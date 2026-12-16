"""ImageNet 迁移学习。三种架构共享数据、预处理与选模规则。"""

import random
import time
import platform
from collections import Counter
from datetime import datetime
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T
from PIL import Image, ImageOps
from common import save, table, digest
from experiment import CFG, parser, splits, select, verify


class Photos(Dataset):
    """仅访问给定分区的清单。"""

    def __init__(self, root, items, training):
        """使用一致的 224 像素输入与 ImageNet 标准化。"""
        self.items = items
        self.root = root
        size = CFG["size"]
        ops = (
            [
                T.RandomResizedCrop(size, scale=(0.75, 1.0)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.12, 0.12, 0.1),
            ]
            if training
            else [T.Resize(256), T.CenterCrop(size)]
        )
        self.transform = T.Compose(
            ops
            + [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )

    def __len__(self):
        """返回清单长度。"""
        return len(self.items)

    def __getitem__(self, i):
        """统一 EXIF 方向与颜色通道。"""
        r, target = self.items[i]
        with Image.open(self.root / r["path"]) as im:
            return self.transform(ImageOps.exif_transpose(im).convert("RGB")), target


def network(name, n, pretrained=True):
    """加载官方预训练权重并替换最后一层。"""
    weights = models.get_model_weights(name).DEFAULT
    model = models.get_model(name, weights=weights if pretrained else None)
    if name == "resnet18":
        head = model.fc = nn.Linear(model.fc.in_features, n)
    else:
        head = model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n)
    return model, head, str(weights)


def metrics(cm):
    """行是真实类别，列为预测类别，零分母记零。"""
    tp = np.diag(cm)
    p = tp / cm.sum(0).clip(min=1)
    r = tp / cm.sum(1).clip(min=1)
    f = 2 * tp / (cm.sum(0) + cm.sum(1)).clip(min=1)
    return dict(
        accuracy=float(tp.sum() / cm.sum()),
        macro_f1=float(f.mean()),
        precision=p.tolist(),
        recall=r.tolist(),
        f1=f.tolist(),
        confusion=cm.tolist(),
    )


def fit(a, name, names, items, out):
    """按验证 Macro-F1 早停并保存最优模型与逐图结果。"""
    seed = CFG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dev = torch.device("cpu" if a.device == "cpu" else "cuda:" + a.device)
    amp = dev.type == "cuda"
    run = out / name
    run.mkdir()
    model, head, weights = network(name, len(names))
    model.to(dev)
    trunk = [
        p for p in model.parameters() if all(p is not q for q in head.parameters())
    ]
    opt = torch.optim.AdamW(
        [
            dict(params=trunk, lr=CFG["backbone_lr"]),
            dict(params=head.parameters(), lr=CFG["head_lr"]),
        ],
        weight_decay=CFG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    counts = Counter(i for _, i in items["train"])
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([counts[i] ** -0.5 for i in range(len(names))], device=dev)
    )
    loaders = {
        k: DataLoader(
            Photos(a.root, v, k == "train"),
            batch_size=a.batch,
            shuffle=k == "train",
            num_workers=a.workers,
            pin_memory=amp,
            generator=torch.Generator().manual_seed(seed),
        )
        for k, v in items.items()
    }
    best = -1
    history = []
    start = time.monotonic()
    print(name, weights, flush=True)
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        for x, y in loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("损失非有限值")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            probs = torch.cat(
                [model(x.to(dev)).softmax(1).cpu() for x, _ in loaders["val"]]
            )
        conf, pred = probs.max(1)
        cm = np.zeros((len(names), len(names)), dtype=int)
        predictions = []
        for (row, y), i, c in zip(items["val"], pred.tolist(), conf.tolist()):
            cm[y, i] += 1
            predictions.append(
                dict(
                    path=row["path"], truth=names[y], prediction=names[i], confidence=c
                )
            )
        scores = metrics(cm)
        record = dict(
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            accuracy=scores["accuracy"],
            macro_f1=scores["macro_f1"],
        )
        print(name, record, flush=True)
        history.append(record)
        table(run / "history.csv", record.keys(), history)
        if scores["macro_f1"] > best:
            best = scores["macro_f1"]
            choice = record
            torch.save(
                dict(
                    model=name,
                    state_dict=model.state_dict(),
                    classes=names,
                    epoch=epoch,
                    weights=weights,
                    pilot=a.pilot,
                    task=a.task,
                ),
                run / "best.pth",
            )
            save(run / "val_metrics.json", dict(scores, classes=names))
            table(run / "val_predictions.csv", predictions[0].keys(), predictions)
        if epoch - choice["epoch"] >= CFG["patience"]:
            break
    return dict(
        model=name,
        weights=weights,
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=round(time.monotonic() - start, 2),
        **choice,
    )


def main():
    """同一次比较固定样本顺序和类别顺序，分开保存试跑输出。"""
    p = parser()
    p.add_argument("--task", choices=["fine", "four"], default="fine")
    p.add_argument("--models", nargs="+", choices=CFG["models"], default=CFG["models"])
    a = p.parse_args()
    a.root = a.root.resolve()
    a.epochs = 1 if a.pilot else a.epochs or CFG["epochs"]
    a.batch = a.batch or CFG["batch"]
    if a.batch < 2 or a.epochs < 1:
        raise ValueError("检查 batch 和 epochs")
    names, items = select(a.root, splits(a.root, a.pilot), a.task)
    for split, rows in items.items():
        if len(set(i for _, i in rows)) != len(names):
            raise ValueError(
                split
                + " 类别不完整，四分类需 metadata/confirmed.csv，经人工确认后再训练"
            )
        if a.pilot:
            # 每类固定抽取少量图片，仅验证训练流程
            rng = random.Random(CFG["seed"])
            rng.shuffle(rows)
            items[split] = [
                pair
                for i in range(len(names))
                for pair in [s for s in rows if s[1] == i][
                    : (12 if split == "train" else 6)
                ]
            ]
        for r, _ in items[split]:
            verify(a.root, r)
    out = (
        a.root
        / "runs"
        / ("pilot" if a.pilot else "formal")
        / (a.task + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    save(
        out / "experiment.json",
        dict(
            config=CFG,
            options=dict(vars(a), root=str(a.root)),
            classes=names,
            python=platform.python_version(),
            torch=torch.__version__,
            vision=torchvision.__version__,
            device="cpu"
            if a.device == "cpu"
            else torch.cuda.get_device_name(int(a.device)),
            report=digest(a.root / "splits/split_report.json"),
            samples={k: [(r["sha256"], i) for r, i in v] for k, v in items.items()},
        ),
    )
    results = []
    for name in a.models:
        results.append(fit(a, name, names, items, out))
        results.sort(key=lambda r: -r["macro_f1"])
        table(out / "comparison.csv", results[0].keys(), results)


if __name__ == "__main__":
    main()
