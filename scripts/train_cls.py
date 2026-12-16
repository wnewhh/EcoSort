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
                T.RandAugment(num_ops=2, magnitude=CFG["randaugment"]),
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
    """固定每轮随机流，恢复模型、优化器、EMA、缩放器及选模状态。"""
    from optim import Average, stage, checkpoint, plot

    seed = CFG["seed"]
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dev = torch.device("cpu" if a.device == "cpu" else "cuda:" + a.device)
    amp = dev.type == "cuda"
    run = out / name
    run.mkdir(exist_ok=True)
    last = run / "last.pth"
    model, head, weights = network(name, len(names), not last.exists())
    model.to(dev)
    trunk = [
        p for p in model.parameters() if all(p is not q for q in head.parameters())
    ]
    opt = torch.optim.AdamW(
        [dict(params=trunk), dict(params=head.parameters())],
        weight_decay=CFG["weight_decay"],
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    avg = Average(model) if a.ema else None
    counts = Counter(i for _, i in items["train"])
    # 平均权重归一化，避免平滑项因绝对权重尺度变化而失真。
    w = torch.tensor([counts[i] ** -0.5 for i in range(len(names))], device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w / w.mean(), label_smoothing=CFG["smoothing"])
    loaders = {
        k: DataLoader(
            Photos(a.root, v, k == "train"),
            batch_size=a.batch,
            shuffle=k == "train",
            num_workers=a.workers,
            pin_memory=amp,
            generator=torch.Generator(),
        )
        for k, v in items.items()
    }
    history = []
    elapsed = 0.0
    binding = digest(out / "experiment.json")
    if last.exists():
        ck = torch.load(last, map_location="cpu")
        if ck["binding"] != binding or ck["name"] != name:
            raise ValueError("断点与实验不符")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        if avg:
            avg.net.load_state_dict(ck["ema"])
            avg.steps = ck["steps"]
        history = ck["history"]
        elapsed = ck["elapsed"]
        del ck
    start = time.monotonic()
    print(name, weights, "已完成轮数", len(history), flush=True)
    choice = max(history, key=lambda x: x["macro_f1"], default=None)
    for epoch in range(len(history) + 1, a.epochs + 1):
        if choice and epoch - 1 - choice["epoch"] >= CFG["patience"]:
            break
        random.seed(seed + epoch)
        np.random.seed(seed + epoch)
        torch.manual_seed(seed + epoch)
        for loader in loaders.values():
            loader.generator.manual_seed(seed + epoch)
        phase = stage(model, head, opt, epoch, a.epochs, CFG)
        losses = []
        skipped = 0
        for x, y in loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("损失非有限值")
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < scale:
                skipped += 1
            elif avg:
                avg.update(model, CFG["ema_decay"])
            losses.append(loss.item())
        evaluated = avg.net if avg else model
        evaluated.eval()
        with torch.inference_mode():
            logits = torch.cat(
                [evaluated(x.to(dev)).float().cpu() for x, _ in loaders["val"]]
            )
            targets = torch.tensor([y for _, y in items["val"]])
            val_loss = loss_fn(logits.to(dev), targets.to(dev)).item()
            if not np.isfinite(val_loss):
                raise ValueError("验证损失非有限值")
            conf, pred = logits.softmax(1).max(1)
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
            phase=phase,
            optimizer_steps=len(losses) - skipped,
            amp_skipped=skipped,
            train_loss=float(np.mean(losses)),
            val_loss=val_loss,
            accuracy=scores["accuracy"],
            macro_f1=scores["macro_f1"],
            head_lr=opt.param_groups[1]["lr"],
            backbone_lr=opt.param_groups[0]["lr"],
        )
        print(name, record, flush=True)
        history.append(record)
        if choice is None or scores["macro_f1"] > choice["macro_f1"]:
            choice = record
            checkpoint(
                dict(
                    model=name,
                    state_dict=evaluated.state_dict(),
                    classes=names,
                    epoch=epoch,
                    weights=weights,
                    pilot=a.pilot,
                    task=a.task,
                    ema=a.ema,
                ),
                run / "best.pth",
            )
            save(run / "val_metrics.json", dict(scores, classes=names))
            table(run / "val_predictions.csv", predictions[0].keys(), predictions)
        table(run / "history.csv", record.keys(), history)
        checkpoint(
            dict(
                binding=binding,
                name=name,
                state=model.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                history=history,
                ema=avg.net.state_dict() if avg else None,
                steps=avg.steps if avg else 0,
                elapsed=elapsed + time.monotonic() - start,
            ),
            last,
        )
        if a.pause_after == epoch and epoch < a.epochs:
            plot(history, run)
            print("已按指定轮次暂停，可用 --resume", out)
            return None
    seconds = elapsed + time.monotonic() - start
    plot(history, run)
    return dict(
        model=name,
        weights=weights,
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=round(seconds, 2),
        **choice,
    )


def main():
    """同一次比较固定样本顺序和类别顺序，分开保存试跑输出。"""
    p = parser()
    p.add_argument("--task", choices=["fine", "four"], default="fine")
    p.add_argument("--models", nargs="+", choices=CFG["models"], default=CFG["models"])
    from pathlib import Path
    from common import read

    p.add_argument("--resume", type=Path, help="恢复本项目可信的实验目录")
    p.add_argument("--ema", action="store_true")
    p.add_argument("--pause-after", type=int, help="在指定轮后保存并退出")
    a = p.parse_args()
    if len(set(a.models)) != len(a.models):
        p.error("模型名称不能重复")
    a.root = a.root.resolve()
    a.epochs = a.epochs if a.epochs is not None else (1 if a.pilot else CFG["epochs"])
    a.batch = a.batch or CFG["batch"]
    if a.batch < 2 or a.epochs < 1:
        raise ValueError("检查 batch 和 epochs")
    names, items = select(a.root, splits(a.root, a.pilot), a.task)
    for split, rows in items.items():
        if len(set(i for _, i in rows)) != len(names):
            raise ValueError(split + " 类别不完整，请核对数据来源和四分类标签")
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
        print(split, "实际使用图片", len(items[split]), flush=True)
        for r, _ in items[split]:
            verify(a.root, r)
    out = (
        a.root
        / "runs"
        / ("pilot" if a.pilot else "formal")
        / (a.task + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    if a.resume:
        out = a.resume.resolve()
        if out.parent != a.root / "runs" / ("pilot" if a.pilot else "formal"):
            raise ValueError("断点必须在当前数据版本及试跑类型对应的目录")
    else:
        out.mkdir(parents=True)
    print(out, flush=True)
    auto_file = a.root / "metadata/auto_four.json"
    manifest = dict(
        config=CFG,
        options=dict(
            {k: v for k, v in vars(a).items() if k not in ("resume", "pause_after")},
            root=str(a.root),
        ),
        classes=names,
        python=platform.python_version(),
        torch=torch.__version__,
        vision=torchvision.__version__,
        device="cpu"
        if a.device == "cpu"
        else torch.cuda.get_device_name(int(a.device)),
        report=digest(a.root / "splits/split_report.json"),
        samples={k: [[r["sha256"], i] for r, i in v] for k, v in items.items()},
    )
    if a.task == "four" and auto_file.exists():
        manifest["auto_four"] = read(auto_file)
    f = out / "experiment.json"
    if a.resume:
        if read(f) != manifest:
            raise ValueError("实验数据、参数或设备改变，请使用原始配置恢复")
    else:
        save(f, manifest)
    results = []
    for name in a.models:
        result = fit(a, name, names, items, out)
        if result is None:
            return
        results.append(result)
        results.sort(key=lambda r: -r["macro_f1"])
        table(out / "comparison.csv", results[0].keys(), results)


if __name__ == "__main__":
    main()
