"""统一四分类验证阈值、图像输入和计时，网页与验收复用。"""

import csv
import os
import time
from pathlib import Path
from io import BytesIO
import torch
from PIL import Image, ImageOps
from common import read, digest
from experiment import RULES, CFG
from predict_cls import cutoff
from train_cls import network, Photos

ROOT_DATA = Path(
    os.getenv("ECOSORT_DATA", "/root/autodl-tmp/EcoSort_Data_v2")
).resolve()
NAMES = RULES["categories"]
LIMIT = 12 * 1024 * 1024


def decode(raw):
    """拒绝超大、损坏、动画和过小图，统一方向。"""
    if not raw or len(raw) > LIMIT:
        raise ValueError("请上传 12 MB 以内的图片")
    with Image.open(BytesIO(raw)) as im:
        if im.format not in ("JPEG", "PNG", "WEBP") or getattr(
            im, "is_animated", False
        ):
            raise ValueError("仅支持 JPG、PNG、静态 WebP")
        if min(im.size) < 32 or im.width * im.height > 24000000:
            raise ValueError("短边至少 32 像素，最多 2400 万像素")
        im.load()
        return ImageOps.exif_transpose(im).convert("RGB")


def csv_rows(path):
    """读取带或不带 BOM 的表格。"""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def calibration(folder, target=0.90, legacy=False):
    """仅从对应验证集确定覆盖范围，无法达到目标则全部拒识。"""
    vals = csv_rows(folder / "val_predictions.csv")
    if not vals or any(
        v["truth"] not in NAMES
        or v["prediction"] not in NAMES
        or not 0 <= float(v["confidence"]) <= 1
        for v in vals
    ):
        raise ValueError("缺少有效的四分类验证结果")
    threshold = cutoff(vals, target)
    # 在每个预测类分别统计，避免多数类掩盖少数类的误判。
    limits = {}
    if not legacy:
        for c in NAMES:
            group = sorted(
                (v for v in vals if v["prediction"] == c),
                key=lambda v: -float(v["confidence"]),
            )
            hits = 0
            limits[c] = None
            for i, v in enumerate(group, 1):
                hits += int(v["truth"] == c)
                score = float(v["confidence"])
                if i < len(group) and float(group[i]["confidence"]) == score:
                    continue
                if (
                    i >= 30
                    and i * 100 <= 95 * len(group)
                    and hits / i >= target
                    and threshold is not None
                    and score >= threshold
                ):
                    limits[c] = score
    accepted = []
    for v in vals:
        limit = limits.get(v["prediction"], threshold)
        if limit is not None and float(v["confidence"]) >= limit:
            accepted.append(v)
    return dict(
        **({"by_class": limits} if not legacy else {}),
        threshold=threshold,
        target=target,
        n=len(vals),
        coverage=len(accepted) / len(vals),
        accepted_accuracy=sum(v["truth"] == v["prediction"] for v in accepted)
        / len(accepted)
        if accepted
        else None,
    )


def ranking(run):
    """按验证 Macro-F1 排列已完成的实验。"""
    if not (run / "comparison.csv").exists():
        return []
    rows = csv_rows(run / "comparison.csv")
    return sorted(
        [
            r
            for r in rows
            if r["model"] in CFG["models"] and (run / r["model"] / "best.pth").exists()
        ],
        key=lambda r: -float(r["macro_f1"]),
    )


def current(root):
    """正式目录优先锁定版本，否则使用最新已完成比较的版本。"""
    locked = root / "evaluation/protocol.json"
    if locked.exists():
        spec = read(locked)
        return root / "runs/formal" / spec["run"] / spec["winner"]
    formal = root / "runs/formal"
    for run in sorted(formal.glob("four_*"), reverse=True):
        ranks = ranking(run)
        if ranks:
            return run / ranks[0]["model"]
    return None


class Classifier:
    """只加载本机正式四分类权重。"""

    def __init__(self, folder, device="cpu", target=0.90):
        """恢复训练结构和验证预处理，检查来源。"""
        ck = torch.load(folder / "best.pth", map_location="cpu", weights_only=True)
        if (
            ck["pilot"]
            or ck["task"] != "four"
            or ck["classes"] != NAMES
            or ck["model"] != folder.name
        ):
            raise ValueError("仅支持正式四分类模型")
        self.device = torch.device(device)
        self.model, _, _ = network(ck["model"], 4, False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.transform = Photos(folder, [], False).transform
        self.cal = calibration(folder, target)
        self.name = folder.name
        protocol = folder.parents[3] / "evaluation/protocol.json"
        if protocol.exists():
            spec = read(protocol)
            locked = spec["models"][self.name]
            if "by_class" not in locked["calibration"]:
                self.cal = calibration(folder, target, legacy=True)
            if (
                folder.parent.name != spec["run"]
                or fingerprint(folder) != locked["files"]
                or self.cal != locked["calibration"]
            ):
                raise ValueError("模型和锁定记录不符")

    def explain(self, image):
        """计算最高分输出的 Grad-CAM，叠加于真实 224 中心裁剪上。"""
        import numpy as np
        from matplotlib import colormaps
        from torchvision.transforms import Normalize

        layer = self.model.layer4 if self.name == "resnet18" else self.model.features
        activations = []
        handle = layer.register_forward_hook(
            lambda module, inputs, out: activations.append(out)
        )
        try:
            with torch.enable_grad():
                x = self.transform(image).unsqueeze(0).to(self.device)
                y = self.model(x)
                data = activations[0]
                grad = torch.autograd.grad(y[0, y[0].argmax()], data)[0]
                heat = (
                    (grad.mean((2, 3), keepdim=True) * data).sum(1, keepdim=True).relu()
                )
                heat = (
                    torch.nn.functional.interpolate(
                        heat, size=x.shape[-2:], mode="bilinear", align_corners=False
                    )[0, 0]
                    .detach()
                    .cpu()
                    .numpy()
                )
                if not np.isfinite(heat).all() or heat.max() <= 0:
                    return None
                colors = colormaps["turbo"](heat / heat.max())[:, :, :3]
                norm = self.transform.transforms[-1]
                if not isinstance(norm, Normalize):
                    raise ValueError("归一化方式不匹配")
                rgb = x[0].detach().cpu().permute(1, 2, 0).numpy() * np.array(
                    norm.std
                ) + np.array(norm.mean)
                return Image.fromarray(
                    (np.clip(0.58 * rgb + 0.42 * colors, 0, 1) * 255).astype(np.uint8)
                )
        finally:
            handle.remove()

    @torch.inference_mode()
    def predict(self, image):
        """批量为 1，预处理到概率回传，GPU 同步计时。"""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        x = self.transform(image).unsqueeze(0).to(self.device)
        probs = self.model(x).softmax(1)[0].cpu().tolist()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        ms = (time.perf_counter() - start) * 1000
        score = max(probs)
        th = self.cal.get("by_class", {}).get(
            NAMES[probs.index(score)], self.cal["threshold"]
        )
        return dict(
            prediction=NAMES[probs.index(score)],
            confidence=score,
            threshold=th,
            accepted=th is not None and score >= th,
            ms=ms,
            probabilities=dict(zip(NAMES, probs)),
        )


def fingerprint(folder):
    """冻结模型、验证输出和对应实验记录。"""
    return {
        n: digest(folder / n)
        for n in ("best.pth", "val_predictions.csv", "val_metrics.json")
    }
