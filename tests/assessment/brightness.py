"""保持权重不变，对相同 42 张原图做三档亮度配对实验。"""
import argparse
import csv
import hashlib
from pathlib import Path
import zipfile
from io import BytesIO

import torch
from PIL import Image, ImageOps
from torchvision import models, transforms as T
from .records import rows, require

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "efficientnet_b0": ("EfficientNet-B0", "ff946bef35f9599e1d00ca99f8098cfaaa6a58957795291e91e91868b70eafc4"),
    "resnet18": ("ResNet18", "96c7d697ab45826b1208c7bb492016379733b043f0d1ba7646e9b36cda79a25f"),
    "mobilenet_v3_small": ("MobileNetV3-Small", "7e46b2c5ae11c16256174604623112520450012f42df08303d1e096e1fb9d52a"),
}


def load_pixels(archive, samples):
    """按项目原预处理顺序解码，仅读取常规图，不解压到磁盘。"""
    transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
    images = []
    with zipfile.ZipFile(archive) as pack:
        for item in samples:
            with Image.open(BytesIO(pack.read("EcoSort_External_62/" + item["路径"]))) as im:
                images.append(transform(ImageOps.exif_transpose(im).convert("RGB")))
    return torch.stack(images)


def measure(args):
    """逐模型复现原图预测，随后只改变归一化前的像素强度。"""
    torch.set_num_threads(2)
    baseline = rows(args.reference)
    samples = [x for x in baseline if x["模型"] == "EfficientNet-B0" and x["参考标签"] != "异常输入"]
    require(len(samples) == len({x["编号"] for x in samples}) == 42, "独立常规样本不完整")
    pixels = load_pixels(args.photos, samples)
    norm = T.Normalize([.485, .456, .406], [.229, .224, .225])
    for name, (title, sha) in MODELS.items():
        data = (args.run / name / "best.pth").read_bytes()
        require(hashlib.sha256(data).hexdigest() == sha, "权重与报告不一致")
        ck = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
        net = models.get_model(name, weights=None, num_classes=4)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        ref = {x["编号"]: x["最高分类别"] for x in baseline if x["模型"] == title}
        for gain in (1.0, 0.6, 1.4):
            with torch.inference_mode():
                scores = torch.cat([net(norm((b * gain).clamp(0, 1))).softmax(1)
                                    for b in pixels.split(6)])
            count = change = 0
            for x, score in zip(samples, scores):
                label = ck["classes"][int(score.argmax())]
                prev = ref[x["编号"]]
                truth = x["参考标签"]
                count += label == truth
                change += label != prev
                yield [title, x["编号"], x["路径"], x["背景"], x["亮度代理"], truth,
                       gain, label, float(score.max()), prev, label != prev, label == truth]
            if gain == 1:
                require(change == 0, "原图预测未复现，停止比较")
            print(title, gain, "正确", count, "改变", change)


def main():
    """先完成实验再写入一个新文件，避免覆盖既有记录。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photos", type=Path, required=True, help="原 EcoSort_External_62.zip")
    p.add_argument("--run", type=Path, required=True, help="含三模型子目录的 four_*")
    p.add_argument("--reference", type=Path, default=ROOT / "records/EcoSort_三模型逐图结果.csv")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("输出已存在，请指定新文件")
    results = list(measure(args))
    with args.out.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["模型", "编号", "路径", "背景", "原始亮度代理", "参考标签",
                         "像素倍率", "预测", "最高分", "原图预测", "类别变化", "正确"])
        writer.writerows(results)
