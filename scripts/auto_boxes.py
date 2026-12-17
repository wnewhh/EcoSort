"""用 Grounding DINO + SAM 生成有来源记录的训练框。只读取分类训练图。"""

import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
from common import ROOT, read, digest, save
from experiment import splits, verify

CONFIG = ROOT / "configs/detection_v2.yaml"
BASE = Path("/root/autodl-tmp/EcoSort_Data_v2")
WORK = BASE.with_name("EcoSort_Detection_v2")
MODELS = {
    "IDEA-Research/grounding-dino-tiny": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    "facebook/sam-vit-base": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
}


def normalize(box, w, h):
    """将像素角点转成归一化 YOLO 坐标，拒绝非法几何。"""
    x, y, r, b = box
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("边界框越界")
    return [(x + r) / (2 * w), (y + b) / (2 * h), (r - x) / w, (b - y) / h]


def refine(mask, box, quality):
    """过滤空掩码、低质量、面积异常、与文本框不一致的目标。"""
    h, w = mask.shape
    y, x = np.nonzero(mask)
    if not len(x) or not 0.75 <= quality <= 1.5:
        return None
    left, t, r, b = map(int, (x.min(), y.min(), x.max() + 1, y.max() + 1))
    area = (r - left) * (b - t)
    a, c, d, e = box
    inter = max(0, min(d, r) - max(a, left)) * max(0, min(e, b) - max(c, t))
    if (
        not 0.005 <= area / (w * h) <= 0.95
        or min(r - left, b - t) < 8
        or len(x) / area < 0.12
        or inter / (area + (d - a) * (e - c) - inter) < 0.5
    ):
        return None
    return normalize((left, t, r, b), w, h)


class Teacher:
    """两个预训练模型只加载一次，支持离线目录。"""

    def __init__(self, device, models=None):
        """固定上游版本，禁用自定义 CUDA 算子。"""
        from transformers import (
            AutoProcessor,
            AutoModelForZeroShotObjectDetection,
            SamModel,
            SamProcessor,
        )

        def load(cls, key, **kw):
            """优先从用户指定本地权重目录加载。"""
            return cls.from_pretrained(
                str(models / key) if models else key,
                revision=MODELS[key],
                local_files_only=bool(models),
                **kw,
            )

        d, s = MODELS
        self.device = device
        self.dp = load(AutoProcessor, d)
        self.d = (
            load(
                AutoModelForZeroShotObjectDetection,
                d,
                use_safetensors=True,
                disable_custom_kernels=True,
            )
            .eval()
            .to(device)
        )
        self.sp = load(SamProcessor, s)
        self.s = load(SamModel, s, use_safetensors=True).eval().to(device)

    def predict(self, image, prompts, threshold):
        """只接受完整匹配的短语，先去重，再用 SAM 掩码收紧外框。"""
        import torch
        from torchvision.ops import nms

        w, h = image.size
        with torch.inference_mode():
            inp = self.dp(
                images=image, text=". ".join(prompts) + ".", return_tensors="pt"
            ).to(self.device)
            out = self.d(**inp)
            pred = self.dp.post_process_grounded_object_detection(
                out,
                inp.input_ids,
                box_threshold=threshold,
                text_threshold=0.25,
                target_sizes=[(h, w)],
            )[0]
            boxes = pred["boxes"].cpu()
            scores = pred["scores"].cpu()
            boxes[:, 0::2].clamp_(0, w)
            boxes[:, 1::2].clamp_(0, h)
            ids = [
                i
                for i in nms(boxes, scores, 0.5).tolist()
                if pred["labels"][i].strip() in prompts
                and bool(((boxes[i, 2:] - boxes[i, :2]) >= 8).all())
            ]
            if not ids or len(ids) > 12:
                return []
            # 按框分批解码，限制大图掩码的峰值内存。
            result = []
            embedding = None
            for offset in range(0, len(ids), 4):
                batch = ids[offset : offset + 4]
                data = self.sp(
                    images=image,
                    input_boxes=[boxes[batch].tolist()],
                    return_tensors="pt",
                )
                if embedding is None:
                    embedding = self.s.get_image_embeddings(
                        data.pixel_values.to(self.device)
                    )
                sam = self.s(
                    image_embeddings=embedding,
                    input_boxes=data.input_boxes.to(self.device),
                    multimask_output=False,
                )
                masks = self.sp.image_processor.post_process_masks(
                    sam.pred_masks.cpu(), data.original_sizes, data.reshaped_input_sizes
                )[0]
                for j, i in enumerate(batch):
                    q = float(sam.iou_scores[0, j, 0])
                    coords = refine(masks[j, 0].numpy(), boxes[i].tolist(), q)
                    if coords:
                        phrase = pred["labels"][i].strip()
                        result.append(
                            dict(
                                name=prompts[phrase],
                                xywh=coords,
                                phrase=phrase,
                                score=float(scores[i]),
                                sam=q,
                            )
                        )
            return result


def context(a):
    """隔离输出目录，限定已冻结的基线，不读取测试图片。"""
    a.root = a.root.resolve()
    a.work = a.work.resolve()
    if any(
        p == a.work or p in a.work.parents or a.work in p.parents
        for p in (ROOT, a.root)
    ):
        raise ValueError("增强目录必须独立于项目和原数据目录")
    parts = splits(a.root)
    a.work.mkdir(exist_ok=True, parents=True)
    return (
        parts,
        read(CONFIG),
        dict(config=digest(CONFIG), report=digest(a.root / "splits/split_report.json")),
    )


def annotate(a, teacher=None):
    """按原始细类限量，缓存单图结果，重跑可续接。"""
    parts, cfg, binding = context(a)
    if not 0.25 <= a.threshold <= 1 or a.per_label < 0:
        raise ValueError("检查阈值与每类数量")
    folder = a.work / "pseudo"
    folder.mkdir(exist_ok=True)
    params = dict(
        binding,
        models=MODELS,
        threshold=a.threshold,
        local=str(a.models) if a.models else None,
    )
    if getattr(a, "skip_supplement", False):
        params["skip_supplement"] = True
    meta = folder / "settings.json"
    if meta.exists() and read(meta) != params:
        # 模型首次下载失败只留下设置，尚无自动标注时允许改用离线目录。
        previous = read(meta)
        previous["local"] = params["local"]
        if previous != params or any(p != meta for p in folder.glob("*.json")):
            raise ValueError("配置或基线变化，请指定新的 --work")
    save(meta, params)
    tried = Counter()
    got = Counter()
    for row in sorted(parts["train"], key=lambda x: x["sha256"]):
        key = row["label"]
        if (
            row["task"] != "classification"
            or (params.get("skip_supplement") and row["source"] == "supplement")
            or key not in cfg["prompts"]
            or (a.per_label and tried[key] >= a.per_label)
        ):
            continue
        tried[key] += 1
        file = folder / (row["sha256"] + ".json")
        if not file.exists():
            if teacher is None:
                print(
                    "加载 Grounding DINO 与 SAM 权重，首次运行约下载 1 GiB", flush=True
                )
                teacher = Teacher(a.device, a.models)
            with Image.open(verify(a.root, row)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                boxes = teacher.predict(rgb, cfg["prompts"][key], a.threshold)
            save(file, dict(sha256=row["sha256"], label=key, boxes=boxes))
        got.update(b["name"] for b in read(file)["boxes"])
        if sum(tried.values()) <= 3 or sum(tried.values()) % 25 == 0:
            print("已处理", sum(tried.values()), "框", sum(got.values()), flush=True)
    save(
        a.work / "annotation_summary.json",
        dict(attempted=tried, boxes=got, settings=params),
    )
    print("尝试", dict(tried), "通过的自动框", dict(got))


def parser(description):
    """统一原版和增强版目录参数。"""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--work", type=Path, default=WORK)
    return p


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", type=Path)
    p.add_argument(
        "--skip-supplement", action="store_true", help="不使用来源许可待核实的补充图片"
    )
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument(
        "--per-label", type=int, default=100, help="每个原始细类最多尝试数量，0 为全部"
    )
    annotate(p.parse_args())
