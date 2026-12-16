"""按清洗后分组清单生成独立 YOLO 数据目录，原图不受缓存和 JPEG 修复影响。"""

import shutil
from datetime import datetime
from collections import Counter
from pathlib import Path
import yaml
from common import ROOT, read, save, digest
from experiment import CFG, parser, splits, verify


def export(root, parts, dest, pilot):
    """按第一阶段的框类别名重新编码，避免不同导出版本的 ID 顺序不一致。"""
    names = read(ROOT / "configs/datasets.yaml")["roboflow"]["classes"]
    data = dict(path=str(dest.resolve()), names=names)
    mapping = {}
    for split, rows in parts.items():
        if split not in ("train", "val"):
            raise ValueError("禁止导出测试集")
        images = dest / "images" / split
        labels = dest / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        data[split] = "images/" + split
        counts = Counter()
        for row in rows:
            if row["task"] != "detection" or row["source"] != "roboflow":
                continue
            classes = row["original_labels"]
            if not classes or len(classes) != len(row["boxes"]):
                raise ValueError("缺少框或类别")
            if pilot and all(
                counts[c] >= (6 if split == "train" else 2) for c in classes
            ):
                continue
            p = verify(root, row)
            if digest(root / row["annotation"]) != row["annotation_hash"]:
                raise ValueError("标注已变化")
            stem = row["sha256"]
            mapping[stem] = [split, row["path"]]
            shutil.copyfile(p, images / (stem + p.suffix.lower()))
            lines = []
            for c, box in zip(classes, row["boxes"]):
                lines.append(" ".join(map(str, [names.index(c)] + box[1:])))
            (labels / (stem + ".txt")).write_text(
                "\n".join(lines) + "\n", encoding="utf8"
            )
            counts.update(classes)
        print(split, "框数", counts, flush=True)
        if not counts or (not pilot and set(counts) != set(names)):
            raise ValueError(split + " 缺少 Roboflow 检测样本或类别")
    save(dest / "sources.json", mapping)
    target = dest / "data.yaml"
    target.write_text(yaml.safe_dump(data), encoding="utf8")
    return target


def main():
    """从 COCO 预训练权重开始，独立输出指标与权重。"""
    cfg = CFG["detect"]
    p = parser()
    p.add_argument("--weights", type=Path, default=Path(cfg["weights"]))
    a = p.parse_args()
    root = a.root.resolve()
    parts = splits(root, a.pilot)
    out = (
        root
        / "runs"
        / ("pilot" if a.pilot else "formal")
        / ("yolo11n_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    yaml_file = export(root, parts, out / "dataset", a.pilot)
    from ultralytics import YOLO

    detector = YOLO(str(a.weights))
    detector.train(
        data=str(yaml_file),
        project=str(out),
        name="detect",
        epochs=1 if a.pilot else a.epochs or cfg["epochs"],
        imgsz=320 if a.pilot else cfg["size"],
        batch=a.batch or cfg["batch"],
        workers=a.workers,
        seed=CFG["seed"],
        device=a.device,
        patience=cfg["patience"],
        deterministic=True,
        plots=not a.pilot,
        amp=a.device != "cpu",
        cache=False,
    )
    print("检测输出", out)


if __name__ == "__main__":
    main()
