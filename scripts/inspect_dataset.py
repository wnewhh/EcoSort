"""识别两个分类来源和一个检测来源。检测图保留多框标签及原始划分。"""

import math
from collections import Counter
from pathlib import Path

from common import META, ROOT, arguments, digest, logging, read, save, start


def annotation(path, names):
    """检查归一化 YOLO 检测框，空标签视为待核实负样本。"""
    label = path.parent.parent / "labels" / (path.stem + ".txt")
    result = dict(
        annotation=str(label),
        boxes=[],
        original_labels=[],
        original_split=path.parent.parent.name,
    )
    if not label.is_file():
        return dict(result, reason="missing_annotation")
    result["annotation_hash"] = digest(label)
    try:
        for line in label.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            index, *coords = line.split()
            i = int(index)
            x, y, w, h = map(float, coords)
            if (
                not 0 <= i < len(names)
                or not all(math.isfinite(z) and 0 <= z <= 1 for z in (x, y, w, h))
                or min(w, h) <= 0
                or min(x - w / 2, y - h / 2) < -0.001
                or max(x + w / 2, y + h / 2) > 1.001
            ):
                raise ValueError
            result["boxes"].append([i, x, y, w, h])
            result["original_labels"].append(names[i])
    except (ValueError, UnicodeError):
        result["reason"] = "invalid_annotation"
    if not result["boxes"]:
        result.setdefault("reason", "empty_annotation_review")
    return result


def inspect(raw, cfg):
    """目录确定标签，原始路径用于追溯；不使用文件名猜测实物编号。"""
    sources = read(ROOT / "configs/datasets.yaml")
    lookup = {
        (r["source"], f.casefold()): r["original_class"]
        for r in cfg["rules"]
        for f in r["folders"]
    }
    items, unknown = [], set()
    if not raw.is_dir() or raw.is_symlink():
        raise ValueError("原始目录不存在或不安全")
    paths = sorted(raw.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("禁止使用原始目录符号链接")
    for d in paths:
        if d.is_dir() and not any(d.iterdir()):
            source = d.relative_to(raw).parts[0]
            if source != "roboflow" and (source, d.name.casefold()) not in lookup:
                unknown.add(str(d))
    for folder in raw.iterdir():
        if (
            folder.is_dir()
            and folder.name not in sources
            and not any(key[0] == folder.name for key in lookup)
        ):
            unknown.add(str(folder))
    rf = raw / "roboflow"
    if rf.exists() and any(rf.iterdir()):
        (y,) = rf.rglob("data.yaml")
        names = read(y)["names"]
        if isinstance(names, dict):
            names = [names[i] for i in range(len(names))]
        if sorted(names) != sorted(sources["roboflow"]["classes"]):
            raise ValueError("Roboflow 类别改变，需核验版本和映射")
    for p in paths:
        if not p.is_file():
            continue
        parts = p.relative_to(raw).parts
        src = parts[0]
        if src == "roboflow":
            if p.parent.name != "images":
                continue
            a = annotation(p, names)
            label = "+".join(sorted(set(a["original_labels"]))) or "unlabeled"
            items.append(
                dict(
                    path=str(p),
                    source=src,
                    label=src + "/" + label,
                    task="detection",
                    **a,
                )
            )
            continue
        if src == "realwaste" and p.name == "README.md" and len(parts) == 3:
            continue
        folder = p.parent.name
        original = lookup.get((src, folder.casefold()))
        if not original:
            unknown.add(str(p.parent))
        items.append(
            dict(
                path=str(p),
                source=src,
                raw_folder=folder,
                original_labels=[original] if original else [],
                label=src + "/" + original if original else None,
                task="classification",
            )
        )
    counts = Counter(x["label"] or "unknown" for x in items)
    info = dict(
        files=len(items),
        sources=Counter(x["source"] for x in items),
        counts=counts,
        unknown_dirs=sorted(unknown),
    )
    save(META / "inventory.json", items)
    save(META / "inspection.json", info)
    logging.info("%s", info)
    return items


if __name__ == "__main__":
    a = start(arguments(__doc__))
    if not inspect(Path("raw"), read(a.config)):
        raise SystemExit("目录为空")
