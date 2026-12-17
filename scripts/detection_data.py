"""整合 Roboflow、TACO 与自动框。在已封存版本之外构建新训练目录。"""

import math
import shutil
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import yaml
from PIL import Image, ImageOps
from auto_boxes import context, parser, normalize, MODELS
from common import digest, read, save
from experiment import verify
from clean_dataset import examine
from inspect_dataset import annotation


def key(name):
    """忽略标点、大小写差异。"""
    return "".join(c for c in name.casefold() if c.isalnum())


def external(folder, src, cfg, skipped):
    """读取标准 YOLO 检测导出或 TACO COCO JSON，保留多框。"""
    mapping = {key(k): v for k, v in cfg[src].items()}
    if (
        not folder.is_dir()
        or folder.is_symlink()
        or any(p.is_symlink() for p in folder.rglob("*"))
    ):
        raise ValueError("请解压到独立且无符号链接的目录 " + str(folder))
    files = list(folder.rglob("annotations.json" if src == "taco" else "data.yaml"))
    if len(files) != 1:
        raise ValueError("需要唯一的 data.yaml 或 TACO annotations.json " + str(folder))
    spec = files[0]
    meta = read(spec)
    if src == "taco":
        cats = {c["id"]: c["name"] for c in meta["categories"]}
        idx = defaultdict(list)
        for b in meta["annotations"]:
            idx[b["image_id"]].append(b)
        items = [(spec.parent / i["file_name"], "pool", i) for i in meta["images"]]
    else:
        names = meta["names"]
        if isinstance(names, dict):
            names = [
                names[i] if i in names else names[str(i)] for i in range(len(names))
            ]
        items = [
            (p, "train" if k == "train" else "val", None)
            for k in ("train", "valid", "val")
            for p in sorted((spec.parent / k / "images").glob("*"))
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        ]
    for p, split, info in items:
        if folder.resolve() not in p.resolve().parents:
            raise ValueError("图片路径越界")
        reason = None
        boxes = []
        try:
            if info:
                for b in idx[info["id"]]:
                    name = mapping.get(key(cats[b["category_id"]]))
                    if not name or b.get("iscrowd"):
                        skipped[src + "/忽略框/" + cats[b["category_id"]]] += 1
                        continue
                    x, y, w, h = b["bbox"]
                    boxes.append(
                        dict(
                            name=name,
                            xywh=normalize(
                                (x, y, x + w, y + h), info["width"], info["height"]
                            ),
                        )
                    )
            else:
                ann = annotation(p, names)
                reason = ann.get("reason")
                for original, b in zip(ann["original_labels"], ann["boxes"]):
                    name = mapping.get(key(original))
                    if name:
                        boxes.append(dict(name=name, xywh=b[1:]))
                    else:
                        skipped[src + "/忽略框/" + original] += 1
            if reason or not boxes:
                skipped[src + "/" + (reason or "无映射框")] += 1
                continue
            row = examine(
                dict(path=str(p), label=src, source=src, split=split, targets=boxes)
            )
            if row.get("reason"):
                skipped[src + "/" + row["reason"]] += 1
                continue
            with Image.open(p) as im:
                if im.getexif().get(274, 1) != 1 or (
                    info and im.size != (info["width"], info["height"])
                ):
                    skipped[src + "/尺寸或方向异常"] += 1
                    continue
            yield row
        except (ValueError, OSError, ZeroDivisionError):
            skipped[src + "/图片或框异常"] += 1


def isolate(old, new):
    """新增图对全基线及彼此查重。冲突分量整体隔离，同源增强副本同组。"""
    values = np.array([int(r["phash"], 16) for r in old + new], dtype=np.uint64)
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        axis=1, dtype=np.uint8
    )
    parent = list(range(len(new)))

    def find(i):
        """并查集路径压缩。"""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        """合并所有间接相连的候选。"""
        parent[find(i)] = find(j)

    hits = {}
    family = {}
    exact = {r["sha256"] for r in old}
    n = len(old)
    for i, r in enumerate(new):
        d = bits[(values[: n + i] ^ values[n + i]).view(np.uint8).reshape(-1, 8)].sum(
            axis=1, dtype=np.uint8
        )
        if r["sha256"] in exact or np.any(d[:n] <= 6):
            hits[i] = "基线完全重复" if r["sha256"] in exact else "基线近重复"
        for j in np.flatnonzero(d[n:] <= 6):
            join(i, int(j))
        stem = Path(r["path"]).stem
        if ".rf." in stem:
            join(i, family.setdefault(stem.split(".rf.")[0], i))
    groups = defaultdict(list)
    for i in range(len(new)):
        groups[find(i)].append(i)
    kept = []
    rejected = []
    for ids in groups.values():
        group = min(new[i]["sha256"] for i in ids)
        partitions = {new[i]["split"] for i in ids} - {"pool"}
        # 不把公开验证图挪入训练。跨分区冲突整组隔离。
        bad = any(i in hits for i in ids) or len(partitions) > 1
        split = next(
            iter(partitions), "val" if int(group[:8], 16) % 5 == 0 else "train"
        )
        seen = {}
        conflict = False
        for i in ids:
            row = new[i]
            if seen.setdefault(row["sha256"], row["targets"]) != row["targets"]:
                conflict = True
        used = set()
        for i in ids:
            row = new[i]
            if bad or conflict or row["sha256"] in used:
                rejected.append(
                    dict(
                        path=row["path"],
                        group=group,
                        reason=hits.get(
                            i, "冲突关联组" if bad or conflict else "新增完全重复"
                        ),
                    )
                )
            else:
                kept.append(dict(row, split=split, group_id="external-" + group))
            used.add(row["sha256"])
    return kept, rejected


def baseline(root, parts, work, cfg, binding, skipped, no_pseudo=False):
    """原有检测框按名称重编码，仅接受来自训练清单的自动框。"""
    cache = work / "pseudo"
    if not no_pseudo and cache.exists():
        settings = read(cache / "settings.json")
        if settings["models"] != MODELS or any(
            settings[k] != v for k, v in binding.items()
        ):
            raise ValueError("自动框版本过期")
    for split, rows in parts.items():
        for row in rows:
            pseudo = row["task"] == "classification"
            if pseudo:
                if no_pseudo:
                    continue
                file = cache / (row["sha256"] + ".json")
                if split != "train" or not file.is_file():
                    continue
                if settings.get("skip_supplement") and row["source"] == "supplement":
                    continue
                rec = read(file)
                if rec["sha256"] != row["sha256"] or rec["label"] != row["label"]:
                    raise ValueError("自动框身份不符")
                boxes = rec["boxes"]
                if not boxes:
                    skipped["自动框未通过"] += 1
                    continue
                for b in boxes:
                    if (
                        cfg["prompts"][row["label"]][b["phrase"]] != b["name"]
                        or not settings["threshold"] <= b["score"] <= 1
                        or not 0.75 <= b["sam"] <= 1.5
                    ):
                        raise ValueError("自动框与原始标签不匹配")
            else:
                if digest(root / row["annotation"]) != row["annotation_hash"] or len(
                    row["original_labels"]
                ) != len(row["boxes"]):
                    raise ValueError("原标注变化")
                boxes = [
                    dict(name=name, xywh=b[1:])
                    for name, b in zip(row["original_labels"], row["boxes"])
                ]
            yield dict(
                row,
                path=str(verify(root, row)),
                split=split,
                targets=boxes,
                pseudo=pseudo,
            )


def export(rows, folder, cfg):
    """生成独立 YOLO 副本，保持原始数据不变。只启用训练中有样本的类别。"""
    counts = {
        s: Counter(b["name"] for r in rows if r["split"] == s for b in r["targets"])
        for s in ("train", "val")
    }
    names = [k for k in cfg["classes"] if counts["train"][k]]
    if not names or not counts["val"]:
        raise ValueError("缺少训练图片或可信验证框，不能使用自动框验证")
    if set(counts["val"]) - set(names) or set(counts["train"]) - set(names):
        raise ValueError(
            "存在无训练样本或未配置类别 "
            + str((set(counts["val"]) | set(counts["train"])) - set(names))
        )
    hashes = set()
    groups = {}
    for r in rows:
        split = r["split"]
        sha = r["sha256"]
        if (
            sha in hashes
            or groups.setdefault(r["group_id"], split) != split
            or split not in counts
            or (r.get("pseudo") and split != "train")
        ):
            raise ValueError("数据重复或分区泄漏")
        hashes.add(sha)
        image = Path(r["path"])
        if digest(image) != sha:
            raise ValueError("源图变化")
        stem = folder / "images" / split
        labels = folder / "labels" / split
        stem.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        if r.get("pseudo"):
            target = stem / (sha + ".png")
            with Image.open(image) as im:
                ImageOps.exif_transpose(im).convert("RGB").save(target)
        else:
            target = stem / (sha + image.suffix.lower())
            shutil.copyfile(image, target)
        lines = []
        for b in r["targets"]:
            x, y, w, h = b["xywh"]
            if (
                not all(math.isfinite(z) and 0 <= z <= 1 for z in (x, y, w, h))
                or min(w, h) <= 0
                or min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) < -0.001
            ):
                raise ValueError("非法检测框")
            lines.append(" ".join(map(str, [names.index(b["name"]), x, y, w, h])))
        label = labels / (sha + ".txt")
        label.write_text("\n".join(lines) + "\n", encoding="utf8")
        r.update(
            image=str(target.relative_to(folder)),
            image_hash=digest(target),
            label_hash=digest(label),
        )
    data = dict(path=str(folder), train="images/train", val="images/val", names=names)
    (folder / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf8")
    return dict(
        boxes=counts,
        images=Counter(r["split"] for r in rows),
        pseudo_images=sum(bool(r.get("pseudo")) for r in rows),
        without_validation=sorted(set(names) - set(counts["val"])),
    )


def build(a):
    """把增强集写入新版本，只有完整核验后才写就绪标记。"""
    parts, cfg, binding = context(a)
    manifest = a.root / "cleaned/manifest.json"
    if digest(manifest) != read(a.root / "splits/split_report.json")["manifest_sha256"]:
        raise ValueError("清洗清单不匹配")
    old = read(manifest)
    skipped = Counter()
    new = []
    sources = {}
    for src in ("edith", "waste", "taco"):
        folder = a.work / "sources" / src
        if folder.exists():
            batch = list(external(folder, src, cfg, skipped))
            print(src, "可用候选", len(batch), flush=True)
            if not batch:
                raise ValueError("未找到可用标注 " + str(folder) + " " + str(skipped))
            spec = next(
                folder.rglob("annotations.json" if src == "taco" else "data.yaml")
            )
            sources[src] = dict(
                file=str(spec), sha256=digest(spec), accepted_before_dedup=len(batch)
            )
            new.extend(batch)
    additions, rejected = isolate(old, new)
    no_pseudo = getattr(a, "no_pseudo", False)
    rows = list(baseline(a.root, parts, a.work, cfg, binding, skipped, no_pseudo))
    # 只在新增验证集中出现的类别无法训练，整幅隔离，防止漏标成背景。
    trained = {
        b["name"]
        for r in rows + additions
        if r["split"] == "train"
        for b in r["targets"]
    }
    for r in additions:
        absent = {b["name"] for b in r["targets"]} - trained
        if absent:
            rejected.append(
                dict(
                    path=r["path"],
                    group=r["group_id"],
                    reason="仅验证集有该类",
                    classes=sorted(absent),
                )
            )
        else:
            rows.append(r)
    if not any(r.get("pseudo") or r["source"] in sources for r in rows):
        raise ValueError("未找到可用新增数据")
    if not a.version.isidentifier():
        raise ValueError("版本名使用字母开头，限字母数字下划线")
    dest = a.work / "datasets" / a.version
    dest.mkdir(parents=True)
    summary = export(rows, dest, cfg)
    save(dest / "manifest.json", rows)
    save(dest / "excluded.json", rejected)
    summary.update(
        binding,
        skipped=skipped,
        sources=sources,
        pseudo_settings=read(a.work / "pseudo/settings.json")
        if not no_pseudo and (a.work / "pseudo/settings.json").is_file()
        else None,
        by_source=Counter(r["split"] + "/" + r["source"] for r in rows),
        isolated=len(rejected),
        manifest=digest(dest / "manifest.json"),
        yaml=digest(dest / "data.yaml"),
    )
    save(dest / "summary.json", summary)
    print(dest, summary)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--version", default="expanded")
    p.add_argument("--no-pseudo", action="store_true", help="仅使用数据集已有检测框")
    build(p.parse_args())
