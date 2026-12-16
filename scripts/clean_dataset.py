"""只读清洗。清单引用原图，异类同哈希整组隔离。"""

import hashlib
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
from common import (
    CLEAN,
    META,
    Path,
    arguments,
    digest,
    logging,
    read,
    save,
    start,
    suggest,
)
from inspect_dataset import inspect
from PIL import Image, ImageOps
from scipy.fft import dctn

FORMATS = {
    "JPEG": {".jpg", ".jpeg", ".jfif"},
    "PNG": {".png"},
    "WEBP": {".webp"},
    "BMP": {".bmp"},
    "TIFF": {".tiff", ".tif"},
}


def examine(item):
    """校验文件结构，再实际解码，计算低频 DCT 感知哈希与边缘亮度。"""
    path = Path(item["path"])
    data = path.read_bytes()
    row = dict(item, sha256=hashlib.sha256(data).hexdigest(), flags=[])
    try:
        with Image.open(BytesIO(data)) as im:
            row.update(format=im.format, width=im.width, height=im.height)
            if im.format not in FORMATS:
                return dict(row, reason="unsupported_format")
            if path.suffix.lower() not in FORMATS[im.format]:
                row["flags"].append("extension_mismatch")
            if min(im.size) < 1:
                return dict(row, reason="invalid_size")
            if min(im.size) < 32 or max(im.size) > 5 * min(im.size):
                row["flags"].append("unusual_size")
            im.verify()
        with Image.open(BytesIO(data)) as im:
            im.load()
            gray = (
                ImageOps.exif_transpose(im)
                .convert("L")
                .resize((32, 32), Image.Resampling.LANCZOS)
            )
            pixels = np.asarray(gray, dtype=float)
            block = dctn(pixels, type=2)[:8, :8]
            bits = np.packbits(block > np.median(block))
            row["phash"] = bits.tobytes().hex()
            edge = np.r_[pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]]
            row["bright_border"] = bool((edge >= 240).mean() >= 0.9)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return dict(row, reason="oversize_review")
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        return dict(
            row,
            reason="decode_failed"
            if path.suffix.lower() in set.union(*FORMATS.values()) or "format" in row
            else "unknown_file",
            detail=str(exc).split("<_io")[0],
        )
    if not row["label"]:
        return dict(row, reason="unknown_label")
    return row


def deduplicate(rows):
    """完全相同的同类图片只引用第一张，冲突标签全部等待复核。"""
    groups = defaultdict(list)
    bad, keep = [], []
    for row in rows:
        if "reason" in row:
            bad.append(row)
        else:
            groups[row["sha256"]].append(row)
    for group in groups.values():
        if len({(x["label"], x.get("annotation_hash")) for x in group}) > 1:
            bad.extend(dict(x, reason="conflicting_labels") for x in group)
        else:
            keep.append(group[0])
            bad.extend(
                dict(x, reason="exact_copy", original=group[0]["path"])
                for x in group[1:]
            )
    return keep, bad, sum(len(g) - 1 for g in groups.values())


def clean(a):
    """执行完整清洗并记录逐文件结果与计算口径。"""
    cfg = read(a.config)
    rules = {(r["source"], r["original_class"]): r for r in cfg["rules"]}
    items = inspect(a.raw, cfg)
    if not items:
        raise ValueError("目录为空，未生成清单")
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    with ThreadPoolExecutor(a.workers) as pool:
        keep, bad, extra = deduplicate(pool.map(examine, items))
    for row in keep:
        applicable = [rules[(row["source"], c)] for c in row["original_labels"]]
        row["conditional_categories"] = [
            r["category"] or cfg["fallback"] for r in applicable
        ]
        row["unverified_advice"] = [suggest(r, cfg) for r in applicable]
    reasons = Counter(x["reason"] for x in bad)
    summary = dict(
        files=len(items),
        kept=len(keep),
        rejected=len(bad),
        reasons=reasons,
        exact_extra=extra,
        raw_counts=read(META / "inspection.json")["counts"],
        cleaned_counts=Counter(x["label"] for x in keep),
        conditional_counts=Counter(
            c
            for x in keep
            if x["task"] == "classification"
            for c in x["conditional_categories"]
        ),
        config_sha256=digest(a.config),
    )
    save(CLEAN / "manifest.json", keep)
    save(CLEAN / "rejected.json", bad)
    summary["rejected_sha256"] = digest(CLEAN / "rejected.json")
    summary["manifest_sha256"] = digest(CLEAN / "manifest.json")
    save(META / "cleaning_summary.json", summary)
    logging.info("%s", summary)
    if not keep:
        raise SystemExit("没有可用样本")
    from duplicate_check import analyze

    analyze(keep, a.distance, cfg)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--distance", type=int, default=6, choices=range(0, 17))
    clean(start(parser))
