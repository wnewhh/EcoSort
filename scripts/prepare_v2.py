"""创建独立复核版本，候选图不自动产生四分类真值。"""

import csv
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from common import ROOT, arguments, read, save, digest, table
from check_hazard import NAME, check
from labels_four import supplement

CODES = {"256": "insecticide", "260": "ointment", "261": "pills", "264": "nail_polish"}


def seen(root):
    """收集所有已知试跑的训练和验证哈希，重划时禁止分入测试。"""
    old = root / "metadata/pilot_exclusions.json"
    used = set(read(old)) if old.exists() else set()
    pilot = root / "runs/pilot"
    for p in pilot.glob("*/experiment.json"):
        for part in read(p)["samples"].values():
            used.update(h for h, _ in part)
    for p in pilot.glob("*/dataset/sources.json"):
        used.update(read(p))
    return sorted(used)


def candidates(folder, review):
    """核对来源编号及人工选择，未传选择表时仅创建完整待审池。"""
    with (folder / "manifest.csv").open(encoding="utf-8-sig") as f:
        by_path = {r["path"]: r for r in csv.DictReader(f)}
    if review is None:
        return list(by_path.values())
    decisions = read(review)
    if not isinstance(decisions, dict) or any(
        p not in by_path or v not in ("保留外观候选", "排除", "待核实")
        for p, v in decisions.items()
    ):
        raise ValueError("审核 JSON 与原始候选不匹配")
    selected = [r for p, r in by_path.items() if decisions.get(p) == "保留外观候选"]
    if not selected:
        raise ValueError("没有已保留的外观候选")
    return selected


def prepare(a):
    """只写全新目录，联合清洗并保留旧版本的人工复核依据。"""
    src = a.root.resolve()
    target = a.target.resolve() if a.target else src.with_name(src.name + "_v2")
    if (
        target.exists()
        or src in target.parents
        or ROOT in target.parents
        or target == ROOT
    ):
        raise ValueError(
            "目标必须为项目及原数据目录之外的新目录，拒绝覆盖 " + str(target)
        )
    if (src / "splits/seal.json").exists() or (src / "runs/formal").exists():
        raise ValueError("已经封存或正式训练，需单独设计不改变历史测试集的增量方案")
    original = src / "raw"
    if (
        not original.is_dir()
        or original.is_symlink()
        or any(p.is_symlink() for p in original.rglob("*"))
        or (original / "supplement").exists()
    ):
        raise ValueError("原始目录不存在、包含链接或已经补充")
    check(src, a.archive)
    folder = src / "review_only/hazard" / NAME
    rows = candidates(folder, a.review)
    used = seen(src)
    print(
        "待审候选",
        len(rows),
        "已知试跑图片",
        len(used),
        "新数据目录",
        target,
        flush=True,
    )
    target.mkdir()
    meta = target / "metadata"
    supplement(target)
    save(meta / "pilot_exclusions.json", used)
    shutil.copytree(original, target / "raw")
    records = []
    for r in rows:
        path = Path(r["path"])
        dest = Path("raw/supplement") / CODES[path.parts[1]] / path.name
        (target / dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / path, target / dest)
        if digest(target / dest) != r["sha256"]:
            raise ValueError("候选复制校验失败")
        records.append(dict(r, destination=str(dest)))
    table(meta / "hazard_candidates.csv", records[0].keys(), records)
    for p in (src / "metadata").glob("*_source.json"):
        shutil.copyfile(p, meta / p.name)
    save(
        meta / "supplement_source.json",
        dict(
            source="https://huggingface.co/datasets/fritz1024/garbage265-classification/tree/0c4ded172264068ec61a886c1f618cfddf3ca2ae",
            license="未核实，复核用",
            review_sha256=digest(a.review) if a.review else None,
        ),
    )
    cfg = meta / "extended.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/clean_dataset.py"),
            "--root",
            str(target),
            "--config",
            str(cfg),
        ],
        check=True,
    )
    manifest = read(target / "cleaned/manifest.json")
    hashes = {r["path"]: r["sha256"] for r in manifest}
    if (src / "cleaned/manifest.json").exists():
        old = {r["path"]: r["sha256"] for r in read(src / "cleaned/manifest.json")}
        changed = [p for p, h in old.items() if hashes.get(p) != h]
        if changed:
            raise ValueError(
                "新版本有原图片缺失或变化，请检查冲突清单 " + str(changed[:3])
            )
    from groups import entries

    for file, cols in [
        ("groups.csv", ["path", "group_id"]),
        ("reviews.csv", ["a", "b", "decision"]),
    ]:
        p = src / "metadata" / file
        if p.exists():
            if not (src / "cleaned/manifest.json").exists():
                raise ValueError("无法核实旧审核记录")
            choices = list(entries(p, cols))
            if file == "groups.csv":
                table(meta / file, cols, [dict(path=x, group_id=g) for x, g in choices])
            else:
                edges = {
                    frozenset((r["a"], r["b"])): (r["a"], r["b"])
                    for r in read(meta / "near_pairs.json")
                }
                result = []
                for x, y, v in choices:
                    left, right = edges[frozenset((x, y))]
                    result.append(dict(a=left, b=right, decision=v))
                table(meta / file, cols, result)
    from labels_four import worksheet

    worksheet(target, False)
    links = Counter()
    for pair in read(meta / "near_pairs.json"):
        names = sorted(Path(pair[k]).parts[1] for k in ("a", "b"))
        if "supplement" in names:
            links[" + ".join(names)] += 1
    print("新增近重复候选", dict(links), "旧版确认表未自动沿用。请在新版完成目标审核。")


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--target", type=Path)
    p.add_argument("--review", type=Path)
    prepare(p.parse_args())
