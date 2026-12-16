"""验证覆盖、内容、分组、分层统计及可复现性。"""

from collections import Counter
from itertools import combinations

from common import (
    CLEAN,
    META,
    SPLIT,
    Path,
    arguments,
    digest,
    logging,
    read,
    save,
    start,
)
from groups import MANUAL, entries, fingerprint, inputs
from split_dataset import NAMES, allocate


def require(ok, msg):
    """即使启用 Python 优化选项也执行验证。"""
    if not ok:
        raise ValueError(msg)


def check(parts, expected):
    """独立检查路径、摘要及关联分量，防止伪造组号。"""
    known = {x["path"]: x for group in expected.values() for x in group}
    overlaps = {}
    for a, b in combinations(NAMES, 2):
        metrics = {}
        for field in ["path", "sha256", "group_id"]:
            common = {x[field] for x in parts[a]} & {x[field] for x in parts[b]}
            metrics[field] = len(common)
            require(not common, f"{a}/{b} 有 {field} 交集")
        overlaps[a + "_" + b] = metrics
    rows = [r for part in parts.values() for r in part]
    require(
        len(rows)
        == len(known)
        == len({r["path"] for r in rows})
        == len({r["sha256"] for r in rows}),
        "缺失或重复",
    )
    for row in rows:
        require(known.get(row["path"]) == row, "清单不一致 " + row["path"])
    return overlaps


def validate(a):
    """复算划分并读取磁盘字节校验，全部复核完成后才允许封存。"""
    report = SPLIT / "split_report.json"
    seal = SPLIT / "seal.json"
    files = {k: SPLIT / (k + ".json") for k in NAMES}
    hashes = {k: digest(f) for k, f in files.items()}
    if seal.exists():
        require(
            read(seal) == dict(parts=hashes, report=digest(report)),
            "已封存文件发生变化",
        )
    info = read(report)
    groups, pending = inputs(a.config)
    summary = read(META / "cleaning_summary.json")
    require(
        info["manual_inputs"] == fingerprint() and pending == info["pending_pairs"],
        "复核记录发生变化，请重划",
    )
    for field in ("manifest_sha256", "pairs_sha256"):
        require(info[field] == summary[field], "清洗版本已过期")
    parts = {k: read(f) for k, f in files.items()}
    info["intersections"] = check(parts, groups)
    require(parts == allocate(groups, info["ratios"], info["seed"]), "未能复现划分")
    for k, part in parts.items():
        require(
            part
            and len(part) == info["counts"][k]
            and Counter(x["label"] for x in part) == info["by_class"][k],
            "统计不符或空集合",
        )
    require(
        digest(CLEAN / "rejected.json") == summary["rejected_sha256"], "排除清单已变化"
    )
    rows = read(CLEAN / "manifest.json") + read(CLEAN / "rejected.json")
    require(
        len(rows) == summary["files"] == len({x["path"] for x in rows}), "清洗数量不符"
    )
    for row in rows:
        require(
            digest(Path(row["path"])) == row["sha256"], "文件内容变化 " + row["path"]
        )
        if "annotation_hash" in row:
            require(
                digest(Path(row["annotation"])) == row["annotation_hash"],
                "原始标注变化",
            )
    confirmed = META / "confirmed.csv"
    if seal.exists() and info.get("confirmed_sha256"):
        require(digest(confirmed) == info["confirmed_sha256"], "四类标注发生变化")
    if a.seal:
        if confirmed.exists():
            labels = dict(entries(confirmed, ["sha256", "category"]))
            categories = set(read(a.config)["categories"])
            for name, part in parts.items():
                available = {
                    labels.get(r["sha256"])
                    for r in part
                    if r["task"] == "classification"
                }
                require(categories <= available, name + " 未覆盖四类，请检查人工标注")
            info["confirmed_sha256"] = digest(confirmed)
        known = {path for path, _ in entries(MANUAL, ["path", "group_id"])}
        require(
            known == {x["path"] for x in read(CLEAN / "manifest.json")},
            "物品分组未核实，禁止封存",
        )
        require(not pending, "仍有近重复未人工复核，禁止封存")
    if not seal.exists():
        info.update(
            validated=True,
            sha256=hashes,
            verified_raw_files=len(rows),
            status="sealed" if a.seal else "draft",
        )
        save(report, info)
        if a.seal:
            save(seal, dict(parts=hashes, report=digest(report)))
    logging.info(
        "验证通过 %s，%s，待复核 %d", info["intersections"], info["status"], pending
    )


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--seal", action="store_true")
    validate(start(p))
