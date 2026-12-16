"""验证覆盖、内容、分组、分层统计及可复现性。"""

from collections import Counter
from auto_four import automatic, mapped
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
from constraints import versions, restrictions, coverage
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


def check_candidates(parts, pairs, used):
    """独立逐边检查，连同所有已知试跑图片防止测试泄漏。"""
    locations = {
        r["path"]: (name, r["group_id"]) for name, rows in parts.items() for r in rows
    }
    for pair in pairs:
        require(
            locations[pair["a"]] == locations[pair["b"]], "候选近重复未在同组同分区"
        )
    require(not any(r["sha256"] in used for r in parts["test"]), "试跑图片进入测试集")
    return dict(
        policy="all_candidates_v1",
        checked_pairs=len(pairs),
        cross_split_pairs=0,
        pilot_hashes=len(used),
    )


def validate(a):
    """复算划分并读取磁盘字节校验，按所选模式检验封存条件。"""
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
    excluded, labels = restrictions(groups, a.config)
    if "constraint_files" in info:
        require(
            info["constraint_files"] == versions(),
            "人工决策、试跑或许可文件更新，请重新划分",
        )
        require(coverage(parts, labels) == info["four_counts"], "四分类统计出错")
    elif excluded or labels:
        require(seal.exists(), "请使用新版分组划分")
        excluded, labels = set(), {}
    require(
        not any(r["sha256"] in excluded for r in parts["test"]), "试跑图片泄漏到测试集"
    )
    require(
        parts == allocate(groups, info["ratios"], info["seed"], excluded, labels),
        "未能复现划分",
    )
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
    auto = automatic(Path("."), info)
    if auto:
        categories = read(a.config)["categories"]
        derived = {
            r["sha256"]: mapped(r, categories)
            for part in parts.values()
            for r in part
            if mapped(r, categories)
        }
        counts = coverage(parts, derived)
        if seal.exists():
            require(info.get("auto_four_counts") == counts, "自动标签统计不一致")
        info["auto_four_counts"] = counts
        info["auto_four_sha256"] = digest(META / "auto_four.json")
    freeze = getattr(a, "freeze_reviewed", False)
    by_graph = getattr(a, "freeze_auto", False)
    if by_graph or (seal.exists() and info["status"] == "auto_grouped"):
        from prepare_v2 import seen

        require(auto, "需要先运行 bash scripts/v2.sh auto")
        require(
            info["seed"] == 42 and info["ratios"] == [0.6, 0.2, 0.2], "划分参数不符"
        )
        pairs = read(META / "near_pairs.json")
        require(len(pairs) == summary["near_pairs"], "候选数量不符")
        audit = check_candidates(parts, pairs, set(seen(Path.cwd())))
        if seal.exists():
            require(
                info["status"] == "auto_grouped"
                and all(
                    info["group_audit"][k] == audit[k]
                    for k in ("policy", "checked_pairs", "cross_split_pairs")
                ),
                "冻结记录不一致",
            )
        info["group_audit"] = audit
        logging.info("自动分组 %s，保留未人工复核数 %d", audit, pending)
    if a.seal or freeze or by_graph:
        if auto:
            require(
                all(set(categories) == set(c) for c in counts.values()),
                "各分区必须覆盖四类",
            )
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
            by_graph
            or freeze
            or known == {x["path"] for x in read(CLEAN / "manifest.json")},
            "物品分组未核实，禁止封存",
        )
        require(by_graph or not pending, "仍有近重复未人工复核，禁止封存")
    if not seal.exists():
        info.update(
            validated=True,
            sha256=hashes,
            verified_raw_files=len(rows),
            status="auto_grouped"
            if by_graph
            else "sealed"
            if a.seal
            else ("reviewed" if freeze else "draft"),
        )
        save(report, info)
        if a.seal or freeze or by_graph:
            save(seal, dict(parts=hashes, report=digest(report)))
    logging.info(
        "验证通过 %s，%s，待复核 %d", info["intersections"], info["status"], pending
    )


if __name__ == "__main__":
    p = arguments(__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--seal", action="store_true")
    mode.add_argument(
        "--freeze-reviewed",
        action="store_true",
        help="缺真实物品 ID 时仅冻结人工复核后的关联分量，仍报告缺失 ID 数",
    )
    mode.add_argument(
        "--freeze-auto",
        action="store_true",
        help="核验所有近重复边后冻结，保留人工未审数量",
    )
    validate(start(p))
