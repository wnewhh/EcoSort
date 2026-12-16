"""从清洗时绑定的规则派生训练标签，保持原图、分区和人工判断不变。"""

from collections import Counter
from pathlib import Path
from common import (
    arguments,
    start,
    read,
    digest,
    save,
    table,
    META,
    CLEAN,
    SPLIT,
    REPORT,
)

MODE = "source_rules_v1"


def mapped(row, categories):
    """仅分类单标签图片可用。缺失、含混或需要补充类型的标签不猜测。"""
    if row["task"] != "classification":
        return None
    names = row.get("original_labels", [])
    targets = row.get("conditional_categories", [])
    if len(names) != 1 or len(targets) != 1 or targets[0] not in categories:
        return None
    return targets[0]


def automatic(root, info):
    """训练只读取当前分区内置标签，核验映射版本，兼容旧版人工封存。"""
    path = root / "metadata/auto_four.json"
    fixed = info.get("status") in ("sealed", "reviewed", "auto_grouped")
    expected = info.get("auto_four_sha256")
    if not path.exists() and not expected:
        return False
    if fixed and (not expected or not path.exists() or expected != digest(path)):
        raise ValueError("自动标签与冻结版本不一致")
    if (root / "metadata/confirmed.csv").exists():
        raise ValueError(
            "已有人工标签。请保留人工结果，移出 auto_four.json 后再使用人工模式"
        )
    spec = read(path)
    if (
        spec["mode"] != MODE
        or spec["manifest_sha256"] != info["manifest_sha256"]
        or digest(root / "metadata/extended.json") != spec["config_sha256"]
    ):
        raise ValueError("映射或清洗版本已变化")
    return True


def generate():
    """验证清洗阶段每个映射，输出可追溯的弱标签表和独立开关。"""
    if (SPLIT / "seal.json").exists():
        raise ValueError("已冻结，禁止更改标签模式")
    if (META / "confirmed.csv").exists() or Path("inbox/four_decisions.json").exists():
        raise ValueError("已有人工标注或待导入判断，未覆盖；请先核对人工记录")
    cfg = META / "extended.json"
    manifest = CLEAN / "manifest.json"
    summary = read(META / "cleaning_summary.json")
    report = read(SPLIT / "split_report.json")
    if (
        report["status"] != "draft"
        or not report["validated"]
        or report["manifest_sha256"] != summary["manifest_sha256"]
        or digest(manifest) != summary["manifest_sha256"]
        or digest(cfg) != summary["config_sha256"]
    ):
        raise ValueError("请检查草案、配置及清洗清单版本")
    rules = read(cfg)
    index = {(r["source"], r["original_class"]): r for r in rules["rules"]}
    rows = []
    counts = Counter()
    skipped = Counter()
    for r in read(manifest):
        if r["task"] != "classification":
            continue
        targets = [
            index[(r["source"], name)]["category"] or rules["fallback"]
            for name in r["original_labels"]
        ]
        if targets != r["conditional_categories"]:
            raise ValueError("原始标签与清洗映射不一致 " + r["path"])
        label = mapped(r, rules["categories"])
        if label:
            counts[label] += 1
        else:
            skipped[r["label"]] += 1
        rows.append(
            dict(
                sha256=r["sha256"],
                path=r["path"],
                original=r["label"],
                category=label or "",
                origin="conditional_rule" if label else "excluded",
            )
        )
    if not rows:
        raise ValueError("没有分类图片")
    table(REPORT / "auto_four.csv", rows[0].keys(), rows)
    save(
        META / "auto_four.json",
        dict(
            mode=MODE,
            manifest_sha256=summary["manifest_sha256"],
            config_sha256=summary["config_sha256"],
            counts=counts,
            excluded=skipped,
        ),
    )
    print("规则派生训练标签", dict(counts), "共", sum(counts.values()))
    print("不纳入四分类", dict(skipped), "检测图保持原始框")
    print("未改动划分或复核状态。来源标签推导的类别不代表逐张核实过的投放结论。")


if __name__ == "__main__":
    start(arguments(__doc__))
    generate()
