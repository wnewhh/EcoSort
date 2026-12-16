"""复用实际试跑清单和人工标签，在分组划分、验证与训练时检查版本。"""

from pathlib import Path
from collections import Counter
from common import read, digest
from groups import entries


def versions(root=Path(".")):
    """保留文件缺失状态，防止封存后静默更改决策。"""
    result = {}
    for name in (
        "reviews.csv",
        "groups.csv",
        "confirmed.csv",
        "pilot_exclusions.json",
        "supplement_source.json",
        "usage_basis.txt",
    ):
        p = root / "metadata" / name
        result[name] = digest(p) if p.is_file() else None
    return result


def restrictions(groups, config):
    """外观候选不能自动作为真值，试跑接触的整个关联组不得进入测试集。"""
    used = Path("metadata/pilot_exclusions.json")
    excluded = set(read(used)) if used.exists() else set()
    rows = {r["sha256"]: r for group in groups.values() for r in group}
    allowed = set(read(config)["categories"])
    labels = {}
    for h, label in entries(Path("metadata/confirmed.csv"), ["sha256", "category"]):
        if (
            h in labels
            or h not in rows
            or rows[h]["task"] != "classification"
            or label not in allowed
        ):
            raise ValueError("无效或过期的已确认标签 " + h)
        labels[h] = label
    return excluded, labels


def coverage(parts, labels):
    """对参与四分类的子集单独统计，保留原始标签和检测框。"""
    return {
        k: dict(Counter(labels[r["sha256"]] for r in rows if r["sha256"] in labels))
        for k, rows in parts.items()
    }
