"""由人工分组与候选关联构造保守的划分约束。"""

import csv
from collections import defaultdict

from common import CLEAN, META, digest, read

REVIEW = META / "reviews.csv"
MANUAL = META / "groups.csv"


def entries(path, columns):
    """表格可选，拒绝空值或列名错误。"""
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != columns:
                raise ValueError(f"{path} 需要列 {columns}")
            for row in reader:
                if any(not row[k] or not row[k].strip() for k in columns):
                    raise ValueError(f"{path} 存在空值")
                yield tuple(row[k].strip() for k in columns)


def build(rows, pairs, manual, decisions):
    """合并关联的连通分量，单张以内容摘要标识，绝不推断物品编号。"""
    parent = {x["path"]: x["path"] for x in rows}

    def find(x):
        """路径压缩查找根节点。"""
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        """固定选择字典序最小的根节点。"""
        x, y = sorted([find(a), find(b)])
        parent[y] = x

    seen, first = set(), {}
    for path, group in manual:
        if path in seen or path not in parent:
            raise ValueError(f"非法或重复人工分组 {path}")
        seen.add(path)
        join(path, first.setdefault(group, path))
    valid = {(p["a"], p["b"]) for p in pairs}
    marked = {}
    for a, b, result in decisions:
        if (
            (a, b) not in valid
            or (a, b) in marked
            or result not in ("same", "different")
        ):
            raise ValueError("复核记录不匹配或重复")
        marked[a, b] = result
    pending = 0
    for p in pairs:
        key = p["a"], p["b"]
        if key not in marked:
            pending += 1
        if marked.get(key) != "different":
            join(*key)
    groups = defaultdict(list)
    for row in rows:
        groups[find(row["path"])].append(row)
    out = {}
    for items in groups.values():
        prefix = "linked-" if len(items) > 1 else "single-"
        gid = prefix + min(r["sha256"] for r in items)
        out[gid] = [dict(r, group_id=gid) for r in items]
    return out, pending


def inputs(config):
    """绑定清洗、配置和复核输入，发现过期文件即停止。"""
    summary = read(META / "cleaning_summary.json")
    manifest, pairs = CLEAN / "manifest.json", META / "near_pairs.json"
    for key, file in [("manifest", manifest), ("pairs", pairs), ("config", config)]:
        if summary[key + "_sha256"] != digest(file):
            raise ValueError(f"{file} 已变化，需重新运行清洗")
    return build(
        read(manifest),
        read(pairs),
        entries(MANUAL, ["path", "group_id"]),
        entries(REVIEW, ["a", "b", "decision"]),
    )


def fingerprint():
    """记录人工输入版本。"""
    return {p.name: digest(p) if p.exists() else None for p in (REVIEW, MANUAL)}
