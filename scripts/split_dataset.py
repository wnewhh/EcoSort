"""按类别缺口分配完整组，优先处理大组。"""

import random
from collections import Counter

from common import META, REPORT, SPLIT, arguments, logging, read, save, start, table
from constraints import versions, restrictions, coverage
from groups import MANUAL, entries, fingerprint, inputs

NAMES = ("train", "val", "test")


def allocate(groups, ratios, seed, excluded=(), labels=None):
    """按组内标签数量计算平方误差增量，同时约束总体数量。"""
    if len(ratios) != 3 or min(ratios) <= 0 or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError("三个比例必须为正且和为 1")
    rng = random.Random(seed)

    def strata(r):
        """同时平衡原始标签与确认过的上海类别。"""
        yield r["label"]
        if labels and r["sha256"] in labels:
            yield "four/" + labels[r["sha256"]]

    totals = Counter(c for g in groups.values() for r in g for c in strata(r))
    n = sum(totals.values())
    counts = [Counter() for _ in ratios]
    parts = [[] for _ in ratios]
    order = list(groups.values())
    rng.shuffle(order)
    for group in sorted(order, key=len, reverse=True):
        delta = Counter(c for x in group for c in strata(x))

        def cost(i):
            """评价整组加入后的分层偏差增量。"""
            return (
                sum(
                    (2 * (counts[i][c] - totals[c] * ratios[i]) + d) * d / totals[c]
                    for c, d in delta.items()
                )
                + (2 * (len(parts[i]) - n * ratios[i]) + len(group)) * len(group) / n
            )

        possible = range(2) if any(r["sha256"] in excluded for r in group) else range(3)
        best = min(possible, key=lambda i: (cost(i), rng.random()))
        parts[best].extend(group)
        counts[best].update(delta)
    return dict(zip(NAMES, parts))


def split(a):
    """生成可复现草案，已封存版本禁止覆盖。"""
    if (SPLIT / "seal.json").exists():
        raise ValueError("已封存，请新建独立实验目录")
    groups, pending = inputs(a.config)
    from prepare_v2 import seen
    from pathlib import Path

    pilot_file = META / "pilot_exclusions.json"
    known = set(read(pilot_file)) if pilot_file.exists() else set()
    known.update(seen(Path.cwd()))
    if known:
        save(pilot_file, sorted(known))
    excluded, labels = restrictions(groups, a.config)
    parts = allocate(groups, a.ratios, a.seed, excluded, labels)
    counts = {k: Counter(x["label"] for x in part) for k, part in parts.items()}
    totals = {k: len(v) for k, v in parts.items()}
    for k, v in parts.items():
        save(SPLIT / (k + ".json"), v)
    summary = read(META / "cleaning_summary.json")
    info = dict(
        seed=a.seed,
        ratios=a.ratios,
        counts=totals,
        by_class=counts,
        groups=len(groups),
        linked_groups=sum(len(g) > 1 for g in groups.values()),
        largest_group=max(map(len, groups.values())),
        pending_pairs=pending,
        unverified_items=sum(map(len, groups.values()))
        - sum(1 for _ in entries(MANUAL, ["path", "group_id"])),
        manual_inputs=fingerprint(),
        constraint_files=versions(),
        four_counts=coverage(parts, labels),
        pilot_excluded=len(excluded),
        manifest_sha256=summary["manifest_sha256"],
        pairs_sha256=summary["pairs_sha256"],
        status="draft",
        validated=False,
        limitation="缺少可靠物品或批次 ID 时，单图与关联分量不能排除未发现的同物品泄漏。测试集禁用于调参、选模或阈值设定。",
    )
    save(SPLIT / "split_report.json", info)
    stats = []
    for c in sorted({x["label"] for v in parts.values() for x in v}):
        sizes = {k: counts[k][c] for k in NAMES}
        stats.append(dict(label=c, total=sum(sizes.values()), **sizes))
    stats.append(dict(label="ALL", total=sum(totals.values()), **totals))
    table(REPORT / "split_statistics.csv", stats[0].keys(), stats)
    logging.info("划分 %s，待复核 %s", totals, pending)


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", nargs=3, type=float, default=[0.6, 0.2, 0.2])
    split(start(p))
