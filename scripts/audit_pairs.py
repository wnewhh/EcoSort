"""只读统计近重复候选和关联组，不打开图片或测试清单。"""

import os
from collections import Counter, defaultdict
from common import CLEAN, META, SPLIT, arguments, digest, read
from groups import MANUAL, REVIEW, build, entries, fingerprint


def analyze(rows, pairs, manual, reviews):
    """复用正式分组算法，按未决边统计涉及图片和完整约束组。"""
    groups, pending = build(rows, pairs, manual, reviews)
    done = {(a, b) for a, b, _ in reviews}
    lookup = {r["path"]: r for group in groups.values() for r in group}
    touched = set()
    sources, distances, counts, cross = Counter(), Counter(), Counter(), Counter()
    members = defaultdict(set)
    for pair in pairs:
        a, b = pair["a"], pair["b"]
        if (a, b) in done:
            continue
        x, y = lookup[a], lookup[b]
        gid = x["group_id"]
        if gid != y["group_id"]:
            raise ValueError("未决候选未合并")
        touched.update([a, b])
        members[gid].update([a, b])
        sources[" + ".join(sorted([x["source"], y["source"]]))] += 1
        distances[pair["distance"]] += 1
        counts[gid] += 1
        if x["label"] != y["label"]:
            cross[gid] += 1
    ranking = []
    for gid, n in counts.most_common():
        labels = Counter(r["label"] for r in groups[gid])
        ranking.append(
            dict(
                group=gid,
                pending=n,
                involved=len(members[gid]),
                size=len(groups[gid]),
                cross=cross[gid],
                labels=labels,
            )
        )
    return dict(
        pending=pending,
        images=len(touched),
        sources=sources,
        distances=distances,
        cross=sum(cross.values()),
        groups=ranking,
    )


def main():
    """校验元数据版本，展示来源、距离和优先检查的大组。"""
    p = arguments(__doc__)
    p.add_argument("--top", type=int, default=6)
    args = p.parse_args()
    os.chdir(args.root)
    summary = read(META / "cleaning_summary.json")
    manifest = CLEAN / "manifest.json"
    candidates = META / "near_pairs.json"
    for name, f in [("manifest", manifest), ("pairs", candidates)]:
        if digest(f) != summary[name + "_sha256"]:
            raise ValueError("清洗数据已变化 " + str(f))
    rows = read(manifest)
    pairs = read(candidates)
    manual = list(entries(MANUAL, ["path", "group_id"]))
    reviews = list(entries(REVIEW, ["a", "b", "decision"]))
    stats = analyze(rows, pairs, manual, reviews)
    print("清洗后图片", len(rows), "缺人工分组记录", len(rows) - len(manual))
    print("候选总对数", len(pairs), "已审", len(reviews), "待审", stats["pending"])
    print(
        "待审涉及不同图片",
        stats["images"],
        "涉及关联组",
        len(stats["groups"]),
        "跨原始标签对",
        stats["cross"],
    )
    print("待审按来源", dict(stats["sources"].most_common()))
    print("待审按 pHash 距离", dict(sorted(stats["distances"].items())))
    report = SPLIT / "split_report.json"
    if report.exists():
        info = read(report)
        if (
            info["manual_inputs"] != fingerprint()
            or any(info[k] != summary[k] for k in ("manifest_sha256", "pairs_sha256"))
            or not info["validated"]
        ):
            raise SystemExit("当前划分与输入不一致或未验证，暂停试跑。")
        print("划分", info["status"], "集合交集", info["intersections"])
    for g in stats["groups"][: max(0, args.top)]:
        print(
            g["group"][:19],
            "待审对",
            g["pending"],
            "涉及图",
            g["involved"],
            "整组图",
            g["size"],
            "跨标签对",
            g["cross"],
            dict(g["labels"].most_common(4)),
        )
    print("关联组仅用于约束划分，不能当作物品编号。未修改任何审核记录。")


if __name__ == "__main__":
    main()
