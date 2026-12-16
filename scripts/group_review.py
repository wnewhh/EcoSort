"""生成按关联组查看的离线复核页。只呈现未决边，导出时保留既有判断。"""

import json
from collections import defaultdict
from common import ROOT, META, SPLIT, arguments, read, start, digest, logging
from groups import REVIEW, entries, inputs, fingerprint
from review import thumbnail


def organize(groups, pairs, existing):
    """按保守分组索引待审边。跨标签组优先，其次按配对数排列。"""
    lookup = {r["path"]: k for k, items in groups.items() for r in items}
    done = {(a, b) for a, b, _ in existing}
    pending = defaultdict(list)
    blocked = set()
    for a, b, decision in existing:
        if decision == "different" and lookup[a] == lookup[b]:
            blocked.add(lookup[a])
    for pair in pairs:
        a, b = pair["a"], pair["b"]
        if (a, b) in done:
            continue
        gid = lookup[a]
        if gid != lookup[b]:
            raise ValueError("未决边跨组，请检查审核表")
        pending[gid].append((a, b))
    batches = []
    for gid, edges in pending.items():
        paths = {p for edge in edges for p in edge}
        items = sorted(
            (r["label"], r["path"]) for r in groups[gid] if r["path"] in paths
        )
        indices = {p: i for i, (_, p) in enumerate(items)}
        links = [[indices[a], indices[b]] for a, b in edges]
        cross = sum(items[a][0] != items[b][0] for a, b in links)
        batches.append(
            dict(id=gid, items=items, links=links, cross=cross, blocked=gid in blocked)
        )
    return sorted(batches, key=lambda b: (-b["cross"], -len(b["links"]), b["id"]))


def render(config):
    """检查清洗版本，内嵌缩略图和决策，只写复核页面。"""
    if (SPLIT / "seal.json").exists():
        raise ValueError("禁止查看已封存数据")
    groups, count = inputs(config)
    existing = list(entries(REVIEW, ["a", "b", "decision"]))
    pairs = META / "near_pairs.json"
    batches = organize(groups, read(pairs), existing)
    images = {}
    for batch in batches:
        for label, path in batch["items"]:
            images[path] = thumbnail(path)
            if len(images) % 250 == 0:
                logging.info("已生成 %s 张预览", len(images))
    key = [digest(pairs), digest(META / "cleaning_summary.json"), fingerprint()]
    data = json.dumps(
        [key, batches, images, existing], ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = (ROOT / "scripts/group_review.html").read_text(encoding="utf8")
    target = META / "group_review.html"
    tmp = target.with_suffix(".html.tmp")
    tmp.write_text(template.replace("/*DATA*/", data), encoding="utf8")
    tmp.replace(target)
    logging.info(
        "未决 %d 对，%d 张，%d 组。请下载后本地打开 %s",
        count,
        len(images),
        len(batches),
        target.resolve(),
    )


if __name__ == "__main__":
    render(start(arguments(__doc__)).config)
