"""全量两两比较感知哈希，输出可追溯候选，不删除近似图。"""

import numpy as np
from common import CLEAN, META, arguments, digest, logging, read, save, start


def candidates(rows, distance):
    """逐行异或并统计汉明距离，内存随图片数线性增长。"""
    values = np.array([int(x["phash"], 16) for x in rows], dtype=np.uint64)
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        axis=1, dtype=np.uint8
    )
    for i, v in enumerate(values):
        diff = bits[(values[:i] ^ v).view(np.uint8).reshape(-1, 8)].sum(
            axis=1, dtype=np.uint8
        )
        for j in np.flatnonzero(diff <= distance):
            a, b = rows[j], rows[i]
            yield dict(
                a=a["path"],
                b=b["path"],
                distance=int(diff[j]),
                cross_label=a["label"] != b["label"],
            )


def analyze(rows, distance, cfg):
    """记录所有近似对、跨类候选、隔离冲突和可复核文件。"""
    summary = read(META / "cleaning_summary.json")
    if summary["manifest_sha256"] != digest(CLEAN / "manifest.json"):
        raise ValueError("清单已修改，请重新清洗")
    if len({x["sha256"] for x in rows}) != len(rows):
        raise ValueError("清洗清单仍有完全重复")
    pairs = list(candidates(rows, distance))
    save(META / "near_pairs.json", pairs)
    cross = [p for p in pairs if p["cross_label"]]
    rejected = read(CLEAN / "rejected.json")
    save(
        META / "label_candidates.json",
        dict(
            cross_label_pairs=cross,
            exact_conflicts=[
                x for x in rejected if x["reason"] == "conflicting_labels"
            ],
            file_flags=[x for x in rows if x["flags"]],
        ),
    )
    summary.update(
        distance=distance,
        near_pairs=len(pairs),
        cross_label_pairs=len(cross),
        near_images=len({p[k] for p in pairs for k in ("a", "b")}),
        pairs_sha256=digest(META / "near_pairs.json"),
    )
    save(META / "cleaning_summary.json", summary)
    logging.info("近似对 %s，跨类 %s", len(pairs), len(cross))
    from reporting import report

    report(rows, summary, cfg)


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--distance", type=int, choices=range(17), default=6)
    a = start(p)
    analyze(read(CLEAN / "manifest.json"), a.distance, read(a.config))
