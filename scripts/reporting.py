"""从清洗记录输出来源分布、重复候选、投放条件和可复核的 CSV。"""

from collections import Counter

from common import CLEAN, META, REPORT, ROOT, read, table
from PIL import Image, ImageDraw, ImageFont


def report(rows, s, cfg):
    """分类按图统计，检测按框统计，分母独立。"""
    bad = read(CLEAN / "rejected.json")
    pairs = read(META / "near_pairs.json")
    table(
        REPORT / "near_review.csv",
        ["a", "b", "distance", "cross_label", "decision"],
        [dict(p, decision="") for p in pairs],
    )
    table(
        REPORT / "exact_review.csv",
        ["path", "label", "sha256", "reason", "original"],
        [
            {k: r.get(k, "") for k in ("path", "label", "sha256", "reason", "original")}
            for r in bad
            if r["reason"] in ("exact_copy", "conflicting_labels")
        ],
    )
    table(
        REPORT / "groups_template.csv",
        ["path", "group_id"],
        [dict(path=r["path"], group_id="") for r in rows],
    )
    stats = []
    lines = [
        "# EcoSort 数据质量报告",
        "",
        f"扫描 {s['files']} 张，保留 {s['kept']} 张，排除 {s['rejected']} 张。逐图原因见 cleaned/rejected.json。",
        str(s["reasons"]),
        f"可用图片中按 SHA-256 分组超出首张 {s['exact_extra']} 张，占扫描数 {s['exact_extra'] / s['files']:.3%}。跨标签冲突整组隔离。解码失败率 {s['reasons'].get('decode_failed', 0) / s['files']:.3%}。",
        f"64 位 pHash 距离 ≤ {s['distance']} 的候选 {len(pairs)} 对，其中跨来源或标签 {s['cross_label_pairs']} 对。相似不代表重复，未自动删除近似图。",
        f"未知目录 {read(META / 'inspection.json')['unknown_dirs']}。格式或尺寸告警 {sum(bool(x['flags']) for x in rows)} 张。",
    ]
    for src in ("kaggle", "realwaste", "roboflow", "supplement"):
        subset = [r for r in rows if r["source"] == src]
        raw = [r for r in rows + bad if r["source"] == src]
        if not raw:
            lines.append(f"\n{src} 本轮未纳入。")
            continue
        before = Counter(c for r in raw for c in r["original_labels"])
        kept = Counter(c for r in subset for c in r["original_labels"])
        unit = "框" if src == "roboflow" else "图"
        if (
            src == "roboflow"
            and len(raw) != read(ROOT / "configs/datasets.yaml")[src]["expected_images"]
        ):
            lines.append("警告，检测图片数与公开版本页不同，需核实导出版本。")
        labels = [r["original_class"] for r in cfg["rules"] if r["source"] == src]
        ratio = round(max(kept.values()) / min(kept.values()), 3) if kept else None
        lines.extend(
            [
                "",
                f"## {src}",
                f"原始 {len(raw)} 张，保留 {len(subset)} 张。非空类别最大最小比 {ratio}。检测只计可解析框。",
                "",
                f"| 原始标签 | 原始（{unit}） | 保留（{unit}） | 占比 |",
                "|---|---:|---:|---:|",
            ]
        )
        for c in labels:
            share = kept[c] / max(1, sum(kept.values()))
            stats.append(
                dict(
                    source=src,
                    label=c,
                    unit=unit,
                    raw=before[c],
                    kept=kept[c],
                    share=round(share, 6),
                )
            )
            lines.append(f"| {c} | {before[c]} | {kept[c]} | {share:.2%} |")
    lines.extend(["", "## 上海分类条件统计（仅分类图片）", ""])
    for c in cfg["categories"] + [cfg["fallback"]]:
        lines.append(f"- {c} {s['conditional_counts'].get(c, 0)}")
    lines += [
        "",
        "衣鞋和废织物仅清洁且适宜回收时计入可回收物。Trash 与 Miscellaneous Trash 仅在排除另外三类后可判干垃圾。未辨识电池类型不直判有害。未核实材质、污染或实际用途时保留人工确认。",
        "网页商品图与填埋场实拍存在背景差异。分来源核对表现，勿把自动分组当作真实物品编号。划分状态和交集以 splits/split_report.json 为准。",
    ]
    table(REPORT / "dataset_statistics.csv", stats[0].keys(), stats)
    (REPORT / "cleaning_report.md").write_text("\n".join(lines), encoding="utf8")
    im = Image.new("RGB", (1020, 90 + 35 * len(stats)), "#f8fbfa")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    draw.text(
        (20, 15),
        "EcoSort   /   Retained images by class   |   Roboflow counts boxes",
        font=font,
        fill="#125950",
    )
    for i, row in enumerate(stats):
        y = 65 + i * 35
        peak = max(r["kept"] for r in stats if r["unit"] == row["unit"])
        draw.text(
            (20, y), row["source"] + " / " + row["label"], font=font, fill="#16383b"
        )
        if row["kept"]:
            draw.rectangle(
                (335, y, 335 + 590 * row["kept"] / peak, y + 17),
                fill={
                    "kaggle": "#18796b",
                    "realwaste": "#345d96",
                    "roboflow": "#a55a27",
                    "supplement": "#9c2542",
                }[row["source"]],
            )
        draw.text((940, y), str(row["kept"]), font=font, fill="#16383b")
    im.save(REPORT / "distribution.png")
