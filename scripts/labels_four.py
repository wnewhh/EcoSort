"""在划分封存前生成并收回人工四分类标注表，未知项留空。"""

import csv
from common import read, save, table, ROOT
from experiment import RULES, parser
from collections import Counter


def worksheet(root, submit):
    """对照完整清洗清单检查每行，保留待确认项但不用于监督。"""
    if (root / "splits/seal.json").exists():
        raise ValueError("请在封存前完成标注")
    rows = {
        r["sha256"]: r
        for r in read(root / "cleaned/manifest.json")
        if r["task"] == "classification"
    }
    path = root / "metadata/four_review.csv"
    if not submit:
        if path.exists():
            raise ValueError("标注表已存在，未覆盖")
        table(
            path,
            ["sha256", "path", "label", "candidate", "category"],
            [
                dict(
                    sha256=h,
                    path=r["path"],
                    label=r["label"],
                    candidate=r["conditional_categories"][0],
                    category="",
                )
                for h, r in rows.items()
            ],
        )
        print("请填写 category 列，无法确定的留空", path)
        return
    chosen = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            h = r["sha256"]
            if h in seen or h not in rows or rows[h]["path"] != r["path"]:
                raise ValueError("重复或过期记录 " + h)
            seen.add(h)
            label = r["category"].strip()
            if label:
                if label not in RULES["categories"]:
                    raise ValueError("分类无效 " + label)
                chosen.append(dict(sha256=h, category=label))
    if seen != set(rows):
        raise ValueError("请保留完整行，待确认行仅清空 category")
    print("已确认", Counter(x["category"] for x in chosen))
    table(root / "metadata/confirmed.csv", ["sha256", "category"], chosen)


def supplement(root):
    """生成可选扩展规则，仅描述有害物品候选，不替用户确认用途和标签。"""
    config = read(ROOT / "configs/shanghai.yaml")
    for name, display in [
        ("insecticide", "杀虫剂"),
        ("ointment", "药膏"),
        ("pills", "药片"),
        ("nail_polish", "指甲油"),
    ]:
        config["rules"].append(
            dict(
                source="supplement",
                original_class=name,
                display_name=display,
                folders=[name],
                category="有害垃圾",
                condition="确认家庭废弃物及具体物品，排除普通包装和商品宣传图",
                requires_manual_confirmation=True,
                basis=config["source"] + " 表1、表2",
            )
        )
    target = root / "metadata/extended.json"
    if (root / "splits/seal.json").exists() or target.exists():
        raise ValueError("已封存或已经生成规则")
    target.parent.mkdir(parents=True, exist_ok=True)
    save(target, config)
    print(target)


if __name__ == "__main__":
    p = parser()
    p.add_argument("operation", choices=["template", "submit", "supplement"])
    a = p.parse_args()
    if a.operation == "supplement":
        supplement(a.root)
    else:
        worksheet(a.root, a.operation == "submit")
