"""训练前核对第一阶段清单。训练脚本不加载测试样本。"""

import os
import argparse
from collections import Counter
from pathlib import Path
from common import ROOT, CONFIG, read, digest
from groups import entries
from auto_four import automatic, mapped

CFG = read(ROOT / "configs/train.yaml")
RULES = read(CONFIG)


def parser():
    """统一训练参数，默认正式模式。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=os.getenv("ECOSORT_DATA", read(ROOT / "configs/datasets.yaml")["root"]),
    )
    p.add_argument(
        "--pilot", action="store_true", help="仅小规模调通，禁止用于正式评测"
    )
    p.add_argument("--workers", type=int, default=CFG["workers"])
    p.add_argument("--batch", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--device", default="0", help="CUDA 设备序号或 cpu")
    return p


def splits(root, pilot=False):
    """检查验证记录和分组，草案只可用于试跑。"""
    folder = root / "splits"
    report = folder / "split_report.json"
    if not report.exists():
        raise ValueError("缺少划分，请先执行 split_dataset.py 和 validate_splits.py")
    info = read(report)
    print(
        "划分",
        info["status"],
        "未人工复核对",
        info["pending_pairs"],
        "未核实分组",
        info["unverified_items"],
        flush=True,
    )
    if (
        not info["validated"]
        or info["seed"] != 42
        or info["ratios"] != [0.6, 0.2, 0.2]
        or any(v for row in info["intersections"].values() for v in row.values())
    ):
        raise ValueError("请按 6:2:2、种子 42 重新验证划分")
    if "constraint_files" in info:
        from constraints import versions

        if info["constraint_files"] != versions(root):
            raise ValueError("审核输入变化，需重新划分并验证")
    if not pilot or info["status"] in ("sealed", "reviewed", "auto_grouped"):
        seal = folder / "seal.json"
        if (
            info["status"] not in ("sealed", "reviewed", "auto_grouped")
            or not seal.exists()
            or read(seal) != dict(report=digest(report), parts=info["sha256"])
            or (info["status"] != "auto_grouped" and info["pending_pairs"])
            or (info["status"] == "sealed" and info["unverified_items"])
        ):
            raise ValueError("正式训练需要冻结划分。未封存只能 --pilot 调通")
    if info["status"] == "auto_grouped":
        audit = info["group_audit"]
        if (
            audit["policy"] != "all_candidates_v1"
            or audit["cross_split_pairs"] != 0
            or audit["checked_pairs"] < info["pending_pairs"]
            or digest(root / "metadata/near_pairs.json") != info["pairs_sha256"]
            or not automatic(root, info)
        ):
            raise ValueError("自动分组核验失败")
        print("自动冻结，候选跨集合 0 对。未识别的同物品仍可能跨集合。")
    if info["status"] == "reviewed":
        print(
            "注意：复核关联组已冻结，仍缺少部分真实物品 ID，不能排除未发现的同物泄漏。"
        )
    parts = {}
    for name in ("train", "val"):
        f = folder / (name + ".json")
        if digest(f) != info["sha256"][name]:
            raise ValueError("清单变化 " + name)
        parts[name] = read(f)
    for key in ("path", "sha256", "group_id"):
        if {r[key] for r in parts["train"]} & {r[key] for r in parts["val"]}:
            raise ValueError("跨集合泄漏 " + key)
    return parts


def verify(root, row):
    """仅允许使用清单绑定的原图，拒绝外部评估图。"""
    p = (root / row["path"]).resolve()
    if root / "raw" not in p.parents or digest(p) != row["sha256"]:
        raise ValueError("路径或哈希异常 " + str(p))
    return p


def select(root, parts, task):
    """保留原始细类。四分类区分来源规则和人工真值。"""
    names = (
        sorted(r["original_class"] for r in RULES["rules"] if r["source"] == "kaggle")
        if task == "fine"
        else RULES["categories"]
    )
    labels = {}
    auto = False
    if task == "four":
        report = read(root / "splits/split_report.json")
        auto = automatic(root, report)
        if auto:
            print("上海四分类使用条件映射标签，非人工真值")
        if (
            not auto
            and report["status"] in ("sealed", "reviewed", "auto_grouped")
            and (
                not report.get("confirmed_sha256")
                or report["confirmed_sha256"] != digest(root / "metadata/confirmed.csv")
            )
        ):
            raise ValueError("四分类需要封存前确认标签，并保持标签版本一致")
        for sha, label in entries(
            root / "metadata/confirmed.csv", ["sha256", "category"]
        ):
            if label not in names or sha in labels:
                raise ValueError("重复或无效人工分类 " + sha)
            labels[sha] = label
    result = {}
    for split, rows in parts.items():
        out = []
        for r in rows:
            if r["task"] != "classification":
                continue
            if task == "fine":
                if r["source"] != "kaggle":
                    continue
                label = r["original_labels"][0]
            else:
                label = mapped(r, names) if auto else labels.get(r["sha256"])
                if not label:
                    continue
            out.append((r, names.index(label)))
        result[split] = out
        print(split, task, dict(Counter(names[i] for r, i in out)))
    return names, result


if __name__ == "__main__":
    root = parser().parse_args().root.resolve()
    data = splits(root, True)
    select(root, data, "fine")
    if (root / "metadata/confirmed.csv").exists() or (
        root / "metadata/auto_four.json"
    ).exists():
        select(root, data, "four")
    else:
        print("尚无上海四分类确认表")
    for part, rows in data.items():
        print(part, "检测图片", sum(r["task"] == "detection" for r in rows))
