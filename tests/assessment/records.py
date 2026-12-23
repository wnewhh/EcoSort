"""从提交包的逐图记录复算固定测试指标和划分交集，仅读取文件。"""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

LABELS = ["可回收物", "有害垃圾", "湿垃圾", "干垃圾"]


def require(ok, message):
    """即使 Python 开启优化也执行校验。"""
    if not ok:
        raise ValueError(message)


def rows(path):
    """读取含中文表头或带 BOM 的 CSV。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    """读取 UTF-8 格式的实验记录。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scores(records, expected):
    """按真实标签为行计算混淆矩阵，拒识前的全部预测都计入分母。"""
    matrix = [[0] * 4 for _ in LABELS]
    seen = set()
    for row in records:
        key = row["sha256"]
        require(key not in seen and expected.get(key) == (row["path"], row["truth"]),
                "发现清单外、重复或标签不一致的预测")
        seen.add(key)
        matrix[LABELS.index(row["truth"])][LABELS.index(row["prediction"])] += 1
    require(seen == set(expected) and seen, "预测不完整")
    accuracy = sum(matrix[i][i] for i in range(4)) / len(seen)
    f1 = []
    for i, row in enumerate(matrix):
        denom = sum(row) + sum(r[i] for r in matrix)
        f1.append(2 * row[i] / denom if denom else 0.0)
    return accuracy, sum(f1) / 4, matrix


def verify(base):
    """匹配封存清单、训练记录、四分类索引和三个模型的实际输出。"""
    fixed = base / "fixed"
    seal = read(fixed / "seal.json")
    for file, digest in [("test.json", seal["parts"]["test"]),
                         ("split_report.json", seal["report"])]:
        require(sha256((fixed / file).read_bytes()).hexdigest() == digest,
                "封存摘要不匹配 " + file)
    exp = read(base / "experiment.json")
    require(exp["report"] == seal["report"] and exp["classes"] == LABELS, "训练配置不匹配")
    expected = {r["sha256"]: (r["path"], r["conditional_categories"][0])
                for r in read(fixed / "test.json") if r["task"] == "classification"
                and r["label"] != "kaggle/Batteries"}
    require(len(expected) == 4031, "固定测试集数量异常")
    seen = set()
    for split in ("train", "val", "test"):
        index = rows(base / "splits" / (split + ".csv"))
        current = {r["sha256"]: (r["path"], r["truth"]) for r in index}
        require(len(current) == len(index) and not seen.intersection(current), "划分发生重复")
        seen.update(current)
        if split == "test":
            require(current == expected, "测试索引与封存不符")
        else:
            require([[r["sha256"], LABELS.index(r["truth"])] for r in index]
                    == exp["samples"][split], "训练或验证索引被修改")
    for model in ("efficientnet_b0", "resnet18", "mobilenet_v3_small"):
        folder = fixed / model
        acc, macro, matrix = scores(rows(folder / "predictions.csv"), expected)
        summary = read(folder / "summary.json")
        require(isclose(acc, summary["accuracy"]) and isclose(macro, summary["macro_f1"])
                and matrix == summary["confusion"], "指标与预测不符 " + model)
        print(model, f"Accuracy {acc:.2%}  Macro-F1 {macro:.2%}")


def main():
    """无需显卡和图片即可核查提交包。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path(__file__).resolve().parents[2] / "records")
    args = parser.parse_args()
    try:
        verify(args.records)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.error(str(error))
