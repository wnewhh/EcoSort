"""仅在原验证图片上复算复核策略，复用三个模型原始验证预测。"""
import argparse
import csv
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from recognition import ROOT_DATA, calibration, csv_rows, current
from guarded import NETWORKS, Semantic, decide, UNKNOWN


def evaluate(root, device, dest):
    """核对各模型的验证集顺序，拒绝覆盖旧结果。"""
    winner = current(root)
    if not winner:
        raise ValueError("未找到正式运行")
    votes = {}
    for name in NETWORKS:
        folder = winner.parent / name
        limits = calibration(folder)["by_class"]
        seq = csv_rows(folder / "val_predictions.csv")
        keys = [(v["path"], v["truth"]) for v in seq]
        if len(set(keys)) != len(keys) or (votes and list(votes) != keys):
            raise ValueError("验证清单不匹配或存在重复")
        for key, v in zip(keys, seq):
            score = float(v["confidence"])
            limit = limits[v["prediction"]]
            votes.setdefault(key, []).append(dict(
                model=name, prediction=v["prediction"], confidence=score,
                accepted=limit is not None and score >= limit))
    verifier = Semantic(device)
    counts = Counter()
    with dest.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path","truth","output","reason","semantic"])
        for (path, truth), group in votes.items():
            p = (root / path).resolve()
            if (root / "raw").resolve() not in p.parents:
                raise ValueError("路径越界")
            with Image.open(p) as im:
                evidence = verifier.predict(ImageOps.exif_transpose(im).convert("RGB"))
            r = decide(group, evidence)
            pred = r["category"]
            counts["拒识" if pred == UNKNOWN else "正确" if pred == truth else "错误"] += 1
            writer.writerow([path, truth, pred, r["reason"], evidence["category"]])
    print(counts, "接收率", (len(votes)-counts["拒识"])/len(votes),
          "接收后准确率", counts["正确"]/max(1,len(votes)-counts["拒识"]))


def main():
    """解析参数，按指定任务开展评估。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT_DATA)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.root.resolve(), args.device, args.out)


if __name__ == "__main__":
    main()
