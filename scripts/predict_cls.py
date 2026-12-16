"""仅供单张新图片演示，阈值只从对应验证集预测估计。"""

import argparse
import csv
import json
from pathlib import Path
import torch
from PIL import Image
from train_cls import Photos, network
from experiment import RULES


def cutoff(rows, target):
    """从高到低按同分组累计，满足目标准确率时选覆盖率最大的阈值。"""
    ordered = sorted(rows, key=lambda x: -float(x["confidence"]))
    hits = 0
    selected = None
    for i, r in enumerate(ordered, 1):
        hits += int(r["truth"] == r["prediction"])
        if i < len(ordered) and float(ordered[i]["confidence"]) == float(
            r["confidence"]
        ):
            continue
        if i >= min(len(rows), 30) and hits / i >= target:
            selected = float(r["confidence"])
    return selected


def predict(folder, image, target):
    """加载本人训练的权重，返回视觉类别与有条件的投放提示。"""
    ck = torch.load(folder / "best.pth", map_location="cpu")
    names = ck["classes"]
    model, _, _ = network(ck["model"], len(names), False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    with (folder / "val_predictions.csv").open(encoding="utf-8-sig") as f:
        threshold = cutoff(list(csv.DictReader(f)), target)
    x, _ = Photos(image.parent, [({"path": image.name}, 0)], False)[0]
    with torch.inference_mode():
        score, index = model(x.unsqueeze(0)).softmax(1)[0].max(0)
    label = names[index.item()]
    ok = threshold is not None and score.item() >= threshold
    result = dict(
        pilot=ck["pilot"],
        candidate=label,
        confidence=score.item(),
        threshold=threshold,
        accepted=ok,
        advice=RULES["fallback"],
    )
    if ok and ck["task"] == "fine":
        rule = next(
            r
            for r in RULES["rules"]
            if r["source"] == "kaggle" and r["original_class"] == label
        )
        result.update(
            item=rule["display_name"], condition=rule["condition"], basis=rule["basis"]
        )
        if not rule["requires_manual_confirmation"]:
            result["advice"] = "满足条件后可投" + rule["category"]
    elif ok:
        result["advice"] = "确认材质、污染及废弃状态后参考" + label
    else:
        result["advice"] = "请重新拍摄或人工确认"
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("--target", type=float, default=0.9)
    a = p.parse_args()
    if not 0 < a.target <= 1:
        p.error("目标准确率应在 (0,1] 内")
    try:
        print(
            json.dumps(
                predict(a.folder, a.image, a.target), ensure_ascii=False, indent=2
            )
        )
    except (OSError, Image.DecompressionBombError) as exc:
        p.error("请检查训练输出或图片是否损坏 " + str(exc))
