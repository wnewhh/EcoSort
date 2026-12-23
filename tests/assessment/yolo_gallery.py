"""从已定版的增强模型生成独立场景结果图。仅做推理，不调整门槛。"""

import argparse
import base64
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
from common import ROOT, digest, save, table
from .evaluate import scenes
from item_display import POLICY, UNKNOWN, detect
from recognition import ROOT_DATA


def outcome(result, truth):
    """只比较投放候选与文件夹标签，不把类别一致当作框或物品名正确。"""
    objects = result["objects"]
    obj = objects[0] if len(objects) == 1 else {}
    category = obj.get("category", UNKNOWN)
    status = (
        "无法判断" if category == UNKNOWN else ("正确" if category == truth else "错误")
    )
    return dict(
        status=status,
        prediction=category,
        item=obj.get("item", UNKNOWN),
        confidence=obj.get("confidence"),
        reason=result["reason"] or obj.get("tip", ""),
    )


def thumbnail(image):
    """预览使用无元数据缩略图，原始图片保持不变。"""
    small = image.copy()
    small.thumbnail((640, 480))
    buf = BytesIO()
    small.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def export(records, base, model, device, dest, metadata):
    """逐图保存原始决策、坐标及独立的可离线导出大图页面。"""
    samples = [r for r in records if r["kind"] == "single"]
    dest.mkdir(parents=True, exist_ok=False)
    rows, cards = [], []
    for i, r in enumerate(sorted(samples, key=lambda x: x["rel"]), 1):
        path = base / r["rel"]
        if digest(path) != r["sha256"]:
            raise ValueError("检查后文件变化 " + r["rel"])
        with Image.open(path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        result = detect(model, image, device, True, POLICY["accept"])
        row = dict(
            id=i,
            path=r["rel"],
            sha256=r["sha256"],
            truth=r["truth"],
            **outcome(result, r["truth"]),
        )
        rows.append(row)
        save(
            dest / f"image_{i:03}.json",
            dict(**row, width=image.width, height=image.height, result=result),
        )
        cards.append(
            dict(
                **row,
                photo=thumbnail(image),
                width=image.width,
                height=image.height,
                boxes=[o["xyxy"] for o in result["objects"]],
            )
        )
        print(i, len(samples), row["truth"], row["status"], flush=True)
    table(dest / "predictions.csv", list(rows[0]), rows)
    save(
        dest / "summary.json",
        dict(metadata, policy=POLICY, counts=Counter(r["status"] for r in rows)),
    )
    template = (ROOT / "web/yolo_gallery.html").read_text(encoding="utf8")
    payload = json.dumps(cards, ensure_ascii=False).replace("<", "\\u003c")
    (dest / "gallery.html").write_text(
        template.replace("/*CARDS*/", payload), encoding="utf8"
    )
    print("下载并用浏览器打开", dest / "gallery.html")


def main():
    """必须指定已定版的权重和新目录，不自动选取正在训练的文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT_DATA)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    from ultralytics import YOLO

    if not a.weights.is_file():
        parser.error("未找到指定的本地权重")
    base = a.captures.resolve()
    records = scenes(a.root.resolve(), base)
    sha = digest(a.weights)
    model = YOLO(str(a.weights))
    if sha != digest(a.weights):
        raise ValueError("权重发生变化，请在训练完成后运行")
    export(
        records,
        base,
        model,
        a.device,
        a.out,
        dict(
            weights_sha256=sha,
            device=a.device,
            rules_sha256=digest(ROOT / "configs/web_rules.yaml"),
            classes=model.names,
        ),
    )


if __name__ == "__main__":
    main()
