"""将独立检测器的预测转换成可解释的物品、投放候选和拒识状态。"""

import base64
from html import escape
from io import BytesIO
from common import ROOT, read

GUIDE = read(ROOT / "configs/web_rules.yaml")
CATS = GUIDE["categories"]
ITEMS = read(ROOT / "configs/detection_v2.yaml")["classes"]
POLICY = GUIDE["detection"]
UNKNOWN = "无法判断"


def overlap(a, b):
    """计算交并比，避免同一物品的竞争标签重复计数。"""
    x, y, r, s = a
    u, v, w, h = b
    inter = max(0, min(r, w) - max(x, u)) * max(0, min(s, h) - max(y, v))
    return inter / max(1, (r - x) * (s - y) + (w - u) * (h - v) - inter)


def decide(rows, single, threshold):
    """按分数筛选、合并高度重叠框，单件模式不从多件中强选。"""
    kept = []
    for row in sorted(rows, key=lambda o: -o["confidence"]):
        if row["confidence"] < POLICY["show"]:
            continue
        prev = next(
            (p for p in kept if overlap(p["xyxy"], row["xyxy"]) >= POLICY["overlap"]),
            None,
        )
        if prev:
            if (
                prev["label"] != row["label"]
                and prev["confidence"] - row["confidence"] <= POLICY["gap"]
            ):
                prev["conflict"] = True
            continue
        kept.append(dict(row))
    strong = sum(o["confidence"] >= threshold for o in kept)
    if single and strong > 1:
        return dict(
            status=UNKNOWN,
            reason="发现多个主体，请切换到多物品检测或单独拍摄。",
            objects=[],
            threshold=threshold,
        )
    objects = []
    for o in kept[:1] if single else kept:
        name = o["label"]
        reason = ""
        if o.get("conflict"):
            reason = "同一位置出现相近的不同标签，请换角度重拍。"
        elif o["confidence"] < threshold:
            reason = "物品分数低于确认门槛，请靠近主体重拍。"
        elif name not in ITEMS:
            reason = "当前规则未覆盖这个标签。"
        known = not reason
        category = next((c for c in CATS if known and name in CATS[c]["items"]), None)
        tip = (
            reason
            or POLICY["notes"].get(name)
            or (CATS[category]["tip"] if category else "请先核实类型、材质和残留物。")
        )
        objects.append(
            dict(
                o,
                item=POLICY["names"].get(name, ITEMS.get(name)) if known else UNKNOWN,
                category=category or UNKNOWN,
                tip=tip,
                identified=known,
            )
        )
    count = sum(o["identified"] for o in objects)
    return dict(
        status="已识别" if count else UNKNOWN,
        reason="" if objects else "未检测到支持的物品，请靠近、补光或换角度。",
        objects=objects,
        threshold=threshold,
    )


def detect(model, image, device, single, threshold):
    """只调用 YOLO，保留原始类别和分数用于排查误识别。"""
    result = model.predict(image, device=device, conf=POLICY["show"], max_det=30, verbose=False)[0]
    rows = [
        dict(
            label=result.names[int(b.cls.item())],
            confidence=float(b.conf.item()),
            xyxy=b.xyxy[0].tolist(),
        )
        for b in result.boxes
    ]
    return decide(rows, single, threshold)


def overlay(image, objects):
    """浏览器使用本机中文字体绘制标注，服务器无需安装中文字库。"""
    width = 800
    height = round(width * image.height / image.width)
    scale = width / image.width
    thumb = image.copy()
    thumb.thumbnail((1440, 1440))
    buf = BytesIO()
    thumb.save(buf, format="JPEG", quality=90)
    encoded = base64.b64encode(buf.getvalue()).decode()
    svg = [
        f'<svg width="100%" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg"><image width="{width}" height="{height}" href="data:image/jpeg;base64,{encoded}"/>'
    ]
    occupied = []
    for i, o in enumerate(objects, 1):
        x, y, r, b = [v * scale for v in o["xyxy"]]
        color = CATS.get(o["category"], {}).get("color", "#996122")
        # 多物品场景只在框上标号，详细候选和分数由下方卡片呈现。
        label = str(i)
        size, length = 24, 48
        slots = [(max(0, min(800-length, px)), max(0, min(height-36, py)))
                 for py in (y-36, y, b-36, b) for px in (x, r-length)]
        left, top = min(slots, key=lambda pos: sum(
            abs(pos[0]-u)<length and abs(pos[1]-v)<36 for u, v in occupied))
        occupied.append((left, top))
        # 框上保持短编号，悬停及无障碍读屏同时提供物品和类别。
        description = escape(f"{i} · {o['item']} · {o['category']}")
        svg.append(
            f'<g><title>{description}</title><rect x="{x}" y="{y}" width="{r - x}" height="{b - y}" stroke="{color}" stroke-width="4" fill="none"/><rect x="{left}" y="{top}" rx="6" width="{length}" height="36" fill="{color}"/><text x="{left + 7}" y="{top + 26}" font-size="{size}" fill="white" font-weight="600">{label}</text></g>'
        )
    return "".join(svg) + "</svg>"
