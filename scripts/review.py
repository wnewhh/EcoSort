"""在本机生成可离线复核的 HTML，包含缩略图，禁止随代码公开。"""

import base64
import io
import json

from common import META, SPLIT, arguments, logging, read, start
from groups import REVIEW, entries
from PIL import Image, ImageOps


def thumbnail(path):
    """从原始图生成仅供本地核对的内嵌预览。"""
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
        image.thumbnail((420, 360))
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode()


def page():
    """将复核进度与图片嵌入单文件，离线导出 CSV。"""
    if (SPLIT / "seal.json").exists():
        raise ValueError("封存后不得再查看测试候选")
    pairs = sorted(read(META / "near_pairs.json"), key=lambda p: not p["cross_label"])
    decisions = {(a, b): v for a, b, v in entries(REVIEW, ["a", "b", "decision"])}
    for p in pairs:
        p["choice"] = decisions.get((p["a"], p["b"]), "")
    images = {
        x: thumbnail(x) for x in sorted({p[k] for p in pairs for k in ("a", "b")})
    }
    data = json.dumps([pairs, images]).replace("<", r"\u003c")
    from common import ROOT

    template = (ROOT / "scripts/review_template.html").read_text(encoding="utf8")
    (META / "review.html").write_text(
        template.replace("/*DATA*/", data), encoding="utf8"
    )
    logging.info("已生成私有复核页，共 %d 对", len(pairs))


if __name__ == "__main__":
    start(arguments(__doc__))
    page()
