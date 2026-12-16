"""为正式划分前的逐张复核生成静态分页，只有明确选择才会导出四类标签。"""

import base64
import io
import json
from PIL import Image, ImageOps
from common import META, ROOT, CLEAN, arguments, digest, read, start


def small(path):
    """生成复核缩略图，不改动原图。"""
    with Image.open(path) as im:
        im.draft("RGB", (256, 256))
        img = ImageOps.exif_transpose(im).convert("RGB")
        img.thumbnail((180, 180))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=68)
        return base64.b64encode(buf.getvalue()).decode()


def gallery():
    """按原始细类排布，先检查补充来源。没有测试分区信息。"""
    manifest = CLEAN / "manifest.json"
    version = digest(manifest)
    if version != read(META / "cleaning_summary.json")["manifest_sha256"]:
        raise ValueError("清洗清单不一致")
    rows = [r for r in read(manifest) if r["task"] == "classification"]
    rows.sort(key=lambda r: (r["source"] != "supplement", r["label"], r["path"]))
    template = (ROOT / "scripts/four_gallery.html").read_text(encoding="utf8")
    before, after = template.split("/*DATA*/")
    dest = META / "four_gallery.html"
    temp = dest.with_suffix(".html.tmp")
    with temp.open("w", encoding="utf8") as f:
        f.write(
            before
            + "["
            + json.dumps(version)
            + ","
            + json.dumps(read(ROOT / "configs/shanghai.yaml")["categories"])
            + ",["
        )
        for i, r in enumerate(rows):
            if i:
                f.write(",")
            if i % 1000 == 0:
                print("生成复核缩略图", i, "/", len(rows), flush=True)
            item = [
                r["sha256"],
                r["label"],
                r["conditional_categories"][0],
                r["path"],
                small(r["path"]),
            ]
            f.write(json.dumps(item, ensure_ascii=False).replace("<", r"\u003c"))
        f.write("]]" + after)
    temp.replace(dest)
    print(dest.resolve())


if __name__ == "__main__":
    start(arguments(__doc__))
    gallery()
