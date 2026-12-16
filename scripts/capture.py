"""初始化独立自采目录。不移动、覆盖或拍摄任何图片。"""

from common import table, read, ROOT
from experiment import parser


def prepare(root):
    """单物、异常、多物保持互斥，创建空白人工标注表。"""
    base = root / "self_collected"
    folders = ["single/" + s for s in ("recyclable", "hazardous", "wet", "dry")]
    folders += ["abnormal/" + s for s in ("non_waste", "no_subject", "ambiguous")]
    folders += ["multi/images", "multi/labels"]
    for name in folders:
        (base / name).mkdir(parents=True, exist_ok=True)
    for path, columns in [
        ("scenes.csv", "path,scene_id,lighting,background,notes"),
        (
            "multi/objects.csv",
            "file,object_id,item,category,xmin,ymin,xmax,ymax,occluded",
        ),
    ]:
        target = base / path
        if not target.exists():
            table(target, columns.split(","), [])
    target = base / "multi/classes.txt"
    if not target.exists():
        target.write_text(
            "\n".join(read(ROOT / "configs/datasets.yaml")["roboflow"]["classes"])
            + "\n",
            encoding="utf8",
        )
    return base


if __name__ == "__main__":
    print(prepare(parser().parse_args().root.resolve()))
