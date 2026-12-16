"""定位并核验 EcoSort 有害垃圾候选包，隔离解压，不写入训练目录。"""

import csv
from pathlib import Path
from collections import Counter
from common import ROOT, arguments, digest, read
from download import extract

NAME = "EcoSort_Hazard_Review"
SHA = "e5f8973c31c2b4e04770d6835379f114dd745fd8d63645a5043d39cf206b5836"


def locate(parent, archive):
    """只接受已核实的原版压缩包，包括上传时被重命名的副本。"""
    paths = [archive] if archive else sorted(parent.rglob(NAME + "*.zip"))
    for p in paths:
        if p.is_file():
            print("核验归档", p, flush=True)
            if digest(p) == SHA:
                return p
    raise SystemExit(
        "未找到与原版 SHA-256 一致的文件。可指定 --archive /完整路径/EcoSort_Hazard_Review.zip，核实是否上传完整。"
    )


def check(root, archive=None):
    """逐张核验来源标签和文件，重复运行保留已解压的复核目录。"""
    root = root.resolve()
    if root == ROOT or ROOT in root.parents:
        raise ValueError("请使用项目外部的数据目录")
    dest = root / "review_only" / "hazard"
    folder = dest / NAME
    if dest.is_symlink() or (root / "review_only").is_symlink() or folder.is_symlink():
        raise ValueError("拒绝符号链接")
    z = locate(root.parent, archive)
    if not dest.exists():
        extract(z, dest)
    else:
        print("复核目录已存在，仅校验，不覆盖")
    import zipfile

    with zipfile.ZipFile(z) as pack:
        for f in [
            "manifest.csv",
            "README.md",
            "review.html",
            "near_pairs.csv",
            "existing_pairs.csv",
        ]:
            if (folder / f).read_bytes() != pack.read(NAME + "/" + f):
                raise ValueError("复核资料与原包不一致 " + f)
    with (folder / "manifest.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    labels = {}
    for row in rows:
        h = row["sha256"]
        if h not in labels and digest(folder / row["path"]) != h:
            raise ValueError("图片校验失败 " + row["path"])
        if labels.setdefault(h, row["label"]) != row["label"]:
            raise ValueError("同图异类 " + h)
    print(
        "来源记录",
        len(rows),
        "唯一图片",
        len(labels),
        "类别",
        dict(Counter(labels.values())),
    )
    manifest = root / "cleaned/manifest.json"
    if manifest.is_file():
        kept = read(manifest)
        print(
            "当前清洗清单中相同 SHA-256 的图片数",
            sum(r["sha256"] in labels for r in kept),
        )
    print("复核入口", folder / "review.html")
    print("仅供复核，未加入 raw，未修改数据划分。")


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    check(a.root, a.archive)
