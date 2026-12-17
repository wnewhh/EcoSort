"""增强检测数据下载。保留原始包，逐文件续传，不接触原划分和自采数据。"""

import argparse
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from PIL import Image
import requests
from auto_boxes import WORK, CONFIG
from common import read, save, digest
from detection_data import key
from download import extract, fetch, roboflow_link

RF = {
    "edith": dict(
        workspace="amethyst-yhmds", project="edithv2-r1efd", version=3, format="yolov8"
    ),
    "waste": dict(
        workspace="waste-mgecv", project="waste-c8x8v", version=2, format="yolov8"
    ),
}
TACO = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
SHA = "812c2e3f0d336b437f276597715de2abb08bb8a641599c45f593d233ec66457b"


def rf_source(work, src, api):
    """优先已有导出目录和本地 ZIP。只有显式 API 模式才请求凭证。"""
    target = work / "sources" / src
    cfg = RF[src]
    archive = work / "manual" / (src + ".zip")
    if not target.exists():
        if not archive.exists():
            if not api:
                raise ValueError(f"请将 YOLOv8 检测导出放入 {archive} 或使用 --api")
            tmp = archive.with_suffix(".part")
            if tmp.exists():
                raise ValueError("已有未完成下载，请保留并重命名 " + str(tmp))
            try:
                fetch(roboflow_link(cfg, prompt=True), tmp)
                if not zipfile.is_zipfile(tmp):
                    raise ValueError
                tmp.rename(archive)
            except Exception:
                raise ValueError(
                    f"{src} 导出失败，请检查权限、网络或改用本地 ZIP。"
                ) from None
        extract(archive, target)
        save(
            work / (src + "_archive.json"),
            dict(requested=cfg, sha256=digest(archive), origin="manual_or_api"),
        )
    specs = list(target.rglob("data.yaml"))
    if len(specs) != 1:
        raise ValueError("需唯一的 YOLO 检测导出 " + str(target))
    spec = read(specs[0])
    names = spec["names"]
    names = list(names.values()) if isinstance(names, dict) else names
    expected = read(CONFIG)[src]
    missing = set(map(key, expected)) - set(map(key, names))
    if missing:
        raise ValueError(f"{src} 类别不匹配，缺少 {sorted(missing)}")
    info = spec.get("roboflow", {})
    for field in ("project", "version"):
        if field in info and str(info[field]) != str(cfg[field]):
            raise ValueError(f"{src} 导出项目或版本不符，请核对 data.yaml")
    print(
        src, "导出类别", names, "元数据版本", info.get("version", "未声明"), flush=True
    )


def check_image(path, item):
    """验证原始尺寸与解码结果，防止半包进入缓存。"""
    try:
        with Image.open(path) as im:
            im.load()
            return im.size == (item["width"], item["height"])
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def taco_image(stage, item):
    """下载官方索引中的单张原图，失败时有限重试。"""
    rel = Path(item["file_name"])
    url = item["flickr_url"]
    u = urlsplit(url)
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or stage.resolve() not in (stage / rel).resolve().parents
        or u.scheme != "https"
        or u.hostname
        not in ("img.tacodataset.org", "olm-s3.s3.eu-west-1.amazonaws.com")
    ):
        raise ValueError("TACO 图片路径或域名不符")
    path = stage / rel
    if path.exists():
        return check_image(path, item)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".download")
    for i in range(2):
        try:
            with requests.get(url, stream=True, timeout=(10, 40)) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for data in resp.iter_content(131072):
                        f.write(data)
            if check_image(tmp, item):
                tmp.replace(path)
                return True
        except (requests.RequestException, OSError):
            pass
        time.sleep(i + 1)
    return False


def taco_index(cache):
    """复用已校验索引，保留被中断的部分下载并重新获取。"""
    index = cache / "index.json"
    tmp = cache / "index.part"
    if not index.exists():
        if tmp.exists() and digest(tmp) != SHA:
            backup = cache / f"index.interrupted-{time.time_ns()}"
            tmp.rename(backup)
            print("已保留中断的索引", backup)
        if not tmp.exists():
            fetch(TACO, tmp)
        if digest(tmp) != SHA:
            raise ValueError("官方索引校验失败，未发布")
        tmp.rename(index)
    if digest(index) != SHA:
        raise ValueError("官方索引发生变化，请先核实版本")
    return read(index)


def taco_source(work, workers):
    """只下载含映射目标的图片，发布时记录下载缺口及官方索引摘要。"""
    target = work / "sources/taco"
    if target.exists():
        if len(list(target.rglob("annotations.json"))) != 1:
            raise ValueError("已有 TACO 目录但缺少唯一标注文件")
        print("复用已有 TACO，未覆盖", target)
        return
    cache = work / "taco_cache"
    cache.mkdir(exist_ok=True)
    d = taco_index(cache)
    labels = set(map(key, read(CONFIG)["taco"]))
    valid = {c["id"] for c in d["categories"] if key(c["name"]) in labels}
    ids = {
        a["image_id"]
        for a in d["annotations"]
        if a["category_id"] in valid and not a.get("iscrowd")
    }
    rows = [i for i in d["images"] if i["id"] in ids]
    ok = []
    missed = []
    print("TACO 索引", len(d["images"]), "拟下载", len(rows), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, (item, success) in enumerate(
            zip(rows, pool.map(lambda i: taco_image(cache, i), rows)), 1
        ):
            (ok if success else missed).append(item)
            if n % 25 == 0:
                print("TACO", n, "/", len(rows), "已通过", len(ok), flush=True)
    save(
        work / "taco_download.json",
        dict(
            index=TACO,
            sha256=SHA,
            requested=len(rows),
            verified=len(ok),
            failed=[i["file_name"] for i in missed],
        ),
    )
    if not ok:
        raise ValueError("没有可用 TACO 图片，请检查网络")
    if missed:
        print(
            "TACO 未成功",
            len(missed),
            "张，仅使用通过校验的子集，详见 taco_download.json",
        )
    ids = {i["id"] for i in ok}
    d.update(
        images=ok, annotations=[a for a in d["annotations"] if a["image_id"] in ids]
    )
    save(cache / "annotations.json", d)
    cache.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", choices=["edith", "waste", "taco"])
    p.add_argument("--api", action="store_true")
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    for dirname in ["manual", "sources"]:
        (a.work / dirname).mkdir(exist_ok=True, parents=True)
    for src in a.sources:
        print("准备来源", src, flush=True)
        if src == "taco":
            taco_source(a.work, a.workers)
        else:
            rf_source(a.work, src, a.api)
