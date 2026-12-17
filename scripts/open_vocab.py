"""开放词汇检测及裁剪分类。只读取已训练模型，不接触数据划分。"""
import os
import math
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
from common import ROOT, read, digest
from item_display import CATS, UNKNOWN, overlap

HOME = Path(os.getenv("ECOSORT_OPEN", "/root/autodl-tmp/EcoSort_Open")).resolve()
VOCAB = read(ROOT / "configs/open_items.yaml")
MODELS = {"YOLO-World": "yolov8s-worldv2.pt", "YOLOE": "yoloe-11s-seg.pt"}
ENCODERS = {"YOLO-World": "ViT-B-32.pt", "YOLOE": "mobileclip_blt.ts"}
HASH = {
    "yolov8s-worldv2.pt": "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
    "yoloe-11s-seg.pt": "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3",
    "ViT-B-32.pt": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    "mobileclip_blt.ts": "a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54",
}


def cache(name):
    """用词表顺序和权重版本隔离缓存。"""
    key = hashlib.sha256((str(VOCAB) + HASH[MODELS[name]]).encode()).hexdigest()
    return HOME / (name + "-" + key[:16] + ".npy")


def ensure(file):
    """下载官方文件并在加载前核对摘要，不覆盖已有文件。"""
    import requests
    path = HOME / file
    if not path.exists():
        url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/" + file
        if file == "ViT-B-32.pt":
            url = "https://openaipublic.azureedge.net/clip/models/" + HASH[file] + "/" + file
        print("下载", file, flush=True)
        with tempfile.NamedTemporaryFile(dir=HOME) as f:
            with requests.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
            f.flush()
            if digest(Path(f.name)) != HASH[file]:
                raise ValueError("下载校验失败 " + file)
            os.link(f.name, path)
    if digest(path) != HASH[file]:
        raise ValueError("本地权重校验失败 " + str(path))
    return path


def prepare(name):
    """首次在独立进程编码提示词，网页推理不再加载文本编码器。"""
    import torch
    HOME.mkdir(parents=True, exist_ok=True)
    path = ensure(MODELS[name])
    if not cache(name).exists():
        encoder = ensure(ENCODERS[name])
        import clip
        with torch.no_grad():
            if name == "YOLO-World":
                model = clip.load(str(encoder), device="cpu")[0]
                vec = model.encode_text(clip.tokenize(list(VOCAB))).float()
                vec = torch.nn.functional.normalize(vec, dim=-1)[None]
            else:
                from ultralytics import YOLOE
                # 该版本从当前目录读取 mobileclip_blt.ts。
                cwd = Path.cwd()
                try:
                    os.chdir(HOME)
                    vec = YOLOE(str(path)).get_text_pe(list(VOCAB))
                finally:
                    os.chdir(cwd)
        with tempfile.NamedTemporaryFile(dir=HOME) as tmp:
            np.save(tmp, vec.cpu().numpy(), allow_pickle=False)
            tmp.flush()
            os.link(tmp.name, cache(name))
    print(name, "已就绪，词条数", len(load_open(name).names))


def available():
    """仅列出已完成准备的检测器。"""
    return {n: HOME / f for n, f in MODELS.items()
            if (HOME / f).is_file() and cache(n).is_file()}


def load_open(name):
    """固定词向量与英文类别的索引，禁止联网加载其他权重。"""
    import torch
    from ultralytics import YOLOE, YOLOWorld
    path = HOME / MODELS[name]
    if digest(path) != HASH[path.name]:
        raise ValueError("检测器文件校验失败")
    vec = torch.from_numpy(np.load(cache(name), allow_pickle=False))
    if vec.shape != (1, len(VOCAB), 512) or not torch.isfinite(vec).all():
        raise ValueError("词表缓存不匹配")
    if name == "YOLOE":
        model = YOLOE(str(path))
        model.set_classes(list(VOCAB), vec)
    else:
        model = YOLOWorld(str(path))
        model.model.txt_feats = vec
        model.model.model[-1].nc = len(VOCAB)
        model.model.names = list(VOCAB)
    return model


def crop_box(box, size):
    """每边外扩 10%，限制在图像内。"""
    x, y, r, b = box
    dx, dy = (r-x)*0.1, (b-y)*0.1
    return [max(0, math.floor(x-dx)), max(0, math.floor(y-dy)),
            min(size[0], math.ceil(r+dx)), min(size[1], math.ceil(b+dy))]


def combine(image, rows, classifier, single):
    """合并重叠框。识别冲突、低分或属性不明时保留人工判断。"""
    kept = []
    for row in sorted(rows, key=lambda v: -v["confidence"]):
        if row["confidence"] < 0.25:
            continue
        old = next((v for v in kept if overlap(v["xyxy"], row["xyxy"]) >= .7), None)
        if old is not None:
            if old["label"] != row["label"] and old["confidence"]-row["confidence"] <= .12:
                old["conflict"] = True
            continue
        kept.append(dict(row))
    strong = [o for o in kept if o["confidence"] >= .60]
    result = dict(objects=[], reason="", status=UNKNOWN, candidates=len(kept))
    if single and len(strong) > 1:
        result["reason"] = "发现多个主体，请切换到多物品检测。"
        return result
    if not kept:
        result["reason"] = "没有找到可靠物品框。"
        if single:
            result["fallback"] = classifier.predict(image)
            if result["fallback"]["accepted"]:
                result["status"] = "原图分类候选"
        return result
    for o in kept[:1] if single else kept:
        box = crop_box(o["xyxy"], image.size)
        name, expected = VOCAB.get(o["label"], (UNKNOWN, "待核实"))
        known = o["confidence"] >= .60 and not o.get("conflict")
        pred = classifier.predict(image.crop(box))
        category = pred["prediction"] if pred["accepted"] else UNKNOWN
        # 名称、分类和投放确认独立记录，不让名称直接改写分类结论。
        review = True
        if not known:
            tip = "检测分数偏低或标签冲突，请换角度确认主体。"
        elif expected == "待核实":
            tip = "请人工核实是否已废弃、具体材质、成分及残留状态。"
        elif not pred["accepted"]:
            tip = "裁剪图分类分数偏低，请靠近重拍。"
        elif pred["prediction"] != expected:
            tip = "物品名称与分类结果不一致，请人工确认。"
        else:
            category = pred["prediction"]
            tip = CATS[category]["tip"]
            review = False
        if pred["accepted"]:
            result["status"] = "已分类"
        o.update(crop=box, item=name if known else UNKNOWN, candidate=name,
                 category=category, review=review, classification=pred, tip=tip, identified=known)
        result["objects"].append(o)
    return result


def joint(model, image, device, classifier, single):
    """同一张图片只检测一次，最多保留 12 个候选区域。"""
    res = model.predict(image, device=device, imgsz=640, conf=.25,
                        max_det=12, verbose=False)[0]
    rows = [dict(label=res.names[int(b.cls.item())], confidence=float(b.conf.item()),
                 xyxy=b.xyxy[0].tolist()) for b in res.boxes]
    return combine(image, rows, classifier, single)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    prepare(parser.parse_args().model)
