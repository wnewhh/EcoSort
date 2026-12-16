"""独立训练扩展 YOLO11n 或对一张新图执行多目标推理。"""

from pathlib import Path
from datetime import datetime
from auto_boxes import context, parser, CONFIG
from common import read, save, digest
from experiment import CFG


def verify_dataset(folder, binding):
    """核对训练副本、原始划分绑定和源文件集合，防止偷偷混入测试图。"""
    summary = read(folder / "summary.json")
    yaml = folder / "data.yaml"
    manifest = folder / "manifest.json"
    if (
        any(summary[k] != v for k, v in binding.items())
        or digest(yaml) != summary["yaml"]
        or digest(manifest) != summary["manifest"]
    ):
        raise ValueError("版本或训练清单发生变化")
    data = read(yaml)
    if (
        data.get("path") != str(folder)
        or data.get("train") != "images/train"
        or data.get("val") != "images/val"
        or "test" in data
    ):
        raise ValueError("训练目录不一致")
    wanted = set()
    for r in read(manifest):
        p = folder / r["image"]
        label = folder / "labels" / r["split"] / (p.stem + ".txt")
        if digest(p) != r["image_hash"] or digest(label) != r["label_hash"]:
            raise ValueError("图片或标注被修改 " + str(p))
        wanted.update([p, label])
    actual = {
        p
        for d in ("images", "labels")
        for p in (folder / d).rglob("*")
        if p.is_file() and p.suffix != ".cache"
    }
    if actual != wanted:
        raise ValueError("训练副本存在额外或缺失文件")
    print("无独立验证框的类别", summary["without_validation"], flush=True)
    return yaml


def train(a):
    """用 COCO 预训练检测器独立训练，重用原项目参数。"""
    from ultralytics import YOLO

    _, _, binding = context(a)
    if not a.version.isidentifier() or a.batch < 1 or a.epochs < 1:
        raise ValueError("版本名或参数无效")
    folder = a.work / "datasets" / a.version
    yaml = verify_dataset(folder, binding)
    cfg = CFG["detect"]
    model = YOLO(str(a.weights))
    model.train(
        data=str(yaml),
        project=str(a.work / "runs"),
        name=a.version + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        epochs=a.epochs,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        imgsz=cfg["size"],
        patience=cfg["patience"],
        seed=CFG["seed"],
        amp=a.device != "cpu",
        cache=False,
        deterministic=True,
    )
    print("训练输出", model.trainer.save_dir)


def predict(a):
    """仅调用检测器，输出带框图和中文物品清单，绝不推断过期状态或电池类型。"""
    from ultralytics import YOLO

    if not a.image.is_file() or a.image.suffix.lower() not in (
        ".jpg",
        ".jpeg",
        ".webp",
        ".png",
    ):
        raise ValueError("请选择单张开发图片")
    if a.weights is None or not a.weights.is_file():
        raise ValueError("请传入自己训练的 --weights .../best.pt")
    if a.root.resolve() in a.image.resolve().parents:
        raise ValueError("请使用原数据目录之外的独立开发图片")
    names = read(CONFIG)["classes"]
    out = a.work / "predictions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    result = YOLO(str(a.weights)).predict(
        str(a.image), conf=a.conf, device=a.device, save=False
    )[0]
    items = []
    for box in result.boxes:
        name = result.names[int(box.cls.item())]
        items.append(
            dict(
                name=name,
                display=names[name],
                confidence=float(box.conf.item()),
                xyxy=box.xyxy[0].tolist(),
            )
        )
    result.save(filename=str(out / "boxes.jpg"))
    save(out / "objects.json", dict(image=str(a.image), objects=items))
    print(out, items or "未检测到支持的物品，请重新拍摄或人工确认")


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("command", choices=["train", "predict"])
    p.add_argument("--version", default="expanded")
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--image", type=Path)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=CFG["detect"]["epochs"])
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    if a.command == "train":
        a.weights = a.weights or CFG["detect"]["weights"]
        train(a)
    elif not a.image or not 0 < a.conf < 1:
        p.error("需要 --image 和 0 至 1 之间的阈值")
    else:
        predict(a)
