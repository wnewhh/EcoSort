"""用临时标注与模拟图检查隔离、格式转换和自动框边界。"""

import sys
import tempfile
import unittest
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import read, save, digest
from auto_boxes import CONFIG, MODELS, refine
from detection_data import external, isolate, baseline, export
from yolo_expanded import verify_dataset


def sample(p, seed):
    """构造不同纹理的临时图，不作为实验数据。"""
    p.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(
        np.random.default_rng(seed).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    ).save(p)


def rf(folder, seed=0):
    """模拟 Roboflow 反序类名、多目标和封存 test 子目录。"""
    for i, split in enumerate(["train", "valid", "test"]):
        sample(folder / split / "images/x.jpg", seed + i)
        labels = folder / split / "labels"
        labels.mkdir()
        (labels / "x.txt").write_text("0 .4 .4 .3 .3\n1 .8 .8 .1 .1\n")
    (folder / "data.yaml").write_text("names: [Tissue, banana-peel]\n")


class Expanded(unittest.TestCase):
    """无需模型下载即可运行。"""

    def test_masks(self):
        """拒绝空掩码、整图、低分和偏离检测框的结果。"""
        m = np.zeros((40, 40), bool)
        box = [10, 10, 30, 30]
        self.assertIsNone(refine(m, box, 0.95))
        m[10:30, 10:30] = 1
        self.assertEqual(refine(m, box, 0.95), [0.5] * 4)
        self.assertIsNone(refine(m, box, 0.4))
        self.assertIsNone(refine(m, [0, 0, 8, 8], 0.95))
        self.assertIsNone(refine(np.ones_like(m), [0, 0, 40, 40], 0.95))

    def test_chain(self):
        """A 接近基线，B 只接近 A，也必须隔离。"""

        def row(s, h, k="train"):
            """合成哈希记录。"""
            return dict(path=s, sha256=s.encode().hex(), phash=h, split=k, targets=[])

        old = [row("o", "0")]
        keep, bad = isolate(
            old,
            [
                row("a", "3f"),
                row("b", "fff"),
                row("x", "ffffffff"),
                row("y", "fffffffe", "val"),
                row("o", "ff00ff00"),
            ],
        )
        self.assertFalse(keep)
        self.assertEqual(len(bad), 5)

    def test_formats(self):
        """按名称合并，排除 test，核验 YOLO 输出和篡改防护。"""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rf(folder)
            cfg = read(CONFIG)
            skipped = Counter()
            rows = list(external(folder, "edith", cfg, skipped))
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                [b["name"] for b in rows[0]["targets"]], ["Tissue", "Banana_peel"]
            )
            rows, bad = isolate([], rows)
            self.assertFalse(bad)
            dest = folder / "export"
            summary = export(rows, dest, cfg)
            save(dest / "manifest.json", rows)
            save(
                dest / "summary.json",
                dict(
                    summary,
                    manifest=digest(dest / "manifest.json"),
                    yaml=digest(dest / "data.yaml"),
                ),
            )
            verify_dataset(dest, {})
            next((dest / "labels/train").glob("*.txt")).write_text("invalid")
            with self.assertRaises(ValueError):
                verify_dataset(dest, {})

    def test_coco(self):
        """TACO 非连续 ID、像素坐标和未映射标注。"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            sample(p / "batch_1/a.jpg", 2)
            save(
                p / "annotations.json",
                dict(
                    images=[dict(id=2, file_name="batch_1/a.jpg", width=64, height=64)],
                    categories=[dict(id=7, name="Tissues")],
                    annotations=[
                        dict(image_id=2, category_id=7, bbox=[16, 16, 32, 32])
                    ],
                ),
            )
            rows = list(external(p, "taco", read(CONFIG), Counter()))
            self.assertEqual(rows[0]["targets"][0]["xywh"], [0.5] * 4)

    def test_pseudo(self):
        """即使缓存含验证图名，也禁止从验证集引入伪标签。"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cache = p / "pseudo"
            cache.mkdir()
            save(cache / "settings.json", dict(models=MODELS, threshold=0.4))
            parts = {}
            for seed, split in enumerate(["train", "val"]):
                img = p / "raw" / (split + ".jpg")
                sample(img, seed)
                h = digest(img)
                parts[split] = [
                    dict(
                        path=str(img),
                        sha256=h,
                        label="kaggle/Shoes",
                        task="classification",
                    )
                ]
                save(
                    cache / (h + ".json"),
                    dict(
                        sha256=h,
                        label="kaggle/Shoes",
                        boxes=[
                            dict(
                                name="Shoe",
                                phrase="shoe",
                                score=0.8,
                                sam=0.95,
                                xywh=[0.5] * 4,
                            )
                        ],
                    ),
                )
            rows = list(baseline(p, parts, p, read(CONFIG), {}, Counter()))
            self.assertEqual([r["split"] for r in rows], ["train"])

    def test_config(self):
        """检查前五类兼容、每个来源均映射到合法细类。"""
        cfg = read(CONFIG)
        self.assertEqual(
            list(cfg["classes"])[:5],
            read(CONFIG.parent / "datasets.yaml")["roboflow"]["classes"],
        )
        for mapping in [cfg[k] for k in ("edith", "waste", "taco")] + list(
            cfg["prompts"].values()
        ):
            self.assertTrue(set(mapping.values()) <= set(cfg["classes"]))

    def test_resume(self):
        """第二次运行命中缓存，不调用模型，不访问缺失的验证图片。"""
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from auto_boxes import annotate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            img = root / "raw/train.jpg"
            sample(img, 0)
            row = dict(
                sha256=digest(img),
                task="classification",
                label="kaggle/Batteries",
                path="raw/train.jpg",
            )
            parts = dict(train=[row], val=[dict(row, path="absent.jpg")])
            args = SimpleNamespace(
                root=root, work=root, threshold=0.4, per_label=0, models=None
            )
            teacher = Mock()
            teacher.predict.return_value = []
            with patch("auto_boxes.context", return_value=(parts, read(CONFIG), {})):
                annotate(args, teacher)
                annotate(args, teacher)
                teacher.predict.assert_called_once()
                args.threshold = 0.5
                with self.assertRaises(ValueError):
                    annotate(args, teacher)
