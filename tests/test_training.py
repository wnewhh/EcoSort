"""离线测试训练隔离、类别、指标和自采模板。"""

from pathlib import Path
import sys
import tempfile
import unittest
import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import read, save, digest
from experiment import splits, select
from labels_four import worksheet, supplement
from train_det import export
from capture import prepare


class Training(unittest.TestCase):
    """用临时清单模拟草案、改动和缺失标签。"""

    def setUp(self):
        """刻意不提供 test.json，确保训练不会读取测试样本。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "splits"
        folder.mkdir()
        hashes = {}
        for k in ("train", "val"):
            f = folder / (k + ".json")
            save(
                f,
                [
                    dict(
                        path=k,
                        sha256=k,
                        group_id=k,
                        task="classification",
                        source="kaggle",
                        original_labels=["Batteries"],
                    )
                ],
            )
            hashes[k] = digest(f)
        save(
            folder / "split_report.json",
            dict(
                status="draft",
                validated=True,
                seed=42,
                ratios=[0.6, 0.2, 0.2],
                pending_pairs=1,
                unverified_items=2,
                intersections={},
                sha256=hashes,
            ),
        )

    def test_draft(self):
        """草案拒绝正式运行，未知电池不进入四分类。"""
        with self.assertRaises(ValueError):
            splits(self.root)
        data = splits(self.root, True)
        self.assertEqual(len(select(self.root, data, "fine")[0]), 12)
        self.assertFalse(select(self.root, data, "four")[1]["train"])
        save(self.root / "splits/val.json", [])
        with self.assertRaises(ValueError):
            splits(self.root, True)

    def test_capture(self):
        """重复初始化不改动人工记录。"""
        base = prepare(self.root)
        f = base / "multi/objects.csv"
        f.write_text("saved")
        self.assertEqual(
            (prepare(self.root) / "multi/objects.csv").read_text(), "saved"
        )
        self.assertTrue((base / "single/hazardous").is_dir())

    def test_boxes_export(self):
        """多框顺序重编码，检测文件为副本。"""
        raw = self.root / "raw"
        raw.mkdir()
        p = raw / "demo.jpg"
        p.write_bytes(b"fixture")
        ann = raw / "demo.txt"
        ann.write_text("fixture")
        row = dict(
            task="detection",
            source="roboflow",
            path="raw/demo.jpg",
            annotation="raw/demo.txt",
            annotation_hash=digest(ann),
            sha256=digest(p),
            original_labels=["PET_Bottle", "Can"],
            boxes=[[0, 0.5, 0.5, 0.1, 0.2], [1, 0.3, 0.3, 0.2, 0.2]],
        )
        dest = self.root / "out"
        export(self.root, {"train": [row]}, dest, True)
        lines = next((dest / "labels/train").glob("*.txt")).read_text().splitlines()
        self.assertEqual([x.split()[0] for x in lines], ["2", "0"])
        with self.assertRaises(ValueError):
            export(self.root, {"test": [row]}, dest, True)

    def test_label_import(self):
        """补充来源和未确认标签不能自动产生四分类真值。"""
        supplement(self.root)
        self.assertEqual(len(read(self.root / "metadata/extended.json")["rules"]), 30)
        (self.root / "cleaned").mkdir()
        save(
            self.root / "cleaned/manifest.json",
            [
                dict(
                    task="classification",
                    sha256="a",
                    path="x",
                    label="Batteries",
                    conditional_categories=["信息不足"],
                )
            ],
        )
        worksheet(self.root, False)
        worksheet(self.root, True)
        self.assertEqual(
            len((self.root / "metadata/confirmed.csv").read_text().splitlines()), 1
        )

    @unittest.skipUnless(importlib.util.find_spec("torchvision"), "仅训练环境测试")
    def test_scores(self):
        """核对宏平均与同分阈值。"""
        import numpy as np
        from train_cls import metrics
        from predict_cls import cutoff

        self.assertAlmostEqual(
            metrics(np.array([[1, 1], [0, 2]]))["macro_f1"], (2 / 3 + 0.8) / 2
        )
        self.assertIsNone(
            cutoff([dict(truth="a", prediction=c, confidence=0.7) for c in "ab"], 0.9)
        )
