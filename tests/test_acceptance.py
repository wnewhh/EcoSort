"""评估口径、拒识和文件隔离的回归检查。"""

import tempfile
import unittest
from pathlib import Path
from io import BytesIO
import sys
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import stats, scenes, lock
from recognition import decode, calibration, NAMES
from common import table, save, read, ROOT
from capture import prepare


class Acceptance(unittest.TestCase):
    """不访问真实测试图片或训练记录。"""

    def test_independent_metrics(self):
        """拒识的错误样本仍进入全量分类指标。"""
        rows = [dict(prediction=c, truth=c, accepted=True, ms=10) for c in NAMES]
        rows.append(dict(prediction=NAMES[0], truth=NAMES[1], accepted=False, ms=20))
        m = stats(rows)
        self.assertEqual(m["accuracy"], 0.8)
        self.assertEqual(m["accepted_accuracy"], 1)
        self.assertEqual(m["recall"][1], 0.5)
        self.assertEqual(m["mean_ms"], 12)
        self.assertEqual(m["confusion"][1][0], 1)

    def test_abnormal(self):
        """异常样本不能当第五类参与 Macro-F1。"""
        m = stats(
            [
                dict(prediction=NAMES[0], truth="异常", accepted=i == 1, ms=1)
                for i in range(5)
            ]
        )
        self.assertNotIn("macro_f1", m)
        self.assertEqual(m["false_accept_rate"], 0.2)
        self.assertEqual(m["rejected"], 4)

    def test_threshold(self):
        """没有达到精度目标的前缀时明确拒绝。"""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(confidence=0.8, truth=NAMES[0], prediction=NAMES[1])] * 35
            table(root / "val_predictions.csv", rows[0].keys(), rows)
            self.assertIsNone(calibration(root)["threshold"])
            rows += [dict(confidence=0.9, truth=NAMES[0], prediction=NAMES[0])] * 35
            table(root / "val_predictions.csv", rows[0].keys(), rows)
            self.assertEqual(calibration(root)["threshold"], 0.9)

    def test_image(self):
        """输入边界、透明通道和损坏文件。"""
        for size in (8, 96):
            buf = BytesIO()
            Image.new("RGBA", (size, size)).save(buf, "PNG")
            if size < 32:
                with self.assertRaises(ValueError):
                    decode(buf.getvalue())
            else:
                self.assertEqual(decode(buf.getvalue()).mode, "RGB")
        with self.assertRaises(OSError):
            decode(b"broken")

    def test_lock(self):
        """已锁定方案不得再次选模，样本不足不能通过检查。"""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "evaluation").mkdir()
            save(root / "evaluation/protocol.json", {})
            with self.assertRaises(ValueError):
                lock(root, None)
            with self.assertRaises(ValueError):
                scenes(root, prepare(root))

    def test_advice(self):
        """规则类别与训练顺序一致，未区分类型的电池不直接给出类别。"""
        cfg = read(ROOT / "configs/web_rules.yaml")["categories"]
        self.assertEqual(list(cfg), NAMES)
        items = [s for rule in cfg.values() for s in rule["items"]]
        self.assertNotIn("Battery", items)
        self.assertEqual(len(items), len(set(items)))
