"""独立物品模式的拒识与标注测试。"""

from pathlib import Path
import sys
import unittest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from item_display import decide, overlay, UNKNOWN


class Items(unittest.TestCase):
    """使用构造检测输出，不读取封存图像。"""

    def test_names(self):
        """物品名称和规则判断可以分别拒识。"""
        rows = [
            dict(label="PET_Bottle", confidence=0.91, xyxy=[0, 20, 100, 150]),
            dict(label="Battery", confidence=0.88, xyxy=[150, 20, 200, 150]),
        ]
        result = decide(rows, False, 0.60)["objects"]
        self.assertEqual(result[0]["category"], "可回收物")
        self.assertEqual(result[1]["category"], UNKNOWN)
        self.assertEqual(result[1]["item"], "电池")
        svg = overlay(Image.new("RGB", (300, 200)), result)
        self.assertIn("PET 饮料瓶 · 可回收物", svg)
        self.assertEqual(decide(rows, True, 0.60)["status"], UNKNOWN)

    def test_uncertain(self):
        """空画面、低分与相互冲突的框均拒识。"""
        row = dict(label="Can", confidence=0.8, xyxy=[5, 10, 30, 40])
        for rows in [
            [],
            [dict(row, confidence=0.49)],
            [row, dict(row, label="Battery", confidence=0.72)],
            [dict(row, label="other")],
        ]:
            self.assertEqual(decide(rows, False, 0.60)["status"], UNKNOWN)
