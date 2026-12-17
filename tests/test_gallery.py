"""测试结果判定，不接触测试图或独立评测数据。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from yolo_gallery import outcome
from item_display import decide


class GalleryTest(unittest.TestCase):
    """对错只比较上海分类，拒识保留独立状态。"""

    def test_status(self):
        """检查类别一致、错误、未检出和电池规则不确定。"""
        for label, expected in [
            ("Can", "正确"),
            ("Tissue", "错误"),
            ("Battery", "无法判断"),
            (None, "无法判断"),
        ]:
            rows = (
                [dict(label=label, xyxy=[1, 2, 5, 6], confidence=0.9)] if label else []
            )
            result = decide(rows, True, 0.6)
            self.assertEqual(outcome(result, "可回收物")["status"], expected)
