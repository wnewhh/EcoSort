"""验证分组复核的数据边界。"""

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from group_review import organize
from groups import build


class GroupReview(unittest.TestCase):
    """用小型关联图覆盖历史决策和跨标签优先级。"""

    def setUp(self):
        """同标签组 ab，跨标签组 cde。"""
        self.rows = [dict(path=p, label=c, sha256=p) for p, c in zip("abcde", "xxxyx")]
        self.pairs = [dict(a=a, b=b) for a, b in ("ab", "cd", "ce", "de")]

    def test_order(self):
        """导出索引保留原始方向，复核排序不改变配对。"""
        groups, _ = build(self.rows, self.pairs, [], [])
        batches = organize(groups, self.pairs, [])
        self.assertEqual([b["cross"] for b in batches], [2, 0])
        self.assertEqual(
            [
                (g["items"][i][1], g["items"][j][1])
                for g in batches
                for i, j in g["links"]
            ],
            [("c", "d"), ("c", "e"), ("d", "e"), ("a", "b")],
        )

    def test_protect(self):
        """传递闭包中的人工排除记录阻止整组覆盖。"""
        reviews = [("c", "d", "different"), ("a", "b", "same")]
        groups, _ = build(self.rows, self.pairs, [], reviews)
        batches = organize(groups, self.pairs, reviews)
        self.assertEqual(len(batches), 1)
        self.assertTrue(batches[0]["blocked"])
        self.assertEqual(len(batches[0]["links"]), 2)
