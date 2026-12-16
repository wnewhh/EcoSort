"""复核统计不读取图像。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_pairs import analyze


class Audit(unittest.TestCase):
    """区分候选对数、图片数和传递分组。"""

    def test_pending(self):
        """跨来源、已审边和额外人工分组不能造成重复计数。"""
        rows = [
            dict(path=x, sha256=x, label=x, source="a" if x == "a" else "b")
            for x in "abcde"
        ]
        pairs = [dict(a=a, b=b, distance=2) for a, b in ["ab", "ac", "bc", "cd"]]
        result = analyze(
            rows, pairs, [("a", "one"), ("e", "one")], [("c", "d", "different")]
        )
        self.assertEqual(result["images"], 3)
        self.assertEqual(result["sources"], {"a + b": 2, "b + b": 1})
        self.assertEqual(len(result["groups"]), 1)
        self.assertEqual(result["groups"][0]["size"], 4)
        self.assertEqual(result["pending"], 3)
        self.assertEqual(result["cross"], 3)

    def test_reviewed(self):
        """已审核的保守合并不计入待审。"""
        rows = [dict(path=x, sha256=x) for x in "ab"]
        result = analyze(rows, [dict(a="a", b="b")], [], [("a", "b", "same")])
        self.assertEqual(result["groups"], [])
        self.assertEqual(result["images"], 0)
