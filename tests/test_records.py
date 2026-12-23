"""使用内存样例检验验收程序，不接触真实固定测试集。"""
import unittest
from assessment.records import LABELS, scores


class Records(unittest.TestCase):
    """防止遗漏或篡改预测造成指标虚高。"""

    def setUp(self):
        """构造每类一个样本。"""
        self.records = [dict(path=k, sha256=k, truth=k, prediction=k) for k in LABELS]
        self.expected = {k: (k, k) for k in LABELS}

    def test_counts(self):
        """一次拒识前误判必须影响准确率和宏平均。"""
        self.records[0].update(prediction=LABELS[1], accepted="False")
        acc, macro, matrix = scores(self.records, self.expected)
        self.assertEqual(acc, .75)
        self.assertAlmostEqual(macro, 2 / 3)
        self.assertEqual(matrix[0][1], 1)

    def test_invalid(self):
        """重复、缺失及错标均应停止。"""
        for records in (self.records[:-1], self.records * 2,
                        [dict(self.records[0], truth=LABELS[1])] + self.records[1:]):
            with self.assertRaises(ValueError):
                scores(records, self.expected)
