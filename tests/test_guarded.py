"""不读训练数据，不下载权重，测试拒识逻辑。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from guarded import NETWORKS, UNKNOWN, decide, finalize_objects


class Guarded(unittest.TestCase):
    """分类复核和检测框的最终决策。"""
    def setUp(self):
        """创建三个不同网络的投票。"""
        self.v = [dict(model=n,prediction="湿垃圾",accepted=True) for n in NETWORKS]
        self.s = dict(category="湿垃圾")

    def test_votes(self):
        """无复核器时需全票通过，有复核器时允许一张异议票。"""
        self.assertTrue(decide(self.v)["accepted"])
        self.v[0]["prediction"]="干垃圾"
        self.assertFalse(decide(self.v)["accepted"])
        self.assertTrue(decide(self.v,self.s)["accepted"])
        self.v[1]["prediction"]="可回收物"
        self.assertFalse(decide(self.v,self.s)["accepted"])

    def test_uncertain(self):
        """冲突、未知外观以及不够置信的投票必须拒识。"""
        for category in ("干垃圾",UNKNOWN):
            self.assertEqual(decide(self.v,dict(category=category))["category"],UNKNOWN)
        for v in self.v:
            v["accepted"]=False
        self.assertFalse(decide(self.v,self.s)["accepted"])

    def test_distinct(self):
        """同一模型不能重复计票。"""
        with self.assertRaises(ValueError):
            decide([self.v[0]]*3,self.s)

    def test_objects(self):
        """需要人工确认的框不能作为投放结论导出。"""
        obj=dict(category="可回收物",identified=True)
        r=dict(objects=[dict(obj,review=True),obj])
        finalize_objects(r)
        self.assertEqual(r["objects"][0]["category"],UNKNOWN)
        self.assertTrue(r["objects"][1]["accepted"])
        self.assertEqual(r["status"],"部分物品无法判断")
        r=dict(objects=[])
        finalize_objects(r)
        self.assertEqual(r["status"],UNKNOWN)
