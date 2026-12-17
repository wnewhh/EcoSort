"""离线验证 视觉 适配层，使用模拟输出，不下载模型。"""
import json
from pathlib import Path
import sys
import unittest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import visual_rules as vr
from guarded import finalize_objects


class Review(unittest.TestCase):
    """验证拒识、冲突和类别映射。"""
    def answer(self, clear=True, tag="西瓜皮"):
        """生成严格结构的模型响应。"""
        return vr.parse(dict(text=json.dumps(dict(item="果皮", tag=tag, clear=clear, evidence="绿皮红瓤"))))

    def test_invalid(self):
        """拒绝文本注入、虚构分类、未知电池和错误类型。"""
        for result in (vr.parse({}), vr.parse({"text":"投可回收物"}), self.answer("true"),
                       self.answer(False), self.answer(tag="可回收物"), self.answer(tag="类型不明的电池")):
            self.assertEqual(result["category"],vr.UNKNOWN)

    def test_single(self):
        """未通过阈值或相互冲突时保留分数，禁止覆盖。"""
        for pred, accepted, output in [("湿垃圾",True,"湿垃圾"),("湿垃圾",False,vr.UNKNOWN),
                                        ("可回收物",True,vr.UNKNOWN)]:
            result = dict(prediction=pred,accepted=accepted,confidence=.89)
            vr.apply_single(result,self.answer())
            self.assertEqual(result["category"],output)
            self.assertEqual(result["confidence"],.89)

    def test_multi(self):
        """逐框输出保留原始候选，超出上限后拒识。"""
        row = dict(item="瓶", category="可回收物", identified=True, xyxy=[0,0,50,50],tip="检查")
        r = dict(objects=[dict(row) for i in range(vr.LIMIT+1)])
        r["objects"][1]["category"]="湿垃圾"
        vr.apply_boxes(r,Image.new("RGB",(70,70)),[self.answer()]*vr.LIMIT)
        finalize_objects(r)
        self.assertFalse(r["objects"][0]["accepted"])
        self.assertTrue(r["objects"][1]["accepted"])
        self.assertFalse(r["objects"][-1]["accepted"])
        self.assertEqual(r["objects"][0]["original_item"],"瓶")
