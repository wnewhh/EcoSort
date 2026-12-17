"""纯逻辑测试，不下载权重。"""
import sys
from pathlib import Path
import unittest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from open_vocab import combine, crop_box, UNKNOWN, VOCAB


class Stub:
    """返回固定分类结果以测试投放判断。"""
    def predict(self, image):
        """模拟通过阈值的湿垃圾。"""
        return dict(prediction="湿垃圾", accepted=True, confidence=.93)


class JointTest(unittest.TestCase):
    """验证检测与四分类的边界条件。"""
    def setUp(self):
        """准备两件物品。"""
        self.im = Image.new("RGB", (200,100))
        self.a = dict(label="bread", confidence=.89, xyxy=[0,0,100,100])
        self.b = dict(label="battery", confidence=.92, xyxy=[105,2,200,99])

    def test_crop(self):
        """边缘扩框不越界。"""
        self.assertEqual(crop_box(self.a['xyxy'],self.im.size),[0,0,110,100])
        self.assertTrue(all(len(v)==2 for v in VOCAB.values()))

    def test_fallback(self):
        """无框仅单件模式提供原图候选。"""
        self.assertIn('fallback',combine(self.im,[],Stub(),True))
        self.assertNotIn('fallback',combine(self.im,[],Stub(),False))

    def test_conflict(self):
        """互相冲突的名称、低分框及分类冲突均保留人工判断。"""
        for boxes in [[self.a,dict(self.a,label='battery')],
                      [dict(self.a,confidence=.35)], [dict(self.a,label='shoe')]]:
            o = combine(self.im,boxes,Stub(),True)['objects'][0]
            self.assertTrue(o['review'])
            self.assertEqual(o['category'],'湿垃圾')

    def test_multi(self):
        """同屏两件物品分别处理，电池不能自动投放。"""
        boxes=[self.a,self.b]
        self.assertFalse(combine(self.im,boxes,Stub(),True)['objects'])
        self.assertEqual([o['review'] for o in combine(self.im,boxes,Stub(),False)['objects']],[True,False])
