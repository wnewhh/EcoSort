"""离线模拟官方接口，不读取真实密钥或花费额度。"""
import json
import os
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import deepseek_review as ds


class Cloud(unittest.TestCase):
    def setUp(self):
        """模拟网络和独立的测试密钥。"""
        for mock in (patch.dict(os.environ, DEEPSEEK_API_KEY="fixture-only"),
                     patch.object(ds.http.client, "HTTPSConnection")):
            mock.start()
            self.addCleanup(mock.stop)
        self.conn = ds.http.client.HTTPSConnection.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.image = Image.new("RGB", (90,80))
        self.row = dict(id=1,item="西瓜皮",tag="西瓜皮",clear=True,evidence="绿皮红瓤")

    def reply(self, rows):
        """返回结构化模拟结果。"""
        msg = dict(content=json.dumps(dict(items=rows)))
        self.response.read.return_value = json.dumps(dict(
            choices=[dict(message=msg,finish_reason="stop")],usage=dict(total_tokens=100)))

    def test_single(self):
        """冲突不自动给投放建议，导出不带密钥。"""
        self.reply([self.row])
        result = dict(prediction="干垃圾",accepted=True)
        ds.review(result,self.image,True)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["deepseek"]["category"],"湿垃圾")
        self.assertEqual(result["api"]["tokens"]["total_tokens"],100)
        self.assertNotIn("fixture-only",json.dumps(result))


    def single_result(self, prediction="湿垃圾", high=.92, accepted=False):
        rest = (1 - high) / 3
        return dict(prediction=prediction, accepted=accepted,
                    probabilities={c: high if c == prediction else rest for c in ds.qr.CATS})

    def test_dominance_with_agreement(self):
        self.reply([self.row])
        result = self.single_result(high=.70)
        ds.review(result, self.image, True)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["base_accepted"])
        self.assertEqual(result["decision_source"], "dominant_agreed")

    def test_clear_unmapped(self):
        self.reply([dict(self.row, tag=ds.UNMAPPED)])
        result = self.single_result()
        ds.review(result, self.image, True)
        self.assertEqual(result["category"], "湿垃圾")
        self.assertEqual(result["decision_source"], "dominant_unmapped")

    def test_dominance_does_not_bypass_rejection(self):
        cases = [
            (self.row, self.single_result("干垃圾", accepted=True)),
            (dict(self.row, tag=ds.UNMAPPED, clear=False), self.single_result()),
            (dict(self.row, tag="类型不明的电池"), self.single_result()),
            (dict(self.row, tag=ds.UNMAPPED), self.single_result("有害垃圾")),
            (dict(self.row, tag=ds.UNMAPPED), self.single_result(high=.69)),
            (dict(self.row, tag=ds.UNMAPPED, evidence=""), self.single_result()),
            (dict(self.row, tag=ds.UNMAPPED), dict(self.single_result(), probabilities={})),
        ]
        close = self.single_result(high=.71)
        close["probabilities"] = dict(zip(("湿垃圾","干垃圾","可回收物","有害垃圾"),
                                          (.71, .25, .02, .02)))
        cases.append((dict(self.row, tag=ds.UNMAPPED), close))
        for row, result in cases:
            with self.subTest(row=row, result=result):
                self.reply([row])
                ds.review(result, self.image, True)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["category"], ds.qr.UNKNOWN)
                self.assertNotIn("decision_source", result)

    def test_batch(self):
        """乱序返回仍按照片编号配对，只发送一次。"""
        self.reply([dict(self.row,id=2,clear=False),self.row])
        obj = dict(xyxy=[0,0,40,40],item="水果",identified=True,category="湿垃圾")
        result = dict(objects=[obj,dict(obj)])
        ds.review(result,self.image,False)
        self.assertEqual([x["review"] for x in result["objects"]],[False,True])
        self.conn.request.assert_called_once()
        payload = json.loads(self.conn.request.call_args.args[2])
        self.assertEqual(payload["model"],"deepseek-flash")
        self.assertEqual(sum(c["type"]=="image_url" for c in payload["messages"][0]["content"]),2)

    def test_bad_ids(self):
        """重复编号拒绝整批。"""
        self.reply([self.row,self.row])
        with self.assertRaises(ds.CloudError):
            ds.request_images([self.image]*2)

    def test_errors(self):
        """错误信息无密钥，超时不重试。"""
        for status in (401,402,429,503):
            self.response.status=status
            with self.assertRaises(ds.CloudError) as error:
                ds.request_images([self.image])
            self.assertNotIn("fixture-only",str(error.exception))
        self.conn.getresponse.side_effect=TimeoutError()
        with self.assertRaises(ds.CloudError):
            ds.request_images([self.image])
        self.assertEqual(self.conn.request.call_count,5)

    def test_skip(self):
        """空框和缺密钥均不发网络请求。"""
        ds.review(dict(objects=[]),self.image,False)
        os.environ.pop("DEEPSEEK_API_KEY")
        with self.assertRaises(ds.CloudError):
            ds.request_images([self.image])
        self.conn.request.assert_not_called()
