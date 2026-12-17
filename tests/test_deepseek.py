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
                    probabilities={c: high if c == prediction else rest for c in ds.vr.CATS})

    def test_clear_lead_retains_class_and_cloud_evidence(self):
        self.reply([dict(self.row, item="透明玻璃杯", tag="非垃圾", clear=False,
                         evidence="无法确认是否废弃。", disposal_confirmed=False)])
        result = dict(prediction="可回收物", accepted=False, reason="之前未通过门槛",
                      probabilities={"可回收物":.885, "有害垃圾":.043, "湿垃圾":.042, "干垃圾":.03})
        ds.review(result, self.image, True)
        self.assertEqual(result["category"], "可回收物")
        self.assertTrue(result["accepted"])
        self.assertFalse(result["disposal_confirmed"])
        self.assertIn("无法确认是否废弃", result["deepseek"]["evidence"])
        self.assertEqual(result["decision_source"], "dominant_local")
        self.conn.request.assert_called_once()

    def test_clear_lead_api_error_and_boundary(self):
        result = dict(prediction="湿垃圾", accepted=False,
                      probabilities={"湿垃圾":.70, "干垃圾":.20, "有害垃圾":.07, "可回收物":.03})
        self.response.status = 429
        ds.review(result, self.image, True)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["category"], "湿垃圾")
        self.assertFalse(result["disposal_confirmed"])
        self.assertIn("deepseek_error", result)
        self.assertNotIn("api", result)
        self.conn.request.assert_called_once()

    def test_confirmed_disposal_is_separate(self):
        self.reply([dict(self.row, disposal_confirmed=True)])
        result = self.single_result()
        ds.review(result, self.image, True)
        self.assertEqual(result["category"], "湿垃圾")
        self.assertTrue(result["disposal_confirmed"])

    def test_weak_or_invalid_distribution_uses_api(self):
        self.reply([dict(self.row, clear=False)])
        cases = [
            self.single_result(high=.69),
            dict(self.single_result(), probabilities={"湿垃圾":.71, "干垃圾":.25,
                                                     "可回收物":.02, "有害垃圾":.02}),
            dict(self.single_result(), probabilities={}),
            dict(self.single_result(), probabilities={"湿垃圾":.91, "干垃圾":.15,
                                                      "可回收物":.04, "有害垃圾":.00}),
        ]
        for result in cases:
            with self.subTest(result=result):
                ds.review(result, self.image, True)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["category"], ds.vr.UNKNOWN)
                self.assertIn("api", result)
        self.assertEqual(self.conn.request.call_count, len(cases))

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
