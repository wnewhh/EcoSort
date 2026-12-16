"""离线测试多源数据、YOLO 原始框、下载安全以及未审核保护。"""

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import CONFIG, read
from download import extract, roboflow_link
from groups import build
from inspect_dataset import annotation


class Sources(unittest.TestCase):
    """不访问网络、账户或真实图片。"""

    def test_rules(self):
        """验证 YAML 覆盖三套源标签，无含混覆盖。"""
        rules = read(CONFIG)["rules"]
        self.assertEqual(len({(x["source"], x["original_class"]) for x in rules}), 26)
        self.assertTrue(all(x["basis"] and x["condition"] for x in rules))

    def test_boxes(self):
        """一图多框完整保留，越界或错误框不能直接纳入。"""
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "train"
            path = base / "images/example.jpg"
            labels = base / "labels"
            labels.mkdir(parents=True)
            names = ["Can", "HDPE"]
            self.assertEqual(annotation(path, names)["reason"], "missing_annotation")
            txt = labels / "example.txt"
            txt.write_text("0 .5 .5 .2 .2\n1 .2 .2 .3 .3\n")
            row = annotation(path, names)
            self.assertEqual(row["original_labels"], names)
            self.assertEqual(row["original_split"], "train")
            for bad in ["2 .5 .5 .2 .2", "0 .03 .5 .5 .3", "0 nan .3 .1 .1", "1 .3 .3"]:
                txt.write_text(bad)
                self.assertEqual(
                    annotation(path, names)["reason"], "invalid_annotation"
                )

    def test_archive(self):
        """拒绝越界路径和覆盖原始目录。"""
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "example.zip"
            target = Path(d) / "raw"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../escape", "bad")
            with self.assertRaises(ValueError):
                extract(archive, target)
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("original", "ok")
            extract(archive, target)
            with self.assertRaises(ValueError):
                extract(archive, target)
            self.assertEqual((target / "original").read_text(), "ok")

    def test_export(self):
        """模拟 Roboflow 导出响应，缺密钥时不发出请求。"""
        with patch.dict("os.environ", {}, clear=True), patch(
            "download.requests.get"
        ) as get:
            with self.assertRaises(SystemExit):
                roboflow_link({})
            get.assert_not_called()
        with patch.dict("os.environ", {"ROBOFLOW_API_KEY": "test-only"}), patch(
            "download.requests.get"
        ) as get:
            get.return_value.__enter__.return_value.json.return_value = {
                "export": {"link": "https://example.org/data"}
            }
            self.assertEqual(
                roboflow_link(
                    dict(workspace="w", project="p", version=2, format="yolov8")
                ),
                "https://example.org/data",
            )
            self.assertEqual(
                get.call_args.args[0], "https://api.roboflow.com/w/p/2/yolov8"
            )

    def test_cross_dataset(self):
        """不同来源相似图及人工物品编号应传递合并。"""
        paths = ["kaggle/a", "realwaste/b", "roboflow/c"]
        rows = [dict(path=x, sha256=str(i)) for i, x in enumerate(paths)]
        groups, pending = build(
            rows,
            [dict(a=paths[0], b=paths[1])],
            [(x, "verified") for x in paths[1:]],
            [],
        )
        self.assertEqual((len(groups), pending), (1, 1))
