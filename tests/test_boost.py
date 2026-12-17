"""增强数据入口的离线回归测试。"""

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from boost_sources import rf_source, taco_image, taco_index
from common import read, digest


class Boost(unittest.TestCase):
    """不使用密钥、真实测试图片或网络。"""

    def test_package(self):
        """复用用户压缩包，检查类别并拒绝错误版本。"""
        with tempfile.TemporaryDirectory() as d:
            w = Path(d)
            (w / "manual").mkdir()
            f = w / "manual/edith.zip"
            with zipfile.ZipFile(f, "w") as z:
                z.writestr(
                    "v3/data.yaml",
                    "names: [battery, Paper-Cup, banana_peel, Syringe, Electrical-Wires, Tissue, bottle]\nroboflow: {version: 3}",
                )
            rf_source(w, "edith", False)
            self.assertTrue(read(w / "edith_archive.json")["sha256"])
            rf_source(w, "edith", True)
            p = w / "sources/edith/v3/data.yaml"
            p.write_text(p.read_text().replace("version: 3", "version: 2"))
            with self.assertRaises(ValueError):
                rf_source(w, "edith", True)
            with self.assertRaises(ValueError):
                rf_source(w, "waste", False)

    def test_taco(self):
        """尺寸正确才可复用，拦截越界及非官方 URL。"""
        with tempfile.TemporaryDirectory() as d, patch(
            "boost_sources.requests.get"
        ) as mock:
            w = Path(d)
            Image.new("RGB", (60, 40)).save(w / "a.jpg")
            r = dict(
                file_name="a.jpg",
                width=60,
                height=40,
                flickr_url="https://img.tacodataset.org/img/a.jpg",
            )
            self.assertTrue(taco_image(w, r))
            self.assertFalse(taco_image(w, dict(r, height=42)))
            for diff in [
                dict(file_name="../a.jpg"),
                dict(flickr_url="https://example.org/a.jpg"),
            ]:
                with self.assertRaises(ValueError):
                    taco_image(w, dict(r, **diff))
            mock.assert_not_called()

    def test_interrupted_index(self):
        """中断的 TACO 索引保留备份，已完整的临时索引免下载。"""
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            tmp = cache / "index.part"
            tmp.write_bytes(b"{")
            good = cache / "fixture"
            good.write_bytes(b"{}")
            with patch("boost_sources.SHA", digest(good)):
                with patch(
                    "boost_sources.fetch",
                    side_effect=lambda _, p: p.write_bytes(good.read_bytes()),
                ) as get:
                    self.assertEqual(taco_index(cache), {})
                    self.assertEqual(
                        next(cache.glob("index.interrupted-*")).read_bytes(), b"{"
                    )
                    (cache / "index.json").rename(tmp)
                    self.assertEqual(taco_index(cache), {})
                    get.assert_called_once()

    def test_resume_teacher(self):
        """验证断点续传及错误摘要不会发布。"""
        from teacher_files import fetch_file

        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "config.json"
            tmp = f.with_name("config.json.part")
            tmp.write_bytes(b"{}")
            sha = digest(tmp)
            tmp.write_bytes(b"{")
            with patch("teacher_files.requests.get") as get:
                r = get.return_value.__enter__.return_value
                r.status_code = 206
                r.headers = {"Content-Range": "bytes 1-1/2"}
                r.iter_content.return_value = [b"}"]
                fetch_file(f, "https://example.org/test", 2, sha)
                self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=1-")
                self.assertEqual(f.read_bytes(), b"{}")
                tmp.write_bytes(b"xx")
                f.rename(f.with_suffix(".saved"))
                with self.assertRaises(ValueError):
                    fetch_file(f, "https://example.org/test", 2, sha)
                self.assertFalse(f.exists())

    def test_no_pseudo(self):
        """有残缺自动框目录也能显式跳过分类图片。"""
        from detection_data import baseline

        with tempfile.TemporaryDirectory() as folder:
            w = Path(folder)
            (w / "pseudo").mkdir()
            parts = {"train": [{"task": "classification"}]}
            self.assertEqual(list(baseline(w, parts, w, {}, {}, {}, True)), [])
