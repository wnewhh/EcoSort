"""增强数据入口的离线回归测试。"""

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from boost_sources import rf_source, taco_image
from common import read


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
        with tempfile.TemporaryDirectory() as d, patch("boost_sources.requests.get") as mock:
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
