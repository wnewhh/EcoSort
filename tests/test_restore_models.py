"""项目权重还原与保护测试，不依赖模型或显卡。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from restore_models import checksum, restore


class ModelRestore(unittest.TestCase):
    def test_join(self):
        """分片按编号合并，重复启动不改已有文件。"""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "best.pth"
            (root / "reference").write_bytes(b"abc")
            spec = {"parts": 2, "sha256": checksum(root / "reference")}
            (root / "best.pth.part00").write_bytes(b"ab")
            (root / "best.pth.part01").write_bytes(b"c")
            restore(root, target.name, spec)
            restore(root, target.name, spec)
            self.assertEqual(target.read_bytes(), b"abc")

    def test_preserve(self):
        """损坏分片不发布，用户已有文件不覆盖。"""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "best.pth"
            spec = {"parts": 1, "sha256": "0" * 64}
            (root / "best.pth.part00").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                restore(root, target.name, spec)
            self.assertFalse(target.exists())
            target.write_bytes(b"local")
            with self.assertRaises(ValueError):
                restore(root, target.name, spec)
            self.assertEqual(target.read_bytes(), b"local")
