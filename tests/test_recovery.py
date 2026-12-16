"""模拟多传、缺块及归档篡改，不依赖真实数据集。"""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recover_archive import BLOCK, fingerprint, recover


class Recovery(unittest.TestCase):
    """仅允许恢复出已知的精确内容。"""

    def test_extra_and_corrupt(self):
        """前后冗余和中间重复可恢复，损坏、截断或伪造索引不得放行。"""
        chunks = [b"PK\x03\x04" + b"a" * (BLOCK - 4), b"b" * BLOCK, b"xyz"]
        original = b"".join(chunks)
        expected = hashlib.sha256(original).hexdigest()
        keys = list(map(fingerprint, chunks))
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            source = folder / "upload.zip"
            for data in (
                b"abc" + original,
                original + b"def",
                chunks[0] * 2 + chunks[1] + chunks[2],
            ):
                source.write_bytes(data)
                out = recover(
                    source, folder, "fixed.zip", expected, len(original), keys
                )
                self.assertEqual(out.read_bytes(), original)
                self.assertEqual(source.read_bytes(), data)
            for data in (original[:-1], original[:-1] + b"q", original[:-1] + b"qqqq"):
                source.write_bytes(data)
                self.assertIsNone(
                    recover(source, folder, "fixed.zip", expected, len(original), keys)
                )
                self.assertEqual(source.read_bytes(), data)
            source.write_bytes(original + b"!")
            self.assertIsNone(
                recover(source, folder, "fixed.zip", "0" * 64, len(original), keys)
            )
