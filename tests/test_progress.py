"""无需网络，验证进度、停滞保护与完整归档复用。"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from download import run_kaggle, cached
from common import digest


class DownloadProgress(unittest.TestCase):
    """只使用测试进程和临时目录。"""

    def test_idle(self):
        """无新增字节时终止子进程。"""
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(SystemExit, "无新增数据"):
                run_kaggle(
                    [sys.executable, "-c", "import time;time.sleep(10)"],
                    Path(d) / "a.zip",
                    0.05,
                    0.12,
                )

    def test_progress(self):
        """验证落盘进度，确保日志不包含子进程原始输出。"""
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "a.zip"
            cmd = [
                sys.executable,
                "-c",
                "import sys,time;print('private-output');open(sys.argv[1],'wb').write(b'a');time.sleep(.3)",
                str(dest),
            ]
            with self.assertLogs(level="INFO") as logs:
                result = run_kaggle(cmd, dest, 0.05, 4)
            self.assertEqual(result.returncode, 0)
            self.assertIn("已写入", str(logs.output))
            self.assertNotIn("private-output", str(logs.output))

    def test_verified_cache(self):
        """拒绝部分归档，不删除不匹配的文件。"""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            archive = folder / "old" / "a.zip"
            archive.parent.mkdir()
            archive.write_bytes(b"abc")
            expected = digest(archive)
            self.assertEqual(cached(folder, "a.zip", expected), archive)
            archive.write_bytes(b"a")
            self.assertIsNone(cached(folder, "a.zip", expected))
            self.assertTrue(archive.exists())
