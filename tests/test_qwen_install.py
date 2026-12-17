"""模拟中断的 Conda 创建过程，离线检查恢复流程。"""
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/qwen.sh'


class QwenInstall(unittest.TestCase):
    def setUp(self):
        """模拟隔离的 AutoDL 数据目录。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, ECOSORT_QWEN=tmp.name, PATH=tmp.name)
        for name in ('bash','mkdir','dirname','flock','mv','mktemp'):
            (self.root/name).symlink_to('/usr/bin/'+name)
        self.script('conda', """
set -eu
[[ "$CONDA_PKGS_DIRS" == "$ECOSORT_QWEN/conda-pkgs" && "$*" == *--copy* ]] || exit 4
mkdir -p "$ECOSORT_QWEN/venv/bin"
if [[ -n "${STALE:-}" ]]; then echo 'Stale file handle'; exit 1; fi
printf '#!/bin/bash\\nexit 0\\n' >"$ECOSORT_QWEN/venv/bin/python"
/usr/bin/chmod +x "$ECOSORT_QWEN/venv/bin/python"
""")

    def script(self, name, body):
        """创建本地模拟程序。"""
        file = self.root/name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('#!/bin/bash\n'+body)
        file.chmod(0o700)

    def prepare(self):
        """只检查 Python 环境，不安装 GPU 依赖。"""
        return subprocess.run(['/bin/bash',str(SCRIPT),'env'], env=self.env,
                              capture_output=True, text=True)

    def test_repair(self):
        """保留损坏环境与模型；再次运行复用新环境。"""
        self.script('venv/bin/python','exit 1')
        (self.root/'model').mkdir()
        part = self.root/'model/weights.part'
        part.write_bytes(b'partial')
        run = self.prepare()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('复用', self.prepare().stdout)
        self.assertEqual(len(list(self.root.glob('incomplete.*/venv/bin/python'))),1)
        self.assertEqual(part.read_bytes(),b'partial')

    def test_stale(self):
        """模拟缓存句柄失效后回退到 uv。"""
        self.env['STALE']='1'
        self.script('tools/bin/uv', """
mkdir -p "$ECOSORT_QWEN/venv/bin"
printf '#!/bin/bash\\nexit 0\\n' >"$ECOSORT_QWEN/venv/bin/python"
/usr/bin/chmod +x "$ECOSORT_QWEN/venv/bin/python"
""")
        run = self.prepare()
        self.assertEqual(run.returncode,0,run.stderr)
        self.assertIn('改用独立 uv',run.stdout)

    def test_busy(self):
        """第二个任务不能重建正在使用的环境。"""
        with (self.root/'install.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self.assertNotEqual(self.prepare().returncode,0)
            self.assertFalse((self.root/'venv').exists())
