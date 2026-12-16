"""来源标签派生测试，不接触用户数据。"""

import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import ROOT, read, digest
from experiment import select, splits
from auto_four import mapped
from labels_four import supplement


class AutoFour(unittest.TestCase):
    """校验映射类型、旧划分不变和自动模式的封存保护。"""

    def test_unknown(self):
        """含混标签和检测框不参与整图四分类。"""
        row = dict(
            task="classification",
            original_labels=["Plastic"],
            conditional_categories=["可回收物"],
        )
        self.assertEqual(mapped(row, ["可回收物"]), "可回收物")
        for update in [
            dict(task="detection"),
            dict(original_labels=["A", "B"]),
            dict(conditional_categories=["信息不足"]),
        ]:
            self.assertIsNone(mapped(dict(row, **update), ["可回收物"]))

    def test_auto(self):
        """在临时版本中从条件映射读取四类，验证冻结及篡改保护。"""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            supplement(root)
            cfg = root / "metadata/extended.json"
            rng = random.Random(42)
            for label in [
                "kaggle/plastic",
                "kaggle/trash",
                "kaggle/biological",
                "supplement/pills",
                "kaggle/battery",
            ]:
                folder = root / "raw" / label
                folder.mkdir(parents=True)
                for i in range(10):
                    Image.frombytes(
                        "RGB", (40, 40), rng.getrandbits(38400).to_bytes(4800, "little")
                    ).save(folder / (str(i) + ".jpg"))

            def run(script, *args):
                """执行真实命令行入口。"""
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / script),
                        "--root",
                        d,
                        "--config",
                        str(cfg),
                        *args,
                    ],
                    check=True,
                    capture_output=True,
                )

            for f in ["clean_dataset.py", "split_dataset.py", "validate_splits.py"]:
                run(f)
            before = {p: digest(p) for p in (root / "splits").glob("*.json")}
            run("auto_four.py")
            run("auto_four.py")
            self.assertEqual(before, {p: digest(p) for p in before})
            self.assertFalse((root / "metadata/confirmed.csv").exists())
            auto = root / "metadata/auto_four.json"
            self.assertEqual(read(auto)["excluded"], {"kaggle/Batteries": 10})
            self.assertEqual(sorted(read(auto)["counts"].values()), [10] * 4)
            with self.assertRaises(ValueError):
                splits(root)
            run("validate_splits.py", "--freeze-reviewed")
            run("validate_splits.py")
            parts = splits(root)
            names, data = select(root, parts, "four")
            self.assertEqual(set(i for _, i in data["train"]), set(range(4)))
            self.assertNotIn(
                "Batteries", [r["original_labels"][0] for r, _ in data["val"]]
            )
            auto.write_text("{}")
            with self.assertRaises(ValueError):
                select(root, parts, "four")
