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
        self.exercise(False)

    def test_auto_grouped(self):
        """带有未审候选时自动冻结可用，原人工模式仍严格拒绝。"""
        self.exercise(True)

    def test_pair_guard(self):
        """拒绝跨集合候选和试跑图进入测试集合。"""
        from validate_splits import check_candidates

        parts = {
            "train": [dict(path="a", group_id="x", sha256="1")],
            "test": [dict(path="b", group_id="x", sha256="2")],
        }
        with self.assertRaises(ValueError):
            check_candidates(parts, [dict(a="a", b="b")], set())
        with self.assertRaises(ValueError):
            check_candidates(parts, [], {"2"})

    def exercise(self, grouped):
        """构造临时四分类数据，用不同的封存路径检验数据隔离。"""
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

            if grouped:
                original = root / "raw/kaggle/plastic/0.jpg"
                original.with_name("near.jpg").write_bytes(
                    original.read_bytes() + b"extra"
                )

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
            self.assertEqual(
                sorted(read(auto)["counts"].values()),
                ([10, 10, 10, 11] if grouped else [10] * 4),
            )
            with self.assertRaises(ValueError):
                splits(root)
            if grouped:
                with self.assertRaises(subprocess.CalledProcessError):
                    run("validate_splits.py", "--freeze-reviewed")
                run("validate_splits.py", "--freeze-auto")
                report = read(root / "splits/split_report.json")
                self.assertEqual(report["status"], "auto_grouped")
                self.assertEqual(report["pending_pairs"], 1)
                self.assertEqual(report["group_audit"]["cross_split_pairs"], 0)
                self.assertEqual(report["group_audit"]["checked_pairs"], 1)
                self.assertFalse((root / "metadata/reviews.csv").exists())
            else:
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
