"""全部使用内存及临时目录，既不读取 Kaggle 图片，也不改动真实划分。"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from clean_dataset import deduplicate, examine
from common import CONFIG, read, suggest
from duplicate_check import candidates
from groups import build
from split_dataset import allocate
from validate_splits import check


def sample(i):
    """构造测试专用清单项。"""
    return dict(
        path=str(i),
        label="Paper" if i % 2 else "Metal",
        sha256=str(i),
        phash=f"{i:016x}",
    )


class Pipeline(unittest.TestCase):
    """验证分类条件、文件损坏、重复和组隔离。"""

    def test_rules(self):
        """上海类别映射需要满足前置条件。"""
        cfg = read(CONFIG)
        rules = {
            r["original_class"]: r for r in cfg["rules"] if r["source"] == "kaggle"
        }
        self.assertEqual(len(rules), 12)
        for label in ("Clothes", "Shoes"):
            self.assertEqual(suggest(rules[label], cfg, True), "可回收物")
        for label in ("Batteries", "Trash", "Plastic"):
            self.assertEqual(suggest(rules[label], cfg), cfg["fallback"])
        self.assertEqual(suggest(rules["Batteries"], cfg, True), cfg["fallback"])
        self.assertEqual(suggest(rules["Trash"], cfg, True), "干垃圾")

    def test_file(self):
        """损坏图片剔除且原图字节不变，后缀异常允许保留。"""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "wrong.jpg"
            path.write_bytes(b"broken")
            item = dict(path=str(path), label="Metal")
            self.assertEqual(examine(item)["reason"], "decode_failed")
            self.assertEqual(path.read_bytes(), b"broken")
            Image.new("RGB", (40, 80)).save(path, format="PNG")
            self.assertIn("extension_mismatch", examine(item)["flags"])
            self.assertEqual(examine(dict(item, label=None))["reason"], "unknown_label")

    def test_exact(self):
        """检查同类去重与跨类冲突。"""
        r = sample(1)
        keep, bad, n = deduplicate([r, dict(r, path="copy")])
        self.assertEqual((len(keep), len(bad), n), (1, 1, 1))
        keep, bad, n = deduplicate([r, dict(r, label="Metal")])
        self.assertFalse(keep)
        self.assertEqual(len(bad), 2)

    def test_near(self):
        """近似链传递、人工分组及人工拆分。"""
        rows = [sample(i) for i in (0, 1, 3, 15)]
        pairs = list(candidates(rows, 1))
        groups, pending = build(rows, pairs, [("3", "batch"), ("15", "batch")], [])
        self.assertEqual((len(groups), pending), (1, 2))
        groups, pending = build(rows, pairs, [], [("0", "1", "different")])
        self.assertEqual((len(groups), pending), (3, 1))
        with self.assertRaises(ValueError):
            build(rows, pairs, [("missing", "a")], [])

    def test_split(self):
        """验证可复现性，模拟篡改和泄漏。"""
        groups, _ = build(
            [sample(i) for i in range(100)], [], [("1", "a"), ("2", "a")], []
        )
        parts = allocate(groups, [0.6, 0.2, 0.2], 42)
        self.assertEqual(parts, allocate(groups, [0.6, 0.2, 0.2], 42))
        self.assertEqual([len(x) for x in parts.values()], [60, 20, 20])
        check(parts, groups)
        parts["test"].append(parts["train"][0])
        with self.assertRaises(ValueError):
            check(parts, groups)

    def test_pipeline(self):
        """临时数据端到端测试目录标签、空目录、丢弃副本、封存保护。"""
        with tempfile.TemporaryDirectory() as d:

            def run(script, *args, ok=True):
                """调用独立命令入口并检查退出码。"""
                res = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / script),
                        "--root",
                        d,
                        *args,
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode == 0, ok, res.stderr)

            raw = Path(d) / "raw/kaggle"
            raw.mkdir(parents=True)
            run("inspect_dataset.py", ok=False)
            for c in ("paper", "battery", "unmapped"):
                (raw / c).mkdir()
            import random

            rng = random.Random(42)
            for i in range(40):
                Image.frombytes(
                    "L", (64, 64), rng.getrandbits(4096 * 8).to_bytes(4096, "little")
                ).save(raw / ("paper" if i % 2 else "battery") / f"fake{i}.png")
            (raw / "paper/copy.png").write_bytes((raw / "paper/fake1.png").read_bytes())
            run("clean_dataset.py")
            self.assertEqual(len(read(Path(d) / "cleaned/manifest.json")), 40)
            self.assertTrue(read(Path(d) / "metadata/inspection.json")["unknown_dirs"])
            run("split_dataset.py")
            run("validate_splits.py")
            run("validate_splits.py", "--seal", ok=False)
            from common import table

            table(
                Path(d) / "metadata/groups.csv",
                ["path", "group_id"],
                [
                    dict(path=r["path"], group_id=str(i // 2))
                    for i, r in enumerate(read(Path(d) / "cleaned/manifest.json"))
                ],
            )
            run("split_dataset.py")
            run("validate_splits.py", "--seal")
            run("validate_splits.py")
            run("split_dataset.py", ok=False)
            (raw / "paper/fake1.png").write_bytes(b"bad")
            run("validate_splits.py", ok=False)


if __name__ == "__main__":
    unittest.main()
