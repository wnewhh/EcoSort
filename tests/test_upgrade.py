"""验证新版本的导入、约束、锁定与两阶段训练。"""

import importlib.util
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import ROOT, read, save, table
from split_dataset import allocate
from import_review import merge_labels
from experiment import splits
from prepare_v2 import seen


class Upgrade(unittest.TestCase):
    """全部人工记录只在临时测试数据上构造。"""

    def test_seen_group(self):
        """一张试跑图被使用时整个组不得进入测试。"""
        groups = {str(i): [dict(label="a", sha256=str(i))] for i in range(80)}
        groups["0"].append(dict(label="b", sha256="linked"))
        for seed in range(20):
            parts = allocate(
                groups,
                [0.6, 0.2, 0.2],
                seed,
                {"linked"},
                {str(i): str(i % 4) for i in range(80)},
            )
            self.assertFalse({"0", "linked"} & {r["sha256"] for r in parts["test"]})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs/pilot/a"
            (run / "dataset").mkdir(parents=True)
            save(
                run / "experiment.json",
                dict(samples={"train": [["1", 0]], "val": [["2", 1]]}),
            )
            save(run / "dataset/sources.json", {"3": ["train", "x"]})
            self.assertEqual(seen(root), ["1", "2", "3"])

    def test_confirm(self):
        """无确认的电池不自动赋类，不能跨版本或给检测图整图标注。"""
        rows = [
            dict(sha256=x, task=t)
            for x, t in [("a", "classification"), ("b", "detection")]
        ]
        d = dict(version="v", answers={})
        self.assertEqual(merge_labels(rows, "v", d, []), {})
        for h, c in [("b", "湿垃圾"), ("c", "干垃圾"), ("a", "危险品")]:
            with self.assertRaises(ValueError):
                merge_labels(rows, "v", dict(d, answers={h: c}), [])
        with self.assertRaises(ValueError):
            merge_labels(rows, "other", d, [])
        self.assertEqual(
            merge_labels(rows, "v", dict(d, answers={"a": "排除"}), [("a", "干垃圾")]),
            {},
        )

    def test_freeze(self):
        """严格封存拒绝缺真实 ID，关联组冻结同样拒绝未决边，审核后锁定标签。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(36):
                path = root / "raw/kaggle/paper" / f"{i}.png"
                path.parent.mkdir(exist_ok=True, parents=True)
                Image.new("RGB", (50, 50), (i + 1, i + 1, i + 1)).save(path)

            def run(name, *args, fail=False):
                """子进程避免更改测试工作目录。"""
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / (name + ".py")),
                        "--root",
                        str(root),
                        *args,
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode != 0, fail, result.stderr)

            run("clean_dataset")
            run("split_dataset")
            run("validate_splits", "--freeze-reviewed", fail=True)
            meta = root / "metadata"
            pairs = read(meta / "near_pairs.json")
            self.assertGreater(len(pairs), 0)
            table(
                meta / "reviews.csv",
                ["a", "b", "decision"],
                [dict(a=r["a"], b=r["b"], decision="different") for r in pairs],
            )
            rows = read(root / "cleaned/manifest.json")
            cats = ["可回收物", "有害垃圾", "湿垃圾", "干垃圾"]
            save(meta / "pilot_exclusions.json", [rows[0]["sha256"]])
            table(
                meta / "confirmed.csv",
                ["sha256", "category"],
                [
                    dict(sha256=r["sha256"], category=cats[i % 4])
                    for i, r in enumerate(rows)
                ],
            )
            run("split_dataset")
            run("validate_splits", "--seal", fail=True)
            run("validate_splits", "--freeze-reviewed")
            run("validate_splits")
            self.assertEqual(set(splits(root)), {"train", "val"})
            self.assertNotIn(
                rows[0]["sha256"],
                {r["sha256"] for r in read(root / "splits/test.json")},
            )
            (meta / "confirmed.csv").write_text("")
            with self.assertRaises(ValueError):
                splits(root)
            run("validate_splits", fail=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "仅训练环境")
    def test_schedule(self):
        """冻结时 BN 不更新，微调时恢复主干和学习率。"""
        import torch
        from optim import stage, Average
        from experiment import CFG

        model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2))
        opt = torch.optim.AdamW(
            [dict(params=model[0].parameters()), dict(params=model[1].parameters())]
        )
        avg = Average(model)
        self.assertEqual(stage(model, model[1], opt, 1, 35, CFG), "head")
        self.assertFalse(model[0].training or model[0].weight.requires_grad)
        self.assertEqual(opt.param_groups[0]["lr"], 0)
        self.assertEqual(stage(model, model[1], opt, 3, 35, CFG), "finetune")
        self.assertTrue(model[0].training and model[0].weight.requires_grad)
        avg.update(model, 0.999)
        self.assertFalse(avg.net.training)
