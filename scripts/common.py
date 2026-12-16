"""统一命令行、日志、文件读写及分类规则。"""

import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/shanghai.yaml"
META = Path("metadata")
CLEAN = Path("cleaned")
SPLIT = Path("splits")
REPORT = Path("reports")


def arguments(description):
    """允许测试在独立目录运行。"""
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.environ.get("ECOSORT_DATA", read(ROOT / "configs/datasets.yaml")["root"])
        ),
    )
    p.add_argument("--config", type=Path, default=CONFIG)
    return p


def start(p):
    """创建输出目录并将运行过程追加到日志。"""

    args = p.parse_args()
    args.config = args.config.resolve()
    args.root = args.root.resolve()
    if ROOT == args.root or ROOT in args.root.parents:
        raise ValueError("数据目录必须在项目之外")
    args.root.mkdir(parents=True, exist_ok=True)
    os.chdir(args.root)
    if (SPLIT / "seal.json").exists() and p.prog != "validate_splits.py":
        raise ValueError("已封存，请切换到新的 ECOSORT_DATA 目录")
    for d in [META, CLEAN, SPLIT, REPORT, Path("logs")]:
        d.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/pipeline.log", encoding="utf8"),
        ],
    )
    logging.info("%s %s", p.prog, args)
    return args


def read(path):
    """读取 UTF-8 JSON。"""
    if path.suffix in (".yaml", ".yml"):
        return yaml.safe_load(path.read_text(encoding="utf8"))
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    """原子写入，避免中断留下截断清单。"""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def table(path, fields, rows):
    """按固定列导出兼容 Excel 的 CSV。"""
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def digest(path):
    """计算文件内容摘要。"""
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def suggest(rule, cfg, confirmed=False):
    """条件未知时拒绝给出确定投放结论。"""
    if not confirmed and (
        rule["requires_manual_confirmation"] or cfg["unknown_condition_requires_review"]
    ):
        return cfg["fallback"]
    return rule["category"] or cfg["fallback"]
