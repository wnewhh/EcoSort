"""统一验收入口。默认仅显示帮助，单元测试不触发模型评估。"""
import argparse
import importlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "gpu": "gpu", "records": "records", "brightness": "brightness",
    "gallery": "yolo_gallery", "guarded": "check_guarded",
    **dict.fromkeys(("lock", "fixed", "template", "check", "external"), "evaluate"),
}


def main():
    """先选择动作，再加载该动作的依赖，保持调用者工作目录不变。"""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="unit 单元测试，records 离线核验，gpu 设备检查，lock 锁定方案，"
        "fixed 固定集，template/check/external 独立集，gallery 检测，"
        "guarded 本地复核，brightness 亮度对照。各动作可追加 --help。")
    parser.add_argument("action", choices=["unit", *TASKS])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "unit":
        return subprocess.call([sys.executable, "-m", "unittest", "discover",
                                "-s", "tests", "-v", *args.args], cwd=ROOT)
    if args.action == "gpu" and args.args:
        parser.error("gpu 直接运行，无需参数")
    sys.path.insert(0, str(ROOT / "scripts"))
    name = TASKS[args.action]
    sys.argv[1:] = ([args.action] if name == "evaluate" else []) + args.args
    return importlib.import_module("assessment." + name).main()


if __name__ == "__main__":
    sys.exit(main())
