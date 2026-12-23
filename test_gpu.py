"""兼容原 GPU 检查命令，导入时不访问设备。"""
if __name__ == "__main__":
    from pathlib import Path
    import subprocess
    import sys

    sys.exit(subprocess.call([sys.executable, str(Path(__file__).parent / "tests/run.py"), "gpu"]))
