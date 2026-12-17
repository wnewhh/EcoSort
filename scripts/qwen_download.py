"""下载并核对 ModelScope 上的 Qwen2.5-VL-7B-Instruct 官方文件。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

FILES = json.loads((Path(__file__).resolve().parents[1]/"configs/qwen_files.json").read_text())
URL = "https://modelscope.cn/models/Qwen/Qwen2.5-VL-7B-Instruct/resolve/master/"


def valid(path, size, digest):
    """分块核对长度和 SHA-256，不把整个权重读入内存。"""
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8388608), b""):
            h.update(block)
    return h.hexdigest() == digest


def fetch(root, metadata=False):
    """支持中断续传，校验通过后才正式命名。"""
    root.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        if metadata and name.endswith(".safetensors"):
            continue
        path = root / name
        part = root / (name + ".part")
        print("核对", name, flush=True)
        if valid(path, size, digest):
            continue
        if path.exists():
            raise ValueError("已有文件不匹配，请先移走再重试 " + str(path))
        done = part.stat().st_size if part.exists() else 0
        if shutil.disk_usage(root).free < size - done:
            raise OSError("磁盘剩余空间不足")
        if done < size:
            subprocess.run(["curl", "-fL", "--connect-timeout", "20", "--speed-limit", "1024",
                            "--speed-time", "120", "--retry", "4", "-C", "-", "-o",
                            str(part), URL + name], check=True)
        if not valid(part, size, digest):
            raise ValueError("下载内容校验失败，已保留，请移走后重试 " + str(part))
        part.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--metadata", action="store_true")
    args = parser.parse_args()
    fetch(args.folder, args.metadata)
