"""首次启动自动还原大文件并逐个核验仓库权重。仅依赖 Python 标准库。"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "artifacts"


def checksum(path):
    """流式计算文件摘要，避免一次把整个模型放入内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(root, name, spec):
    """核验后原子发布新文件，遇到用户已有的不同权重时保留原件。"""
    path = root / name
    if path.exists():
        if checksum(path) != spec["sha256"]:
            raise ValueError("已有权重与项目版本不同，已保留原件，请核对路径 " + str(path))
        return
    if not spec["parts"]:
        raise FileNotFoundError("缺少权重，请检查 Git 检出是否完整 " + str(path))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        stage = Path(temp.name)
        try:
            for i in range(spec["parts"]):
                part = path.with_name(path.name + ".part%02d" % i)
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, temp)
            temp.flush()
            if checksum(stage) != spec["sha256"]:
                raise ValueError("权重分片不匹配，请检查 Git 检出 " + str(path))
            try:
                os.link(stage, path)
            except FileExistsError:
                if checksum(path) != spec["sha256"]:
                    raise
        finally:
            stage.unlink()


def main():
    """核对三份四分类权重和增强版检测权重。"""
    models = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    for name, spec in models.items():
        restore(ROOT, name, spec)
        print("校验通过", name)


if __name__ == "__main__":
    main()
