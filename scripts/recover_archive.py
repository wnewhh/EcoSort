"""从上传时多写或重复的字节中恢复固定版本。绝不就地修改上传文件。"""

import hashlib
import logging
import tempfile
from pathlib import Path

from common import ROOT, digest

BLOCK = 1024 * 1024


def fingerprint(data):
    """分块短摘要仅供定位，最终认证仍使用整个归档的 SHA-256。"""
    return hashlib.sha256(data).hexdigest()[:16]


def locate(path, size, expected, blocks):
    """优先检查完整前缀或后缀，再按原顺序跳过多出的整 MiB 数据块。"""
    length = path.stat().st_size
    if length <= size:
        return []
    with path.open("rb") as f:
        for start in (length - size, 0):
            f.seek(start)
            if f.read(4) != b"PK\x03\x04":
                continue
            f.seek(start)
            h = hashlib.sha256()
            left = size
            while left:
                block = f.read(min(left, BLOCK))
                if not block:
                    return []
                h.update(block)
                left -= len(block)
            if h.hexdigest() == expected:
                return [(start, size)]
        if not blocks:
            return []
        offsets = []
        f.seek(0)
        for i, key in enumerate(blocks):
            count = min(BLOCK, size - i * BLOCK)
            while f.tell() + size - i * BLOCK <= length:
                pos = f.tell()
                chunk = f.read(count)
                if len(chunk) != count:
                    return []
                if fingerprint(chunk) == key:
                    offsets.append((pos, count))
                    break
                f.seek(pos + BLOCK)
            else:
                return []
        return offsets


def recover(path, folder, filename, expected, size, blocks=()):
    """只在新建目录中写入副本，失败不改变原图或已有下载包。"""
    offsets = locate(path, size, expected, blocks)
    if not offsets:
        return None
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        candidate = Path(temp) / "candidate"
        with path.open("rb") as src, candidate.open("xb") as dest:
            for start, count in offsets:
                src.seek(start)
                while count:
                    buf = src.read(min(count, BLOCK))
                    if not buf:
                        return None
                    dest.write(buf)
                    count -= len(buf)
        if digest(candidate) != expected:
            return None
        out = Path(tempfile.mkdtemp(prefix="verified-", dir=folder)) / filename
        candidate.rename(out)
        logging.info("已另存 SHA-256 完全一致的恢复副本 %s，原文件未修改", out)
        return out


def restore_upload(path, folder, filename, cfg, actual):
    """只处理已固定版本的上传包，绝不通过更改配置接受损坏文件。"""
    size = cfg.get("archive_bytes")
    expected = cfg["sha256"]
    length = path.stat().st_size
    logging.warning(
        "实测 %d 字节，预期 %s 字节。实际 SHA-256 %s，预期 %s",
        length,
        size,
        actual,
        expected,
    )
    if size and length > size:
        index = cfg.get("block_index")
        blocks = (ROOT / "configs" / index).read_text().splitlines() if index else []
        result = recover(path, folder, filename, expected, size, blocks)
        if result:
            return result
    raise SystemExit(
        "未能还原已核验的原包。请确认上传已完成，检查电脑端 SHA-256，必要时使用新文件名完整上传。不要修改校验值。"
    )
