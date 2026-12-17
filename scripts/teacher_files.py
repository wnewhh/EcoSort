"""以普通 HTTPS GET 获取固定版本的公开模型，避免依赖 Hub HEAD 请求。"""

import argparse
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from auto_boxes import MODELS
from common import ROOT, digest, read


def fetch_file(path, url, size, sha):
    """续传临时文件，只有长度和摘要均匹配才发布。"""
    if path.exists():
        if path.stat().st_size != size or digest(path) != sha:
            raise ValueError("本地模型文件不匹配，保留原件，请更换目录 " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    for attempt in range(3):
        offset = tmp.stat().st_size if tmp.exists() else 0
        try:
            if offset < size:
                headers = {"Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                with requests.get(
                    url, headers=headers, stream=True, timeout=(12, 90)
                ) as resp:
                    resp.raise_for_status()
                    if resp.status_code == 206:
                        if not resp.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        ):
                            raise ValueError("续传起点不符")
                    elif resp.status_code == 200:
                        offset = 0
                    else:
                        raise ValueError("未知响应")
                    with tmp.open("ab" if offset else "wb") as f:
                        mark = offset
                        for block in resp.iter_content(1048576):
                            if f.tell() + len(block) > size:
                                raise ValueError("下载超过预期大小")
                            f.write(block)
                            if f.tell() - mark >= 32 * 1048576:
                                mark = f.tell()
                                print(
                                    path.name,
                                    mark // 1048576,
                                    "/",
                                    size // 1048576,
                                    "MiB",
                                    flush=True,
                                )
            if tmp.stat().st_size >= size:
                if tmp.stat().st_size == size and digest(tmp) == sha:
                    tmp.rename(path)
                    return
                tmp.rename(tmp.with_suffix(".invalid-" + str(time.time_ns())))
                raise ValueError("模型摘要不符，已隔离下载文件")
        except requests.RequestException as exc:
            print(path.name, type(exc).__name__, "第", attempt + 1, "次连接失败")
            if attempt < 2:
                time.sleep(2)
    raise SystemExit("下载未完成，已保留进度。请检查网络或更换 HF_ENDPOINT 后重试。")


def prepare(folder, endpoint):
    """只下载项目允许的文件，不读取或发送 Hugging Face 令牌。"""
    u = urlsplit(endpoint)
    if u.scheme != "https" or not u.hostname or u.username or u.query or u.fragment:
        raise ValueError("请使用 HTTPS 模型站点根地址")
    files = read(ROOT / "configs/teacher_files.json")
    for name, (size, sha) in files.items():
        repo, filename = name.rsplit("/", 1)
        url = f"{endpoint.rstrip('/')}/{repo}/resolve/{MODELS[repo]}/{filename}"
        print("检查模型文件", name, flush=True)
        fetch_file(folder / name, url, size, sha)
    print("模型校验完成", len(files), "个文件", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(
        parser.parse_args().folder,
        os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
    )
