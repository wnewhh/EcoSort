"""获取指定来源，保留归档与 SHA-256，原始目录只创建一次。"""

import getpass
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests
from common import META, ROOT, arguments, digest, logging, read, save, start


def extract(archive, target):
    """在空的临时目录逐项校验并解压，阻止目录穿越和重复文件覆盖。"""
    if target.exists() and any(target.iterdir()):
        raise ValueError("拒绝覆盖已有原图")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as base, zipfile.ZipFile(
        archive
    ) as z:
        tree = Path(base) / "files"
        tree.mkdir()
        files = []
        for item in z.infolist():
            rel = Path(item.filename)
            if rel.is_absolute() or ".." in rel.parts or "\\" in item.filename:
                raise ValueError("归档路径非法")
            if item.is_dir():
                continue
            dest = tree / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
            files.append(item.filename)
        if not files:
            raise ValueError("归档为空")
        tree.rename(target)
        return files


def fetch(url, path):
    """流式下载，错误信息不输出签名地址。"""
    if urlsplit(url).scheme != "https":
        raise ValueError("仅接受 HTTPS")
    with requests.get(url, stream=True, timeout=(20, 180)) as r:
        r.raise_for_status()
        with path.open("xb") as f:
            for part in r.iter_content(1048576):
                f.write(part)


def roboflow_link(cfg, prompt=False):
    """请求 YOLO 导出，等待服务器完成准备，链接仅驻留内存。"""
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key and prompt and sys.stdin.isatty():
        key = getpass.getpass("Roboflow Private API Key（输入不回显）: ").strip()
    if not key:
        raise SystemExit("需在本机隐藏输入 ROBOFLOW_API_KEY")
    url = "https://api.roboflow.com/{workspace}/{project}/{version}/{format}".format(
        **cfg
    )
    for _ in range(30):
        with requests.get(url, params={"api_key": key}, timeout=45) as r:
            r.raise_for_status()
            link = r.json().get("export", {}).get("link")
        if link:
            return link
        time.sleep(10)
    raise SystemExit("Roboflow 导出超时，请稍后重试")


def download(name, cfg, local=None):
    """同源归档可离线重放。Kaggle 和 UCI 校验固定快照，Roboflow 现场登记。"""
    target = Path("raw") / name
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"{target} 非空，未覆盖。已有数据可直接运行清洗。")
    folder = Path("archives")
    folder.mkdir(exist_ok=True)
    if local:
        archive = local
    else:
        work = Path(tempfile.mkdtemp(dir=folder))
        archive = work / (name + ".zip")
        if name == "kaggle":
            # 认证只交给官方 CLI，禁用可能含签名 URL 的原始日志。
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/kaggle_cli.py"),
                    "datasets",
                    "download",
                    "-d",
                    cfg["slug"],
                    "-p",
                    str(work),
                    "-q",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if result.returncode:
                message = result.stdout.lower()
                reason = next(
                    (
                        v
                        for k, v in [
                            (b"401", "认证失败"),
                            (b"403", "无访问权限"),
                            (b"kaggle.json", "需要 Kaggle 凭据"),
                            (b"connection", "连接失败"),
                            (b"timeout", "超时"),
                        ]
                        if k in message
                    ),
                    "请检查网络、授权与 CLI",
                )
                raise SystemExit("Kaggle 下载失败，" + reason)
            archive = work / (cfg["slug"].split("/")[-1] + ".zip")
        else:
            fetch(cfg["url"] if name == "realwaste" else roboflow_link(cfg, prompt=True), archive)
    actual = digest(archive)
    if cfg.get("sha256", actual) != actual:
        raise ValueError("归档与固定版本不一致，请核验来源后再更新配置")
    files = extract(archive, target)
    save(
        META / (name + "_source.json"),
        dict(
            source=name,
            reference=cfg,
            sha256=actual,
            files=files,
            method="local_archive" if local else "download",
            registered_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    logging.info("%s 非目录文件 %s SHA-256 %s", name, len(files), actual)


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("source", choices=["kaggle", "realwaste", "roboflow"])
    p.add_argument("--archive", type=lambda x: Path(x).resolve())
    a = start(p)
    try:
        download(a.source, read(ROOT / "configs/datasets.yaml")[a.source], a.archive)
    except requests.RequestException as exc:
        code = getattr(exc.response, "status_code", None)
        raise SystemExit(
            f"下载失败 {type(exc).__name__} HTTP {code}，检查网络、权限与版本"
        ) from None
