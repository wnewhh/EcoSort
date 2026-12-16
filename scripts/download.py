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
            if len(files) % 3000 == 0:
                logging.info("已解压 %d 个文件", len(files))
        if not files:
            raise ValueError("归档为空")
        tree.rename(target)
        return files


def run_kaggle(command, archive, interval=5, idle_limit=180):
    """仅显示落盘字节，不打印可能包含凭据的 CLI 输出。"""
    started = changed = time.monotonic()
    size = 0
    logging.info("Kaggle 开始连接，保存到 %s，每 %d 秒检查进度", archive, interval)
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as proc:
        try:
            while True:
                try:
                    output, _ = proc.communicate(timeout=interval)
                    return subprocess.CompletedProcess(command, proc.returncode, output)
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    current = archive.stat().st_size if archive.exists() else 0
                    if current != size:
                        changed, size = now, current
                    logging.info(
                        "Kaggle 已写入 %.2f MiB，已用 %.0f 秒，%.0f 秒未增长",
                        size / 1048576,
                        now - started,
                        now - changed,
                    )
                    if now - changed >= idle_limit:
                        raise SystemExit(
                            f"Kaggle 连续 {idle_limit} 秒无新增数据，停止本次下载。请检查网络、代理及磁盘空间。"
                        )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()


def cached(folder, filename, expected):
    """仅复用摘要完全匹配的下载包，残缺文件原样保留。"""
    if expected:
        for path in sorted(folder.glob("*/" + filename)):
            if path.is_file() and not path.is_symlink() and digest(path) == expected:
                logging.info("复用已校验的完整归档 %s", path)
                return path
    return None


def fetch(url, path):
    """流式下载，错误信息不输出签名地址。"""
    if urlsplit(url).scheme != "https":
        raise ValueError("仅接受 HTTPS")
    logging.info("正在连接数据源，保存到 %s", path)
    with requests.get(url, stream=True, timeout=(20, 180)) as r:
        r.raise_for_status()
        with path.open("xb") as f:
            last = time.monotonic()
            for part in r.iter_content(1048576):
                f.write(part)
                if time.monotonic() - last >= 5:
                    logging.info("%s 已写入 %.2f MiB", path.name, f.tell() / 1048576)
                    last = time.monotonic()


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
    for attempt in range(30):
        logging.info("等待 Roboflow 生成导出链接，第 %d 次查询", attempt + 1)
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
    filename = (
        cfg["slug"].split("/")[-1] + ".zip" if name == "kaggle" else name + ".zip"
    )
    if not local:
        local = cached(folder, filename, cfg.get("sha256"))
    if local:
        archive = local
    else:
        work = Path(tempfile.mkdtemp(dir=folder))
        archive = work / filename
        if name == "kaggle":
            # 认证只交给官方 CLI，禁用可能含签名 URL 的原始日志。
            result = run_kaggle(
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
                archive,
            )
            if result.returncode:
                message = result.stdout.lower()
                reason = next(
                    (
                        v
                        for k, v in [
                            (b"nameresolutionerror", "域名解析失败，请检查 DNS 或代理"),
                            (b"certificate_verify_failed", "HTTPS 证书校验失败"),
                            (b"no space left", "磁盘空间不足"),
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

        else:
            fetch(
                cfg["url"] if name == "realwaste" else roboflow_link(cfg, prompt=True),
                archive,
            )
    logging.info(
        "%s 归档 %.2f MiB，正在校验 SHA-256", name, archive.stat().st_size / 1048576
    )
    actual = digest(archive)
    if cfg.get("sha256", actual) != actual:
        from recover_archive import restore_upload

        original_sha256 = actual
        archive = cached(folder, filename, cfg["sha256"]) or restore_upload(
            archive, folder, filename, cfg, actual
        )
        actual = digest(archive)
        if actual != cfg["sha256"]:
            raise SystemExit("归档发生变化，停止解压")
    else:
        original_sha256 = actual
    logging.info("正在解压到 %s", target)
    files = extract(archive, target)
    save(
        META / (name + "_source.json"),
        dict(
            source=name,
            reference=cfg,
            sha256=actual,
            input_sha256=original_sha256,
            archive_path=str(archive),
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
