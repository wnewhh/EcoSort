"""接收离线页面导出的真实审核记录，保留旧表，不生成物品 ID。"""

from collections import Counter
from pathlib import Path
from common import META, CLEAN, ROOT, arguments, digest, read, start, table
from groups import build, entries, MANUAL, REVIEW


def merge_labels(rows, version, decisions, existing):
    """严格校验清单版本和选项，排除或未选择项不生成监督标签。"""
    allowed = set(read(ROOT / "configs/shanghai.yaml")["categories"])
    valid = {r["sha256"] for r in rows if r["task"] == "classification"}
    answers = decisions["answers"]
    if decisions["version"] != version or not isinstance(answers, dict):
        raise ValueError("标注文件与图片版本不一致")
    result = dict(existing)
    for h, c in answers.items():
        if h not in valid or c not in allowed | {"排除"}:
            raise ValueError("非法图片或类别 " + h)
        if c == "排除":
            result.pop(h, None)
        else:
            result[h] = c
    return result


def replace(path, cols, rows):
    """保存旧表副本后原子更新，重复导入同样内容不额外备份。"""
    import shutil

    tmp = path.with_suffix(".incoming")
    table(tmp, cols, rows)
    if path.exists():
        if digest(path) == digest(tmp):
            tmp.unlink()
            return
        backup = path.with_suffix("." + digest(path)[:16] + ".bak")
        if not backup.exists():
            shutil.copyfile(path, backup)
    tmp.replace(path)


def receive(inbox):
    """合并已审配对，检查列、方向和路径，拒绝历史判断冲突。"""
    manifest = CLEAN / "manifest.json"
    data = read(manifest)
    version = digest(manifest)
    summary = read(META / "cleaning_summary.json")
    pairs = META / "near_pairs.json"
    if (
        version != summary["manifest_sha256"]
        or digest(pairs) != summary["pairs_sha256"]
    ):
        raise ValueError("清洗文件已变化")
    f = inbox / "four_decisions.json"
    if f.is_file() and (META / "auto_four.json").exists():
        raise ValueError("自动映射已启用，请只导入分组 reviews.csv")
    r = inbox / "reviews.csv"
    if not f.is_file() and not r.is_file():
        raise ValueError("请将审核导出结果放入 " + str(inbox))
    confirmed = META / "confirmed.csv"
    if f.is_file():
        choices = merge_labels(
            data, version, read(f), entries(confirmed, ["sha256", "category"])
        )
    cols = ["a", "b", "decision"]
    if r.is_file():
        previous = {(a, b): v for a, b, v in entries(REVIEW, cols)}
        new = list(entries(r, cols))
        if len(new) != len({(a, b) for a, b, _ in new}):
            raise ValueError("导出表含重复行")
        for a, b, v in new:
            if previous.get((a, b), v) != v:
                raise ValueError("新旧配对判断冲突，请人工核查")
            previous[a, b] = v
        merged = [(a, b, v) for (a, b), v in previous.items()]
        _, pending = build(
            data, read(pairs), entries(MANUAL, ["path", "group_id"]), merged
        )
        replace(REVIEW, cols, [dict(zip(cols, x)) for x in merged])
        print("尚待复核", pending, "对")
    if f.is_file():
        replace(
            confirmed,
            ["sha256", "category"],
            [dict(sha256=h, category=c) for h, c in sorted(choices.items())],
        )
        print("四类已确认", Counter(choices.values()))


if __name__ == "__main__":
    start(arguments(__doc__))
    receive(Path("inbox"))
