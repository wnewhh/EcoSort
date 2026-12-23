"""先用验证集锁定三模型方案，再显式运行封存测试或独立场景评估。"""

import argparse
import platform
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from PIL import Image, ImageOps
from recognition import (
    ROOT_DATA,
    NAMES,
    Classifier,
    calibration,
    ranking,
    csv_rows,
    fingerprint,
)
from common import read, save, digest, table
from experiment import splits, select, verify, CFG
from train_cls import metrics
from capture import prepare
from clean_dataset import examine
from detection_data import isolate

SINGLE = dict(zip(["recyclable", "hazardous", "wet", "dry"], NAMES))
ODD = ["non_waste", "no_subject", "ambiguous"]


def require(ok, msg):
    """在数据或实验条件不一致时停止。"""
    if not ok:
        raise ValueError(msg)


def lock(root, run):
    """按验证集 Macro-F1 选模，固化阈值与训练样本，不读取 test。"""
    dest = root / "evaluation"
    file = dest / "protocol.json"
    require(not file.exists(), "方案已锁定，禁止根据测试结果重选")
    folder = root / "runs/formal"
    candidates = sorted(folder.glob("four_*"), reverse=True)
    run = (
        run.resolve()
        if run
        else next((p for p in candidates if len(ranking(p)) == 3), None)
    )
    require(run and run.parent == folder, "找不到完成三模型对比的正式实验")
    ranks = ranking(run)
    require(
        len(ranks) == 3 and {r["model"] for r in ranks} == set(CFG["models"]),
        "请等三个模型都训练完成",
    )
    exp = read(run / "experiment.json")
    names, parts = select(root, splits(root), "four")
    report = digest(root / "splits/split_report.json")
    require(
        not exp["options"]["pilot"]
        and exp["options"]["task"] == "four"
        and exp["report"] == report
        and exp["classes"] == names == NAMES,
        "实验与当前划分不一致",
    )
    require(
        exp["samples"]
        == {k: [[r["sha256"], i] for r, i in rows] for k, rows in parts.items()},
        "训练或验证样本不符",
    )
    models = {}
    for rank in ranks:
        name = rank["model"]
        sub = run / name
        val = csv_rows(sub / "val_predictions.csv")
        require(
            [(v["path"], v["truth"]) for v in val]
            == [(r["path"], names[i]) for r, i in parts["val"]],
            "验证集来源不匹配",
        )
        f1 = read(sub / "val_metrics.json")["macro_f1"]
        require(abs(f1 - float(rank["macro_f1"])) < 1e-6, "模型对比表不一致")
        models[name] = dict(
            files=fingerprint(sub), val_macro_f1=f1, calibration=calibration(sub)
        )
    dest.mkdir(exist_ok=True)
    spec = dict(
        run=run.name,
        winner=ranks[0]["model"],
        report=report,
        models=models,
        train_counts=Counter(names[i] for _, i in parts["train"]),
        classes=names,
    )
    save(file, spec)
    print("已锁定", spec["winner"], file)


def scenes(root, base, template=False):
    """检查自采数量、场景信息、哈希独立性，保留手工记录。"""
    path = base / "scenes.csv"
    rows = csv_rows(path)
    bypath = {r["path"]: r for r in rows}
    require(len(bypath) == len(rows), "场景表路径重复")
    samples = []
    for kind, labels in [("single", SINGLE), ("abnormal", ODD)]:
        for name in labels:
            for p in sorted((base / kind / name).glob("*")):
                if p.suffix.lower() not in (".jpeg", ".jpg", ".webp", ".png"):
                    continue
                require(
                    p.resolve().parent == base / kind / name, "不允许引用目录外的图片"
                )
                rel = p.relative_to(base).as_posix()
                if rel not in bypath:
                    rows.append(
                        dict(
                            path=rel, scene_id="", lighting="", background="", notes=""
                        )
                    )
                samples.append((kind, name, rel))
    counts = Counter(n for _, n, _ in samples)
    print("自采统计", dict(counts))
    if template:
        table(path, ["path", "scene_id", "lighting", "background", "notes"], rows)
        print("请填写 scene_id、lighting、background", path)
        return
    require(
        all(counts[n] >= 10 for n in SINGLE) and sum(counts[n] for n in ODD) >= 20,
        "需每类至少 10 张独立单物图，另加至少 20 张异常图",
    )
    records = []
    seen = set()
    for kind, name, rel in samples:
        s = bypath.get(rel, {})
        require(
            all(
                (s.get(k) or "").strip() for k in ["scene_id", "lighting", "background"]
            ),
            "缺少场景信息 " + rel,
        )
        r = examine(dict(path=str(base / rel), label=name, split="val", targets=[]))
        require(
            not r.get("reason") and r["sha256"] not in seen, "图片损坏或重复 " + rel
        )
        seen.add(r["sha256"])
        records.append(
            dict(
                r,
                kind=kind,
                rel=rel,
                truth=SINGLE.get(name, "异常"),
                scene_id=s["scene_id"],
                lighting=s["lighting"],
                background=s["background"],
            )
        )
    manifest = root / "cleaned/manifest.json"
    require(
        digest(manifest) == read(root / "splits/split_report.json")["manifest_sha256"],
        "基线清单变化",
    )
    kept, bad = isolate(read(manifest), records)
    require(not bad, "自采照片与基线重复或近似，请检查 " + str(bad[:3]))
    if len({r["group_id"] for r in kept}) < len(kept):
        print("提示：自采内部有近似图，请核对是否同一实物连续拍摄")
    return kept


def stats(rows):
    """原始四分类与拒识分开统计，不因拒识改变全样本准确率。"""
    n = len(rows)
    accept = [r for r in rows if r["accepted"]]
    ms = [r["ms"] for r in rows]
    result = dict(
        n=n,
        accepted=len(accept),
        rejected=n - len(accept),
        rejection_rate=1 - len(accept) / n,
        mean_ms=float(np.mean(ms)),
        p95_ms=float(np.percentile(ms, 95)),
    )
    if rows[0]["truth"] == "异常":
        return dict(
            result,
            false_accept_rate=len(accept) / n,
            false_accepts=len(accept),
            misidentified_as=Counter(r["prediction"] for r in accept),
        )
    cm = np.zeros((4, 4), dtype=int)
    for r in rows:
        cm[NAMES.index(r["truth"]), NAMES.index(r["prediction"])] += 1
    return dict(
        result,
        **metrics(cm),
        support=cm.sum(1).tolist(),
        accepted_accuracy=sum(r["truth"] == r["prediction"] for r in accept)
        / len(accept)
        if accept
        else None,
    )


def score(model, records, out, protocol):
    """固定顺序逐图推理，保存逐样本结果、分组比较和失败案例。"""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        print("保留已有结果", out)
        return read(out / "summary.json")
    for _ in range(5):
        model.predict(Image.new("RGB", (224, 224)))
    rows = []
    for i, r in enumerate(records):
        path = Path(r["path"])
        require(digest(path) == r["sha256"], "评估图变化")
        with Image.open(path) as im:
            prediction = model.predict(ImageOps.exif_transpose(im).convert("RGB"))
        prob = prediction.pop("probabilities")
        row = dict(
            path=r["rel"],
            sha256=r["sha256"],
            truth=r["truth"],
            subset=r["label"],
            scene_id=r.get("scene_id", ""),
            lighting=r.get("lighting", ""),
            background=r.get("background", ""),
            **prediction,
            **prob,
        )
        row["outcome"] = (
            ("误接收" if row["accepted"] else "正确拒识")
            if row["truth"] == "异常"
            else (
                "误分类"
                if row["truth"] != row["prediction"]
                else "正确"
                if row["accepted"]
                else "正确类别被拒识"
            )
        )
        rows.append(row)
        if (i + 1) % 250 == 0:
            print(model.name, i + 1, "/", len(records), flush=True)
    table(out / "predictions.csv", rows[0].keys(), rows)
    result = stats(rows)
    device = model.device
    result.update(
        model=model.name,
        device=torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or platform.machine(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        method="单图 batch=1，预热 5 次，含预处理、模型前向、softmax 与回传，GPU 同步，不含图像读取和解码",
        classes=NAMES,
        calibration=model.cal,
        protocol=protocol,
    )
    groups = []
    for key in ("lighting", "background", "subset"):
        for val in sorted(set(r[key] for r in rows if r[key])):
            group = [r for r in rows if r[key] == val]
            m = stats(group)
            groups.append(
                dict(
                    field=key,
                    value=val,
                    n=len(group),
                    accuracy=m.get("accuracy"),
                    rejection_rate=m["rejection_rate"],
                    mean_ms=m["mean_ms"],
                )
            )
    table(out / "groups.csv", groups[0].keys(), groups)
    if "confusion" in result:
        per = [
            dict(
                category=c,
                **{k: result[k][i] for k in ("support", "precision", "recall", "f1")},
            )
            for i, c in enumerate(NAMES)
        ]
        table(out / "classes.csv", per[0].keys(), per)
        matrix = [
            dict(truth=c, **dict(zip(NAMES, result["confusion"][i])))
            for i, c in enumerate(NAMES)
        ]
        table(out / "confusion.csv", matrix[0].keys(), matrix)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        cm = np.array(result["confusion"])
        ax.imshow(cm, cmap="Blues")
        labels = ["Recyclable", "Hazardous", "Wet", "Dry"]
        ax.set(
            xticks=range(4),
            yticks=range(4),
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted",
            ylabel="True",
        )
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v > cm.max() / 2 else "#102349",
            )
        fig.savefig(out / "confusion.png", dpi=150)
        plt.close(fig)
    bad = sorted(
        [i for i, r in enumerate(rows) if r["outcome"] not in ("正确", "正确拒识")],
        key=lambda i: -rows[i]["confidence"],
    )
    good = [i for i, r in enumerate(rows) if r["outcome"] in ("正确", "正确拒识")]
    for prefix, indices, filename in [
        ("failure", bad[:10], "failures.json"),
        ("success", good[:5], "successes.json"),
    ]:
        cases = []
        for j, i in enumerate(indices):
            with Image.open(records[i]["path"]) as im:
                thumb = ImageOps.exif_transpose(im).convert("RGB")
                thumb.thumbnail((450, 450))
                thumb.save(out / f"{prefix}_{j}.jpg", quality=88)
            cases.append(dict(file=f"{prefix}_{j}.jpg", **rows[i]))
        save(out / filename, cases)
    result["failure_count"] = len(bad)
    save(out / "summary.json", result)
    print(
        out,
        "样本",
        len(rows),
        "拒识",
        result["rejection_rate"],
        "Accuracy",
        result.get("accuracy"),
        "Macro-F1",
        result.get("macro_f1"),
    )
    return result


def final(root, external, base, device):
    """按锁定协议评估，测试结果不回流到选模和阈值计算。"""
    dest = root / "evaluation"
    protocol = dest / "protocol.json"
    require(protocol.exists(), "先执行 lock")
    spec = read(protocol)
    splits(root)
    require(spec["report"] == digest(root / "splits/split_report.json"), "划分变化")
    if external:
        records = scenes(root, base)
        tasks = {
            k: [r for r in records if r["kind"] == k] for k in ("single", "abnormal")
        }
        marker = dest / "external_inputs.json"
        identity = [
            {k: r[k] for k in ("rel", "sha256", "scene_id", "lighting", "background")}
            for r in records
        ]
        if marker.exists():
            require(identity == read(marker), "已固定自采数据发生变化")
        else:
            save(marker, identity)
    else:
        test = root / "splits/test.json"
        require(
            digest(test) == read(root / "splits/seal.json")["parts"]["test"],
            "测试清单变化",
        )
        _, data = select(root, {"test": read(test)}, "four")
        tasks = {
            "fixed": [
                dict(r, path=str(verify(root, r)), rel=r["path"], truth=NAMES[i])
                for r, i in data["test"]
            ]
        }
    for name, info in spec["models"].items():
        if external and name != spec["winner"]:
            continue
        folder = root / "runs/formal" / spec["run"] / name
        require(fingerprint(folder) == info["files"], "权重或验证结果变化")
        model = Classifier(folder, device)
        require(model.cal == info["calibration"], "阈值变化")
        for task, rows in tasks.items():
            score(model, rows, dest / task / name, digest(protocol))
        del model
    compare(dest, spec)


def compare(dest, spec):
    """生成可引用的对照表和不平衡分析。"""
    rows = []
    for k in ("fixed", "single", "abnormal"):
        for name in spec["models"]:
            file = dest / k / name / "summary.json"
            if not file.exists():
                continue
            r = read(file)
            require(r["protocol"] == digest(dest / "protocol.json"), "评估方案不一致")
            rows.append(
                dict(
                    dataset=k,
                    model=name,
                    **{
                        m: r.get(m)
                        for m in (
                            "n",
                            "accuracy",
                            "macro_f1",
                            "accepted_accuracy",
                            "rejection_rate",
                            "false_accept_rate",
                            "mean_ms",
                            "p95_ms",
                        )
                    },
                )
            )
    table(dest / "comparison.csv", rows[0].keys(), rows)
    counts = spec["train_counts"]
    a, b = max(counts, key=counts.get), min(counts, key=counts.get)
    lines = [
        "# 四分类验收记录",
        "",
        f"验证集选定 {spec['winner']}。训练集中{a}有 {counts[a]} 张，{b}有 {counts[b]} 张，相差 {counts[a] / counts[b]:.2f} 倍。准确率按样本数加权，Macro-F1 为四类等权平均。",
    ]
    if counts[a] == counts[b]:
        lines[-1] = (
            f"验证集选定 {spec['winner']}。四个类别训练样本数相同，每类 {counts[a]} 张。"
        )
    winner = dest / "fixed" / spec["winner"] / "summary.json"
    if winner.exists():
        r = read(winner)
        lines.extend(
            [
                "",
                f"固定集 Accuracy {r['accuracy']:.2%}，Macro-F1 {r['macro_f1']:.2%}。多数类和少数类召回率分别为 {r['recall'][NAMES.index(a)]:.2%}、{r['recall'][NAMES.index(b)]:.2%}。仅凭这一差异不能断定成因，还需考虑来源与背景差异。",
            ]
        )
        if counts[a] == counts[b]:
            lines[-1] = lines[-1].split("多数类")[0]
        for x in rows:
            if x["dataset"] == "single":
                lines.append(
                    f"独立场景 Accuracy {x['accuracy']:.2%}，较固定集变化 {(x['accuracy'] - r['accuracy']) * 100:+.2f} 个百分点。Macro-F1 变化 {(x['macro_f1'] - r['macro_f1']) * 100:+.2f} 个百分点。"
                )
    external = dest / "single" / spec["winner"] / "groups.csv"
    if external.exists():
        for field, title in [("lighting", "光照"), ("background", "背景")]:
            groups = [x for x in csv_rows(external) if x["field"] == field]
            summary = "，".join(
                f"{g['value']} {float(g['accuracy']):.2%}（{g['n']} 张）"
                for g in groups
            )
            lines.append(
                title
                + "分组的准确率为 "
                + summary
                + "。"
                + (
                    "仅一种条件，不能横向比较。"
                    if len(groups) < 2
                    else "各组样本构成可能不同。"
                )
            )
    for x in rows:
        if x["dataset"] == "abnormal":
            lines.append(
                f"异常输入共 {x['n']} 张，误接收率 {x['false_accept_rate']:.2%}，拒识率 {x['rejection_rate']:.2%}。"
            )
    lines.extend(
        [
            "",
            "异常输入单独统计误接收和拒识。低置信拒识不等同于完整开放集识别。各组样本量和表现见 groups.csv，自动标签是条件映射，无法完全排除未发现的同物泄漏。",
        ]
    )
    (dest / "report.md").write_text("\n\n".join(lines), encoding="utf8")


def main():
    """解析参数，按指定任务开展评估。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["lock", "fixed", "template", "external", "check"])
    p.add_argument("--root", type=Path, default=ROOT_DATA)
    p.add_argument("--run", type=Path)
    p.add_argument("--captures", type=Path)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    root = a.root.resolve()
    if a.action == "lock":
        lock(root, a.run)
    elif a.action == "check":
        records = scenes(
            root, a.captures.resolve() if a.captures else root / "self_collected"
        )
        for field in ("lighting", "background"):
            print(field, Counter(r[field] for r in records if r["kind"] == "single"))
        print("自采数据检查通过，不运行模型")
    elif a.action == "template":
        scenes(root, a.captures.resolve() if a.captures else prepare(root), True)
    else:
        final(
            root,
            a.action == "external",
            a.captures.resolve() if a.captures else root / "self_collected",
            a.device,
        )


if __name__ == "__main__":
    main()
