"""EcoSort 网页。单物品优先分类，可独立选择检测器；多物品仅使用检测器。"""

import base64
import hashlib
import json
import os
import sys
from pathlib import Path
from threading import Lock
from html import escape
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recognition import ROOT_DATA, Classifier, current, ranking, decode, csv_rows
from common import ROOT, read
from item_display import detect, overlay, POLICY, UNKNOWN
from experiment import RULES
import open_vocab as ov
import guarded as gd
import qwen_review as qr
import deepseek_review as ds

st.set_page_config(
    page_title="EcoSort · 上海垃圾分类助手", page_icon="🌱", layout="wide"
)
WEB = ROOT / "web"
GUIDE = read(ROOT / "configs/web_rules.yaml")
CATS = GUIDE["categories"]

DETDIR = Path(os.getenv("ECOSORT_DET", "/root/autodl-tmp/EcoSort_Detection_v2"))
DEVICE = os.getenv("ECOSORT_DEVICE", "cpu")
camera = components.declare_component("eco_capture", path=str(WEB / "camera"))


def html(s):
    """只用于受控的界面内容。"""
    st.markdown(s, unsafe_allow_html=True)


def heading(n, title):
    """统一栏目标题。"""
    html(f'<div class="section"><span>{n}</span>{title}</div>')


def badge(text, tip, color):
    """显示结论和条件。"""
    html(
        f'<div class="pill" style="background:{color}10;color:{color}"><strong>{escape(text)}</strong>{escape(tip)}</div>'
    )


def model_choices(single):
    """对外显示短名称，同类模型按运行目录倒序区分，内部仍使用实际路径。"""
    options = {}
    if single:
        names = {
            "efficientnet_b0": "EfficientNet-B0",
            "resnet18": "ResNet18",
            "mobilenet_v3_small": "MobileNetV3-Small",
        }
        winner = current(ROOT_DATA)
        if winner:
            # 先列出已锁定的优胜模型，否则使用最新正式运行的验证排名。
            folders = [winner] + [
                winner.parent / r["model"] for r in ranking(winner.parent)
            ]
            for folder in folders:
                if (
                    folder.name in names
                    and (folder / "best.pth").is_file()
                    and (folder / "val_predictions.csv").is_file()
                ):
                    options[names[folder.name]] = folder / "best.pth"
    for title, paths in (
        ("YOLO11n 增强版", DETDIR.glob("runs/*/weights/best.pt")),
        (
            "YOLO11n 基础版",
            ROOT_DATA.glob("runs/formal/yolo11n_*/detect/weights/best.pt"),
        ),
    ):
        for index, path in enumerate(sorted(paths, reverse=True)):
            name = title if not index else f"{title} · 备选 {index}"
            options[name] = path
    return options


def web_calibration(folder, original):
    """只放宽网页端 EfficientNet 的可回收物门槛，保留原评测协议。"""
    category = "可回收物"
    old = original.get("by_class", {}).get(category)
    if folder.name != "efficientnet_b0" or old is None:
        return original
    rows = csv_rows(folder / "val_predictions.csv")
    group = sorted(
        (v for v in rows if v["prediction"] == category),
        key=lambda v: -float(v["confidence"]),
    )
    # 最多接收该预测类的 97%，验证精确率至少 99.5%，同分不拆分。
    limit = old
    hits = 0
    for i, row in enumerate(group, 1):
        hits += int(row["truth"] == category)
        score = float(row["confidence"])
        if i * 100 > 97 * len(group) or score < original["threshold"]:
            break
        if score >= old or i < 30 or float(group[i]["confidence"]) == score:
            continue
        if hits / i >= max(0.995, original["target"]):
            limit = score
    if limit == old:
        return original
    limits = dict(original["by_class"])
    limits[category] = limit
    accepted = [
        r for r in rows if limits[r["prediction"]] is not None
        and float(r["confidence"]) >= limits[r["prediction"]]
    ]
    return dict(
        original, by_class=limits, coverage=len(accepted) / len(rows),
        accepted_accuracy=sum(r["prediction"] == r["truth"] for r in accepted)
        / len(accepted),
    )


@st.cache_resource(max_entries=3)
def load_model(path, stamp, device):
    """按文件修改时间和设备缓存检测器，串行访问共享预测器。"""
    if path.suffix == ".pth":
        model = Classifier(path.parent, device)
        if not isinstance(stamp, tuple) or stamp[-1] != "crop":
            model.cal = web_calibration(path.parent, model.cal)
        return model, Lock()
    for name, file in ov.available().items():
        if file == path:
            return ov.load_open(name), Lock()
    from ultralytics import YOLO

    return YOLO(str(path)), Lock()


@st.cache_resource(max_entries=1)
def review_models(paths, versions, device, semantic):
    """单独缓存正式分类器，不沿用网页放宽阈值。"""
    models = [Classifier(p.parent, device) for p in paths]
    return models, Lock()


@st.cache_resource(max_entries=1)
def semantic_model(device, version):
    """单图与逐框复核共用一份权重，提示词或权重变化时更新。"""
    return gd.Semantic(device), Lock()


def scores(result):
    """直接展示四类分数，包括未通过门槛的结果。"""
    for c, score in sorted(result["probabilities"].items(), key=lambda pair: -pair[1]):
        color = CATS[c]["color"]
        html(f'<div class="note">{c}<span style="float:right">{score:.1%}</span></div>'
             f'<div class="bar"><div style="width:{score * 100}%;background:{color}"></div></div>')


def evidence(match):
    """单独展示文本匹配证据，防止把余弦相似度当成概率。"""
    st.caption(f"CLIP 图文候选 · {match['category']} ｜ 相似度 {match['similarity']:.3f} "
               f"｜ 领先第二名（{match['runner_up']}）{match['gap']:.3f}")
    st.caption("匹配描述 · " + match["description"] + "。相似度不代表正确概率。")


@st.cache_resource
def qwen_worker():
    """所有浏览器会话共用一个本机推理进程。"""
    return qr.Worker()


def visual_evidence(answer, *, show_mapping=True):
    """只展示视觉模型的观察，明确分数来自原分类器或检测器。"""
    st.text("物品候选 · " + answer["item"])
    if show_mapping:
        st.text("条件映射 · " + answer["category"] + " ｜ " + answer.get("tag", "未匹配"))
    st.text("可见依据 · " + answer["evidence"])
    if answer.get("ms") is not None:
        st.caption(f"Qwen 推理 {answer['ms']} ms · 未提供校准概率")


def review_card(r):
    """最终类别优先展示，拒识时不显示投放建议。"""
    if r["accepted"]:
        c = r["category"]
        badge(c, CATS[c]["tip"], CATS[c]["color"])
    else:
        badge(UNKNOWN, r["reason"] + " 请单独拍摄主体，或人工核实。", "#996122")
    st.caption("请先确认物品已废弃。电池、灯管、药品或成分不清的容器请核实类型和残留，勿仅凭外观投放。")
    st.caption(f"分类投票 {r['support']}/3 · 推理用时 {r['ms']:.0f} ms")
    st.markdown("**模型分数和复核依据**")
    for v in r["votes"]:
        limit = v["threshold"]
        note = "通过" if v["accepted"] else "未通过"
        gate = f"{limit:.1%}" if limit is not None else "未校准"
        st.write(f"{v['model']} · {v['prediction']} {v['confidence']:.1%} · {note}（门槛 {gate}）")
        scores(v)
    if r["semantic"]:
        evidence(r["semantic"])
        st.caption("至少两票同类，其中至少一票通过验证门槛，且图文候选与多数票一致时给出建议。")
    else:
        st.caption("未启用图文复核，三票均通过门槛且一致时才确认。")


def classification_card(result):
    """显示四分类分数，拒识时不提供未经确认的投放建议。"""
    cloud = "disposal_confirmed" in result
    if result["accepted"]:
        category = result["category"]
        tip = (CATS[category]["tip"] if not cloud or result["disposal_confirmed"]
               else "是否废弃或投放条件未确认，请核实后再投放。")
        badge(category, tip, CATS[category]["color"])
    else:
        if cloud:
            badge("类别待确认", result.get("reason", "") + " 请核实后再投放。", "#996122")
            st.caption(f"本地最高候选 · {result['prediction']}（{result['confidence']:.1%}，未确认）")
        else:
            badge(UNKNOWN, result.get("reason","") + "请靠近主体重拍，或人工确认材质和污染状态。", "#996122")
    if result.get("decision_source") == "dominant_local":
        st.caption("类别来源 · EfficientNet-B0（最高分及领先幅度均达标）")
    if "deepseek" in result:
        visual_evidence(result["deepseek"], show_mapping=not cloud)
        other = result["deepseek"]["category"]
        if cloud and result["accepted"] and other not in (UNKNOWN, result["category"]):
            st.caption(f"DeepSeek 的类别候选：{other}，与本地结果不一致，请核实。")
    elif "deepseek_error" in result:
        st.caption("未取得 DeepSeek 依据 · " + result["deepseek_error"])
    elif "qwen" in result:
        visual_evidence(result["qwen"])
        st.caption(f"EfficientNet-B0 原始预测 · {result['prediction']} {result['confidence']:.1%}")
    st.caption(
        f"分类器最高分 {result['confidence']:.1%} · 分类用时 {result['ms']:.0f} ms"
    )
    st.markdown("**各类分数**")
    scores(result)


def detection_card(r, image):
    """逐框显示物品和投放判断，区分物品未知和投放规则不确定。"""
    if not r["objects"]:
        badge(UNKNOWN, r["reason"], "#996122")
        return
    st.image(overlay(image, r["objects"]), use_container_width=True)
    for idx, o in enumerate(r["objects"], 1):
        c = o["category"]
        color = CATS[c]["color"] if c in CATS else "#996122"
        if "qwen" in o or "deepseek" in o:
            st.image(image.crop(o["crop"]), width=156, caption=f"物品 {idx}")
            st.caption(f"YOLO 原始候选 · {o['label']} {o['confidence']:.1%}")
            visual_evidence(o.get("deepseek") or o["qwen"])
            badge(f"{idx} · {c}", o["tip"], color)
            continue
        if "semantic" in o:
            st.caption(f"框 {idx} · 检测原始候选 {o['label']} {o['confidence']:.1%}")
            evidence(o["semantic"])
            if o.get("review") and not o["identified"] and "classification" not in o:
                badge(f"{idx} · {o['item']}", f"投放类别 · {UNKNOWN}。{o['tip']}", "#996122")
                continue
        if "classification" in o:
            pred = o["classification"]
            st.image(image.crop(o["crop"]), width=156, caption=f"物品 {idx} · 裁剪区域")
            status = "通过分类门槛" if pred["accepted"] else "低置信，未确认"
            st.caption(f"四分类候选 · {pred['prediction']} {pred['confidence']:.1%} · {status}")
            scores(pred)
            title = o["item"] if o["item"] != UNKNOWN else "物品名称未确认"
            st.write(f"{idx} · {title}" if "semantic" in o else f"{idx} · {title} ｜ 检测分数 {o['confidence']:.1%}")
            if not pred["accepted"]:
                badge(UNKNOWN, "分类分数偏低，请换角度重拍。", "#996122")
            elif o["review"]:
                badge(UNKNOWN, o["tip"], "#996122")
            else:
                badge(c, o["tip"], color)
            continue
        badge(
            f"{idx} · {o['item']}  {o['confidence']:.1%}",
            f"投放候选 · {c}。{o['tip']}",
            color,
        )
    st.caption("框上编号对应下方结果。物品名、四分类候选和投放条件请分别核实。")


def examples():
    """四类投放示例。"""
    icons = [
        '<path d="M10 10h10M10 14h10M10 18h7"/>',
        '<path d="M15 8v8M15 20v1"/>',
        '<path d="M10 20Q6 10 21 8Q23 23 10 20L18 12"/>',
        '<path d="M9 9l12 12M21 9L9 21"/>',
    ]
    cards = ""
    for (c, r), symbol in zip(CATS.items(), icons):
        color = r["color"]
        svg = f'<svg width="40" height="48" viewBox="0 0 30 36" fill="{color}"><rect x="2" y="4" width="26" height="26" rx="5"/><path d="M1 2h28M9 32v1M21 32v1" stroke="{color}" stroke-width="3" stroke-linecap="round"/><g transform="translate(0 2)" stroke="white" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round" fill="none">{symbol}</g></svg>'
        cards += f'<div class="guide">{svg}<div><b style="color:{color}">{c}</b><small>{r["examples"]}</small></div></div>'
    html('<div class="cards">' + cards + "</div>")


def dashboard():
    """只展示已生成的记录，网页不触发任何测试评估。"""
    dest = ROOT_DATA / "evaluation"
    if (dest / "comparison.csv").exists():
        st.subheader("最终评估")
        import pandas as pd

        st.dataframe(
            pd.read_csv(dest / "comparison.csv"),
            hide_index=True,
            use_container_width=True,
        )
        st.markdown((dest / "report.md").read_text(encoding="utf8"))
        for file in sorted(dest.glob("*/*/summary.json")):
            folder = file.parent
            with st.expander(folder.parent.name + " / " + folder.name):
                info = read(file)
                st.caption(info["device"] + " · " + info["method"])
                if (folder / "confusion.png").is_file():
                    st.image(str(folder / "confusion.png"), width=470)
                    st.dataframe(csv_rows(folder / "classes.csv"), hide_index=True)
                st.dataframe(csv_rows(folder / "groups.csv"), hide_index=True)
                if (folder / "successes.json").is_file():
                    successes = read(folder / "successes.json")
                    if successes:
                        st.write("成功样例")
                        st.image(
                            [str(folder / r["file"]) for r in successes[:3]],
                            width=175,
                            caption=[
                                r["outcome"] + " · " + r["truth"] for r in successes[:3]
                            ],
                        )
                failures = read(folder / "failures.json")
                st.write("失败记录", info["failure_count"])
                if len(failures) < 5:
                    st.caption("本组真实失败不足 5 例，按实际数量展示。")
                for i, r in enumerate(failures[:5]):
                    st.image(
                        str(folder / r["file"]),
                        width=250,
                        caption=f"{r['outcome']} · 真实 {r['truth']} · 预测 {r['prediction']} · {float(r['confidence']):.1%}",
                    )
    else:
        st.info("还没有最终评估记录。页面只展示已有结果，不会访问封存的测试集。")
    runs = sorted((ROOT_DATA / "runs/formal").glob("four_*"), reverse=True)
    if runs:
        import pandas as pd

        st.subheader("训练与验证")
        run = st.selectbox(
            "实验版本",
            runs,
            format_func=lambda x: "最近一次"
            if x == runs[0]
            else f"历史实验 {runs.index(x)}",
        )
        if (run / "comparison.csv").exists():
            st.dataframe(
                pd.read_csv(run / "comparison.csv"),
                hide_index=True,
                use_container_width=True,
            )
        for history in sorted(run.glob("*/history.csv")):
            frame = pd.read_csv(history).set_index("epoch")
            st.markdown("**" + history.parent.name + "**")
            st.line_chart(frame[["accuracy", "macro_f1"]], height=190)


def scanner():
    """图片上传、相机抽帧和手动拍照共享识别逻辑。"""
    left, right = st.columns([1.04, 1], gap="medium")
    raw = None
    ack = None
    with left:
        with st.container(border=True):
            heading("01", "选择识别方式")
            kind = st.radio(
                "识别任务",
                ["单物品识别", "多物品检测"],
                horizontal=True,
                label_visibility="collapsed",
            )
            single = kind == "单物品识别"
            threshold = POLICY["accept"]
            choices = model_choices(single)
            classifiers = {k: v for k, v in model_choices(True).items() if v.suffix == ".pth"}
            if classifiers:
                choices.update(ov.available())
            paths = {v.parent.name: v for v in classifiers.values()}
            if single and all(n in paths for n in gd.NETWORKS):
                choices = {gd.TITLE: paths[gd.NETWORKS[0]], **choices}
            semantic = os.getenv("ECOSORT_SEMANTIC") == "1"
            if os.getenv("ECOSORT_QWEN"):
                if single and "efficientnet_b0" in paths:
                    choices[qr.SINGLE] = paths["efficientnet_b0"]
                if not single and "YOLO11n 增强版" in choices:
                    choices[qr.MULTI] = choices["YOLO11n 增强版"]
            if os.getenv("DEEPSEEK_API_KEY"):
                if single and "efficientnet_b0" in paths:
                    choices[ds.SINGLE] = paths["efficientnet_b0"]
                elif not single and "YOLO11n 增强版" in choices:
                    choices[ds.MULTI] = choices["YOLO11n 增强版"]
            selected = st.selectbox(
                "模型选择", list(choices), placeholder="暂无可用模型"
            )
            weight = choices.get(selected)
            classify = weight is not None and weight.suffix == ".pth"
            secondary = None
            review = selected == gd.TITLE
            use_qwen = selected in (qr.SINGLE, qr.MULTI)
            cloud = selected in (ds.SINGLE, ds.MULTI)
            if cloud:
                if single:
                    st.info("最高分 ≥70% 且领先第二名 ≥50 个百分点时，类别以本地模型为准。点击后会将照片发送至 DeepSeek 补充判断依据，按 Token 计费。请避开隐私内容。")
                else:
                    st.info(f"点击云端识别后，将向 DeepSeek 发送最多 {qr.LIMIT} 张 YOLO 裁剪图，按 Token 计费。请避开隐私内容。仅支持上传和手动拍照。")
            elif use_qwen:
                st.caption("实验模式 · 本机 Qwen 独立辨认物品，条件不明或意见冲突时拒识。首次加载较慢。")
                if not single:
                    st.caption(f"按检测分数逐个复核，最多 {qr.LIMIT} 个框。漏检物品无法复核。")
            elif review:
                st.caption("三模型投票与 CLIP 图文复核。无法确认时返回第五种结果「无法判断」。" if semantic else "三模型都通过各自门槛且判断一致才给出类别。语义复核未开启。")
            elif selected in ov.MODELS:
                secondary = st.selectbox("裁剪图分类模型", list(classifiers))
                st.caption("实验模式 · 检测器找物品，分类模型判断投放类别。框偏移或属性不明时请人工核实。")
            elif classify:
                st.caption("直接判断上海垃圾类别。选择开放词汇检测器可查看每个物品的裁剪图。")
            elif selected and "基础版" in selected:
                st.warning("基础版只支持五类包装，其他物品可能被误认。优先使用增强版。")
            if selected and not classify and not use_qwen and not cloud:
                st.caption("已启用逐框图文复核，冲突时暂停投放建议。" if semantic else "未开启逐框复核。使用 bash scripts/open.sh review 启动可启用。")
            mode = st.radio(
                "图像来源",
                ["图片上传", "拍照"] if cloud else ["图片上传", "摄像头", "拍照"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if mode == "图片上传":
                f = st.file_uploader(
                    "选择一张图片",
                    type=["png", "jpg", "jpeg", "webp"],
                    label_visibility="collapsed",
                )
                if f:
                    raw = f.getvalue()
            else:
                frame = camera(
                    ack=st.session_state.get("ack"), photo=mode == "拍照",
                    key="stream" if mode == "摄像头" else "photo", default=None
                )
                if frame:
                    ack = frame["id"]
                    raw = base64.b64decode(frame["jpeg"])
            image = None
            if raw is not None:
                try:
                    image = decode(raw)
                    st.image(image, caption=f"原始画面 · {image.width} × {image.height}", use_container_width=True)
                except (ValueError, OSError, Image.DecompressionBombError, SyntaxError):
                    st.error(
                        "图片无法读取。请换用清晰、完整的静态图片，短边至少 32 像素，最多 2400 万像素。"
                    )
            st.caption(
                "建议主体清晰、光线均匀。多件物品请尽量减少遮挡。"
                if not single
                else "一次拍摄一件物品，避免杂乱背景。"
            )
    with right:
        with st.container(border=True):
            heading("02", "识别结果")
            if not weight or not weight.is_file():
                st.info("暂无可用模型，请在模型准备好后刷新页面。")
            elif not image:
                html(
                    '<div class="empty"><svg width="63" height="60" viewBox="0 0 60 60" stroke="#258363" fill="none" stroke-width="3" stroke-linecap="round"><path d="M9 21V10H21M39 10H51V21M9 39V50H21M39 50H51V39"/><path d="M21 37Q15 20 41 19Q42 42 21 37L33 26" fill="#d1f1b8"/></svg><strong>等待识别</strong>上传图片或打开摄像头</div>'
                )
                st.caption(f"已选择 {selected}，上传后点击云端识别。" if cloud else f"已选择 {selected}，上传后自动识别。")
            else:
                try:
                    stamp = weight.stat().st_mtime_ns
                    if classify:
                        protocol = ROOT_DATA / "evaluation/protocol.json"
                        stamp = (
                            stamp,
                            (weight.parent / "val_predictions.csv").stat().st_mtime_ns,
                            protocol.stat().st_mtime_ns if protocol.exists() else None,
                        )
                    if review:
                        members = tuple(paths[n] for n in gd.NETWORKS)
                        stamp = (stamp, tuple((str(p), p.stat().st_mtime_ns,
                                  (p.parent / "val_predictions.csv").stat().st_mtime_ns)
                                  for p in members), semantic,
                                  gd.PROMPTS.stat().st_mtime_ns if semantic else None, DEVICE,
                                  gd.WEIGHT.stat().st_mtime_ns if semantic else None)
                    aux_stamp = None
                    if secondary:
                        aux = classifiers[secondary]
                        protocol = ROOT_DATA / "evaluation/protocol.json"
                        aux_stamp = (aux.stat().st_mtime_ns,
                                     (aux.parent / "val_predictions.csv").stat().st_mtime_ns,
                                     protocol.stat().st_mtime_ns if protocol.exists() else None, "crop")
                        stamp = (stamp, ov.cache(selected).name, ov.cache(selected).stat().st_mtime_ns)
                    revision = (gd.PROMPTS.stat().st_mtime_ns, gd.WEIGHT.stat().st_mtime_ns) if semantic and not use_qwen and not cloud and (review or not classify) else None
                    sig = (
                        revision, "category-vs-disposal-v3" if cloud and single else None,
                        secondary, aux_stamp, str(aux) if secondary else None,
                        kind,
                        selected,
                        threshold,
                        str(weight),
                        stamp,
                        hashlib.sha256(raw).hexdigest(),
                    )
                    if cloud and st.session_state.get("sig") != sig:
                        if ack:
                            st.session_state.ack = ack
                        label = "开始识别 · DeepSeek 补充依据" if single else "发送至 DeepSeek · 云端识别"
                        if not st.button(label, type="primary", key="send_"+sig[-1]+selected):
                            if ack:
                                # 拍照组件通过下一次渲染解锁拍摄按钮。
                                if st.session_state.get("cloud_ack") != ack:
                                    st.session_state.cloud_ack = ack
                                    st.rerun()
                            st.stop()
                    if st.session_state.get("sig") != sig:
                        message = "图片已读取，正在加载模型并识别。首次使用需要稍等片刻。" if mode == "图片上传" else "正在识别画面…"
                        with st.spinner(message):
                            if review:
                                committee, guard = review_models(members, stamp, DEVICE, semantic)
                            else:
                                model, guard = load_model(weight, stamp, DEVICE)
                            if revision:
                                verifier, semantic_lock = semantic_model(DEVICE, revision)
                            with guard:
                                if review and semantic:
                                    with semantic_lock:
                                        result = gd.predict(committee, image, verifier)
                                elif review:
                                    result = gd.predict(committee, image)
                                elif classify:
                                    result = model.predict(image)
                                    result["category"] = (
                                        result["prediction"]
                                        if result["accepted"]
                                        else UNKNOWN
                                    )
                                elif secondary:
                                    classifier, guard2 = load_model(aux, aux_stamp, DEVICE)
                                    with guard2:
                                        result = ov.joint(model, image, DEVICE, classifier, single)
                                    result["classifier"] = secondary
                                else:
                                    result = detect(model, image, DEVICE, single, threshold)
                            if cloud:
                                ds.review(result, image, single)
                            elif use_qwen:
                                worker = qwen_worker()
                                if classify:
                                    qr.apply_single(result, worker.predict(image))
                                else:
                                    qr.apply_boxes(result, image, worker)
                            if not classify:
                                if semantic and not use_qwen and not cloud and result["objects"]:
                                    with semantic_lock:
                                        gd.verify_boxes(result, image, verifier)
                                gd.finalize_objects(result)
                            result.update(mode=kind, model=selected)
                            st.session_state.update(sig=sig, output=result)
                    result = st.session_state.output
                    if "api" in result:
                        stats = result["api"]
                        tokens = stats["tokens"].get("total_tokens", "未返回")
                        st.caption(f"DeepSeek · {stats['images']} 张图 · {stats['ms']} ms · Token 总量 {tokens}。分数来自本地模型。")
                    if review:
                        review_card(result)
                    elif classify:
                        classification_card(result)
                        if mode != "摄像头" and st.button(
                            "查看模型关注区域 · Grad-CAM"
                        ):
                            model, guard = load_model(weight, stamp, DEVICE)
                            with guard:
                                heat = model.explain(image)
                            if heat is None:
                                st.caption("当前图片没有稳定的正向响应。")
                            else:
                                st.image(
                                    heat,
                                    width=224,
                                    caption="模型中心裁剪视图 · 暖色表示对最高分输出贡献较大的区域。",
                                )
                    else:
                        detection_card(result, image)
                        if "fallback" in result:
                            st.caption("仅显示原图分类候选，未确认物品及投放类别。")
                            fb = result["fallback"]
                            st.write(f"{fb['prediction']} · {fb['confidence']:.1%}")
                            if not fb["accepted"]:
                                st.warning("原图分类分数偏低，无法判断。请重新拍摄。")
                    st.download_button(
                        "保存本次结果",
                        json.dumps(result, ensure_ascii=False, indent=2).encode(),
                        "ecosort.json",
                        "application/json",
                    )
                except ds.CloudError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error("识别未完成，请尝试切换模型或重新上传。")
                    st.caption(type(exc).__name__)
                    if use_qwen:
                        st.info("请查看终端并运行 bash scripts/qwen.sh check 检查显存和模型文件，或切回原模型。")
            st.markdown(f"[投放依据 · {GUIDE['basis']}]({RULES['source']})")
    if ack and ack != st.session_state.get("ack"):
        st.session_state.ack = ack
        st.rerun()
    heading("03", "上海投放速查")
    examples()
    heading("04", "使用说明")
    html("""
<div class="howto">
  <div><b>1　选择识别方式</b>
  <p>只看一件物品，优先选择「单物品识别」里的「多模型复核」。同一画面有多件物品，选「多物品检测」。</p>
  <p>想看每件物品的裁剪图，选择 YOLO-World 或 YOLOE，再选裁剪图分类模型。YOLO11n 按编号展示物品，启用图文复核时会逐框检查。部署 Qwen 后可在模型选择中切换到对应扩展，建议先上传照片。</p></div>
  <div><b>2　提供清晰画面</b>
  <p>上传图片或直接拍照。让主体占据画面中央，多件物品尽量分开摆放。</p>
  <p>连续识别时，选「摄像头」，点击「开启摄像头」并允许访问。可选每 5 秒、每 10 秒或手动拍摄。</p></div>
  <div><b>3　查看投放建议</b>
  <p>按框上的编号查看每件物品。分数表示模型对识别结果的把握，投放前还要检查材质、残留和油污。</p>
  <p>显示「无法判断」时，请靠近、补光或换角度重拍。若电池类型等信息仍不明确，请人工确认。</p></div>
</div>""")
    with st.expander("摄像头打不开，或识别结果不符合预期？"):
        st.markdown(
            "**摄像头打不开**　请用 HTTPS 或 localhost 打开网页，允许浏览器使用摄像头，并关闭占用摄像头的其他程序。也可以改用图片上传。\n\n"
            "**漏检或认错物品**　基础版仅识别五类包装。请尝试增强版，减少遮挡和反光。模型可能把非垃圾物品误判为垃圾。\n\n"
            "**结束识别**　点击「停止」。每次只发送一张图片或一帧画面到服务器，不录制视频。请避开人脸、证件等隐私信息。"
        )


html("<style>" + (WEB / "app.css").read_text(encoding="utf8") + "</style>")
html(
    '<div class="top"><div class="word"><span>♲</span> EcoSort</div><div class="loc">●　上海市　 /　 生活垃圾分类</div></div>'
)
svg = base64.b64encode((WEB / "hero.svg").read_bytes()).decode()
html(
    f'<div class="hero"><div><small>ECOSORT　 /　 SHANGHAI</small><b>看一看，<em>分一分。</em></b><p>识别日常废弃物，查看适合它的投放方式。</p></div><img alt="垃圾投放插画" src="data:image/svg+xml;base64,{svg}"></div>'
)
page = st.radio(
    "页面", ["智能识别", "实验记录"], horizontal=True, label_visibility="collapsed"
)
if page == "智能识别":
    scanner()
else:
    dashboard()
