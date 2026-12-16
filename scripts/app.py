"""EcoSort 网页。两种模型独立运行，无分类和检测级联。"""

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
from recognition import ROOT_DATA, Classifier, decode, current, csv_rows
from common import ROOT, read
from experiment import RULES

st.set_page_config(
    page_title="EcoSort · 上海垃圾分类助手", page_icon="🌱", layout="wide"
)
WEB = ROOT / "web"
GUIDE = read(ROOT / "configs/web_rules.yaml")
CATS = GUIDE["categories"]
ITEMS = read(ROOT / "configs/detection_v2.yaml")["classes"]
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


@st.cache_resource(max_entries=3)
def load_model(path, stamp, det, device):
    """缓存模型，并串行访问共享预测器。"""
    if det:
        from ultralytics import YOLO

        model = YOLO(str(path))
    else:
        model = Classifier(path.parent, device)
    return model, Lock()


def detect(model, image):
    """独立 YOLO 检测，不将框传给四分类器。"""
    result = model.predict(image, device=DEVICE, conf=0.35, verbose=False)[0]
    objects = []
    for b in result.boxes:
        name = result.names[int(b.cls.item())]
        suggestion = next((c for c in CATS if name in CATS[c]["items"]), None)
        objects.append(
            dict(
                item=ITEMS.get(name, name),
                confidence=float(b.conf.item()),
                category=suggestion,
                xyxy=b.xyxy[0].tolist(),
            )
        )
    return dict(objects=objects), Image.fromarray(result.plot()[:, :, ::-1])


def classify_card(r):
    """拒识时不输出强制分类，保留模型最高分。"""
    if r["accepted"]:
        c = r["prediction"]
        badge(c, CATS[c]["tip"], CATS[c]["color"])
    else:
        msg = "请重新拍摄单一主体或人工确认材质、污染状态。"
        if r["threshold"] is None:
            msg = "验证集没有找到满足目标的阈值，当前暂停自动判断。"
        badge("信息不足，需人工确认", msg, "#996122")
    st.caption(f"最高置信分数 {r['confidence']:.1%} · 模型推理 {r['ms']:.0f} ms")
    if r["accepted"]:
        for c, v in sorted(r["probabilities"].items(), key=lambda x: -x[1]):
            color = CATS[c]["color"]
            html(
                f'<div class="note">{c}<span style="float:right">{v:.1%}</span></div><div class="bar"><div style="width:{v * 100}%;background:{color}"></div></div>'
            )
    th = r["threshold"]
    st.caption(
        "验证集阈值 "
        + (f"{th:.2%}" if th is not None else "未达到目标")
        + " · 分数不代表物品一定适合投放。"
    )


def detection_card(r, annotated):
    """列出每个检测框，未知电池等一律要求补充信息。"""
    st.image(annotated, use_container_width=True)
    if not r["objects"]:
        st.info("没有检出支持的物品，请换个角度或靠近拍摄。")
    for idx, o in enumerate(r["objects"], 1):
        c = o["category"]
        st.markdown(f"**{idx}. {o['item']}　{o['confidence']:.1%}**")
        if c:
            st.caption("候选投放类别 · " + c + "　" + CATS[c]["tip"])
        else:
            st.caption("信息不足，需人工确认具体类型、材质和残留物。")
    st.caption("检测框展示门槛 0.35，独立于分类验证阈值。")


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
        run = st.selectbox("实验版本", runs, format_func=lambda x: x.name)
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
                ["单物品分类", "多物品检测"],
                horizontal=True,
                label_visibility="collapsed",
            )
            det = kind == "多物品检测"
            folder = current(ROOT_DATA)
            if det:
                choices = sorted(
                    DETDIR.glob("runs/*/weights/best.pt"), reverse=True
                ) + sorted(
                    ROOT_DATA.glob("runs/formal/yolo11n_*/detect/weights/best.pt"),
                    reverse=True,
                )
                weight = (
                    st.selectbox(
                        "检测权重",
                        choices,
                        format_func=lambda p: p.parents[1].name
                        if p.parents[1].name != "detect"
                        else p.parents[2].name,
                    )
                    if choices
                    else None
                )
            else:
                weight = folder / "best.pth" if folder else None
            mode = st.radio(
                "图像来源",
                ["图片上传", "摄像头", "拍照"],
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
            elif mode == "摄像头":
                frame = camera(
                    ack=st.session_state.get("ack"), key="stream", default=None
                )
                if frame:
                    ack = frame["id"]
                    raw = base64.b64decode(frame["jpeg"])
            else:
                f = st.camera_input("拍摄一张照片")
                if f:
                    raw = f.getvalue()
            image = None
            if raw is not None:
                try:
                    image = decode(raw)
                    st.image(image, caption="原始画面", use_container_width=True)
                except (ValueError, OSError, Image.DecompressionBombError, SyntaxError):
                    st.error(
                        "图片无法读取。请换用清晰、完整的静态图片，短边至少 32 像素，最多 2400 万像素。"
                    )
            st.caption(
                "建议主体清晰、光线均匀。多件物品请尽量减少遮挡。"
                if det
                else "一次拍摄一件物品，避免杂乱背景。"
            )
    with right:
        with st.container(border=True):
            heading("02", "识别结果")
            if not weight or not weight.is_file():
                st.info("暂未找到检测权重。" if det else "等待正式四分类模型完成验证。")
            elif not image:
                html(
                    '<div class="empty"><svg width="63" height="60" viewBox="0 0 60 60" stroke="#258363" fill="none" stroke-width="3" stroke-linecap="round"><path d="M9 21V10H21M39 10H51V21M9 39V50H21M39 50H51V39"/><path d="M21 37Q15 20 41 19Q42 42 21 37L33 26" fill="#d1f1b8"/></svg><strong>等待识别</strong>上传图片或打开摄像头</div>'
                )
                st.caption(
                    ("YOLO11n" if det else folder.name) + " 已就绪 · 推理设备 " + DEVICE
                )
            else:
                try:
                    stamp = weight.stat().st_mtime_ns
                    sig = (str(weight), stamp, hashlib.sha256(raw).hexdigest())
                    if st.session_state.get("sig") != sig:
                        model, guard = load_model(weight, stamp, det, DEVICE)
                        with guard:
                            result, annotated = (
                                detect(model, image)
                                if det
                                else (model.predict(image), None)
                            )
                        st.session_state.update(sig=sig, output=(result, annotated))
                    result, annotated = st.session_state.output
                    if det:
                        detection_card(result, annotated)
                    else:
                        classify_card(result)
                        if mode != "摄像头" and st.button(
                            "查看模型关注区域 · Grad-CAM"
                        ):
                            classifier, mutex = load_model(weight, stamp, False, DEVICE)
                            with mutex:
                                heat = classifier.explain(image)
                            if heat is None:
                                st.caption("当前图片没有稳定的正向响应。")
                            else:
                                st.image(
                                    heat,
                                    width=224,
                                    caption="模型中心裁剪视图 · 暖色表示对最高分输出贡献较大的区域。热图不能证明判断正确。",
                                )
                    st.download_button(
                        "保存本次结果",
                        json.dumps(result, ensure_ascii=False, indent=2).encode(),
                        "ecosort.json",
                        "application/json",
                    )
                except Exception as exc:
                    st.error("识别未完成，请检查权重、依赖和设备，或切换到 CPU。")
                    st.caption(type(exc).__name__)
            st.markdown(f"[投放依据 · {GUIDE['basis']}]({RULES['source']})")
    if ack and ack != st.session_state.get("ack"):
        st.session_state.ack = ack
        st.rerun()
    heading("03", "上海投放速查")
    examples()
    with st.expander("操作说明与识别边界"):
        st.write(
            "单件物品选择分类，可同时看到各类分数。多件选择检测，只识别模型支持的细类。相机需 HTTPS 或 localhost 和浏览器授权。定时模式在上一帧处理完成后等待 5 或 10 秒再采样，离开页面停止。"
        )
        st.write(
            "每次只提交一张图片或采样帧到服务器，不录制视频。低分拒识无法保证识别所有非垃圾输入。请勿提交包含个人隐私的照片。"
        )
        for c, r in CATS.items():
            st.write(c + " · " + r["tip"])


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
