"""网页端通过本机管道使用视觉模型，规则映射和模型置信分开保存。"""
import atexit
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import select
import subprocess
import threading

from item_display import UNKNOWN, CATS
from open_vocab import crop_box

ROOT = Path(__file__).resolve().parents[1]
RULES = json.loads((ROOT/"configs/qwen_rules.json").read_text(encoding="utf8"))
TAGS = {t:c for c, tags in RULES.items() for t in tags}
SINGLE = "Qwen 物品识别 + EfficientNet-B0"
MULTI = "YOLO11n 增强版 + Qwen"
LIMIT = 6


def parse(reply):
    """禁止自由生成投放建议和概率。字段缺失、未收录或不确定时拒识。"""
    empty = dict(item=UNKNOWN, category=UNKNOWN, evidence="未取得有效判断，请重拍或人工核实。")
    try:
        text = reply["text"].strip()
        if text.startswith("```json") and text.endswith("```"):
            text = text[7:-3].strip()
        obj = json.loads(text)
        if not all(isinstance(obj[k], str) and 0 < len(obj[k].strip()) <= n
                   for k,n in (("item",40),("tag",40),("evidence",180))):
            return empty
        category = TAGS.get(obj["tag"], UNKNOWN) if obj["clear"] is True else UNKNOWN
        return dict(item=obj["item"], tag=obj["tag"], category=category,
                    evidence=obj["evidence"], ms=reply.get("ms"))
    except (KeyError, TypeError, ValueError, AttributeError):
        return empty


class Worker:
    """串行发送请求，超时后关闭子进程，避免串帧。"""
    def __init__(self):
        """启动时暂不占用显存。"""
        self.proc = None
        self.lock = threading.Lock()
        atexit.register(self.close)

    def close(self):
        """仅释放本对象创建的进程。"""
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = None

    def predict(self, image):
        """传入去元数据 RGB 图，不发送文件名和模型预测。"""
        data = BytesIO()
        image = image.convert("RGB")
        image.thumbnail((1536,1536))
        image.save(data, format="PNG")
        with self.lock:
            try:
                if not self.proc or self.proc.poll() is not None:
                    self.close()
                    home = Path(os.environ["ECOSORT_QWEN"])
                    self.proc = subprocess.Popen([str(home/"venv/bin/python"), "-I", "-u",
                        str(ROOT/"scripts/qwen_worker.py"), str(home/"model")],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                self.proc.stdin.write(base64.b64encode(data.getvalue()) + b"\n")
                self.proc.stdin.flush()
                if not select.select([self.proc.stdout], [], [], 180)[0]:
                    raise TimeoutError()
                reply = json.loads(self.proc.stdout.readline())
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return parse(reply)
            except Exception:
                self.close()
                raise


def apply_single(result, answer, source="qwen"):
    """四分类保留原始结果，单独记录语义候选，不用弱证据强行改类。"""
    result[source] = answer
    result["base_accepted"] = result["accepted"]
    cat = answer["category"]
    if cat == UNKNOWN:
        reason = "物品或投放条件不明确。"
    elif result["accepted"] and result["prediction"] != cat:
        reason = "图像分类与物品判断冲突。"
    elif not result["accepted"]:
        reason = "分类分数未通过验证门槛。"
    else:
        reason = ""
    result.update(accepted=not reason, category=UNKNOWN if reason else cat, reason=reason)


def apply_boxes(result, image, worker, answers=None, source="qwen"):
    """YOLO 提供位置，Qwen 独立命名，已知大类冲突时拒识。"""
    for i, obj in enumerate(result["objects"]):
        obj["original_item"] = obj["item"]
        obj["original_category"] = obj["category"]
        if i >= LIMIT:
            obj.update(item=UNKNOWN, identified=False, category=UNKNOWN, review=True,
                       tip="超出本帧复核数量，请分批拍摄。")
            continue
        obj["crop"] = crop_box(obj["xyxy"], image.size)
        ans = answers[i] if answers is not None else worker.predict(image.crop(obj["crop"]))
        obj[source] = ans
        cat = ans["category"]
        if not obj["identified"]:
            reason = obj["tip"]
        elif cat == UNKNOWN:
            reason = "无法确认物品或投放条件。"
        elif obj["category"] not in (cat, UNKNOWN):
            reason = "物品复核与检测类别冲突。"
        elif obj["category"] == UNKNOWN:
            reason = "原检测标签需要人工核实。"
        else:
            reason = ""
        obj.update(item=ans["item"], review=bool(reason), category=UNKNOWN if reason else cat,
                   tip=reason or CATS[cat]["tip"])
