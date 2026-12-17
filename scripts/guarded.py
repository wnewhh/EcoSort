"""四分类之外的拒识决策。只使用训练好的模型以及原验证门槛。"""
import time
from collections import Counter
from common import ROOT, read, digest
from item_display import UNKNOWN
from open_vocab import HOME, HASH, crop_box

WEIGHT = HOME / "ViT-B-32.pt"
PROMPTS = ROOT / "configs/semantic.yaml"
TITLE = "多模型复核"
NETWORKS = ("efficientnet_b0", "resnet18", "mobilenet_v3_small")


def decide(votes, semantic=None):
    """按有效票数与语义证据决定是否接受，不将拒识分数伪装成概率。"""
    actual = [v["prediction"] for v in votes if v["accepted"]]
    if len(votes) != 3 or {v["model"] for v in votes} != set(NETWORKS):
        raise ValueError("必须提供三个不同模型的结果")
    ranked = Counter(v["prediction"] for v in votes).most_common()
    category, count = ranked[0] if ranked else (UNKNOWN, 0)
    reason = ""
    if semantic and semantic["category"] == UNKNOWN:
        reason = "可能是非垃圾、主体不清或需要核实材质和成分。"
    elif count < 2 or category not in actual:
        reason = "分类结果不一致或多数类别未通过验证门槛。"
    elif semantic and semantic["category"] != category:
        reason = "物品外观与分类模型的判断冲突。"
    elif not semantic and (count != len(NETWORKS) or len(actual) != 3):
        reason = "未启用语义复核，需三个分类模型一致。"
    return dict(category=UNKNOWN if reason else category, accepted=not reason,
                reason=reason, votes=votes, semantic=semantic, support=count)


class Semantic:
    """CLIP 对候选描述进行图文匹配，分数为余弦相似度。"""
    def __init__(self, device):
        """核实官方权重文件，预先计算提示词向量。"""
        import clip
        import torch
        if digest(WEIGHT) != HASH[WEIGHT.name]:
            raise ValueError("CLIP 权重摘要不符")
        self.device = device
        self.model, self.preprocess = clip.load(str(WEIGHT), device=device)
        self.model.eval()
        pairs = [(c, t) for c, prompts in read(PROMPTS).items() for t in prompts]
        self.texts = [t for _, t in pairs]
        self.labels = [c for c, _ in pairs]
        with torch.no_grad():
            text = clip.tokenize([t for _, t in pairs]).to(device)
            self.features = torch.nn.functional.normalize(self.model.encode_text(text).float(), dim=-1)

    def match(self, features):
        """按各类别最相近描述取分，保留不同类的分差。"""
        scores = features.float() @ self.features.T
        result = []
        for row in scores.tolist():
            values = {}
            for c, s in zip(self.labels, row):
                values[c] = max(s, values.get(c, -1.0))
            first, second = sorted(values, key=values.get, reverse=True)[:2]
            result.append(dict(category=first, similarity=values[first],
                               gap=values[first]-values[second], runner_up=second,
                               description=self.texts[row.index(max(row))]))
        return result

    def predict(self, image):
        """对一张图编码，不使用文件名或标注。"""
        return self.batch([image])[0]

    def batch(self, images):
        """批量编码裁剪图，复用已计算的文本特征。"""
        import torch
        with torch.no_grad():
            x = torch.stack([self.preprocess(im) for im in images]).to(self.device)
            return self.match(torch.nn.functional.normalize(
                self.model.encode_image(x).float(), dim=-1))


def verify_boxes(result, image, verifier):
    """复核框内物品。只拦截冲突，不允许图文匹配绕过原有拒识。"""
    objects = result["objects"]
    for start in range(0, len(objects), 12):
        group = objects[start:start+12]
        crops = [image.crop(crop_box(o["xyxy"], image.size)) for o in group]
        for obj, match in zip(group, verifier.batch(crops)):
            obj["semantic"] = match
            desc = match["description"]
            bucket = any(word in desc for word in ("bucket", "pail", "paint can"))
            if bucket:
                tip = "外观像桶状容器，请核实原装物和残留。疑似油漆桶请勿按饮料瓶回收。"
            elif match["category"] == UNKNOWN:
                tip = "框内可能有非垃圾物品或成分不明，需人工确认。"
            elif obj["category"] != UNKNOWN and match["category"] != obj["category"]:
                tip = "检测与框内图文复核类别不一致，请单独拍摄确认。"
            elif obj["label"] in ("PET_Bottle", "Plastic_bottle", "plastic bottle") and "bottle" not in desc:
                tip = "框内外观不支持瓶类判断，请核实物品类型。"
            else:
                continue
            obj.update(review=True, identified=False, category=UNKNOWN,
                       item="疑似桶状容器" if bucket else UNKNOWN, tip=tip)


def predict(models, image, semantic=None):
    """执行三个正式模型的推理并单独保留投票明细。"""
    start = time.perf_counter()
    votes = [dict(model=m.name, **m.predict(image)) for m in models]
    result = decide(votes, semantic.predict(image) if semantic else None)
    result['ms'] = (time.perf_counter() - start) * 1000
    return result


def finalize_objects(result):
    """待复核框的最终类别统一拒识，保留原始分类预测用于复盘。"""
    for obj in result["objects"]:
        if obj.get("review") or not obj.get("identified"):
            obj["category"] = UNKNOWN
        obj["accepted"] = obj["category"] != UNKNOWN
    accepted = sum(o["accepted"] for o in result["objects"])
    if not accepted:
        result["status"] = UNKNOWN
    elif accepted < len(result["objects"]):
        result["status"] = "部分物品无法判断"
