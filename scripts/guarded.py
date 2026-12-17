"""四分类之外的拒识决策。只使用训练好的模型以及原验证门槛。"""
import time
from collections import Counter
from common import ROOT, read, digest
from item_display import UNKNOWN
from open_vocab import HOME, HASH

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
                               gap=values[first]-values[second]))
        return result

    def predict(self, image):
        """对一张图编码，不使用文件名或标注。"""
        import torch
        with torch.no_grad():
            x = self.preprocess(image).unsqueeze(0).to(self.device)
            return self.match(torch.nn.functional.normalize(self.model.encode_image(x).float(),dim=-1))[0]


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
