"""两阶段迁移、指数移动平均、断点和训练曲线。"""

import math
import copy
import torch


def stage(model, head, opt, epoch, total, cfg):
    """先固定特征及 BN 统计，再解冻并使用分组学习率。"""
    frozen = min(cfg["freeze_epochs"], total - 1)
    warm = min(cfg["warmup_epochs"], total)
    factor = (
        epoch / max(1, warm)
        if epoch <= warm
        else 0.05
        + 0.95 * (1 + math.cos(math.pi * (epoch - warm) / max(1, total - warm + 1))) / 2
    )
    model.requires_grad_(epoch > frozen)
    model.train(epoch > frozen)
    head.requires_grad_(True)
    head.train()
    opt.param_groups[0]["lr"] = 0.0 if epoch <= frozen else factor * cfg["backbone_lr"]
    opt.param_groups[1]["lr"] = factor * cfg["head_lr"]
    return "head" if epoch <= frozen else "finetune"


class Average:
    """用滑动平均模型验证，并保存与指标对应的权重。"""

    def __init__(self, model):
        """复制模型参数和缓冲区，禁用梯度。"""
        self.net = copy.deepcopy(model).requires_grad_(False).eval()
        self.steps = 0

    @torch.no_grad()
    def update(self, model, decay):
        """前期缩短平均窗口，非浮点缓冲区原样同步。"""
        self.steps += 1
        rate = min(decay, self.steps / (self.steps + 10))
        live = model.state_dict()
        for key, t in self.net.state_dict().items():
            if t.is_floating_point():
                t.lerp_(live[key], 1 - rate)
            else:
                t.copy_(live[key])


def checkpoint(data, path):
    """同一文件系统写临时文件后替换，避免中断损坏上轮断点。"""
    tmp = path.with_suffix(".writing")
    torch.save(data, tmp)
    tmp.replace(path)


def plot(history, run):
    """无图形桌面时生成损失、验证指标及学习率曲线。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    epochs = [r["epoch"] for r in history]
    for ax, cols, title in zip(
        axes,
        [
            ["train_loss", "val_loss"],
            ["accuracy", "macro_f1"],
            ["head_lr", "backbone_lr"],
        ],
        ["Cross entropy", "Validation", "Learning rate"],
    ):
        for col in cols:
            ax.plot(epochs, [r[col] for r in history], ".-", label=col)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.2)
        ax.legend()
    axes[1].set_ylim(0, 1.02)
    fig.savefig(run / "curves.png", dpi=130)
    plt.close(fig)
