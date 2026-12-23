"""检查当前解释器中的 PyTorch 和 GPU 状态。"""


def main():
    """仅打印设备信息，不启动训练。"""
    import torch
    print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
    print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU 模式")
