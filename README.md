# EcoSort 智能垃圾分类系统

《神经网络与深度学习》课程项目。根据[上海市生活垃圾分类投放指引（2024 版）](https://lhsr.sh.gov.cn/srgl/20240806/40b9feaa-53db-472f-8a6b-2c3cf0465def.html)，识别可回收物、有害垃圾、湿垃圾和干垃圾。证据不足时提示“无法判断”。物品类别与是否符合投放条件分开显示。

## 运行网页

已有 AutoDL 环境和训练权重时，在 JupyterLab 终端运行以下命令。

```bash
cd /root/autodl-tmp/EcoSort
source /root/.virtualenvs/EcoSort/bin/activate
git pull --ff-only origin main
bash scripts/deepseek.sh
```

在终端隐藏输入官方 API Key。保持终端运行，通过 SSH 转发 8501 端口后在电脑访问 http://localhost:8501 。不要把密钥写入代码、截图或报告。停止服务按 Ctrl+C。只用本地模型可运行 `bash scripts/open.sh start`，启用本地 CLIP 复核用 `bash scripts/open.sh review`。

| 任务 | 选择 | 如何读结果 |
|---|---|---|
| 单物品 | DeepSeek + EfficientNet-B0 | 本地模型给四类分数，云端辨认物品并说明依据。高分明显领先时先显示类别，投放条件另行核实。 |
| 多物品 | YOLO11n 增强版 + DeepSeek | 按编号看检测框和局部图。每次最多复核六个目标。 |
| 连续采样 | 本地分类或检测模型 | 允许摄像头权限，每 5 秒、10 秒或手动识别一帧。 |

云端仅在点击按钮后发送图片，按 Token 计费。上传 JPG、PNG 或 WebP，文件不超过 12 MB。避开人脸和敏感信息。[调用、计费与拒识规则](DEEPSEEK.md)

## 复现实验

原环境为 Ubuntu、Python 3.8.10、PyTorch 2.0.0、RTX 4090。先准备与驱动匹配的 PyTorch 和 torchvision。首次安装在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
bash scripts/web.sh install
bash scripts/open.sh install
python -m unittest discover -s tests -v
```

训练数据和模型权重不在 GitHub。已有实验结果的用户请跳过重新训练。缺失权重或验证预测文件时，相应模型不会出现在网页菜单。

| 路径（相对 /root/autodl-tmp） | 用途 |
|---|---|
| EcoSort_Data/manual | 原始归档与有害垃圾补充包 |
| EcoSort_Data_v2/metadata、splits | 映射、清洗记录、分组与固定清单 |
| EcoSort_Data_v2/runs/formal/four_*/ | comparison.csv、各模型 best.pth 和 val_predictions.csv |
| EcoSort_Detection_v2/manual | edith.zip 和 waste.zip |
| EcoSort_Detection_v2/runs/*/weights/best.pt | 增强版检测模型 |

按[数据来源与许可](docs/sources.md)、[数据准备](docs/JupyterLab.md)和[四分类实验](docs/v2.md)准备原始归档，再按阶段运行。prepare 只适用于新目录。先检查分组和清单，再封存。封存后的测试集不参与选模和阈值调整。

```bash
bash scripts/v2.sh prepare
bash scripts/v2.sh auto
bash scripts/v2.sh freeze-auto
python scripts/train_cls.py --root /root/autodl-tmp/EcoSort_Data_v2 --task four --batch 16 --workers 2 --epochs 35 --device 0
TACO=0 bash scripts/boost.sh full
python scripts/evaluate.py --help
```

[检测扩充与自动标注](docs/boost.md) · [测试与独立场景评估](docs/demo.md) · [项目总结、指标及限制](ECOSORT_SUMMARY.md)

## 实验结论

在相同的 4,032 张验证图上，EfficientNet-B0 的 Accuracy 为 98.09%，Macro-F1 为 95.47%，据此选作主分类器。42 张独立图的拒识前准确率为 54.76%。4,031 张同源评估图的清单由训练记录重建，仍须核对原始测试清单。三组结果分别报告。

增强版 YOLO11n 在 2,065 张验证图上的 mAP50 为 85.5%，mAP50–95 为 65.5%。两版检测器类别与验证集不同。DeepSeek 负责补充物品信息和语义复核，尚无证据证明它提高了独立场景准确率。

## 实现与引用

分类使用 [TorchVision](https://github.com/pytorch/vision) 的 ImageNet 权重，检测使用 [Ultralytics](https://github.com/ultralytics/ultralytics)，自动标注使用 [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) 和 [SAM](https://github.com/facebookresearch/segment-anything)，本地复核使用 [CLIP](https://github.com/openai/CLIP)。项目实现了跨来源清洗、关联分组、分层划分、对照训练、拒识校准、物品裁剪、云端复核和 Streamlit 界面。数据及模型遵循各自许可。
