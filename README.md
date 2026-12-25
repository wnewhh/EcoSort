# EcoSort 智能垃圾分类系统

按[上海市生活垃圾分类投放指引（2024 版）](https://lhsr.sh.gov.cn/srgl/20240806/40b9feaa-53db-472f-8a6b-2c3cf0465def.html)输出四类建议。单物品用 EfficientNet-B0，多物品用 YOLO11n。证据不足时提示人工确认。以下命令都在项目根目录执行。

## 直接运行

Ubuntu、Python 3.8.10、PyTorch 2.0.0、torchvision 0.15.1。使用独立环境，已有匹配的 CUDA 版 PyTorch 可保留。课程提交包自带三份分类权重和增强版 YOLO 权重。GitHub 仅存代码和配置，默认从 AutoDL 数据盘加载已有模型。

```bash
python -m pip install -r requirements-train.txt -r requirements-web.txt
bash launch.sh
```

浏览器访问 http://127.0.0.1:8501 。AutoDL 用户先在本机执行 `ssh -L 8501:127.0.0.1:8501 -N -p 端口 root@主机`。上传 JPG、PNG、WebP（≤12 MB）或开启摄像头。可用空桌面、模糊图片和无效文件检查异常提示。

选用 CLIP 或 DeepSeek 时先执行 `ECOSORT_PYTHON="$(command -v python)" bash scripts/open.sh install`（AutoDL）。运行 `bash launch.sh review` 或 `bash launch.sh cloud`。云端在终端隐藏输入密钥，点击后才发送图片，按 Token 计费。无 GPU 时用 `ECOSORT_DEVICE=cpu bash launch.sh cloud`。

## 统一测试

```bash
python tests/run.py unit       # 自动化测试，无须数据和权重
python tests/run.py records    # 提交包离线复算，不运行模型
python tests/run.py --help     # 查看全部入口
```

提交包的 `records/splits` 包含四分类三份清单。train、val 由训练记录的有序哈希与清洗清单匹配，test 来自原封存清单。`records/fixed` 保存原测试清单、逐图预测及指标。`artifacts/cls` 与 `artifacts/det` 保存运行所需权重。原始训练图片与密钥不随包分发。

固定测试共 4,031 张，EfficientNet-B0 准确率 98.31%，Macro-F1 96.05%。独立常规图答对 23/42，异常图拒识 10/20。YOLO 增强版验证 mAP50 为 85.5%。上述成绩不包含云端复核。

## 从原始数据复现（AutoDL）

已完成训练或封存的目录请直接使用，重做实验须另建空目录。原始归档放在 `EcoSort_Data/manual`，另需有害垃圾包 EcoSort_Hazard_Review.zip。检测扩展的 edith.zip、waste.zip 放在 `EcoSort_Detection_v2/manual`。各来源版本和许可见 [数据来源](docs/sources.md)。

```bash
export ECOSORT_PYTHON="$(command -v python)"
D=/root/autodl-tmp/EcoSort_Data
V=${D}_v2
python scripts/download.py kaggle --archive "$D/manual/garbage-classification.zip"
python scripts/download.py realwaste --archive "$D/manual/realwaste.zip"
python scripts/download.py roboflow --archive "$D/manual/roboflow.zip"
bash scripts/v2.sh prepare --archive "$D/manual/EcoSort_Hazard_Review.zip"
bash scripts/v2.sh auto
bash scripts/v2.sh freeze-auto
python scripts/train_cls.py --root "$V" --task four --epochs 35 --batch 16 --workers 2 --device 0
python scripts/train_det.py --root "$V" --batch 4 --workers 2 --device 0
TACO=0 bash scripts/boost.sh full
```

补充数据需自行取得使用权限。正式复现实验还需相同原图、历史试跑排除记录和划分配置。训练从 ImageNet 和 yolo11n.pt 预训练权重开始，随机种子 42。实际训练参数以 `records/experiment.json` 与两版检测的 args.yaml 为准。

```bash
# 仅对新的正式实验执行一次。按验证集锁定模型和门槛后才可评估测试集。
python tests/run.py lock --root "$V"
python tests/run.py fixed --root "$V" --device cpu
python tests/run.py check --root "$V" --captures "$D/self_collected"
python tests/run.py external --root "$V" --captures "$D/self_collected" --device cpu
```

独立图片按 single/{recyclable,hazardous,wet,dry} 和 abnormal/{non_waste,no_subject,ambiguous} 组织，填写 scenes.csv。检测图册、亮度配对和复核参数分别用 `python tests/run.py gallery --help`、`brightness --help` 和 `guarded --help` 查看。勿用测试结果调参。

分类基于 [TorchVision](https://github.com/pytorch/vision)，检测基于 [Ultralytics](https://github.com/ultralytics/ultralytics)，训练框辅助标注使用 [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) 与 [SAM](https://github.com/facebookresearch/segment-anything)。项目实现了清洗分组、上海规则、训练对比、拒识、复核和网页交互。
