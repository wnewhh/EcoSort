# EcoSort 智能垃圾分类系统

EcoSort 支持图片上传、摄像头采样和手动拍照。单物品模式预测可回收物、有害垃圾、湿垃圾、干垃圾，多物品模式用 YOLO11n 标出物品位置和名称。网页依据[上海市生活垃圾分类投放指引（2024 版）](https://lhsr.sh.gov.cn/srgl/20240806/40b9feaa-53db-472f-8a6b-2c3cf0465def.html)给出投放条件。证据不足时提示人工确认，“无法判断”属于拒识状态。

| 我想做什么 | 准备材料 | 阅读顺序 |
|---|---|---|
| 运行网页演示 | 克隆仓库，安装依赖即可 | 第 2、3 节 |
| 核对实验指标 | 本地实验记录 records，无需 GPU 和原图 | 第 2、6 节 |
| 从头训练并评估 | GitHub 源码、指定数据归档、GPU | 第 2、4、5、6 节，再看第 3 节 |

**仓库包含三种分类模型和增强版 YOLO11n 的训练权重。** 本地识别无需重新训练、下载原始数据或提供 API 密钥。原始图像、完整实验清单、私有凭证和 API 密钥不随仓库分发。

## 1. 项目文件目录

以下列出主要文件和入口。命令都从含有 `launch.sh` 的项目根目录执行。

```text
EcoSort/
├── README.md                     安装、演示、训练和评估
├── launch.sh                     网页启动入口
├── requirements.txt              数据处理依赖
├── requirements-train.txt        训练依赖，已包含基础依赖
├── requirements-web.txt          Streamlit 网页依赖
├── requirements-annotate.txt     自动框标注依赖，由 boost.sh 安装
├── requirements-open.txt         可选复核依赖，由 open.sh 安装
├── configs/
│   ├── datasets.yaml             数据版本、归档校验值及类别
│   ├── shanghai.yaml             原始细标签到上海四类的映射
│   ├── train.yaml                训练默认值，命令行参数优先
│   ├── detection_v2.yaml         检测类别、来源映射和自动标注提示
│   └── visual_rules.json         物品名称与投放规则
├── scripts/
│   ├── download.py               下载或导入本地归档
│   ├── inspect_dataset.py        检查目录、类别和样本数
│   ├── clean_dataset.py          解码检查、冲突记录、重复检测
│   ├── split_dataset.py          分层分组划分
│   ├── validate_splits.py        检查交集并封存划分
│   ├── v2.sh                     串联补充数据、清洗、映射和封存
│   ├── train_cls.py              三种分类模型的迁移学习
│   ├── train_det.py              基础版 YOLO11n
│   ├── boost.sh                  检测扩类、自动标注和增强版训练
│   ├── capture.py                建立独立场景目录和标注表
│   ├── restore_models.py         还原权重并校验文件完整性
│   ├── recognition.py            分类推理和验证集阈值
│   ├── deepseek_review.py        可选云端复核
│   └── app.py                    网页交互
├── tests/
│   ├── run.py                    统一测试与评估入口
│   ├── assessment/               固定测试、独立场景、亮度与记录核验
│   └── test_*.py                 自动化测试
├── web/                          摄像头组件、网页样式和图册模板
├── docs/                         数据来源、许可及专项实验说明
├── artifacts/                    项目权重、校验清单和验证集分数
└── records/                      本地可选，存放划分、指标与预测
```

## 2. 安装与自检

以下使用 Ubuntu 或 AutoDL 的 JupyterLab 终端。训练环境为 Python 3.8.10、PyTorch 2.0.0、torchvision 0.15.1、RTX 4090。正式日志记录的 PyTorch 构建为 cu117。

**获取代码。** 首次克隆执行以下命令。已有 AutoDL 仓库时进入原目录，确认无本地冲突后用 `git pull --ff-only origin main` 更新。

```bash
cd /root/autodl-tmp
git clone -b main https://github.com/wnewhh/EcoSort.git
cd EcoSort
```

**选择环境。** 已有项目环境执行 `source /root/.virtualenvs/EcoSort/bin/activate`。新环境可执行以下两行，需预先安装 Python 3.8 和 venv。

```bash
python3.8 -m venv .venv
source .venv/bin/activate
```

**安装和检查。** 每次打开新终端都要重新激活环境并设置 ECOSORT_PYTHON。已有匹配的 GPU 版 PyTorch 可保留。

```bash
export ECOSORT_PYTHON="$(command -v python)"
python -V
python -m pip install -r requirements-train.txt -r requirements-web.txt
python tests/run.py gpu
python tests/run.py unit
```

单元测试应以 `OK` 结束。CPU 可以运行网页和离线核验。若要执行下文的 GPU 训练，先确认设备检查打印出显卡名称。

## 3. 启动网页

在项目根目录启动，默认读取 `artifacts/cls` 和 `artifacts/det`。首次启动时脚本自动合并 ResNet18 和 EfficientNet-B0 的分片，按照 [models.json](artifacts/models.json) 核对四份权重的 SHA-256。请预留至少 65 MB 可用空间，不要单独下载某个分片。只想验证模型文件时执行 `python scripts/restore_models.py`。

```bash
bash launch.sh
```

| 本地模型 | 用途 | 项目文件 |
|---|---|---|
| EfficientNet-B0 | 默认单模型四分类 | `efficientnet_b0/best.pth`，首次启动从 3 个分片还原 |
| ResNet18 | 残差网络基线 | `resnet18/best.pth`，首次启动从 8 个分片还原 |
| MobileNetV3-Small | 轻量分类 | `mobilenet_v3_small/best.pth` |
| YOLO11n 增强版 | 多物品检测与定位 | `artifacts/det/runs/boost_*/weights/best.pt` |

分类模型位于 `artifacts/cls/runs/formal/four_*/`。comparison.csv 用于读取模型排名，val_predictions.csv 仅保留验证真值、预测类别与分数，用于还原拒识门槛。请保持文件层级。仅加载来自可信项目的模型文件。

**使用自己训练的权重。** 若已有 AutoDL 训练结果，用下列命令替代上面的启动命令。指定的目录要包含 runs。若要切回仓库权重，请先执行 `unset ECOSORT_DATA ECOSORT_DET`。

```bash
ECOSORT_DATA=/root/autodl-tmp/EcoSort_Data_v2 ECOSORT_DET=/root/autodl-tmp/EcoSort_Detection_v2 bash launch.sh
```

本机打开 http://127.0.0.1:8501 。若服务在 AutoDL 上，在**自己电脑的终端**另开 SSH 隧道，将端口和主机替换成实例登录信息，保持两个终端运行。

```bash
ssh -L 8501:127.0.0.1:8501 -N -p "SSH端口" "root@SSH主机"
```

- 单物品选 EfficientNet-B0，上传一张清晰照片，观察四类分数、投放条件及 Grad-CAM。支持 JPG、PNG、WebP，单张不超过 12 MB。
- 多物品选 YOLO11n 增强版，检查编号框、物品名和候选类别。未检测到的物品无法进入后续复核。
- 上传损坏文件可检查错误提示。空桌面、模糊图可观察拒识，也可能被高分误接收。按 Ctrl+C 停止服务。
- 可选扩展先执行 `bash scripts/open.sh install`，再任选 `bash launch.sh review`（首次下载 CLIP）或 `bash launch.sh cloud`（DeepSeek）。云端模式在终端隐藏输入密钥，手动点击后才发送图片并按 Token 计费。没有 GPU 时用 `ECOSORT_DEVICE=cpu bash launch.sh cloud`。

## 4. 从原始数据建立新实验

**已有正式划分时跳过本节。** 建议用新数据目录，避免修改历史结果。以下变量在同一终端中使用。新开终端时重新执行本段，确保后续的 $D、$V 指向正确位置。只创建两个 manual 目录，目标 V 由 prepare 首次创建。

```bash
export ECOSORT_SOURCE=/root/autodl-tmp/EcoSort_Data
export ECOSORT_V2="${ECOSORT_SOURCE}_v2"
export ECOSORT_DET=/root/autodl-tmp/EcoSort_Detection_v2
D="$ECOSORT_SOURCE"
V="$ECOSORT_V2"
export ECOSORT_DATA="$V"
mkdir -p "$D/manual" "$ECOSORT_DET/manual"
df -h /root/autodl-tmp
```

### 4.1 准备归档

| 来源与用途 | 放置路径 |
|---|---|
| [Kaggle Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)，12 类物品 | `$D/manual/garbage-classification.zip` |
| [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste)，9 类真实场景 | `$D/manual/realwaste.zip` |
| [Waste Detection v2](https://universe.roboflow.com/ecosifttrain/waste-detection-ri1v4/dataset/2)，五类包装框 | `$D/manual/roboflow.zip` |
| [Garbage265 指定版本](https://huggingface.co/datasets/fritz1024/garbage265-classification/tree/0c4ded172264068ec61a886c1f618cfddf3ca2ae)，四类有害垃圾候选 | `$D/manual/EcoSort_Hazard_Review.zip` |
| [EDITHv2 v3](https://universe.roboflow.com/amethyst-yhmds/edithv2-r1efd/dataset/3)，仅增强检测 | `$ECOSORT_DET/manual/edith.zip` |
| [Waste v2](https://universe.roboflow.com/waste-mgecv/waste-c8x8v/dataset/2)，仅增强检测 | `$ECOSORT_DET/manual/waste.zip` |

Roboflow 选择 YOLOv8 检测格式。前三项也可在下方对应命令中省略 `--archive` 及其路径，使用在线下载，Kaggle 和 Roboflow 需按来源配置凭证。许可与版本差异见[来源记录](docs/sources.md)。

**复现限制。** 有害垃圾包是另外整理的指定归档，包含 1,029 张唯一图片，脚本会核验其哈希。公开数据集整包不能直接改名使用。项目未附该原始归档。缺少归档时仍可运行单元测试和网页演示，无法按下列流程重建相同四分类数据。历史试跑排除记录也会影响划分，增强检测缺少完整逐图入库清单。

### 4.2 导入、清洗与封存

```bash
python scripts/download.py kaggle --root "$D" --archive "$D/manual/garbage-classification.zip"
python scripts/download.py realwaste --root "$D" --archive "$D/manual/realwaste.zip"
python scripts/download.py roboflow --root "$D" --archive "$D/manual/roboflow.zip"
python scripts/inspect_dataset.py --root "$D"
python scripts/check_hazard.py --root "$D" --archive "$D/manual/EcoSort_Hazard_Review.zip"
bash scripts/v2.sh prepare --archive "$D/manual/EcoSort_Hazard_Review.zip"
bash scripts/v2.sh auto
python scripts/experiment.py --root "$V"
```

检查 `$V/metadata/cleaning_summary.json` 和 `$V/splits/split_report.json`。本次记录为 31,241 张原图、31,194 张保留图。排除 9,920 张检测图和 945 张类型不明的电池图后，四分类共 20,329 张。数字仅用于核对版本，勿为匹配数量删图。

按 SHA-256 去重，并将感知哈希距离不超过 6 的关联图放在同一组。使用种子 42 按组分层，接近 6∶2∶2。自动映射保留条件标签，关联组也不能保证识别所有同物异角度照片。确认各集合路径、哈希及分组无交叉后执行一次封存。

```bash
bash scripts/v2.sh freeze-auto
ls "$V/splits/"{train,val,test,seal}.json
```

## 5. 模型训练

### 5.1 单物品四分类

```bash
python scripts/train_cls.py --root "$V" --task four --epochs 35 --batch 16 --workers 2 --device 0
```

程序依次训练 ResNet18、EfficientNet-B0、MobileNetV3-Small。首次运行需要获取 ImageNet 预训练权重。输入 224×224，前两轮冻结主干，随后全网络微调。AdamW 分类头学习率 0.001，主干 0.0001，早停耐心值 7。按验证集 Macro-F1 选模。

结果位于 `$V/runs/formal/four_*/`。查看 experiment.json 的 options 核对实际参数，comparison.csv 对比三模型。每个模型目录保留 best.pth、history.csv 和 val_predictions.csv。

### 5.2 多物品检测（可选）

基础版从 yolo11n.pt 微调五类包装。首次运行需联网获取预训练权重，也可通过 `--weights` 指定本地文件。

```bash
python scripts/train_det.py --root "$V" --epochs 50 --batch 4 --workers 2 --device 0
```

增强版使用第 4 节的两个扩展归档和分类训练图生成的自动框。以下命令按本次实验关闭 TACO，先下载教师权重，再明确指定本地目录。单卡建议依次执行，避免重复启动。

```bash
bash scripts/boost.sh check
bash scripts/boost.sh models
TACO=0 MODEL_DIR="$ECOSORT_DET/teachers" bash scripts/boost.sh full
```

基础版结果在 `$V/runs/formal/yolo11n_*/detect/`，增强版在 `$ECOSORT_DET/runs/boost_*/`。查看 results.csv 和 weights/best.pt。仓库只提供增强版检测权重，基础版需自行训练。

## 6. 统一测试与结果核对

**已有实验记录时复算。** 仅克隆代码和模型的用户可跳过这一步。 无需重新训练。下列命令核对三份分类清单及逐图预测，复算指标，不运行模型。原记录在 `records/splits`、`records/fixed` 和 `records/yolo_v2`。训练与验证清单按训练记录中的有序哈希匹配还原，测试清单来自封存记录。

```bash
python tests/run.py --help
python tests/run.py records
```

**新训练的实验。** 三个分类模型都完成后，用验证集锁定模型和阈值，再执行固定测试。不要根据测试表现修改参数、拒识门槛或模型选择。

```bash
python tests/run.py lock --root "$V"
python tests/run.py fixed --root "$V" --device cpu
```

查看 `$V/evaluation/protocol.json` 和 `$V/evaluation/fixed/<模型名>/` 中的 summary.json、classes.csv、confusion.csv、predictions.csv。

**独立场景。** 先运行 `python scripts/capture.py --root "$V"`，按下表放入图片。独立图不参与训练或阈值调整。

| 相对 $V/self_collected 的目录 | 内容 |
|---|---|
| `single/{recyclable,hazardous,wet,dry}/` | 每类至少 10 张，单个主要物品 |
| `abnormal/{non_waste,no_subject,ambiguous}/` | 非垃圾、无主体、难判断合计至少 20 张 |
| `multi/images/`、`multi/labels/` | 可选多物品图片与标注，单独评估 |

```bash
python tests/run.py template --root "$V"
# 此时先填写 self_collected/scenes.csv 的 scene_id、lighting、background，再继续
python tests/run.py check --root "$V"
python tests/run.py external --root "$V" --device cpu
```

独立结果在 `evaluation/single` 和 `evaluation/abnormal`。亮度配对、检测图册与本地复核分别用 `python tests/run.py brightness --help`、`gallery --help`、`guarded --help` 查看输入要求。

## 7. 实验结果

固定测试使用相同的 4,031 张图片。分类结果按拒识前的最高分类别统计。单图耗时在 x86_64 CPU 上预热 5 次后测量，含预处理、前向与 Softmax，不含读取和解码。

| 模型 | Accuracy | Macro-F1 | 平均耗时 | 独立常规图 |
|---|---:|---:|---:|---:|
| ResNet18 | 97.20% | 93.32% | 53.26 ms | 23/42 |
| EfficientNet-B0 | 98.31% | 96.05% | 36.06 ms | 23/42 |
| MobileNetV3-Small | 97.92% | 95.05% | 10.09 ms | 21/42 |

EfficientNet-B0 原门槛拒识 10/20 张异常图。增强版 YOLO11n 在 2,065 张验证图上的 mAP50 为 85.5%，mAP50–95 为 65.5%。这些结果不含 DeepSeek，也不代表网页组合策略的准确率。

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| 归档哈希不一致 | 核对下载版本、格式和文件完整性，保留原件。不要修改校验值绕过检查。 |
| prepare 提示目标已存在 | 已准备完成则继续 auto 或直接使用封存结果。重新实验需指定新目录，并同步更新 V 和 ECOSORT_DATA。 |
| 找不到分类或检测权重 | 核对运行目录层级。运行 `python scripts/restore_models.py`，检查文件完整性。检查环境变量是否指向旧目录。 |
| 页面无法打开 | 查看启动终端，确认 SSH 隧道两端端口一致。端口冲突时用 `ECOSORT_PORT=8502 bash launch.sh` 并同步修改隧道。 |
| 云端或自动标注网络超时 | 本地四分类不依赖云端。增强训练先完成教师权重下载，检查网络和剩余磁盘空间。 |

## 开源依赖与项目实现

分类基于 [TorchVision](https://github.com/pytorch/vision)，检测基于 [Ultralytics](https://github.com/ultralytics/ultralytics)，训练框辅助标注使用 [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) 与 [SAM](https://github.com/facebookresearch/segment-anything)。项目实现跨来源清洗分组、地区映射、迁移学习对比、检测类别扩充、拒识评估和网页交互。
