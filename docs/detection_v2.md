# 独立 YOLO11n 增强版

仅在离线制备训练数据时使用 Grounding DINO 和 SAM。部署只加载增强版 best.pt，输出细类、坐标和置信度，无需分类模型。识别“电池”不能说明电池化学类型，识别“药品”不能判断过期。目录与当前分类和五类检测实验分开。

## 1　AutoDL 安装

已完成 v2 封存后执行。建议等 GPU 空闲再跑自动标注。使用单独的依赖目录复用已安装的 torch、torchvision 和 ultralytics，不重装 CUDA 依赖。

```bash
cd /root/autodl-tmp/EcoSort
git pull --ff-only origin main
source /root/.virtualenvs/EcoSort/bin/activate
export D=/root/autodl-tmp/EcoSort_Detection_v2
mkdir -p "$D/sources"
python -m pip install --target "$D/annotation_lib" --no-deps -r requirements-annotate.txt
export PYTHONPATH="$D/annotation_lib${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch, transformers, ultralytics; print(torch.__version__, torch.cuda.is_available(), transformers.__version__,ultralytics.__version__)'
```

若已安装过上述库可跳过安装。重新打开终端时再次设置 D、PYTHONPATH 和激活环境。依赖文件是在已装 requirements-train.txt 的环境上增装。遇到缺少 Python 包可按报错安装到同一 target。

## 2　获取自动框

```bash
python -u scripts/auto_boxes.py --per-label 1
python -u scripts/auto_boxes.py --per-label 100
cat "$D/annotation_summary.json"
```

每个有配置的原始细类按 SHA-256 排序取前 N 张训练图。1 用于连通测试，100 用于第一轮扩充，0 遍历所有配置细类。每张图一个 JSON，未命中也缓存。原命令可断点续跑。合并时读取本目录全部累积缓存，调小 N 不会撤销已生成记录。修改阈值、配置、数据版本或教师权重时请为三个入口传相同的全新 --work 目录。

首次自动从 Hugging Face 获取约 1 GiB 的 safetensors 权重，可设置 HF_HOME 到数据盘。离线时用 --models /绝对路径/模型根目录，其下保留 IDEA-Research/grounding-dino-tiny 和 facebook/sam-vit-base 两级目录，分别放对应版本的 model.safetensors、配置、预处理文件及 DINO 分词器文件。不要把权重或密钥提交到代码仓库。

## 3　可选的带框数据

只使用自动框时直接跳过本节，程序仍保留原 Roboflow 训练和验证框。若有以下下载包，先解压到对应目录再构建。只建实际使用的目录，每个目录仅放一个版本。保存来源、版本、授权和署名要求，勿把数据上传 GitHub。

| 路径（相对 D） | 格式 | 来源 |
|---|---|---|
| sources/edith | YOLOv8 Object Detection 导出 | [EDITHv2](https://universe.roboflow.com/amethyst-yhmds/edithv2-r1efd) |
| sources/waste | YOLOv8 Object Detection 导出 | [Waste](https://universe.roboflow.com/waste-mgecv/waste-c8x8v) |
| sources/taco | 官方 COCO annotations.json 及实际图片 | [TACO](https://github.com/pedropro/TACO) |

Roboflow 的 data.yaml 旁为 train/images、train/labels、valid/images、valid/labels。忽略 test，优先选择未做离线增强的版本。TACO 要保留 annotations.json 中 file_name 指向的 batch_*/图片路径，只有代码仓库或 JSON 时需按官方说明先下载图片。加载时按名称映射，额外类别和无法使用的标注计入 skipped。不混用 YOLO 分割多边形与检测框。

## 4　构建并训练

```bash
python -u scripts/detection_data.py --version expanded
cat "$D/datasets/expanded/summary.json"
python -u scripts/yolo_expanded.py train --version expanded --batch 4 --device 0
```

同名构建不会覆盖。如新增来源或继续自动标注，改用 --version expanded2 同时传给构建和训练。默认从 yolo11n.pt 开始，可用 --weights 指定自己保存的可信 COCO 权重。默认 640、50 轮上限，使用原训练配置中的早停参数与种子 42。若显存不足，先停止额外任务或减小 batch。只读取训练和验证部分。权重在 D/runs/版本名_时间戳/weights/best.pt。

- datasets/版本名/data.yaml 决定实际类别及 ID，仅启用训练中有框的类别。不同版本请按名称对照。配置表中的细类数量不代表最终训练覆盖数。
- manifest.json 记录源路径、原始图像摘要、框、关联组、训练副本摘要。pseudo 为 true 表示自动框，其中含提示词、DINO 分数和 SAM 质量估计。excluded.json 记录查重隔离等原因。
- summary.json 中 boxes 是框数，images 是图片数，pseudo_images 是自动标注图片数。without_validation 中的类没有独立验证框，不能声称这些类取得了已验证精度。不要将扩充验证集的总体 mAP 与原五类验证集直接比较。

## 5　单张新图多目标推理

```bash
BEST=$(ls -t "$D"/runs/expanded_*/weights/best.pt | head -1)
python scripts/yolo_expanded.py predict --weights "$BEST" --image /root/autodl-tmp/demo.jpg
```

使用独立开发照片替换示例路径。D/predictions 下生成 boxes.jpg 和 objects.json。图中显示英文类名，JSON 含中文名称和像素角点。默认展示阈值 0.35 是初始值，如需调优仅使用验证数据。

## 方法与边界

[Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 根据原始标签限定文本提示。保留完整短语匹配、默认检测分数至少 0.40 的框，使用 IoU 0.5 的非极大值抑制。[SAM ViT-B](https://huggingface.co/facebook/sam-vit-base) 用提示框生成掩码。过滤低质量、过大、过小或与定位结果偏差大的掩码，用外接矩形生成 YOLO 坐标。模型版本固定在 scripts/auto_boxes.py，调用 [Transformers](https://github.com/huggingface/transformers/tree/v4.44.2) 与 [Ultralytics](https://github.com/ultralytics/ultralytics/tree/v8.3.40)。本项目实现提示词映射、几何筛选、缓存、来源隔离、格式转换与训练前校验。自动框可能漏标、错标，特别是混合垃圾场景、材质难判或只有部分目标符合提示时。普通瓶子、塑料瓶和 PET 瓶等来源标签粒度不同，可能互相混淆。

原训练与验证成员保持不变。仅用封存清单中的哈希比对全部基线，不读取原测试图或原测试标注。新增数据按 SHA-256、pHash 汉明距离不超过 6 和 Roboflow 衍生文件标识合并关联组，与基线重复或跨新增训练/验证分区的关联组隔离。无原始划分的 TACO 用组摘要稳定分配约 80% 训练和 20% 验证，不产生新测试集。自动框只由原训练部分生成。无法保证发现所有同物异角度图片。新增类别未来需使用独立的真实标注做最终评估。
