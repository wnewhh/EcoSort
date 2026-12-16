# EcoSort 迁移学习与目标检测
当前使用有害垃圾补充版时请先读 [第二版教程](v2.md)。本页保留原始 12 类试跑和自采拍摄说明。

## 先看数据状态

在 AutoDL 的 JupyterLab 终端执行。安装前确认已有 CUDA 版 torch。保留现有 GPU 环境，不使用 Work 的 CPU 轮子。默认数据目录是 /root/autodl-tmp/EcoSort_Data，可通过 ECOSORT_DATA 指定其他实验副本。

```bash
cd /root/autodl-tmp/EcoSort
git pull --ff-only origin main
source /root/.virtualenvs/EcoSort/bin/activate
python -c 'import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.is_available())'
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests -v
python scripts/experiment.py
python scripts/capture.py
```

如果缺少 splits/split_report.json，请先完成 [第一阶段](JupyterLab.md) 的清洗、划分和验证。已有封存时不要重建。experiment.py 报告训练与验证的样本数、待核对的近重复对数和缺少真实物品分组的记录数。单纯完成 inspect_dataset.py 不能证明可正式训练。

## 试跑与正式训练

```bash
bash scripts/run_train.sh parallel --pilot
```

单卡同时运行一个分类进程和一个检测进程，三个分类模型依次执行。首次运行会下载 ImageNet 权重、yolo11n.pt 及可能需要的字体。也可使用 python scripts/train_det.py --weights /绝对路径/yolo11n.pt --pilot。只加载可信权重。显存不足可改为 serial，或者仅执行 cls、det。单任务失败时并行脚本仍会等待另一任务，最后返回非零状态。不要用并行时长比较模型推理效率。

试跑仅 1 轮，分类每类至多训练 12 张、验证 6 张。检测按类别框数选小样本。所有试跑结果仅用于排查环境。后续若调整分组，务必从原始预训练权重重新开始，不能复用试跑权重或用草案指标选模。真实物品分组与近重复人工复核方法见第一阶段第 5 节。缺少真实 ID 时不能用逐图随机编号补齐，严格封存会拒绝运行，缺少真实编号时的复核冻结及披露要求详见第二版教程。未确认四分类前建议先保留草案或为四分类另开数据版本。

正式训练要求 splits/seal.json，默认 fine 在 Kaggle 12 类上比较。第一阶段联合划分保持不变，检测只用 Roboflow 的已清洗框，逐框按名称重新编码。检测图片复制到独立运行目录以防训练库写回原图，磁盘需预留一份检测集和模型空间。训练入口只读 train、val 清单，绝不生成供训练访问的测试路径。

```bash
bash scripts/run_train.sh parallel
# 单卡显存紧张时，改用下一条代替并行命令
CLS_BATCH=16 DET_BATCH=4 bash scripts/run_train.sh serial
# 只做正式四分类对比，需要先完成下节
TASK=four bash scripts/run_train.sh cls
```

训练参数见 configs/train.yaml。脚本入口默认批量 16 和 4，直接运行 Python 默认 32 和 8。分类采用 224 像素、训练增强、逆平方根类别频率加权交叉熵、AdamW、主干和新分类层分组学习率、余弦退火、CUDA 混合精度。验证集 Macro-F1 连续 7 轮未提高则提前停止，最多 35 轮。检测采用 COCO 预训练 YOLO11n，正式输入 640，最多 50 轮。种子 42，GPU 不保证逐位可复现。

结果位于数据目录 runs/pilot 或 runs/formal。分类包含 experiment.json、comparison.csv、每个模型的 best.pth、history.csv、val_predictions.csv 和 val_metrics.json。混淆矩阵行是真值，列是预测。检测输出 detect/weights/best.pt 和 detect/results.csv。所有比较均为验证结果，最终测试另行执行。演示可用一张额外开发图片，避免提前查看自采或测试数据。

```bash
python scripts/predict_cls.py /实际运行目录/resnet18 /开发样例/demo.jpg --target 0.90
```

阈值在对应验证集上确定，默认从达到 90% 接受样本准确率且至少接受 30 张的候选中选择覆盖最多者。验证样本少于 30 时要求全部接受。无可行阈值时全部提示人工确认。此规则不保证对未知物品有效。候选类别仅供诊断，accepted 为 false 时不能强制投放。12 类中的 Batteries 不推定电池化学类型，Trash 需人工确认。

## 四分类补充与审核

Kaggle 的电池和杂项不能直接填充有害和干垃圾真值。若需要补充，先获得可用于训练的图片与许可，在独立的未封存版本中保留原有 raw 三个来源，新增 raw/supplement/ 下的 insecticide、ointment、pills、nail_polish 子目录。仅放经审核的家庭废弃杀虫剂、废药膏、废药片、废指甲油。记录来源和许可，排除广告、外纸盒及无法判定的样本。原有候选包不能直接整体导入。新增来源时使用下列命令进行联合清洗，原目录和已有封存不得覆盖。

```bash
python scripts/labels_four.py supplement
CFG="${ECOSORT_DATA:-/root/autodl-tmp/EcoSort_Data}/metadata/extended.json"
python scripts/clean_dataset.py --config "$CFG"
python scripts/review.py
```

如果没有补充来源，上述三条 Python 命令可省略，并设 CFG="$PWD/configs/shanghai.yaml"。复核一律在封存前完成，勿根据预测结果更改标签。

1. 运行 python scripts/labels_four.py template，在 metadata/four_review.csv 中按图片填写 category 列，候选列只作提示。仅填写可回收物、有害垃圾、湿垃圾或干垃圾，不能确定时保留空白。每类建议至少 200 张，检查样本来源背景，避免有害类完全由商品白底图构成。
2. 执行 python scripts/labels_four.py submit。空白项不参与四类训练。原细类保留。按第一阶段记录真实分组及配对决策。
3. 以下命令使用同一规则配置。先检查是否已覆盖四类，再封存。确认表在封存时绑定哈希，后续禁止修改。已经封存且没有四分类确认表的数据仅能做原任务，需要新的四分类数据版本。

```bash
python scripts/split_dataset.py --config "$CFG" --seed 42
python scripts/validate_splits.py --config "$CFG"
python scripts/experiment.py
python scripts/validate_splits.py --config "$CFG" --seal
```

## 自采照片

运行 python scripts/capture.py 初始化 self_collected。重复执行不会覆盖标注。单物和异常采用独立照片，多物场景额外拍摄。不要把自采图放入 raw，不用自采集调参。

| 相对路径 | 内容 |
|---|---|
| single/recyclable、hazardous、wet、dry（均在 single 下） | 每类至少 10 张，尽量不同实物 |
| abnormal/non_waste、no_subject、ambiguous（均在 abnormal 下） | 在用物品、无主体、难判断，建议 7、6、7 张 |
| multi/images/M001.jpg | 每张 2–5 件，建议另拍 15–20 张，包含遮挡及光照变化 |
| multi/labels/M001.txt | 与照片同名，每个受支持目标一行 YOLO 框 |
| multi/classes.txt | 每行一个类别，行号从 0 开始 |
| multi/objects.csv | 全部目标的人工真值，包括模型暂不支持的物品 |
| scenes.csv | 相对路径、场景编号、光线、背景及备注 |

统一照片方向后再标注。示例 M001.jpg 宽 1000 高 800，PET 瓶框 (100,200) 到 (300,600)，罐框 (600,200) 到 (800,600)。在 multi/labels/M001.txt 填入以下内容，每行依次为类号、中心横纵坐标、宽、高，均按图像宽高归一化。

```text
2 0.200000 0.500000 0.200000 0.500000
0 0.700000 0.500000 0.200000 0.500000
```

multi/objects.csv 记录像素坐标及实际物品，同件实物跨图保留相同编号。以下是示例，不能作为真实记录。

```csv
file,object_id,item,category,xmin,ymin,xmax,ymax,occluded
M001.jpg,B01,PET_Bottle,可回收物,100,200,300,600,0
M001.jpg,C01,Can,可回收物,600,200,800,600,0
```

检测类别固定为 0 Can、1 HDPE、2 PET_Bottle、3 Plastic_wrapper、4 Tetrapak。纸巾、果皮等只记入 objects.csv 并作为超范围案例单独报告，不能硬套类别。用于五类标准检测评分的照片建议只拍这五类并完整标框。跨类挑战照片另设 scene_id 前缀 challenge。若要扩类，先另采训练标注，与这批评测图隔离。

## 开源参考与自主实现

- [TorchVision v0.15.1 分类参考](https://github.com/pytorch/vision/blob/v0.15.1/references/classification/train.py) 与 [许可](https://github.com/pytorch/vision/blob/v0.15.1/LICENSE)。调用官方模型与权重，参考其训练、验证及混合精度分离方式。
- [Ultralytics v8.3.40 DetectionTrainer](https://github.com/ultralytics/ultralytics/blob/v8.3.40/ultralytics/models/yolo/detect/train.py) 与 [AGPL-3.0 许可](https://github.com/ultralytics/ultralytics/blob/v8.3.40/LICENSE)。调用 YOLO 训练接口，部署、分发前复核许可要求。
- 项目自行实现分区校验、按类别重编码、样本筛选、差异学习率、指标计算、按验证集选模及拒识、自采模板和并行启动脚本。

## Work 运行记录

Python 3.8.10、torch 2.0.0+cpu、torchvision 0.15.1+cpu。运行 python scripts/train_cls.py --root ../download38 --pilot --device cpu --workers 0 --batch 8，在已验证草案中按类抽取 144 张训练、72 张验证，各跑 1 轮。分类比较见 [试跑 CSV](pilot.csv)。本地草案尚有 626 对待审，不能据此定型。未读取测试图。Ultralytics 8.3.40 与 yolo11n.pt 使用合成几何图进行训练与验证，另在临时五类标注和十二类随机图上运行 bash scripts/run_train.sh parallel --pilot --device cpu --workers 0 验证两个进程。合成图指标无实际识别含义。尚未在 AutoDL GPU 或真实 Roboflow 图上评估。
