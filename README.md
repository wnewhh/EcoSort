# EcoSort
AI-powered smart waste classification system based on deep learning, transfer learning and YOLO object detection.

[AutoDL 一键准备增强数据并训练 YOLO11n](docs/boost.md)

[网页演示、摄像头、Grad-CAM 与课程最终评估](docs/demo.md)

![EcoSort 网页预览（临时测试环境）](docs/homepage.png)

**当前 AutoDL 入口**　[公开数据自动分组封存、四分类训练与断点恢复](docs/v2.md)

[检测增强版 · Grounding DINO + SAM 自动标注、跨来源查重、独立 YOLO11n 训练和推理](docs/detection_v2.md)

## 第二阶段训练与自采准备

[AutoDL 操作、三模型比较、YOLO11n 和自采标注](docs/training.md) · [仅限小样本验证的试跑记录](docs/pilot.csv)

## 第一阶段数据工程

面向 AutoDL Ubuntu 的图像数据准备工具。只使用 CPU，兼容 Python 3.8.10。保留现有 PyTorch 2.0.0 和 CUDA 11.8，不运行训练。仓库仅保存源码、配置、依赖、测试与文档。

- [JupyterLab 逐步操作](docs/JupyterLab.md)
- [来源、版本、许可冲突与实测](docs/sources.md)

## 从 AutoDL 终端开始

首次执行前确认外部数据目录中没有旧版同名来源。已有原始目录时请按教程只指定缺少的来源。

```bash
cd /root/autodl-tmp/EcoSort
git pull --ff-only origin main
source /root/.virtualenvs/EcoSort/bin/activate
python -m pip install -r requirements.txt
bash scripts/run_phase1.sh kaggle realwaste
```

## 代码与数据

| 仓库路径 | 职责 |
|---|---|
| configs/datasets.yaml | 外部路径、来源、版本和归档指纹 |
| configs/shanghai.yaml | 分来源的细标签、投放条件、人工确认与依据 |
| scripts/download.py、kaggle_cli.py | 两个分类集及可选检测集下载，校验并只读保留原图 |
| scripts/common.py、inspect_dataset.py | 命令行、日志、清单、目录标签及 YOLO 框检查 |
| scripts/clean_dataset.py、duplicate_check.py | 实际格式、解码、尺寸、摘要、pHash、冲突隔离 |
| scripts/groups.py、split_dataset.py、validate_splits.py | 关联分组、分层划分、独立验证与封存 |
| scripts/reporting.py、review.py、review_template.html | 统计图、审核表、离线看图与导出 |
| scripts/run_phase1.sh | 出错即停止的批处理入口 |
| tests/ | 不需要 API 密钥或数据集的自动化测试 |

默认数据根目录为 /root/autodl-tmp/EcoSort_Data，可用 ECOSORT_DATA 覆盖。所有路径相对于数据根目录。不能把数据根目录指到代码仓库内部。

| 外部路径 | 结果 |
|---|---|
| archives/、raw/ | 原始下载和解压文件，不覆盖、不改名、不移除原图 |
| metadata/ | 来源记录、清单、清洗摘要、near_pairs.json、label_candidates.json、review.html |
| cleaned/ | manifest.json 引用原图。rejected.json 保存被隔离记录、原因和同类副本关系 |
| reports/ | dataset_statistics.csv、distribution.png、cleaning_report.md、exact_review.csv、near_review.csv、groups_template.csv、split_statistics.csv |
| splits/ | train.json、val.json、test.json、split_report.json，正式封存后另有 seal.json |
| logs/ | pipeline.log |

## 数据约定

分类任务的 label 为来源加原始细标签，raw_folder 保留原始目录。检测图保留 original_split、original_labels、boxes 和 annotation，按类别组合分层，原始框顺序和类别序号不变。分类数量按图统计，检测类别数量按框统计。多来源统一查重和划分，后续按 task 和 source 过滤，禁止将多框图直接作为单标签样本。

上海规则见[上海市生活垃圾分类投放指引（2024版）](https://lhsr.sh.gov.cn/srgl/20240806/40b9feaa-53db-472f-8a6b-2c3cf0465def.html)。conditional_categories 是条件成立时的统计候选。unverified_advice 在条件未经确认时返回人工确认。电池类型不明不映射有害，清洁可回收的旧衣鞋属于废织物，Trash 必须排除其他三类。配置中 null 表示无确定分类。

逐图验证后按 SHA-256 聚类。同来源同标签同标注的副本保留首个，其余仅从清单排除。来源、标签或框标注不同的同内容图全部隔离。32×32 灰度图经二维余弦变换，取左上 8×8 系数，以中位数二值化。全量对比汉明距离，默认 ≤6 仅为复核候选。逐行计算的时间复杂度为 O(n²)。相似背景可能误报，视角变化可能漏报。

同物品或同批次的可靠编号、已确认同组和未复核配对共同构成连通分量。孤立图使用内容摘要标记，不从文件名推断物品。固定种子 42，按大组优先、同规模随机排序，将完整组分配到使类别与总量加权平方偏差增量最小的集合。目标为 60%、20%、20%。分组完整性优先于精确取整。

v2 的 freeze-auto 逐边检查全部候选同组同分区，保留未人工复核数，无须逐图审核。严格人工封存 --seal 要求复核所有候选并为每张保留图片提供有依据的分组。没有可靠物品编号时，不能声称排除全部同物品泄漏。测试集禁止参与选模、调参、早停或阈值设定。摘要校验用于发现意外改动，不替代文件权限隔离。
