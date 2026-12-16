# 数据来源与证据 · 2026-12-16

## Garbage Classification (12 classes)

[数据页](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) · [官方元数据](https://www.kaggle.com/api/v1/datasets/view/mostafaabla/garbage-classification)

Mostafa Mohamed，mostafaabla/garbage-classification，数字 ID 1115942，查询到 v1，更新时间 2021-01-24T13:53:11.647Z。官方 API 的 licenseName 原文为 “Database: Open Database, Contents: © Original Authors”。数据库条款不覆盖每张图像的版权，未确认图片可商用或再分发。

页面介绍写 15,150，下载实测 15,515。目录 battery 945、biological 985、brown-glass 607、cardboard 891、clothes 5325、green-glass 629、metal 769、paper 1050、plastic 865、shoes 1977、trash 697、white-glass 775。源目录 battery 通过配置对应 Batteries。归档 SHA-256 见 datasets.yaml。

## RealWaste

[UCI 908](https://archive.ics.uci.edu/dataset/908/realwaste) · [原始归档](https://archive.ics.uci.edu/static/public/908/realwaste.zip) · [DOI 10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G)

Single, Iranmanesh & Raad (2023)。未找到明确数字发行版本，采用 DOI 和实测归档 SHA-256 固定版本。归档内 4,753 个非目录文件，含 README 和 4,752 张图片。Cardboard 461、Food Organics 411、Glass 420、Metal 790、Miscellaneous Trash 495、Paper 500、Plastic 921、Textile Trash 318、Vegetation 436。

UCI 网页标注 CC BY 4.0。归档 realwaste-main/README.md 写有 “Please note, this dataset is licenced under CC BY-NC-SA 4.0.”。二者冲突，目前未取得作者澄清。保留两项证据，不宣称已获商业或再分发授权。

## Roboflow Waste Detection

同名项目不唯一。暂选 [EcoSiftTrain / waste-detection-ri1v4](https://universe.roboflow.com/ecosifttrain/waste-detection-ri1v4) 的 [v2](https://universe.roboflow.com/ecosifttrain/waste-detection-ri1v4/dataset/2)。公开版本页为 2024-04-06，9,945 张，CC BY 4.0。类别为 Can、HDPE、PET_Bottle、Plastic_wrapper、Tetrapak。公开版本只有一个但编号为 2。下载导出格式为 yolov8（归一化检测框）。未提供 Roboflow 凭据，未核验导出归档、图数和标注内容，以上为公开页面数据。代码对比导出类别表并报告数量差异。其他同名项目需同时核验并更新两个 YAML。

## Work 实测范围

在 Work Linux 上用 CPython 3.8.10 处理上述两个分类归档。共 20,267 张，解码失败 0，同类副本 16，跨标签冲突 6，保留 20,245 张。Kaggle 保留 15,493，RealWaste 保留 4,752。两源分别最大最小类比为 8.771、2.896。存在商品白底与垃圾处理场景的来源差异。建议后续按来源分别评估。

pHash 距离不超过 6 的候选共 626 对，涉及 795 张，其中 40 对跨来源。未人工判定。草案划分为 12,148 / 4,049 / 4,048。按路径、SHA-256、组号检查三个集合两两交集均为空。该结果仅代表两套数据的当前版本，加入 Roboflow 后须重新生成划分。未使用 AutoDL 实机，未训练模型。
