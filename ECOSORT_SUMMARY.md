# EcoSort 项目总结与视觉语言扩展

截至 2026-12-17。系统采用上海市[生活垃圾分类投放指引（2024版）](https://lhsr.sh.gov.cn/srgl/20240806/40b9feaa-53db-472f-8a6b-2c3cf0465def.html)。四个训练类别为可回收物、有害垃圾、湿垃圾、干垃圾。“无法判断”是系统拒识状态，不计作第五个训练类别。

## 数据来源和用途

| 来源 | 清洗后数量或版本 | 内容与用途 |
|---|---:|---|
| [Kaggle Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) | 15,493 | 纸张、纸板、生物质、金属、塑料、绿玻璃、棕玻璃、白玻璃、衣服、鞋、电池、其他垃圾。主分类来源。945 张电池保留细标签，因化学类型不明排除在四分类之外。 |
| [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) | 4,752 | 纸板、食物有机物、玻璃、金属、混杂垃圾、纸、塑料、废纺织品、植被。补充污渍、变形和杂乱背景。 |
| [Garbage265](https://huggingface.co/datasets/fritz1024/Garbage265) 专项子集 | 1,029 | 杀虫剂 615、药膏 138、药片 148、指甲油 128，补足有害垃圾候选。来源标签不能证明物品已经废弃。 |
| [Roboflow Waste Detection v2](https://universe.roboflow.com/ecosifttrain/waste-detection-ri1v4/dataset/2) | 9,920 | 罐、HDPE 容器、PET 瓶、塑料包装和利乐包装。用原框训练基础版 YOLO11n。 |
| Roboflow EDITHv2 v3 | amethyst-yhmds | 增强版检测。映射瓶子、电池、纸杯、纸巾、香蕉皮、电线、注射器等标签。 |
| Roboflow Waste v2 | waste-mgecv | 增强版检测。映射纸、罐、苹果核、香蕉皮、口罩、手套、药品、药品包装、塑料瓶和包装物。 |
| 独立场景与异常输入 | 42 + 20 | 可回收物 10、有害垃圾 10、湿垃圾 12、干垃圾 10。另有非垃圾、无主体、难判断样本。来源和标签需核实，只有本人实际拍摄的照片才写作自摄。 |

前四行是 AutoDL v2 清洗记录。原始 31,241 张，保留 31,194 张。排除无效标注 10 张、完全重复副本 23 张、标签冲突 14 张。后两套增强数据另计，未取得其实际入库明细。TACO 下载失败，未纳入。不能从数据库许可推断每张图的版权，未核实的图片不公开再分发。

图片解码、尺寸和标注检查后以 SHA-256 查完全重复，以 pHash 距离不超过 6 建立相似关联。45,283 对为候选，不能写成确认重复。按关联组分层近似 6∶2∶2 划分，种子 42。缺少可靠物品编号，未逐张核实，不能保证同物异角度照片全部隔离。

四分类使用条件映射 20,329 张，可回收物 16,276、有害垃圾 1,029、湿垃圾 1,832、干垃圾 1,192。训练 12,266、验证 4,032、余下 4,031。干净且适宜回收的衣鞋可回收，混合垃圾需排除其他类别。类别真值按来源标签推导，实际投放仍需检查材质、用途和污染。

## 模型调整与最终选择

分类训练运行 four_20261217_010652_285279。三模型载入 ImageNet 权重，改为四输出，统一 224×224。前两轮冻结主干，后续全网络微调。AdamW、加权交叉熵、标签平滑 0.05、数据增强、预热和学习率衰减。主干与分类头初始目标学习率 0.0001 和 0.001。实际 batch 16，最多 35 轮，未启用 EMA。按验证 Macro-F1 选模，三者在第 22 轮最佳，第 29 轮早停。

| 模型 | 参数 | 验证 Accuracy / Macro-F1 | 重建同源 Accuracy / Macro-F1 | 独立 42 张拒识前 Accuracy |
|---|---:|---:|---:|---:|
| EfficientNet-B0 | 4,012,672 | 98.09% / 95.47% | 98.31% / 96.05% | 54.76% |
| ResNet18 | 11,178,564 | 97.64% / 94.18% | 97.20% / 93.32% | 54.76% |
| MobileNetV3-Small | 1,521,956 | 97.62% / 94.02% | 97.92% / 95.05% | 50.00% |

正式分类主模型为 EfficientNet-B0。ResNet18 是残差基线，MobileNetV3-Small 是轻量备选。依据 comparison.csv、experiment.json、EcoSort_四分类评估.html。4,031 张为按记录重建的同源评估，待逐项核对原 test 清单和哈希后才能称原固定测试结果。EfficientNet-B0 同源拒识率 4.66%，接收后准确率 98.99%，不能替代全样本准确率。独立图与同源图的来源、类别比例和背景均不同。

| YOLO11n 版本 | 验证图 | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| 五类包装基础版 | 1,990 | 91.07% | 89.20% | 95.34% | 77.71% |
| 增强版 best.pt | 2,065 | 85.5% | 75.6% | 85.5% | 65.5% |

检测输入 640。基础版第 50 轮最佳。增强版 best.pt 取第 38 轮，第 48 轮早停，训练 1.932 小时。增强版优先用于多物品展示，基础版保留作包装对照。两版验证集不同，不能直接据此判定性能退化。增强版验证只有 13 个有样本标签，香蕉皮只有 1 个实例，不能据此推断泛化。

Grounding DINO 文本定位、SAM 分割取紧框，仅用于扩充训练图。1,700 张图得到 1,378 个通过筛选的候选框，涉及 14 个标签。YOLO-World 和 YOLOE 作为开放词汇对照，42 张中有 32 和 27 张可裁剪，严格串联时各仅 1 张通过。通过数量与正确数量分开统计。

网页支持上传、拍照和定时采样，按设备请求 1080p。单物品保留单模型、三模型投票和 CLIP 复核。四分类拒识门槛从验证集估计，网页对 EfficientNet-B0 的可回收物另有验证集校准。检测展示与确认门槛为 0.25 和 0.60。逐框复核、分数、拒识原因、Grad-CAM 与 JSON 保存便于失败分析。既有截图参与过提示词改进，后续请用新场景验证，原测试集不用于继续调参。

## Qwen2.5-VL-7B-Instruct 扩展

[模型说明](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) · [ModelScope 下载源](https://modelscope.cn/models/Qwen/Qwen2.5-VL-7B-Instruct)。预训练推理，无新增训练和付费 API。权重、分词和配置文件合计约 16.60 GB，建议预留 30 GB 可用磁盘。需要可用 NVIDIA GPU，先停止旧网页和不再使用的 GPU 任务。通过原 SSH 隧道访问 localhost:8501，勿在公开仓库放密钥。

在 AutoDL JupyterLab 终端首次执行以下命令。

```bash
cd /root/autodl-tmp/EcoSort
source /root/.virtualenvs/EcoSort/bin/activate
git pull --ff-only origin main
df -h /root/autodl-tmp
nvidia-smi
bash scripts/qwen.sh deploy
```

脚本在 /root/autodl-tmp/EcoSort_Qwen 安装独立 Python 3.11 环境。网页继续使用原 Python 3.8 和已备好的 open.sh review 环境。脚本先安装依赖并检查 GPU，再下载 5 个权重分片和 10 个辅助文件，按 configs/qwen_files.json 核对 SHA-256，用灰色图片试推理，随后启动网页。试推理仅检查生成流程，不计入准确率。首次在页面选择扩展并上传图片时会重新加载权重。使用本地管道，无需新增端口。普通网络中断可重新运行 deploy 续传。完整文件校验失败时先保留异常文件并核对来源。下载阶段如出现锁冲突，检查是否重复启动。

后续启动用 `bash scripts/qwen.sh start`。分步排错可分别运行 `bash scripts/qwen.sh install`、`bash scripts/qwen.sh download`、`bash scripts/qwen.sh check`。检查显存前先停网页，避免两份权重同时占用。回退用 `ECOSORT_DEVICE=cuda:0 bash scripts/open.sh review`。

- 单物品选择「Qwen 物品识别 + EfficientNet-B0」。Qwen 独立生成物品、可见依据和词条。根据 configs/qwen_rules.json 映射候选，分类器通过门槛且同类时才确认。冲突、词表外和条件不明时拒识。展示的概率只属于分类器。
- 多物品选择「YOLO11n 增强版 + Qwen」。YOLO 定位，每个框向外扩展 10%，按检测分数最多复核 6 个，其他框提示分批拍摄。低分、类别冲突或原规则要求人工复核时仍拒识。YOLO 漏检的物品无法进入该流程。
- 该扩展与原 CLIP 模式独立。新增规则可能降低覆盖率，不能承诺准确率提升。保留原图、标注与导出结果，用同一批新样本比较拒识前准确率、拒识率、接收后准确率、异常误接收率和端到端耗时。没有真实 GPU 结果之前不得报告扩展性能。
