# EcoSort 网页和课程验收

![在 Work 上使用临时模型验证的网页首页](homepage.png)

首页截图展示界面布局，模型名称来自临时流程测试。界面动态读取本机正式运行目录，不内置演示成绩。单物品识别优先使用四分类模型，也可在模型选择中独立切换到 YOLO。多物品检测只使用 YOLO。

## AutoDL 运行

JupyterLab 新开 Terminal，不要关掉训练窗口。已有 v2 数据和 requirements-train.txt 环境的用户执行以下命令。

```bash
cd /root/autodl-tmp/EcoSort
git pull --ff-only origin main
source /root/.virtualenvs/EcoSort/bin/activate
bash scripts/web.sh install
bash scripts/web.sh start
```

install 只需首次运行，装入项目外的 EcoSort_Web/lib。默认 CPU 推理，避免和训练竞争显存。GPU 空闲时可用 ECOSORT_DEVICE=cuda:0 bash scripts/web.sh start。分类当前使用最新实验中已完成模型里验证集 Macro-F1 最高的模型，锁定后默认选用锁定的优胜模型。没有正式模型时展示明确提示。两种识别模式均可切换基础版和增强版，训练过程中的 best.pt 仍可能变化，建议完成后再演示。

### Windows 打开摄像头

网页默认只监听服务器 127.0.0.1:8501。打开 AutoDL 控制台，复制当前实例的 SSH 登录命令。在自己电脑 PowerShell 中将 -L 8501:127.0.0.1:8501 -N 加在 ssh 后，其他部分沿用控制台参数。例如以下命令请替换主机和端口。

```powershell
ssh -L 8501:127.0.0.1:8501 -N -p 端口 root@主机地址
```

保持该窗口运行，在本机浏览器访问 [http://localhost:8501](http://localhost:8501)。允许摄像头权限，选择摄像头后点开启。每次只传一张最大边 960 像素的 JPEG 到服务器，不采集音频。上一帧处理完再等 5 秒或 10 秒，可切换手动模式。点击停止、切换输入源或隐藏标签页可停止。相机不可用时检查浏览器权限、HTTPS 或 localhost，或改用上传。网页不提供用户认证，会展示实验记录与失败样例，不建议直接暴露公网。图片在识别期间会被发送至运行网页的机器处理，演示请使用不含隐私的开发图片。

### 展示建议

1. 单物品模式可选择 EfficientNet-B0、ResNet18 或 MobileNetV3-Small 查看四分类分数及投放建议。图片上传和拍照支持 Grad-CAM。需要物品名称与框时独立选择 YOLO11n 增强版或基础版，每次只运行选中的模型。同一版本的其他运行按目录倒序标为备选。单物品 YOLO 识别展示物品名称、分数、投放条件和[上海 2024 版规则](https://lhsr.sh.gov.cn/srgl/20240806/40b9feaa-53db-472f-8a6b-2c3cf0465def.html)。可下载本次 JSON。
2. 切换多物品检测，逐个查看标注框。两种模式共用后台配置 `configs/web_rules.yaml` 的 `detection.show` 和 `detection.accept`，默认分别为 0.25 和 0.60，调整后重启服务。当前值用于展示，未经检测验证集校准。高度重叠且分数相近的冲突标签、低分、未检出和单件模式下的多主体会触发无法判断。电池等物品即使识别成功仍需核实投放类别。PET 瓶可能是矿泉水瓶，模型无法确认原装液体。
3. 用破损 JPG 或低清图片演示异常处理。低分拒识不保证所有非垃圾都会被拒绝。不要拿最终评测照片反复调试。
4. 实验记录页用于看训练曲线、模型对比和已生成的结果，不会启动评估。

## 独立采集

延续原自采目录 /root/autodl-tmp/EcoSort_Data/self_collected，不要求搬到 v2。文件夹真值按自己的拍摄记录确认。用真实独立场景，避免同一实物连拍凑数。自采不用于模型选择、阈值拟合和训练。

| 目录 | 最低数量 | 示例 |
|---|---:|---|
| single/recyclable | 10 | 干净塑料瓶、纸箱、旧布料 |
| single/hazardous | 10 | 已确认需废弃的药品、带明确种类标识的有害电池等 |
| single/wet | 10 | 果皮、残饭、菜叶 |
| single/dry | 10 | 用过的纸巾、废海绵 |
| abnormal/non_waste | 建议 7 | 在用的手机、键盘 |
| abnormal/no_subject | 建议 6 | 空桌面、天空 |
| abnormal/ambiguous | 建议 7 | 遮挡、反光、模糊或难辨材质 |

异常合计至少 20 张，与正常四类分开。建议每类均衡安排亮光、弱光及简单、复杂背景。额外多物品可继续放在 multi/images，参见 [自采目录](training.md)，增强版如要标框需另存对应 data.yaml 类别顺序，不沿用五类 ID。多物体照片不计入 40 张单物图。

```bash
cd /root/autodl-tmp/EcoSort
source /root/.virtualenvs/EcoSort/bin/activate
export CAP=/root/autodl-tmp/EcoSort_Data/self_collected
python scripts/capture.py --root /root/autodl-tmp/EcoSort_Data
# 照片放好后再执行，自动补齐路径，保留已有行
python scripts/evaluate.py template --captures "$CAP"
```

打开 CAP 目录下的 scenes.csv。每行填写 scene_id、lighting、background，notes 可留空。例子如下。

```csv
path,scene_id,lighting,background,notes
single/wet/W01.jpg,S001,自然光,简单背景,厨房台面
abnormal/no_subject/A08.jpg,S048,弱光,复杂背景,没有主要物品
```

```bash
python scripts/evaluate.py check --captures "$CAP"
```

检查数量、重复、清单字段、基线哈希冲突和拍摄条件。无法仅靠程序证明不同实物或独立来源。只用 JPG、PNG、WebP。

## 固定实验与最后评估

以下命令分阶段执行。先完成训练和验证集选型，确认实验设计不再变化。lock 不读取测试图。默认选最新完成三模型比较的正式目录，也可用 --run 指定目录。三模型共用的划分、原始输出、最优权重、验证阈值被记录，测试集不能用于再次选择模型。

```bash
python scripts/evaluate.py lock
```

新方案在原全局阈值基础上，按预测类别对验证分数降序分组，同分整组纳入。每类选择覆盖率最高且不超过 95%、接收数至少 30、接收精度至少 90% 的前缀。95% 是主动预留低分拒识空间的设计选择。无可行阈值的类暂停判断。已有锁定方案保持原阈值。无法判断属于拒识状态，原始四分类指标仍按全部样本统计。90% 是阈值策略目标，不能写成实测模型准确率。

仅在最终评估时执行 fixed。收集完并核验自采集后执行 external。两者可以分开运行，已完成的结果不会被覆盖。

```bash
python scripts/evaluate.py fixed
python scripts/evaluate.py external --captures /root/autodl-tmp/EcoSort_Data/self_collected
```

结果在 /root/autodl-tmp/EcoSort_Data_v2/evaluation 下。固定测试集评估三个模型，独立和异常样本只使用事先选定的模型。四分类基线的真值来自条件映射；实际投放仍需结合污染与材质情况。

- protocol.json 与 comparison.csv 记录方案和分组结果。report.md 汇总类别不平衡、光照与背景、独立场景差值和异常拒识情况。
- fixed、single、abnormal 下分模型保存原始 predictions.csv、统计 summary.json 和 groups.csv。正常四类另存 classes.csv、confusion.csv、confusion.png。混淆矩阵行是真值，列是预测。Accuracy、Macro-F1 和各类 Precision、Recall、F1 使用全部原始预测；接收准确率和覆盖率需一起解释。
- 异常输入的误接收指被系统直接接收为任何一种垃圾，并记录误分到哪一类。这是拒识实验，不能据此主张完整的开放集能力。
- failures.json 保留最多 10 个真实失败及缩略图，successes.json 保留成功样例。按分数排序展示前 5 个失败，实际不足时应跨组选择不同案例并披露数量，不能编造。结合原图与光照、背景分析原因。
- 时间使用 batch=1，5 次预热后从预处理计到概率返回，GPU 同步，排除图像文件读取、解码和网页传输。记录设备、软件版本、平均值和 P95。比较耗时前结束其他训练任务。

## 实现参考

[Streamlit](https://github.com/streamlit/streamlit) 用于页面和自定义组件通信，[PyTorch](https://github.com/pytorch/vision) 用于模型结构，[Grad-CAM 论文](https://arxiv.org/abs/1610.02391) 用于热图方法。自行实现相机采样与回传、界面、阈值校准、梯度可视化、锁定与评估。自动标注和 YOLO 数据来源参见 [检测增强版](detection_v2.md)。

## 答辩用 YOLO 单物品对照图

请在训练结束、确定最终检测权重及门槛、核对独立照片来源和参考类别后运行一次。提前在 AutoDL 解压 EcoSort_External_62.zip，CAP 指向包含 scenes.csv、single 和 abnormal 的目录。使用前确认下列第一个命令列出的最佳权重中哪一个对应最终实验，按实际路径填写 WEIGHTS。

```bash
cd /root/autodl-tmp/EcoSort
source /root/.virtualenvs/EcoSort/bin/activate
D=/root/autodl-tmp/EcoSort_Detection_v2
find "$D/runs" -name best.pt
CAP=/root/autodl-tmp/EcoSort_External_62
WEIGHTS="$D/runs/替换为最终实验目录/weights/best.pt"
python scripts/yolo_gallery.py --captures "$CAP" --weights "$WEIGHTS" --device 0 --out "$D/external_gallery"
```

脚本沿用 evaluate.py check 对数据来源清单、样本和场景表的校验，仅读取 single 分组进行模型推理。复用网页的单物品 YOLO 判断和上海分类规则。新增检测图与独立照片的来源独立性还需单独核对。异常组由 evaluate.py external 单独统计。输出目录必须是新目录。

下载 external_gallery/gallery.html 到本地，用浏览器离线打开。选择全部类别或某一类，点击「保存高清 PNG」得到 4800 × 2700 的图片。每个编号对应 predictions.csv 和 image_编号.json，具体文件名按三位数字补零。summary.json 记录使用的权重摘要和判定设置。页面内嵌缩略图，请勿上传公共仓库。

颜色表示投放类别与文件夹参考标签是否一致。未检出、单物品模式遇到多主体及规则无法判断均保留，不人为补框。此图不衡量框的位置精度，也不能替代固定测试集的四分类评估或检测验证集的 mAP。
