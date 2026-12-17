# YOLO11n 增强版操作单

沿用 EcoSort_Data_v2 封存划分。单独训练检测器，推理不串联分类网络。请在 AutoDL 的 JupyterLab 终端执行。先确认基础版已能运行，原 GPU 环境可用。

## 数据与来源

|来源|选用内容|取得方式|
|---|---|---|
|原 Roboflow v2|罐、HDPE、PET、塑料包装、利乐包装|复用原检测训练和验证标注|
|[EDITHv2 v3](https://universe.roboflow.com/amethyst-yhmds/edithv2-r1efd/dataset/3)|电池、纸杯、纸巾、香蕉皮、电线、注射器、瓶子|YOLOv8 检测导出|
|[Waste v2](https://universe.roboflow.com/waste-mgecv/waste-c8x8v/dataset/2)|含苹果核、药品、药品包装、口罩等，选用 10 类|YOLOv8 检测导出|
|[TACO](https://github.com/pedropro/TACO)|自然背景中的小目标及多件垃圾|自动获取 COCO 索引与选中的照片|
|原分类训练图片|仅对有提示词的细类尝试生成框|[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) 定位与 [SAM](https://github.com/facebookresearch/segment-anything) 分割，默认各标签最多尝试 100 张|

新增两项 Roboflow 项目页面标示 CC BY 4.0，保留导出包中的作者、链接和许可证，报告说明类别重映射、过滤与分组。未声明版本的包需自行对照导出页，脚本只能核对已声明字段。TACO 索引快照共 1500 图、4784 条标注，按当前映射筛出 989 张候选，下载成功数看 taco_download.json。索引摘要见 scripts/boost_sources.py。代码许可不能替代图片许可，原图权利需逐来源核实。默认跳过许可待核实的 supplement。不要公开上传原始包、模型或密钥。

## 开始

```bash
cd /root/autodl-tmp/EcoSort
git pull --ff-only origin main
source /root/.virtualenvs/EcoSort/bin/activate
bash scripts/boost.sh check
bash scripts/boost.sh sources && bash scripts/boost.sh full
```

sources 优先复用已有导出，缺包时在终端隐藏输入 Roboflow Private API Key，两个来源可能分别询问。若 API 不可用，在上表两页选对应版本、YOLOv8 Object Detection，分别保存到 /root/autodl-tmp/EcoSort_Detection_v2/manual/edith.zip 和 waste.zip，保持 ZIP 内部结构，再运行 full。无需手工解压。不要把两个压缩包放入原 raw。

full 并行下载 TACO 和运行自动标注，随后合并查重、检查清单，使用 [Ultralytics](https://github.com/ultralytics/ultralytics) COCO 预训练 yolo11n.pt 训练，640 像素，batch 4，最多 50 轮，patience 10，seed 42。若需关闭浏览器，完成 sources 后可用以下命令代替前台 full。不要同时开两份。
```bash
D=/root/autodl-tmp/EcoSort_Detection_v2
nohup bash scripts/boost.sh full > "$D/launch_$(date +%s).txt" 2>&1 < /dev/null &
echo $!
```

## 检查与恢复

- check 检查环境。prepare 可以在未取得两包时先下载 TACO 并生成自动框，结束后再执行 sources 和 full。local 会使用当前可用来源直接训练，缺失来源会影响覆盖范围。
- TACO=0 仅跳过下载，已存在的 TACO 仍会合并。下载有缺口时保留通过的子集，记录失败文件，已发布目录不会自动覆盖。TACO 索引中断后会自动保留残片并重试，Roboflow 的 .part 需先改名保留。
- 第一次需联网取得教师模型，可用 MODEL_DIR 指向本地模型根目录，下含 IDEA-Research/grounding-dino-tiny 和 facebook/sam-vit-base，版本见 scripts/auto_boxes.py。若已有不同设置的自动框缓存，设置新的 ECOSORT_DET 路径用于整套命令。
- 查看 logs/boost_*.log、datasets/版本/summary.json 和 runs/版本_时间/results.csv、weights/best.pt。训练阶段显存不足，用 VERSION=实际数据版本 BATCH=2 bash scripts/boost.sh train 复用数据，从预训练权重新开一轮。自动标注阶段显存不足需先释放占用 GPU 的其他进程。
- 原测试图片、自采图不参与训练或选模。查重使用原全量清单哈希及新增图片的相似关系，无法保证找出所有同一物品。自动框只进训练。部分来源标签粒度重叠且可能漏标，检查 without_validation，缺少独立验证框的类别不能声称已验证。比较基础版和增强版时另用相同图片、相同五类定义和评估设置，不能直接比较不同验证集的 mAP。详见[标注与合并](detection_v2.md)。

## 自动标注组件导入失败

若日志出现 AutoProcessor 导入失败，先确认旧任务已经退出，再运行 `bash scripts/boost.sh deps`。该命令单独检查四个组件，无需 GPU 或模型权重。检测到残缺时自动安装到新目录，通过验证才替换，旧目录保存在增强数据目录下的 .annotation-*.previous。正常后运行一次 full 即可复用现有数据。使用同一增强数据目录的任务共享文件锁，第二次启动会退出并返回 75。不要手工删除锁文件。

## 无法连接 Hugging Face

有两条独立的训练路线。一次只启动一个任务，现有训练进程退出后再操作。

1. `bash scripts/boost.sh boxes` 跳过教师模型和全部自动框，仅使用原检测框、EDITHv2、Waste 和已有的 TACO 导出。不会下载 TACO。需要可用的 YOLO11n 预训练权重，可用 WEIGHTS 指定已有 yolo11n.pt 的绝对路径。此实验不能写成使用了自动框。
2. 完整自动标注流程可按下面的顺序执行。models 使用普通 GET 下载 11 个文件，支持续传和 SHA-256 校验。默认从官方站点下载，若不可达可仅对 models 设定可信的 HTTPS 镜像 HF_ENDPOINT。下载程序不传入 Hugging Face 令牌。校验基准来自此前试跑通过的固定版本本地快照，见 configs/teacher_files.json。模型来源为 [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 和 [SAM ViT Base](https://huggingface.co/facebook/sam-vit-base)。

```bash
D=/root/autodl-tmp/EcoSort_Detection_v2
export MODEL_DIR="$D/teachers"
bash scripts/boost.sh models && bash scripts/boost.sh full
```

也可在能联网且已装项目数据依赖的电脑运行 python scripts/teacher_files.py teachers，将生成的 teachers 目录整体复制到增强数据目录，再执行上述命令核验。已通过校验的文件不重复下载。若此前模型加载失败只留下 pseudo/settings.json，首次切换到本地模型路径可直接继续。已保存自动框时仍需保持原配置。若仅 TACO 网络不可用，可用 TACO=0 bash scripts/boost.sh full 保留自动标注并跳过 TACO 下载，报告以实际合并来源为准。
