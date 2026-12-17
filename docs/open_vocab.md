# 开放词汇检测与独立裁剪分类

在已能运行旧版网页的 AutoDL 环境中执行。无需训练。模型只会下载到项目外。原网页仍可用 bash scripts/web.sh start 启动。

```bash
cd /root/autodl-tmp/EcoSort
git pull --ff-only origin main
bash scripts/open.sh install
bash scripts/open.sh world
bash scripts/open.sh yoloe
ECOSORT_DEVICE=cuda:0 bash scripts/open.sh start
```

两个准备命令任选其一或都执行。首次需要访问 GitHub、PyPI 和相应权重站点。World 首次下载约 363 MiB，YOLOE 约 599 MiB。检查 SHA-256 后缓存提示词向量，已有完整文件无需重下。下载校验失败时先检查网络和代理，避免直接覆盖已有文件。默认目录 /root/autodl-tmp/EcoSort_Open，可提前 export ECOSORT_OPEN 指定其他绝对路径。修改 configs/open_items.yaml 后再次运行对应准备命令并重启网页。网页依赖独立于训练环境，运行前须有正式四分类模型和对应验证预测。

单物品或多物品入口选择 YOLO-World 或 YOLOE，再选分类网络。分类器直接读取原图的模式保持不变。检测长边使用 640，候选分数至少 0.25，每张最多 12 框。框重叠 IoU 至少 0.70 时去重，分差不超过 0.12 且标签不同时标冲突。0.60 为名称确认参考门槛，未经开放词汇模型专项校准。分类器使用原验证门槛，裁剪输入的分数仍需独立验证。网页逐框外扩 10% 裁剪，未做像素级去背景。

单物品无框仅显示原图候选，多个高分主体建议切换模式。多物品分别显示裁剪、检测分数、分类候选及投放核对项。分类通过仍可能存在物品不明、材质不清、模型冲突等情况。保留人工确认，不把未能明确投放的结果算作物品检测错误。非垃圾也可能被误认。实验选项不改变封存评测协议。

开源依赖和权重来源见 [Ultralytics](https://github.com/ultralytics/ultralytics/tree/v8.3.161)、[官方权重](https://github.com/ultralytics/assets/releases/tag/v8.3.0)、[YOLO-World](https://github.com/AILab-CVC/YOLO-World)、[YOLOE](https://github.com/THU-MIG/yoloe)、[CLIP](https://github.com/ultralytics/CLIP)。本项目实现中文词典、缓存、区域裁剪、分类器调用、条件核对与展示。发布前核对各上游许可。
