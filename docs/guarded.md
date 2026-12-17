# EcoSort 多模型复核

在已有三份正式四分类权重、验证记录及原网页环境的 AutoDL 上运行。

```bash
cd /root/autodl-tmp/EcoSort
git pull --ff-only origin main
bash scripts/open.sh install
ECOSORT_DEVICE=cuda:0 bash scripts/open.sh review
```

首次下载官方 CLIP ViT-B/32，约 338 MiB。已通过 YOLO-World 准备好的同一权重会校验复用。无需下载 YOLOE，无需训练。若无法联网，可用原来的 bash scripts/web.sh start 运行不含 CLIP 的版本，此时多模型复核要求三票全部通过并一致。

单物品首选“多模型复核”。三个网络各自对原图预测，采用原验证集的类别门槛，不沿用网页针对单个模型放宽的门槛。至少两票同类、同类票中至少一票通过门槛，且 CLIP 最相似的文本属于同一类时才接受。其他情况返回“无法判断”。这是一条拒识规则，没有训练第五个类别。分数为各网络自身输出，投票比例不等于正确概率。拒识时可查看分歧，不能直接当作投放建议。暗光、材质相近、多个物体或不同类别都可能产生高分误判。废弃意图、化学成分和残留须另行确认。

单模型入口用于对照，保留原行为。多物品检测逐框输出，检测冲突、类别规则不明或需要复核的候选统一记为无法判断。保留裁剪图及原始分数供复盘。多物品模式不使用整图 CLIP 投票。

验证集复算（先准备好 CLIP）。新的 CSV 文件名不能与旧结果重名。

```bash
cd /root/autodl-tmp/EcoSort
PYTHONPATH=/root/autodl-tmp/EcoSort_Open/lib-8.3.161:/root/autodl-tmp/EcoSort_Web/lib /root/.virtualenvs/EcoSort/bin/python scripts/check_guarded.py --device cuda:0 --out /root/autodl-tmp/guard_val.csv
```

该脚本复用三个正式模型保存的验证预测，不访问固定测试。多模型复核为初次固定测试后的产品改进，需要全新、来源清楚的独立样本进行确认。报告时同时给出全体命中数、错判数、拒识数、覆盖率、接收后准确率及异常输入误接收数。人工标签待核实的例子要单列。

使用 [OpenAI CLIP](https://github.com/openai/CLIP) 预训练权重和 [Ultralytics CLIP](https://github.com/ultralytics/CLIP) 接口。项目新增英文语义提示、三网络投票、图文一致性判断、拒识与验证脚本。提示词位于 configs/semantic.yaml。没有上传图片或模型权重到 GitHub。
