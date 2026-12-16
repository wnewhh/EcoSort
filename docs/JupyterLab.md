# 在 AutoDL JupyterLab 运行

## 1. 更新项目

打开 JupyterLab 的 Launcher → Terminal。以下命令在终端执行。若 git status 显示本地改动，先保留本地工作，勿强制重置。只有新提交已到达 GitHub main，pull 才会获取这些脚本。

```bash
cd /root/autodl-tmp/EcoSort
git status --short --branch
git branch --show-current
git remote get-url origin
git pull --ff-only origin main
git log -1 --oneline
ls scripts/run_phase1.sh
```

确认当前分支是 main，origin 指向 wnewhh/EcoSort。若未切换且工作区干净，可运行 `git switch main` 后再次拉取。

## 2. 使用指定虚拟环境

```bash
source /root/.virtualenvs/EcoSort/bin/activate
python -c 'import sys; print(sys.executable,sys.version)'
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

预期解释器 /root/.virtualenvs/EcoSort/bin/python，版本 3.8.10。默认外部数据目录 /root/autodl-tmp/EcoSort_Data。脚本自动创建，避免原图进入 Git 仓库。若使用独立数据版本，可在本次终端中设置 `export ECOSORT_DATA=/root/autodl-tmp/EcoSort_Data/experiment_02`。每次切换后都要在同一目录完成下载、清洗、审核和验证。

## 3. 首次下载及执行

首次获取两套分类数据时运行以下命令。

```bash
bash scripts/run_phase1.sh kaggle realwaste
```

如果 Kaggle 下载已成功，RealWaste 下载中断，下一次仅运行 `bash scripts/run_phase1.sh realwaste`。已获取全部所需数据就运行 `bash scripts/run_phase1.sh`。已有来源拒绝覆盖。网络超时检查公网与证书，401 检查认证，403 检查访问限制，摘要异常先核对来源。不要关闭证书验证。

Kaggle 公开数据优先匿名。若 CLI 要求认证，在 Kaggle 设置中获取兼容 1.6.17 的 Legacy API 凭据，在自己可信的终端逐行执行。提示时分别输入个人用户名和密钥，不将真实值粘到代码、命令参数或聊天中。

```bash
set +x
read -rsp 'Kaggle username: ' KAGGLE_USERNAME
read -rsp 'Kaggle key: ' KAGGLE_KEY
export KAGGLE_USERNAME KAGGLE_KEY
python scripts/download.py kaggle
unset KAGGLE_USERNAME KAGGLE_KEY
```

### 加入 Roboflow v2

[EcoSiftTrain v2](https://universe.roboflow.com/ecosifttrain/waste-detection-ri1v4/dataset/2) 是带目标框的五类检测集。页面列出 9,945 张训练图、0 张验证图、0 张测试图。不要直接把原始 train 当作训练清单。检测框的 YOLOv8 导出格式可用于后续 YOLO11 检测任务。此处仅下载和检查标注。

登录 [Roboflow API Keys](https://app.roboflow.com/settings/api) 复制 Private API Key。在 JupyterLab 的 Terminal 中执行下列命令，提示输入时粘贴并回车，屏幕不会显示密钥。无需把密钥放进代码或聊天。

```bash
cd /root/autodl-tmp/EcoSort
source /root/.virtualenvs/EcoSort/bin/activate
bash scripts/run_phase1.sh roboflow
```

上面的命令适用于两个分类集已到位、检测集尚未下载的情形。三个来源都未下载时，改用 `bash scripts/run_phase1.sh kaggle realwaste roboflow`。若下载中断，检查 raw 下已经生成的目录，只传入尚未取得的来源。若三个来源已到位，只运行 `bash scripts/run_phase1.sh`。

查看 metadata/inspection.json 的 sources.roboflow 核实实际图数，查看 reports/dataset_statistics.csv 核实各类框数。检测和分类共用防泄漏分组，按 task 分别使用，不能将框数当作图片数。若没有权限可先完成两个分类集，待补齐检测数据再重跑，期间不要封存。

每增加一种来源都要从清洗开始重跑全部数据，避免跨来源泄漏。新配置不要复用旧版人工结论。若来源不变，下面命令可分别执行用于排错。

```bash
python scripts/inspect_dataset.py
python scripts/clean_dataset.py --workers 4 --distance 6
python scripts/split_dataset.py --seed 42 --ratios 0.6 0.2 0.2
python scripts/validate_splits.py
python scripts/review.py
```

clean_dataset.py 会调用重复检测，已有清单可用 `python scripts/duplicate_check.py --distance 6` 单独重新生成候选。之后必须重划和验证。

## 4. 在 JupyterLab 查看质量报告

在 Python Notebook 里执行以下单元格，若另设数据目录请修改 base。

```python
from pathlib import Path
from IPython.display import Markdown, Image, display
import json
base = Path("/root/autodl-tmp/EcoSort_Data")
display(Markdown((base/"reports/cleaning_report.md").read_text(encoding="utf8")))
display(Image(filename=str(base/"reports/distribution.png")))
report = json.loads((base/"splits/split_report.json").read_text(encoding="utf8"))
print(report["counts"], report["intersections"], report["status"])
```

## 5. 人工分组和封存

- 在 JupyterLab 中查看 reports/exact_review.csv 的冲突条目，这些图片已隔离。需要更正标签时另建带依据的标注版本，不修改原图。
- metadata/review.html 包含缩略图，仅限本地复核。若 JupyterLab 限制 HTML 脚本，可直接在其文件浏览器中查看 reports/near_review.csv，按路径打开原图。通过 JupyterLab 文本编辑器创建 metadata/reviews.csv，列为 a,b,decision，路径顺序不变，决策为 same 或 different。只录入已确定的配对，待定项省略。different 只表示确认不是同物品或近重复，不能为追求比例而使用。复核页导出的 CSV 也是这一格式。
- 参考 reports/groups_template.csv，在 metadata/groups.csv 中记录 path,group_id。每张图一行，复制原始相对路径，同物品或同批次使用同一真实编号。编号在所有来源间唯一，若同一物品出现在多个来源需共用编号。无依据时省略该行，不要批量填入虚拟编号。
- 两个 CSV 都是独立人工输入，程序不会重写。改动后重新执行 split_dataset.py 和 validate_splits.py。所有人工配对已判断且真实物品信息完整才允许封存。

```bash
python scripts/split_dataset.py --seed 42
python scripts/validate_splits.py
python scripts/validate_splits.py --seal
```

若封存被拒绝，保留草案和具体原因。成功后保管好 splits/seal.json，后续实验另开目录。不得以任何方式使用测试集优化模型。到此停止。

## 手动上传包的 SHA-256 不匹配

先确认传输结束。原始 Kaggle v1 归档应为 250641573 字节，RealWaste 为 688545323 字节。执行以下命令可重新检查本地包，无需联网下载数据。

```bash
cd /root/autodl-tmp/EcoSort
git pull --ff-only origin main
/root/.virtualenvs/EcoSort/bin/python scripts/download.py kaggle --archive /root/autodl-tmp/EcoSort_Data/manual/garbage-classification.zip
```

如果上传文件过大，程序先检查有无完整缓存，再尝试定位原包前缀、后缀或跳过多出的整 MiB 块。configs 下的 .blocks 文件只包含定位用的短摘要。只有完整 SHA-256 校验通过才可解压。恢复副本在 archives/verified-* 下，manual 中的原件不会改写。

若仍失败，在 Windows 下载文件所在目录的 PowerShell 中运行 `Get-FileHash .\garbage-classification.zip -Algorithm SHA256`，与 configs/datasets.yaml 中 kaggle.sha256 比对。电脑原件正确时用新文件名从头传输，避免追加到旧文件。原件本身不匹配时先核查来源和版本，切勿直接替换校验值。
