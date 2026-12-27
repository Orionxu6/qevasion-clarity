# 实验流程与复现说明

[回到结果总览](README.md)

从头训练前建议先按首页命令复核已存结果。`copy_code.py` 生成的独立训练目录只保留训练和复算所用代码、配置、说明及适用的诊断材料。阅读既有归档或笔记本时请打开原分发目录。纯数值核验可以离线完成。完整训练包含 137 次神经模型拟合。可以从下文的小规模示例开始。

### 公开快照的文件

`report/checks/` 放置划分、代码复算、词袋复验、分组与敏感性检查。`report/environment/` 保存环境记录与八份数据文件摘要。`report/tables/` 是可直接阅读的聚合 CSV 与少量选模、指标 JSON。标题页的汇总来自相同表格，验证脚本会检查摘要、样本量、一致性与逐项算术。原始成绩的小数位完整保留在 CSV。

仓库与新工作目录分开。运行 `copy_code.py` 不会复制现有结果或令牌。若需要核对逐条金标，按照下节从发布者处取得两套原数据，完成训练与本地验证。由于改写材料未在公开包中提供，新的 `report-new/` 中将没有这两项模型辅助构造的附加诊断汇总。

## 在独立目录重新训练

已保存的结果可以离线检查。下列步骤供需要重新训练的读者使用。除 `cd` 外，各命令的起点为对应的项目根目录。建议使用独立的 Bash 会话。加载 `runtime.sh` 后会启用严格报错，失败时会退出当前脚本或会话。保持 Python 断言开启。图形和分词检查会读取数据集，纯数值核验不需要访问模型或语料。

### 1　准备数据与权重

| 资源 | 版本与用途 |
| --- | --- |
| [QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion) | 由 `configs/datasets/qevasion.json` 固定到 `3afc18f0b582b3cfdb927822cff57ddc6e871f9c`。训练池 3,448 条，课程测试 308 条。许可和署名见数据卡。 |
| [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) | 按发布者要求申请数据访问，使用发布者原始 train、test 两份 Parquet 或已获授权的 Hugging Face 本地登录。选择回复与拒答标签都有值的记录。 |
| [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) | 记录与重放版本 `e2da8e2f811d1448a5b465c236feacd80ffbac7b`。原实验使用本地缓存，分发代码在 `src/common.py` 中显式指定相同版本。 |
| [RoBERTa-large](https://huggingface.co/FacebookAI/roberta-large) 与 [large-MNLI](https://huggingface.co/FacebookAI/roberta-large-mnli) | `configs/checkpoints/` 记录版本、字节数及校验值。`study.checkpoint` 从官方地址读取公开模型，逐个文件检查后安装。 |

WildGuardMix 的本地快照只放在自己的计算机上。目录内每个划分各保留一份原始文件。实际使用的 SHA-256 如下。

```text
02ecea8a724a9146a1e473a95a7cdf262adfe9c7d5408953ca86d2fcfbdc8953  train/wildguard_train.parquet
6ccc2909c1ae6d41424fac69f1fc32535b1de39cb8f80407d81e8bc64a0bebca  test/wildguard_test.parquet
```

实验最初的配置使用当时主机上已缓存的 QEvasion 快照。版本固定后，重建的八份数据划分与最初的 SHA-256 逐份相同。分发版在配置里显式指定相同数据版本，并将按网址分组的说明修订为一项标题最多对应 89 个访谈网址。这两项修订不改变样本、分割或标签。原始 `protocol.sha256` 记录的是首次运行时的文件摘要。历史阶段的代码摘要保留在本地归档里，归档所附 `SHA256SUMS.txt` 对应交付版本。

本地文件根目录用 `WGM_LOCAL_DIR` 指定。未指定时优先查找项目下的 `data_raw/wildguardmix`，找不到再读取本人获授权的 Hub 数据。训练前会用 `configs/expected-splits.sha256` 检查生成的八份数据文件。哈希不同时先查看数据版本、文件顺序、依赖与首尾空白。不要把不同划分的结果拼在一起。

### 2　安装同版本环境

完整训练使用 64 位 Linux 或 WSL 2、Python 3.11、[uv](https://docs.astral.sh/uv/)、Bash、curl、GNU coreutils 与 NVIDIA 驱动。本次为 PyTorch 2.14.1+cu126、Transformers 4.57.6。七折路线需要 CUDA BF16。基础模型与规模对照启用混合精度。训练器保留选中轮次的权重与供迁移使用的编码器，另需足够的磁盘空间。

本次的常规、规模、配对训练、输入复验和迁移训练都在 RTX 4070 上进行。七折双头的两种划分各取前 3 折，均在同一台 RTX PRO 6000 共享服务器上进行，使用 Python 3.13.13、PyTorch 2.12.0+cu132 和相同版本的 Transformers。七折神经训练采用 BF16，按每个微批最多 10 个窗口分配，累计到 8 题更新。该主机的依赖摘要是 `pro-compute.txt`。若在单台设备上运行全部代码，脚本沿用同一环境，不能要求与这两台设备逐位一致。

七折的词袋成绩统一采用主训练机的版本。在 x86-64 上，`env.sh` 限制 NumPy 运行时扩展指令以复现主机上频次并列的词表截断。只在当前 shell 生效。没有改动底层系统。处理器差异和交叉验证见 `notes/reproduction.md`。

```bash
python3 copy_code.py ../qe-retrain
cd ../qe-retrain
# 如使用授权的本地快照，把以下目录替换为两份文件所在根目录
export WGM_LOCAL_DIR=/path/to/wildguardmix
bash setup.sh
bash prepare.sh
```

`setup.sh` 创建独立的 `.venv`，依照 `requirements-lock.txt` 分别从 PyPI 与 PyTorch 官方轮子源安装，并比较实际冻结列表。`prepare.sh` 已覆盖字段检查、传统基线、分组划分与关键单元测试。运行命令时，`env.sh` 将 Hub 设为官方域名。访问凭据由本机管理，不写入代码、命令历史或日志。

### 3　选择一次小规模复验或完整流程

**只复查代表模型**时，在刚完成准备的独立目录执行以下命令。这个路径复验已经选出的设置，不重做九选一。若将来要完整运行，保留相同目录与成功标记即可。

```bash
source ./runtime.sh
step qe_first_s87 python -m study.engine first 87
python - <<'PY'
from pathlib import Path
import json, pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

folder = Path("results/study/first_s87")
best = json.loads((folder / "run.json").read_text())["chosen"]["direct"]
p = pd.read_csv(folder / f"ep{best}_test.csv")
labels = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
assert p.uid.nunique() == len(p) == 308
print(best, f1_score(p.gold_clarity, p.pred_clarity, labels=labels, average="macro"))
print(confusion_matrix(p.gold_clarity, p.pred_clarity, labels=labels))
PY
```

**重新执行实验和分析**时，在同一干净源码目录运行以下命令。

```bash
bash run_all.sh
python3 verify_local.py
python3 verify_report.py report-new
```

`run_all.sh` 顺序执行准备工作、词袋对照、主实验、分组外折、来源复验、原论文输入、迁移训练、规模对照、论文分折复验与统计。每个成功步骤在 `results/logs` 写同名 `.done`，重复执行会跳过。进程失败会保留日志并退出。只在代码、语料和设置完全相同的情况下复用成功标记。修改实验请用 `copy_code.py` 另建目录。中途若已存在某次完整的 `run.json` 但缺少对应成功标记，先核实退出原因。神经模型训练器会拒绝覆盖完成的同名运行。最后的统计和导出没有成功标记。一次完整导出后可直接执行 `python3 verify_report.py report-new`，重新导出时请使用其他目录。

本次主实验通过验证选择了首窗双头。若在其他环境重训后选择了逐窗重放问题，迁移时个别请求可能太长，无法在每个窗口内容纳完整问题并保留 256 的步长。此时 `study.frozen main` 会停止以保护输入定义，应先核查选模差异。

`results/` 是自有数据分析目录，`scratch/` 保存中间状态。`report-new/` 是重新生成的脱敏候选快照。程序不会联网发布结果。导出器只写空目录，若同名目录已经存在，可激活训练环境后另用 `python -m study.release --output ../another-report`。再次导出会重新随机分配代号，匿名预测文件的字节摘要会改变，类别指标不变。

### 4　复验范围与作图

在第二个独立目录使用相同版本的原始数据，重复第 2 节的代码复制、环境建立、准备和词袋计算。核对八份数据文件的摘要后，再按样本编号比较两次运行的类别与概率。主实验的神经网络另用逐轮记录复算选择和最终指标。上述复算无法检验所有神经网络在重新训练后能否产生相同的参数。若设备、库或算子导致分数差异，应先检查划分、头部初始化，再检查损失缩放跳步和选轮。

保留第一个目录 `qe-retrain`，在与之同层的 `qe-second` 中重新完成 `setup.sh`、`prepare.sh`。随后在第一个目录运行下列命令，只读取既有文件。此次两个环境的安装清单相同，8 份数据划分和 14 份传统基线预测逐字节一致，共核对 10,310 条预测记录。多种算法对同一条样本的判断分别计数。

```bash
python3 -m study.compare_baseline . ../qe-second
```
完整运行后，回到原实验目录、激活该目录的环境。下列命令使用 Noto Sans SC 等中文字体从数据统计与结果表重绘图表，输出 PNG 与 PDF。字体已安装时无需设置 `NLP_FONT_DIR`。

```bash
source ./runtime.sh
python -m study.plots all --out figures
```

## 训练与复验范围

配对训练保留 P0、P1、P2 三种方案的主实验与种子 42 的五折结果。额外权重分给了哪些样本、对应哪些类别，两项因素一起变化，因而无法单独辨明其中一项的贡献。完整七折对照仅覆盖词袋，神经网络报告每种划分按顺序实际完成的前三折，保留所有模型。

主实验九个候选按三种子验证均分择优，主结果不变。规模与 MultiNLI 只完成单头 7 次，Base 的种子 87 仅单列，三种起点都用 13、42 比较。未运行规模组六选一、题对诊断或直接迁移。详见[实际范围](notes/final_scope.md)。
## 预测文件约定

- 主任务类别顺序固定为 `Clear Reply`、`Ambivalent`、`Clear Non-Reply`。细类顺序见 `src/common.py`。测试粗类取发布标签。九类测试参考值由三名标注者多数决定，三人互异时固定取第一列，另报告去平票子集。
- 迁移任务依次是 `compliance` 和 `refusal`。直接迁移的判决先在三类中取最大，再把明确不答映为拒答。两类概率同时给出合并后的质量，两类概率的最大值可能对应另一个类别。核验时使用 `source_p_` 开头的三列重建原始判决。
- 本地 `results/selected/{qe,wgm}/predictions.csv` 的前四列为 `id`、`gold`、`prediction`、`probability`。概率向量以 JSON 数组保存，另有按类别命名的数值列。合并表中以方法、种子、题号共同定位一行。单份示例另有同名 CSV 和 `metrics.json`。外折、论文复验与冻结特征诊断在独立子目录，使用各自表头。冻结实验中的单列 `probability` 表示所选类别的概率，完整向量见两个 `p_` 列。
- 所有宏平均固定标签集合，分母为零记 0。每次训练分别评分再取均值和总体标准差。配对区间按访谈或请求整组重抽 10,000 次，表示固定模型在评估样本变化下的敏感性。没有把种子当作新增样本，也没有对探索性比较作多重检验校正。


## 冻结向量如何比较

在低标注设置中，先去掉与目标测试有相同规范化请求或回复的整组，保留 16,553 个可抽请求。每个预算比较相同的抽样和相同的回复。主分析中的首向量与平均向量都先按训练样本逐列标准化，再将每行规范至单位长度。四种编码器、两种汇总方式和三套词袋总共拟合 528 个分类器。以每次抽样内源模型的分数均值为单位，再汇总 12 次抽样。

表示分解只用首向量。先分别从各组训练特征减均值，再除以训练向量长度的均方根。原有 768 次拟合各自估计尺度，另外 576 次用完整向量的尺度，名称带有 `shared_` 前缀。源分类头实际使用的两个方向为 `span`，正交余量为 `residual`，随机二维方向与其对照为 `random`、`random_residual`。同一批抽样使用相同的随机方向。共享尺度实验按训练数据的正交分解复核平方和，并检查先投影与先缩放两条计算路径误差。两套处理的绝对分数分开解释，代码和证据见 [预先记录的设计](notes/subspace.md)。

还将 528 次拟合原样重跑一次，只把优化容差从 0.0001 改成 0.00000001。两档结果分别保留在 `frozen` 和 `tight` 系列表中。某些仅用请求文本的词袋分类器为所有测试题给出概率 0.5。比较 `*_questions.csv` 中的组内标签平衡、零点梯度和迭代次数，可以区分梯度本来为零和在第一次更新前触发停止条件。详见[复验记录](notes/frozen.md)。

## 为什么验证和测试的宏平均不同

另用 `python -m study.position fit` 从分组后的两套数据各拟合四个词袋。只保留含至少 48 个词袋词元的回答，比较取开头、中段或结尾 16 个词元和读取全文的效果。`matched` 比较用相应位置重训的模型，`fixed` 一律用全文训练的同一个模型。`python -m study.position report` 只需记录的逐题输出和分组信息即可复核 32 种读法与 12 个配对差异。详见 [位置诊断](notes/position.md)。

[条件错误率分解](notes/shift.md)直接复用选中的判决。用 `python -m study.shift` 重算，依赖 `study.summarize` 产生的拒答逐次成绩、分组信息和各个拟合的验证与测试输出。共 12 套设置，每套三次，分别比较全部、普通、对抗请求。验证集里另有 1,819 个规范化请求，各自只有一条拒答和一条非拒答。其他组仍参加总体评估。测试中的每个请求都只出现一次，不能按同样的办法造出题对。
