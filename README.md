# 政治访谈中的回答清晰度识别及其向拒答检测的迁移

**[期末论文对应的代码与结果](final/)** · [按论文表号查数据](final/README.md#按论文表号查数据) · [训练指南](final/GUIDE.md)

给同一段回答换一个问题，模型还能判断对方有没有答清吗？本项目在 QEvasion 上识别回答清晰度，再用 WildGuardMix 检验访谈模型能否发现对话系统拒绝用户请求的情况。

| 研究问题 | 主要发现 | 结果 |
| --- | --- | --- |
| 哪个模型最能判断回答清晰度？ | 按验证集选出的首窗双头在 308 题上取得 **0.6189** 的 Macro-F1。共用回答但标签不同的 56 对问题中，平均只有 8 对能同时判对。 | [表 7–8](final/report/tables/qe_results.csv) · [表 14](final/report/tables/natural.csv) |
| 访谈分类器能直接识别拒答吗？ | 首窗双头直接迁移只找出 **35.6%** 的拒答。用目标标签微调通用模型后，拒答召回率达到 **97.9%**。 | [表 10 直接迁移](final/report/tables/zero_source.csv) · [表 10–11 目标训练](final/report/tables/wgm.csv) |
| 九种策略如何帮助判断三类清晰度？ | 固定标准双头的预测，把同类策略概率相加，Macro-F1 从 **0.5438** 提高到 **0.5936**。 | [表 12](final/report/tables/readouts.csv) |

[课堂滑窗模型复验（表 13）](final/report/tables/seven_scores.csv) 单独报告。按访谈分组的 RoBERTa-large 只完成七折中的前三折，集成后清晰度头得 0.7262，同类概率求和得 0.7341。两项都在课程的 308 题上评估。

## 离线核验

下载或克隆仓库后，在**仓库根目录**运行以下命令。只需 Python 3.11 或更新版本的标准库，无需下载数据、安装训练环境或使用 GPU。

```bash
python3 final/verify_report.py final/report
```

程序校验 144 个结果文件，复算混淆矩阵对应的指标并核对选模结果。成功时最后一行以 `PASS.` 开头。公开文件省略原始问答、逐题真实标签和模型权重。

期末论文的训练脚本、配置和结果都在 [`final/`](final/) 中。根目录的 `run_all.sh`、`src/` 和 `results/` 对应首轮实验。

<details>
<summary>展开早期版本的实验说明、命令与结果</summary>

深圳大学《自然语言处理》实验与期末大作业代码。任务：给定政治访谈中的问题 `question` 与回答 `interview_answer`，预测回答清晰度 `clarity_label`（Clear Reply / Ambivalent / Clear Non-Reply），并以 9 类回避策略 `evasion_label` 作为层级辅助标签；再用统一的 `text_a / text_b / label / group` 字段适配器迁移到 WildGuardMix 拒答检测。

### 早期版 · 实验内容

| 模块 | 说明 | 代码 |
|---|---|---|
| 数据 | 读取 HF `ailsntua/QEvasion`，标签规范化；训练集按访谈（`url`，一场访谈一个；`title` 不唯一）分组切出约 15% 验证集，防同源泄漏；HF test 作测试集 | `src/data.py` |
| EDA | 数据统计表、标签分布、长度分布、来源分布、token 长度 | `src/eda.py` |
| 基线 A | 多数类；TF-IDF + LR（unigram / uni+bigram × class_weight），C 在验证集上选 | `src/tfidf.py` |
| 基线 B | RoBERTa-base 句对微调（单头 clarity），3 个随机种子 | `src/roberta.py --mode single` |
| 类别不均衡复核 | RoBERTa 单头 + balanced 类别加权交叉熵（对照论文“加权损失反而下降”的结论） | `--mode single --class_weight` |
| 扩展：标签层级 | 双头（clarity + evasion，L = Lc + Le），粗细粒度一致性分析 | `--mode dual` |
| 复现论文设计 | 512 滑窗分块（步长 256）+ 逐维最大池化 + 双头（Stefan & Nisioi, 2026） | `--mode chunk` |
| 迁移 | WildGuardMix：直接迁移（Clear Non-Reply → refusal）与适配后重训 | `src/transfer_tfidf.py`, `--task transfer/wgm` |
| 字段适配器 | 每个数据集一个配置（`configs/datasets/*.json`：text_a/text_b/label/group 列名、标签映射、直接迁移映射），代码不变 | `src/adapter.py` |
| 字段检查与误判分析 | 原始字段类型与缺失比例；10 个误判样本的 TF-IDF 权重分解、误差与长度、类别召回 | `src/profile_fields.py`, `src/error_analysis.py` |

### 早期版 · 运行

环境：Linux / WSL2 + NVIDIA GPU（实测 RTX 4070 12GB，驱动 560.94），需要 [uv](https://docs.astral.sh/uv/)。
`env.sh` 默认设置 `HF_ENDPOINT=https://hf-mirror.com`，可直连 huggingface.co 时可改为官方地址。

```bash
bash setup.sh        # uv 创建 Python 3.11 的 .venv，安装 CUDA 12.6 版 PyTorch 与依赖
hf auth login        # WildGuardMix 为 gated 数据集，需先在 HF 页面同意条款（也可 export HF_TOKEN=...）
bash smoke_test.sh   # 约 3 分钟，小样本检查全部 GPU 代码路径
bash run_all.sh      # 完整流程，日志在 results/logs/
bash repro_check.sh  # 复现性检查：重跑 TF-IDF 与一个 RoBERTa 种子并比较
```

配置见 `configs/default.json`。所有随机种子固定（Python / NumPy / PyTorch），每个模型保存逐样本的 gold、预测与各类概率（`predictions_*.csv`）及 `metrics.json`。

### 早期版 · 主要结果（RTX 4070，一次完整运行）

QEvasion 测试集（308 条）clarity 三分类：

| 模型 | 种子数 | 验证集 Macro-F1 | 测试集 Macro-F1 | 宽松 Macro-F1 |
|---|---|---|---|---|
| 多数类 | 1 | 0.247 | 0.267 | 0.295 |
| TF-IDF + LR（uni+bi, balanced，验证集最佳） | 1 | 0.499 | 0.421 | 0.540 |
| RoBERTa 单头（验证集所选） | 3 | 0.605 | 0.572 ± 0.007 | 0.716 |
| RoBERTa 单头 + 类别加权 | 1 | 0.584 | 0.567 | 0.712 |
| RoBERTa 双头 clarity+evasion | 3 | 0.600 | 0.592 ± 0.020 | 0.750 |
| RoBERTa 分块双头 | 1 | 0.601 | 0.628 | 0.740 |

模型选择只看验证集：单头 / 双头 / 分块的验证集均值为 0.605 / 0.600 / 0.601，按规则选单头（seed 87）。分块在测试集上最高，但只有 1 个种子且验证集未显示优势，不作确定结论。

标签层级：evasion 九分类 Macro-F1 双头 0.319 ± 0.022，evasion 单任务 0.321 ± 0.040，没有差别；双头两层预测一致率 76.5%。

WildGuardMix 拒答检测（test 1,720 条）Macro-F1：

| 设置 | TF-IDF | RoBERTa |
|---|---|---|
| 直接迁移（Clear Non-Reply → refusal） | 0.555 | 0.658 |
| 适配后重训 | 0.883 | 0.893 |

复现检查（`repro_check.sh`）：TF-IDF 两次完全一致（0.4208）；RoBERTa 单头 seed 42 两次为 0.5799 / 0.5835（GPU 算子非确定性）。

### 早期版 · 结果文件

- `results/tables/`：数据统计（表1）、总体性能（表3）、类别级结果（表4）、扩展实验、迁移对比（表7）
- `results/figures/`：标签分布、长度分布、混淆矩阵等
- `results/qevasion/*/metrics.json`、`results/transfer/*/metrics.json`

### 早期版 · 参考

- Thomas et al. (2024). "I Never Said That": A dataset, taxonomy and baselines on response clarity classification. Findings of EMNLP 2024.
- Thomas et al. (2026). SemEval-2026 Task 6: CLARITY – Unmasking Political Question Evasions.
- Stefan & Nisioi (2026). SG-UniBuc-NLP at SemEval-2026 Task 6: Multi-Head RoBERTa with Chunking for Long-Context Evasion Detection.
- Han et al. (2024). WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs.

</details>
