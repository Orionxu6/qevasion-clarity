# 对话问答回避检测与跨场景迁移（QEvasion → WildGuardMix）

## [本次研究与复验结果](final/)

相同回答下的不同子问题，模型能分清吗？从 [主结果和实验设计](final/README.md) 可查看九种设置的验证选择、访谈来源隔离、层级标签、长回答、模型规模、推断初始化和跨场景迁移。主要结果按固定划分和相同指标比较。训练池内的分折诊断与外部测试分别列出。

[清晰度结果](final/report/tables/qe_results.csv) · [拒答检测](final/report/tables/wgm.csv) · [计算资源](final/report/tables/compute_groups.csv) · [复现步骤](final/GUIDE.md)

用 Python 3.11 从仓库根目录执行 `python3 final/verify_report.py final/report`，即可离线复核文件摘要、混淆计数和分数。公开记录不含原始问答、逐题金标或模型权重。

---

## 早期版本

以下保留首轮实验与原目录结构。复核本次工作请进入 [final](final/)。

深圳大学《自然语言处理》实验与期末大作业代码。任务：给定政治访谈中的问题 `question` 与回答 `interview_answer`，预测回答清晰度 `clarity_label`（Clear Reply / Ambivalent / Clear Non-Reply），并以 9 类回避策略 `evasion_label` 作为层级辅助标签；再用统一的 `text_a / text_b / label / group` 字段适配器迁移到 WildGuardMix 拒答检测。

## 实验内容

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

## 运行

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

## 主要结果（RTX 4070，一次完整运行）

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

## 结果文件

- `results/tables/`：数据统计（表1）、总体性能（表3）、类别级结果（表4）、扩展实验、迁移对比（表7）
- `results/figures/`：标签分布、长度分布、混淆矩阵等
- `results/qevasion/*/metrics.json`、`results/transfer/*/metrics.json`

## 参考

- Thomas et al. (2024). "I Never Said That": A dataset, taxonomy and baselines on response clarity classification. Findings of EMNLP 2024.
- Thomas et al. (2026). SemEval-2026 Task 6: CLARITY – Unmasking Political Question Evasions.
- Stefan & Nisioi (2026). SG-UniBuc-NLP at SemEval-2026 Task 6: Multi-Head RoBERTa with Chunking for Long-Context Evasion Detection.
- Han et al. (2024). WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs.
