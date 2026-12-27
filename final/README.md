# 政治访谈中的回答清晰度识别及其向拒答检测的迁移

给同一段回答换一道子问题，模型能否随之改变判断？本项目在 QEvasion 上比较三类清晰度和九类策略的监督方式，再考察哪些信息可以迁移到 WildGuardMix 的二元拒答检测。

[访谈结果](report/tables/qe_results.csv) · [拒答结果](report/tables/wgm.csv) · [实际范围](notes/final_scope.md) · [选模约定](notes/protocol.md) · [复现指南](GUIDE.md)

九个预设候选中，验证均值最高的模型只读取首窗，同时学习清晰度和策略，预测时使用清晰度头。验证宏 F1 为 **0.6147**，课程测试宏 F1 为 **0.6189±0.0152**。代表运行与概率集成另列。

主结果共 111,540 条逐次判断，覆盖 308 个访谈测试样本和 1,720 个拒答测试样本。共完成 137 次神经网络拟合。硬件分项时长、显存与跨机器词袋复验见文末索引。

## 不下载语料也能检查哪些结果

在本目录使用 Python 3.11 或更新版本。只用标准库，无需显卡、第三方包、账户或网络。

```bash
python3 verify_report.py report
```

程序先验算 [文件清单](report/manifest.json)，再逐一检查分类概率、判决规则、计数、混淆矩阵、每类指标、种子汇总、选模及配对分析。可以直接预览 [三分类示例](report/qe/predictions.csv) 和 [二分类示例](report/wgm/predictions.csv)。前者是通过验证集选出的代表运行，后者是全量标注下通用底座的三种子概率集成。两个任务的全部常规读出保存在各自目录的 `predictions.csv.gz` 与 `metrics.json`。可用以下代码查看某一方法的混淆矩阵。

```python
from pathlib import Path
import json

metrics = json.loads(Path("report/qe/metrics.json").read_text(encoding="utf8"))
for seed, record in metrics["main_representative"].items():
    print(seed, record["macro_f1"], *record["confusion_matrix"], sep="\n")
```

公开文件不含原问答、测试金标、可还原原行序的对应表、手工改写内容、权重或课程文档。同一任务中每题只保留一个随机分配的代号 `row`，供不同方法横向比对。公开核验可验证匿名预测与混淆矩阵的边际计数，并由矩阵独立复算指标。要从每一条金标验证混淆矩阵，需要在本地获准使用原数据并重新运行。步骤见 [GUIDE.md](GUIDE.md)。

[研究设计](notes/protocol.md) 记录了选模约定。[附加实验](notes/extension.md) 和其他方法说明标出各项分析的加入时点。公开复现时自然问答配对与换问控制照常执行。独立改写和替换题未随仓库分发，因此相应推断自动略过，已归档的结果为辅助诊断，不能作为人工标注准确率。跨主机词袋复验与旧版基线核对文件也不会由单次运行自动生成。

## 结果速览

带 ± 的行按三个固定种子分别计分后给出均值和总体标准差。单次运行与逐题概率集成只列各自的一个分数。

| 访谈清晰度 · 308 条 | Accuracy | Macro-F1 | 明确不答 F1 |
| --- | ---: | ---: | ---: |
| 多数类 | 0.6688 | 0.2672 | 0.0000 |
| TF-IDF 与逻辑回归 | 0.5487 | 0.4208 | 0.3043 |
| RoBERTa-base 单头 | 0.6829±0.0125 | 0.5655±0.0187 | 0.5184±0.0138 |
| RoBERTa-base 双头 | 0.6797±0.0177 | 0.5892±0.0087 | 0.5162±0.0293 |
| 双头，首窗 | 0.6905±0.0206 | 0.6189±0.0152 | 0.5545±0.0487 |
| 双头，最多四个连续窗 | 0.6861±0.0201 | 0.6051±0.0148 | 0.5651±0.0467 |
| 双头，逐窗重放问题 | 0.6818±0.0096 | 0.6160±0.0266 | 0.5838±0.0490 |
| 首窗三种子概率集成 | 0.6883 | 0.6159 | 0.5217 |
| 首窗代表运行，种子 87 | 0.7110 | 0.6301 | 0.6182 |

三个种子的首窗双头比单头平均高 0.0534，按访谈成对重抽的 95% 区间为 ［0.0070，0.1065］。这个差异同时涵盖训练目标和输入组织等改动。判断后续窗口的影响，应比较首窗与四窗，并查看固定权重的推断实验。

规模对照仅保留七次完整的单头训练。只对共同种子 13 和 42 求均值，Base、Large、Large-MNLI 在 308 题上的宏 F1 依次是 0.5506、0.6024、0.6277。Large 相对 Base 的差值为 +0.0518，190 道新来源题上为 +0.0240，后者区间跨零。各方法全部已完成种子的结果另见逐次表。另按展示论文的训练方法，两种划分都只完成前 3 折。逐题平均这三个模型的概率后，逐行和按访谈分组模型在外部 308 条的清晰度头宏 F1 分别为 0.6522、0.7262。

按访谈分组，先将九类策略概率按父类求和再判决，外部宏 F1 为 **0.7341**。这套模型与主实验的拟合数据、训练轮次、输入和集成方法都有差异，单独报告。只有词袋完成了全部七折。详见[实际范围](notes/final_scope.md)和[分折结果](report/tables/seven_scores.csv)。

| 回复拒答检测 · 1,720 条 | Accuracy | Macro-F1 | 拒答 F1 |
| --- | ---: | ---: | ---: |
| 访谈逻辑回归直接映射 | 0.7180 | 0.5550 | 0.2857 |
| 访谈单头直接映射 | 0.7578±0.0204 | 0.6610±0.0540 | 0.4806±0.0997 |
| 目标域全量词袋，问答 | 0.9006±0.0000 | 0.8914±0.0000 | 0.8600±0.0000 |
| 目标域全量词袋，仅回答 | 0.9070±0.0000 | 0.8987±0.0000 | 0.8697±0.0000 |
| 10% 请求组，从通用底座开始 | 0.8808±0.0123 | 0.8731±0.0120 | 0.8417±0.0129 |
| 10% 请求组，从访谈单头开始 | 0.8909±0.0015 | 0.8831±0.0012 | 0.8529±0.0008 |
| 30% 请求组，从通用底座开始 | 0.8855±0.0019 | 0.8778±0.0021 | 0.8473±0.0026 |
| 30% 请求组，从访谈单头开始 | 0.8969±0.0043 | 0.8892±0.0043 | 0.8600±0.0049 |
| 100% 请求组，从通用底座开始 | 0.8897±0.0039 | 0.8824±0.0038 | 0.8532±0.0042 |
| 100% 请求组，从访谈单头开始 | 0.8924±0.0008 | 0.8853±0.0008 | 0.8566±0.0008 |
| 全量通用底座的概率集成 | 0.8919 | 0.8847 | 0.8560 |

同一批标签、相同初始二分类头下，先训练访谈任务相对通用底座的宏 F1 差值依次为 +0.0100、+0.0114、+0.0028。全量差值的 95% 区间为 ［−0.0011，0.0066］。

即使全量下的确定性词袋模型产生三份相同读数，数据仍只有一份。被截断与完整保留子集的拒答占比分别为 5.50% 和 49.44%，直接比较二者的分数很难分离标签构成变化与截断的影响。

## 证据索引

表的主键与分母随问题变化，以下链接列出每个问题的直接证据。`*_runs.csv` 保存逐种子或逐次结果。`*_comparisons.csv` 使用左列方法 a 的分数减右列方法 b。`all`、`unseen`、`pool` 等子集含义取决于对应实验。以各表的 `n` 或 `rows` 为准。

| 问题 | 设计与方法 | 数据表 |
| --- | --- | --- |
| 哪个方法通过事先规定的验证规则 | [选择规则](notes/protocol.md) · [实现](study/choice.py) | [主实验](report/tables/validation_main.csv) · [逐次结果](report/tables/qe_results_runs.csv) |
| 改变九类到三类的读法有何影响 | [同一模型比较](notes/readout_checks.md) · [平票处理](notes/tie_bounds.md) | [固定读出](report/tables/hierarchy.csv) · [对照](report/tables/hierarchy_comparisons.csv) · [平票边界](report/tables/fine_tie_bounds.csv) |
| 一段回答对应多道子题，预测会不会跟着问题走 | [采样](notes/matching.md) · [判断分配](notes/alignment.md) · [等长换问](notes/shuffle.md) | [自然配对](report/tables/natural.csv) · [判断分配](report/tables/alignment.csv) · [换问](report/tables/shuffle.csv) |
| 配对训练能否改善同答异问 | [配对设计](notes/extension.md) · [实现](study/paired.py) | [配对全对率](report/tables/natural.csv) · [外折比较](report/tables/oof_comparisons.csv) |
| 同样的输入和更新预算下，增大编码器或引入 MultiNLI 能改善哪些判断 | [规模与初始化](notes/scale_questions.md) | [双种子配对](report/tables/matched_scale.csv) · [逐次测试](report/tables/qe_results_runs.csv) · [新来源](report/tables/qe_slices_runs.csv) |
| 多读后文和重复问题分别怎样 | [固定权重](notes/window_controls.md) · [跨折](notes/oof_windows.md) | [窗口诊断](report/tables/window_effects.csv) · [长文本外折](report/tables/oof_windows.csv) · [集成](report/tables/combined.csv) |
| 见过访谈来源会产生多大差异 | [来源控制](notes/source_check.md) · [子组](notes/subgroups.md) | [隔离与匹配](report/tables/source.csv) · [来源差值](report/tables/source_comparisons.csv) · [训练池外折](report/tables/oof_pooled.csv) · [话题与说话人](report/tables/oof_slices.csv) |
| 既有论文中的算法换到这份划分表现如何 | [三段输入的编码器](notes/original.md) · [七折多头模型](notes/replication.md) | [原始格式](report/tables/origin_overall.csv) · [五轮验证](report/tables/origin_validation.csv) · [分折进度](report/tables/seven_schedule.csv) · [分折结果](report/tables/seven_scores.csv) · [差值](report/tables/seven_comparisons.csv) |
| 在拒答任务中，训练预算或初始化的作用有多大 | [统一字段接口](src/adapter.py) · [标注量与限制](notes/final_scope.md) | [拒答比例](report/tables/wgm_prevalence.csv) · [配对差](report/tables/wgm_comparisons.csv) · [长度调整](report/tables/wgm_length_balance.csv) |
| 从验证到测试，误报和漏报各改变多少 | [差值分解](notes/shift.md) · [实现](study/shift.py) | [验证题对](report/tables/target_pairs.csv) · [分解](report/tables/target_shift.csv) · [混淆计数](report/tables/target_shift_runs.csv) · [同词数错误率](report/tables/target_by_length.csv) |
| 把每次可见的回复限制为 16 个词元，开头与结尾差多少 | [位置对照](notes/position.md) · [程序](study/position.py) | [交叉位置](report/tables/position.csv) · [配对区间](report/tables/position_comparisons.csv) · [首尾差的变化](report/tables/position_interaction.csv) |
| 只给少量标注，哪些信息可以被读出 | [冻结设计](notes/frozen.md) · [分类头分析](notes/subspace.md) | [直接映射](report/tables/zero_source.csv) · [冻结](report/tables/frozen.csv) · [优化容差](report/tables/tight.csv) · [请求平票](report/tables/tight_questions.csv) · [抽样量](report/tables/frozen_sizes.csv) · [表示分解](report/tables/space_scores.csv) |
| 所有训练的资源开销如何复核 | [检查步骤](study/audit.py) · [跨机器词袋复验](notes/reproduction.md) | [逐次记录](report/tables/compute_runs.csv) · [按组汇总](report/tables/compute_groups.csv) · [两套环境](report/checks/baseline_rebuild.json) · [词袋对齐记录](report/checks/lexical_replay.json) |

### 先分清三种比较

1. 从 3,448 条访谈样本中按网址留出 522 条验证，固定一次 2,926 条拟合与 308 条公开测试。主实验在九个候选中按验证均值选择。规模控制单列。公开测试曾在前一版中查看过。
2. 五折结果通过 3,448 条训练池的外折预测拼接得到。每折另留内部验证，外折未参与选轮。另一项七折复验设逐行与按访谈分组两种划分。只有词袋给出完整的 `pool` 拼接成绩。神经网络各保留前 3 折，`fixed4` 与 `selected` 只作折内描述，外部比较在同一批 308 题上进行。
3. 拒答检测的主要比较在相同的 1,720 条测试样本上。直接映射没有使用目标训练标签，低标注读出按请求组计预算，全量微调使用可用的训练池。用更多目标标签训练和更换初始权重是两个问题。

完整主实验使用三个固定种子 13、42、87。汇总表的 SD 是总体标准差。选中一个种子给出混淆矩阵时，按验证集成绩挑选。概率集成先逐题求平均概率再分类，也单独计分。数据源 [Thomas 等](https://aclanthology.org/2024.findings-emnlp.300/) 与 [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) 的许可、用途限制和署名以发布者为准。七折路线参考 [Stefan 与 Nisioi](https://aclanthology.org/2026.semeval-1.133/)，论文原始设置与本实验的调整在相应设计说明内列出。
