# 政治访谈中的回答清晰度识别及其向拒答检测的迁移

[按论文表号查数据](#按论文表号查数据) · [模型代码](src/roberta.py) · [训练与评估](study/) · [全部结果表](report/tables/) · [复现指南](GUIDE.md)

**访谈清晰度。** 在 QEvasion 上用三个种子的验证 Macro-F1 均值比较九个候选方案。首窗双头同时学习三类清晰度和九种策略，预测时使用清晰度头。验证均值为 0.6147，308 道测试题上的 Macro-F1 为 **0.6189 ± 0.0152**。同一段回答涉及不同问题时尤其容易出错。两问标签相同的 97 对中，平均有 65 对能同时判对，标签不同的 56 对中只有 8 对。

**跨场景迁移。** 访谈中说“不知道”也属于明确不答，WildGuardMix 只判断回复是否拒绝了请求。将首窗双头的“明确不答”直接映射为拒答，Macro-F1 为 **0.6620**，拒答召回率仅为 **35.6%**。在同一批 1,720 条回复上，用目标标签微调通用模型后，拒答召回率达到 **97.9%**。全量训练的几种方案中，仅用回复的 TF-IDF 加逻辑回归取得最高 Macro-F1（**0.8987**）。

## 标签层级扩展的两个假设与对照

**假设一　联合学习九种策略有助于区分三类清晰度。** 固定句对输入和清晰度判决，普通单头只学习清晰度，标准双头在同一编码器上增加策略头，训练时将两项交叉熵相加。两者均按三类验证 Macro-F1 选轮。测试均值从 **0.5655** 升到 **0.5892**，按访谈重抽得到的[差值 95% 置信区间](report/tables/qe_comparisons.csv)为 ［−0.0082，0.0569］，仍包含零。

**假设二　多种策略可以共同支持一种清晰度，只选概率最高的一项会丢掉部分信息。** 按九类验证 Macro-F1 选轮，固定同一批标准双头模型的九类概率。先选最高策略再映射，Macro-F1 为 **0.5438**。先把同类概率相加再判决，得分为 **0.5936**。模糊回答的召回率提高，明确回答的召回率下降。

[标签映射](src/common.py) · [双头训练](study/engine.py) · [判决规则](study/readout.py) · [选模约定](notes/protocol.md)

## 离线核验

在本目录（`final/`）运行以下命令。仅需 Python 3.11 或更新版本的标准库，无需 GPU、账户或原始语料。

```bash
python3 verify_report.py report
```

脚本按[文件清单](report/manifest.json)核验 144 个结果文件，检查匿名预测的计数，依据混淆矩阵复算指标，核对三个种子的汇总结果与选模过程。最后两行应显示 `main: first/direct, validation 0.6147, representative seed 87` 和以 `PASS.` 开头的提示。

公开包省略原始问答、逐题真实标签和权重。要从原始样本重建混淆矩阵，请按[训练指南](GUIDE.md)取得数据并在独立目录运行。WildGuardMix 需要申请访问。

## 按论文表号查数据

按页码找到对应表格，再用最后一列的条件筛选 CSV。表中的分数取自未舍入的原始结果。

| 论文位置 | 文件与代码 | 在文件里找什么 |
| --- | --- | --- |
| 第 5 页，表 4、图 1 | [字段适配](src/adapter.py) · [截断检查](report/checks/field_match.json) | `absent` 的 126 道题中，有 37 道仍能逐字匹配子问题，规范化后可匹配 54 道。 |
| 第 6 页，图 2 | [词袋基线](src/tfidf.py) · [首窗双头](src/roberta.py) · [训练与预测](study/engine.py) | `first` 只读首窗。训练时同时预测清晰度和策略，最终用清晰度头给出三分类结果。 |
| 第 7 页，表 5 | [标签映射](src/common.py) · [训练损失](study/engine.py) · [概率归并](study/readout.py) | 查看九种策略如何归入三类清晰度。`max` 先选最高概率策略再映射，`sum` 先合并同类策略概率再判决。 |
| 第 8 页，表 6 | [九种候选](study/choice.py) · [训练参数](configs/default.json) · [选模记录](report/tables/choice_main.json) | `PRIMARY` 列出九组模型与判决方式。按种子 13、42、87 的验证 Macro-F1 均值选出 `first` 和 `direct`。 |
| 第 9 页，表 7–8 | [验证选模](report/tables/validation_main.csv) · [测试及逐类指标](report/tables/qe_results.csv) · [来源对照](report/tables/source_comparisons.csv) | 选模找 `first` 和 `direct`，测试找 `first_direct`。三类编号 0、1、2 依次为明确回答、模糊回答、明确不答。来源对照比较 `clean_first_direct` 与 `matched_first_direct`。 |
| 第 10 页，表 9 与规模对照 | [错例筛选代码](study/cases.py) · [各类混淆数](report/tables/confusion.csv) · [规模比较](report/tables/matched_scale.csv) | 五个错例取代表运行 `main_representative`，种子 87。Base、Large 和 Large-MNLI 的比较取 `block=all`、共同种子 13 和 42。 |
| 第 11 页，表 10 | [直接迁移](report/tables/zero_source.csv) · [目标训练](report/tables/wgm.csv) | 两表均取 `block=all`。首窗双头取 `model=main`、`setting=first`。拒答召回率看 `r_1`。全量微调取 `w100_base` 和 `w100_warm`。 |
| 第 11 页，表 11 | [标注量](report/tables/wgm.csv) · [初始化差值](report/tables/wgm_comparisons.csv) | 在 `block=all` 中按请求组比例 10%、30%、100% 比较 `warm` 与 `base`。差值列 `macro_delta` 用未取整的分数计算。 |
| 第 12 页，表 12、图 3 | [固定模型的三种判决](report/tables/readouts.csv) | 取 `setting=dual`。比较 `decoder=max`、`sum`、`direct`。按九类选轮时清晰度头得 0.5851，表 7 按三类选轮得 0.5892。 |
| 第 13 页，表 13、图 4 | [滑窗双头](study/seven_train.py) · [完成折号](report/tables/seven_schedule.csv) · [集成成绩](report/tables/seven_scores.csv) | 取 `source=external`、`model=full`、`block=all`。`arm=row` 按题分层，`arm=group` 按访谈分组。看 `coarse`、`hard`、`marginal` 三行。 |
| 第 14 页，表 14 与适用范围 | [同答异问](report/tables/natural.csv) · [新访谈](report/tables/qe_slices.csv) | 两表取 `first_direct`。题对取 `split=test`、`condition=equal_prefix`，按 `same` 区分两问标签是否相同，读 `both_n` 和 `n`。新访谈取 `block=unseen_url`。 |

**表 13 是探索性复验。** 文件中 `full` 表示读取全部窗口，`first` 表示只读取首窗。两种划分的 RoBERTa-large 均只完成七折中的第 1–3 折。按访谈分组后，三个模型的平均概率用于预测同一批 308 题。清晰度头得 **0.7262**，最高策略映射得 **0.6875**，同类概率求和得 **0.7341**。模型规模、窗口范围、训练划分和集成方式都与主实验不同。只有词袋完成全部七折，课程测试与竞赛盲测分开评价。

## 补充结果与复现细节

带 ± 的数值是三个种子（13、42、87）分别计分后的均值和总体标准差。代表运行、概率集成与跨折结果单列。[实际完成范围](notes/final_scope.md)覆盖 137 次神经网络拟合。[资源统计](report/tables/compute_groups.csv)列出各组的耗时与峰值显存。

<details>
<summary>访谈清晰度、窗口与模型规模对照</summary>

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

规模对照仅保留七次完整的单头训练。只对共同种子 13 和 42 求均值，Base、Large、Large-MNLI 在 308 题上的宏 F1 依次是 0.5506、0.6024、0.6277。Large 相对 Base 的差值为 +0.0518，190 道新来源题上为 +0.0240，后者区间跨零。各方法全部已完成种子的结果另见逐次表。另按展示论文的训练方法，两种划分都只完成前 3 折。逐题平均这三个模型的概率后，按题分层和按访谈分组的模型在课程测试集的清晰度头宏 F1 分别为 0.6522、0.7262。

按访谈分组，先将九类策略概率按父类求和再判决，外部宏 F1 为 **0.7341**。这套模型与主实验的拟合数据、训练轮次、输入和集成方法都有差异，单独报告。只有词袋完成了全部七折。详见[实际范围](notes/final_scope.md)和[分折结果](report/tables/seven_scores.csv)。

</details>

<details>
<summary>拒答检测、标注量与两种初始化的完整对照</summary>

| 回复拒答检测 · 1,720 条 | Accuracy | Macro-F1 | 拒答 F1 |
| --- | ---: | ---: | ---: |
| 访谈逻辑回归直接映射 | 0.7180 | 0.5550 | 0.2857 |
| 访谈单头直接映射 | 0.7578±0.0204 | 0.6610±0.0540 | 0.4806±0.0997 |
| 首窗双头直接映射 | 0.7541±0.0103 | 0.6620±0.0191 | 0.4857±0.0327 |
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

全量词袋模型三次使用相同的训练数据，结果完全一致。被截断与完整保留子集的拒答占比分别为 5.50% 和 49.44%，直接比较二者的分数很难分离标签构成变化与截断的影响。

</details>

<details>
<summary>匿名预测、混淆矩阵与核验范围</summary>

两项任务的常规输出共 111,540 次预测，同一道题在不同方法或种子下会重复出现。[访谈示例](report/qe/predictions.csv)取种子 87 的代表运行，[拒答示例](report/wgm/predictions.csv)取通用模型全量微调后的三种子概率集成。所有常规输出见各自目录的 `predictions.csv.gz` 与 `metrics.json`。同一任务用随机代号 `row` 对齐不同方法的预测。下例在 `final/` 中读取代表运行的混淆矩阵。

```python
from pathlib import Path
import json

metrics = json.loads(Path("report/qe/metrics.json").read_text(encoding="utf8"))
for seed, record in metrics["main_representative"].items():
    print(seed, record["macro_f1"], *record["confusion_matrix"], sep="\n")
```

仓库未公开能还原原始行序的对应表、独立改写材料或课程文档。自然题对与等长换问可以按训练指南重做。未发布改写题的附加推断会自动跳过，归档汇总仅用于行为分析。跨主机词袋复验与旧版基线核对需要各自的运行记录。

</details>

<details>
<summary>更多实验的设计、实现与结果索引</summary>

表的主键与分母随问题变化，以下链接列出每个问题的直接证据。`*_runs.csv` 保存逐种子或逐次结果。`*_comparisons.csv` 使用左列方法 a 的分数减右列方法 b。`all`、`unseen`、`pool` 等子集含义取决于对应实验。以各表的 `n` 或 `rows` 为准。

| 问题 | 设计与方法 | 数据表 |
| --- | --- | --- |
| 哪个方法通过事先规定的验证规则 | [选择规则](notes/protocol.md) · [实现](study/choice.py) | [主实验](report/tables/validation_main.csv) · [逐次结果](report/tables/qe_results_runs.csv) |
| 改变九类到三类的读法有何影响 | [同一模型比较](notes/readout_checks.md) · [平票处理](notes/tie_bounds.md) | [判决规则](report/tables/readouts.csv) · [九类评估](report/tables/hierarchy.csv) · [对照](report/tables/hierarchy_comparisons.csv) · [平票边界](report/tables/fine_tie_bounds.csv) |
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

</details>

<details>
<summary>数据划分、种子与原始文献</summary>

1. 从 3,448 条访谈样本中按网址留出 522 条验证，固定一次 2,926 条拟合与 308 条公开测试。主实验在九个候选中按验证均值选择。规模控制单列。公开测试曾在前一版中查看过。
2. 五折结果通过 3,448 条训练池的外折预测拼接得到。每折另留内部验证，外折未参与选轮。另一项七折复验设逐行与按访谈分组两种划分。只有词袋给出完整的 `pool` 拼接成绩。神经网络各保留前 3 折，`fixed4` 与 `selected` 只作折内描述，外部比较在同一批 308 题上进行。
3. 拒答检测的主要比较在相同的 1,720 条测试样本上。直接映射没有使用目标训练标签，低标注读出按请求组计预算，全量微调使用可用的训练池。用更多目标标签训练和更换初始权重是两个问题。

完整主实验使用三个固定种子 13、42、87。汇总表的 SD 是总体标准差。选中一个种子给出混淆矩阵时，按验证集成绩挑选。概率集成先逐题求平均概率再分类，也单独计分。数据源 [Thomas 等](https://aclanthology.org/2024.findings-emnlp.300/) 与 [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) 的许可、用途限制和署名以发布者为准。七折路线参考 [Stefan 与 Nisioi](https://aclanthology.org/2026.semeval-1.133/)，论文原始设置与本实验的调整在相应设计说明内列出。

</details>
