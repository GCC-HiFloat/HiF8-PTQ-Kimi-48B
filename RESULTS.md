# Kimi-Linear-48B-A3B-Instruct · V1 历史全量结果

每组 46,908 题。按 V1 的九项等权口径，WL 相对 BF16 掉 **0.1838 pp**，点估计和未校正配对区间上界均低于 0.5 pp。GSM8K 掉 0.9856 pp，净少答对 13/1,319 题。

| 配方 | BF16 九项均分 | HiF8 九项均分 | 九项掉点（pp） | 配对 95% 区间（pp） | 按题数加权掉点（pp） | 合并 ARC 后八项掉点（pp） |
|---|---:|---:|---:|---:|---:|---:|---:|
| WL/A1＋KC | 79.9514% | 79.7676% | 0.1838 | [−0.0711, 0.4388] | 0.1279 | 0.2281 |

使用实数中心、无 SmoothQuant 的 HiF8 伪量化，GEMM 为 BF16；KV 只覆盖 7 层 MLA。WY 因六个低频专家投影未收齐 32 行真实训练输入而取消，无全量成绩。

## 逐项得分

| 任务 | Split | 题数 | 主指标 | BF16 | WL |
|---|---|---:|---|---:|---:|
| MMLU | test | 14,042 | `acc` | 75.2671% | 75.0748% |
| CMMLU | test | 11,582 | `acc_norm` | 78.6738% | 78.5443% |
| GSM8K | test | 1,319 | `exact_match,strict-match` | 88.7794% | 87.7938% |
| HellaSwag | validation | 10,042 | `acc_norm` | 82.8919% | 82.9217% |
| PIQA | validation | 1,838 | `acc_norm` | 81.8281% | 81.5016% |
| WinoGrande | validation | 1,267 | `acc` | 76.0852% | 75.8485% |
| BoolQ | validation | 3,270 | `acc` | 89.0520% | 88.8991% |
| ARC-Easy | test | 2,376 | `acc_norm` | 83.3333% | 83.5017% |
| ARC-Challenge | test | 1,172 | `acc_norm` | 63.6519% | 63.8225% |

使用 [lm-eval-harness 0.4.13](https://pypi.org/project/lm-eval/0.4.13/) 的完整 split，seed 42，最大输入长度 2,048，无 chat template。选择题为 0-shot 等长分桶似然评分，最大 batch 8；GSM8K 为官方 5-shot greedy，batch 8，最多生成 256 tokens。BF16 和 WL 分别有 156/165、158/165 个批次触顶；这是批级统计，不能换算为截断题数。

掉点＝BF16 − HiF8，单位为百分点。MMLU／CMMLU 各科先按题数汇总；九项等权时两项 ARC 分别计入。按题数加权用全套正确数除以 46,908。合并 ARC 时先按 Easy／Challenge 的题数加权，再对八项等权。区间基于同题对错差、按学科分层作正态近似，无多重比较或有限总体修正；全量包含此前研发用过的题目。

## 证据与耗时

[results.csv](results.csv) 有 18 行，列出题数、正确数、配对得失和评分耗时。`new_correct`、`new_wrong` 是相对 BF16 新答对、新答错数。BF16 和 WL 的九项历史评分用时分别约 4 小时 39 分、7 小时 37 分，不含加载、校准及权重准备。

V1 在 CPU 上重放保留的原始作答，复算本模型 93,816 题次（含 GSM8K 第二种过滤共 96,454 条评分记录）和 46,908 个同题配对，并核对源题、提示、目标与批次。原 V1 记录提到有一份历史题单清单缺失，未注明所属模型；实际数据源、完整题单与逐题身份摘要已核对。本仓提供汇总和复现代码。[reference.json](configs/reference.json) 中 `macro_delta_pp` 和 `macro_delta_ci95_pp` 方向为 HiF8 − BF16；复现步骤见 [README.md](README.md)。
