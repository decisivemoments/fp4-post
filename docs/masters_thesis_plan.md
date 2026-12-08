# NVFP4 强化学习后训练硕士论文研究计划

讨论稿 · 2026-12-06

## 1. 论文定位与交付目标

首要目标是完成硕士毕业论文和答辩。按“两项算法工作＋一个系统”规划，以**低精度如何影响强化学习后训练的样本质量和策略更新稳定性**为主线。会议投稿放在毕业交付之后单独判断。建议暂用题目《面向稳定强化学习后训练的 NVFP4 方法与系统》。

1. **算法一｜量化感知自蒸馏。** 在进入 GRPO 前恢复 NVFP4 策略的生成质量，研究有限蒸馏预算能恢复多少有效 rollout，以及改善能否延续到后训练。
2. **算法二｜激活与梯度均值校正。** 分别验证激活和反向输出梯度中心化能否降低 NVFP4 量化误差。对激活 mean 额外检验它是否缩小 rollout 和训练重算的概率偏差。主线固定权重直接量化，关闭 W-SVD。
3. **系统｜低精度 RL 后训练实验平台。** 将蒸馏、GRPO、rollout 回放、训推一致性诊断和评测串为可复现的工作流，作为毕业论文的系统贡献。

两项算法分别回答“生成的回答是否有用”和“同一回答的行为概率与训练重算概率是否一致”。实验允许两者互相影响，用独立开关量化各自和组合的效果。论文将“稳定性”落到可观察量上，包括有效奖励组比例、同轨迹 log-prob 差异和尾部异常、跨种子曲线与固定评测集准确率。

## 2. 已有证据与 AAAI 结果复用

| 状态 | 已有结果 | 在新论文中的用途 |
| --- | --- | --- |
| 已核实 | Pro 6000 上同为 Qwen2.5-0.5B-Instruct、种子 42、每卡 batch 96，纯 BF16 第一次 rollout reward 为 0.1497，direct QDQ 为 0.0534。第 16–20 步均值为 0.2294 和 0.0823。 | 支持初始 rollout 质量有差距。第一次 rollout 在首次更新之前，适合做固定 prompt 的前向诊断。 |
| 已核实 | Pro 6000 上新 QDQ 种子 43–47 均完成 20 步，第 16–20 步均值为 0.0711–0.0839，3/5 曾达到 0.10。QDQ 与 native FP4 均完成了各自的 84 步训练。 | 说明 direct FP4 在本轮设置下可以起步并学习。native 84 步作为可运行性证据。 |
| 已核实 | H100 旧 direct QDQ 有一组完成 500 步，最后 50 步均值 0.0304。另有一组记录到 275 步，最后 50 步均值 0.1508。旧 H100 的 BF16 早期 reward 也低于本轮 BF16。 | 保留为各自配置下的历史观察，体现不同运行的差异。正文单列运行条件。 |
| 已核实 | 本轮数据 103,022 条中仅 8 条超过 1024 token。按当前采样重建，种子 42 前 20 步无超长 prompt，43–47 共命中 1 条。 | 1024 截断对本轮主对照没有直接输入影响。旧 H100 批次顺序尚未逐条核对。 |
| 待核查 | AAAI 的坏样本图、量化统计和下游表，以及中期报告的蒸馏与 mean 对照。 | 可追溯的图表尽量复用，注明它们分别支持现象、组合表现或机制中的哪一项。 |

现有产物见 [同种子 BF16 和 QDQ 曲线](../outputs/grpo/0p5b-pure-bf16-seed42-20steps-2026-12-05.GZWbC0/reward-comparison.csv)、[QDQ 五种子汇总](../outputs/grpo/0p5b-qdq-five-seeds-20steps-2026-12-05.dzQR1t/summary.csv)、[H100 事件归档](../outputs/fp4_post/grpo/qwen2_5_0_5b) 和 [AAAI 文稿](../AuthorKit27/fp4_post_aaai_draft.tex)。

**复用规则。** 为旧图表补一张索引，记录 run、模型和数据版本、W-SVD、激活与梯度配置、QDQ/native、硬件、软件版本、批次、实际终止步和评测配置。优先找回 bad-rate 原始样本，以固定规则重算并标注空短输出、重复循环、截断和 0 reward 各自的口径。旧稿中 “Training failed” 逐项改成能核实的事实，例如完成但 reward 偏低、到某步停止、明确报错或缺少评测 checkpoint。带 W-SVD 的旧 full 配方保留为历史组合表现。新实验的权重统一直接 NVFP4，不再引入 W-SVD 因素。坏样本图和 reward 曲线保留出现改善和退化的运行，并报告固定的样本与统计口径。

## 3. 算法一：量化感知自蒸馏与 rollout 恢复

### 3.1 与已有工作的关系

HiFloat4 在其 FP4 配置下将 rollout 退化与激活异常值、量化后大量元素归零联系起来。我们的第一步是在当前 NVFP4 路径上定位相应现象。固定 checkpoint、prompt、chat template、解码参数和采样方式，测 BF16、NVFP4 W4A4，并在可行时分别做仅权重量化和仅激活量化。记录激活归零率、块内极值比例、生成开始后首次出现重复或答案分歧的位置。由此确定现有数据能支持哪一种退化解释。 [HiFloat4，第 3 节](https://arxiv.org/pdf/2607.26515#page=4)

**QATFactory 是本章的直接参照。** 它已经实现从冻结高精度模型到量化学生的 forward-KL 蒸馏和 W4A4 部署，也提供独立的量化感知 RL 实验。其 NVFP4 实验中，W4A16 蒸馏在相同 W4A4 推理口径上可追平或优于 W4A4 蒸馏，取决于模型和指标。其长度与域实验还显示，匹配监督 token 后，较长序列在该设置下总体更好，域间迁移也可能发生。毕业论文把这些结论作为实验设计约束。蒸馏本身作为复用方法，算法章节重点回答**怎样用有限蒸馏预算恢复供 GRPO 使用的 rollout，以及恢复多少才足以改善后续更新**。 [QATFactory v2，第 3.3、4.3、4.5、4.6 节](https://arxiv.org/pdf/2609.39223v2#page=10)

### 3.2 可执行方案

| 优先级 | 实验 | 关键对照与产物 |
| --- | --- | --- |
| P0 | 冻结模型的 rollout 质量基线 | 0.5B 起步，用固定 256–512 条未参与蒸馏的 DeepMath prompts，保留同一组输出与题目 ID。BF16、未蒸馏 NVFP4 W4A4 做配对评测，条件允许时补 W4A16/W16A4 前向定位。 |
| P0 | W4A16 与 W4A4 蒸馏 | 同一个 BF16 教师、同一批教师生成轨迹、同一学生初始权重及可训练参数范围。两组最终均用同一 W4A4 路径评测。复用现有 response-token forward KL，确认 QDQ 权重和激活开关独立。用少量样本校验现有 top-k 近似与完整 KL，分别记录近似损失和评测 KL。 |
| P0 | 蒸馏预算和 GRPO 起步 | 两种蒸馏精度各做一条逐级保存的训练，先用 0、50、200、500 optimizer steps 作为检查点计划，记录实际参与损失的 assistant token 和 GPU 小时。统一按 token 预算比较，冻结评测协议后用其中一个预算进入 20 步 GRPO。 |
| P1 | 数据与长度消融 | 先做 DeepMath 域内和一份可用的域外教师轨迹，同监督 token 比较。若有足够长轨迹，再按同来源、短截断与长截断对照，以实测 token 匹配预算。记录教师答案正确率、长度和数据去重。 |
| P1 | 面向 rollout 的数据选择 | 如需增强算法贡献，测试在相同教师 token 预算下，是否优先蒸馏“教师答对、原始学生常答错”的题目。与随机抽样比较，控制长度与教师正确率，目标是在独立评测集上恢复更多有效奖励组。 |
| P1 | 下游与更长 RL | 用第 5.1 节的五任务协议评估起始 checkpoint、蒸馏后和 GRPO 后的 W4A4 表现。先补已有短跑 checkpoint 的下游分数，再将关键对照延长到 84–100 步，有余量再验证 1.5B。GSM8K 可作为额外的数学评测。 |

在蒸馏长跑之前，用少量固定题目筛选 Qwen2.5-0.5B-Instruct、Qwen3-0.6B-Base 和 Qwen3-1.7B-Base 的 rollout 退化与恢复空间。0.5B Instruct 保留为历史对齐锚点，两款 Qwen3 Base 已确认有本地权重。Qwen2-0.5B-Instruct、Qwen2.5-Math-1.5B 与 Qwen3.5-0.8B-Base 视预算补充。统一保留筛选表和模型各自的模板、解码行为、纯 BF16 与 QDQ 对照。用独立题集确认选中的主场景，并保留效果较弱的模型结果作为适用范围。

报告三段证据。**分布恢复**看持出轨迹上的 forward KL 和 top-1 一致率。**生成恢复**看固定 prompts 上的 accuracy reward、重复/空短/截断率和组内有 reward 方差的 prompt 占比，并分别记录全错组和全对组。**后训练收益**看初始及后续固定集 reward、有效组占比和终点评测。对关键指标按 prompt 配对汇总，置信区间按 prompt 或 seed 计算，避免把同题多条 completion 当作独立试验。

按 QATFactory 的口径，用同一 W4A4 推理路径评测权重适配，按监督 token 比较不同数据预算，同时报告分布保真和下游准确率。冻结教师，优先对齐学生可训练模块的范围。现有 Metis 的 top-k 近似、舍入、scale 策略或权重拆分若与原文配置不同，逐项记录。QAD 训练阶段的 W4A16/W4A4 对照，与随后 GRPO 的 rollout/重算精度分开记录。

方法分析采用有界奖励下的期望差与序列分布总变差的关系，并用 KL 的链式法则说明 token 条件分布偏差如何沿前缀组合。教师前缀上的 token KL 是分布恢复的代理量，实际采样和 GRPO 收益用独立实验验证。若 W4A16 与 W4A4 的排序和 QATFactory 不同，先检查导出/推理 scale 策略、可训练参数、数据长度、token 预算和模型规模。结论限定到本实验条件，按共同的 W4A4 推理口径保留复现结果与差异。

实现入口见 [qat_distill.py](../src/grpo/qat_distill.py) 和 [蒸馏与 checkpoint 说明](fp4_grpo_experiments.md)。

## 4. 算法二：NVFP4 量化上下文与训推一致性

### 4.1 机制假设

FourSight 观察到训练–推理 mismatch 的尾部 token 集中于部分序列，用失配感知序列过滤控制更新，并以稀疏高精度通道补偿改善量化质量。我们的切入点是**固定权重、固定序列、甚至固定同一 token 的激活块时，动态 NVFP4 是否会因同次量化的其他 token 不同而改变结果**。用同一引擎的 decode 与 full-sequence 重算首先隔离这条路径，再测跨引擎情形。 [FourSight，第 3–5 节](https://arxiv.org/pdf/2611.04887#page=4)

设目标 token 的某个 16 元素块为 $x_b$，理想块尺度为 $u_b=\max|x_b|/6$，同次量化的张量级反量化尺度为 $g=\max_b u_b/448$。存储的块尺度是 $s_b=\operatorname{round}_{E4M3}(u_b/g)$，有效反量化尺度是 $g\,s_b$。当输入从 decode 的 $B\times1\times H$ 换成 prefill 或训练重算的 $B\times T\times H$，其他行可能改变 $g$。即使目标块的 $u_b$ 和 E2M1 码值不变，$g\,s_b$ 也可能变化。若 E4M3 不舍入，理想的两级尺度会相消。代码里 torch pack 明确用未舍入块尺度生成 E2M1 码字，TE/native 需实测码字、块尺度、有效尺度以及 GEMM 输出。Tensor Core 舍入或累加顺序用单独的算子对照。 [NVFP4 格式](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.16/user-guide/features/low_precision_training/nvfp4/nvfp4.html) · [QDQ 实现](../src/Metis/Metis/quant.py) · [native 实现](../src/Metis/Metis/native_fp4.py)

主方案定为 **`fixed_mean_bias16`**。每层用独立校准集选择绝对均值最大的 16 个激活通道，减去带符号均值 $\mu$，按校准集的残差峰值固定一级尺度，再补回均值投影。rollout 和训练重算共用这份统计量。动态 moving mean 在 decode 和全序列重算所看的 token 不同，作为历史方案保留。共享本批 prefill 统计量已作为校准来源对照，当前 Native 结果显示它能保持逐 token 一致，但 BF16 MAE 收益不及离线校准。 [多模型尺度与均值结果](fp4_scale_mean_study.md) · [Native 在线实验计划](fp4_fixed_mean_bias16_experiment_plan.md)

理论推导先限定在相同目标块、相同码字的反事实中。若两次有效尺度的舍入误差分别是 $e_1$ 和 $e_2$，单元素反量化差异为 $|c|\,|e_1-e_2|\le 6(|e_1|+|e_2|)$，其中 $c$ 是 E2M1 码值。这个式子把量化上下文的影响落到可测的尺度误差上。若实现使用已舍入的块尺度编码，再增加码值变化项。mean 的效果用同块前后对照检验，分别量化共享均值、量化块重建误差和整层输出误差。

实现上将 activation mean 与 gradient mean 独立开关，允许两者在 W-SVD 关闭时分别运行。现有 native 启动校验把 moving mean 与 W-SVD 和三项选项绑定，需要先解耦并做前向与 dX、dW 的数值校验。activation mean 用固定轨迹检验其前向误差及 TIM。gradient mean 在冻结的同一反向批次上测量 $G-\mu_G$ 的量化误差以及补偿后的 dX、dW 误差，参考为 BF16，舍入方式与随机种子对齐。它只在更新后可能通过改变权重间接影响后续 rollout，用相同起点的短程 GRPO 检验。首轮单卡反事实中，共享 scale 消除了固定块的漂移，共享 prefill mean 的效果因层而异。后续扩大样本后，再决定 mean 对 TIM 的叙事范围。 [固定轨迹首轮结果](fp4_fixed_trajectory_baseline.md)

独立复验中 `fixed` 和 `fixed_mean_bias16` 都在 6,125 个 token 上精确一致。加入 mean16 后，相对 `direct` 的 BF16 MAE 中位比值由 `0.972/0.985` 降为 `0.932/0.906`（decode/full）。局部重建实验支持共享 activation mean 降低量化误差。峰值旁路的失配在固定累加顺序后同样归零，mean16 每个权重版本可以只算一次共享补偿向量。在线训练与吞吐是下一阶段的证据。 [多模型尺度与均值结果](fp4_scale_mean_study.md) · [旁路消融](fp4_prescale_mean_followup.md)

### 4.2 证据链与验收

| 优先级 | 实验 | 验收读数 |
| --- | --- | --- |
| P0 | 同块反事实重放 | 从同一 BF16 前向捕获代表性的 q/k/v/o 与 MLP 输入。保持目标 token 的 16 元素块、权重、舍入与 dtype 不变，周围行换成真实 decode/prefill/训练样本，另加单个 outlier 作机制对照。对比动态 scale 和训练/rollout 两侧共用的固定 scale，输出全局尺度比、存储及有效块尺度、码字变化率、相对重建误差和层输出误差。 |
| P0 | 固定轨迹回放 | 冻结同一 checkpoint 和一组回答 token，分别走 KV-cache decode 与一次性 teacher-forced 重算。统一 token 位移、mask、padding、position IDs 和采样变换。按 BF16、`direct`、`fixed` 和 `fixed_mean_bias16` 复验。隔离校准集，记录越界与饱和，用共享 prefill 和旁路结果界定方法范围。 |
| P0 | 训推指标与实现核对 | 用相同 prefix 和词表对齐的 **raw log-prob** 诊断前向误差，再单独统计按相同采样规则得到的行为 log-prob 与训练重算之差。报告绝对差 P50/P95/P99、序列尾部集中程度、按 token 位置的误差、重要性比率和裁剪占比。先做 BF16 自重放和一条逐 token 对齐用例，确认已有 capture 与 reward 回调没有错步。 |
| P0 | Native GRPO 首轮 | 先接入固定尺度与 mean16，校验 forward、dX 与 dW、版本同步和 batch 账目。Qwen2.5-0.5B-Instruct 从未蒸馏起点跑 `direct`、`fixed`、`fixed_mean_bias16` 各 20 步，统一反向配置、批次与种子，记录同版本 TIM、reward、有效奖励组和吞吐。详见[专项计划](fp4_fixed_mean_bias16_experiment_plan.md)。 |
| P0 | 固定顺序旁路与真实 rollout | 在六个模型的 step 0 比较固定一级尺度、峰值旁路、方差旁路、误差敏感度与组内 GRPO advantage 加权，并测试动态一级尺度搭配普通 GEMM 的峰值旁路。以持出准确率、有效奖励组、同权重 TIM 和耗时衡量。 [专项实验](fp4_advantage_bypass_step0.md) |
| P1 | 动态局部 mean16 | 六模型分别用四卡运行 20 步 `dynamic_local_mean_16` 和 `direct`，每题八条，每步全局 256 条 completion。用训练 reward 和在线同权重 TIM 做配对对照，随后补 step 0/20 持出评测。 [G8 运行与下次接续](fp4_peak_bypass_dynamic_mean_runs.md#下次接续) |
| P1 | 跨模型 Native GRPO | 首轮通过后，Qwen3-0.6B-Base 和 Qwen3-1.7B-Base 各按模型独立校准，完成烟测后分别跑三个配置各 20 步。优先完成两个模型的短跑，再补更多种子和长跑。 [模型和批次安排](fp4_fixed_mean_bias16_experiment_plan.md#3-执行顺序与验收) |

以 $\Delta_t=\log p_\mathrm{train}(y_t\mid x,y_{<t})-\log p_\mathrm{rollout}(y_t\mid x,y_{<t})$ 连接数值误差和策略更新，相同轨迹上的概率比为 $\exp(\Delta_t)$。该量单独记录与策略参数更新带来的变化，解释时同时检查 ratio 尾部和实际裁剪行为。算法章的毕业证据至少要同时覆盖**冻结轨迹上的 mismatch**和**量化层的干预证据**。若固定 scale 消掉主要差距，优先围绕共享 scale 与 mean 的增量来写。若 mean 只降低量化重建误差，章节应收敛到观察到的作用，或调整为共享统计量的方法。若主要误差来自算子或 cache 路径，则报告动态尺度贡献的实测边界，再决定从哪项干预推进。

现有诊断可复用激活、生成质量和日志框架。旧版 mismatch capture 有对齐风险，正式指标采用可复放方式重新生成。 [诊断说明](grpo_diagnostics.md) · [rollout 诊断协议](short_run_rollout_analysis.md) · [QATFactory 的静态激活尺度说明](https://arxiv.org/pdf/2609.39223v2#page=9)

## 5. 联合实验与论文图表

联合主矩阵固定 W-SVD 关闭、模型、数据顺序和采样设置，比较「未蒸馏/蒸馏」与「`direct`/`fixed_mean_bias16`」的四种组合，另有纯 BF16 锚点。Pro 6000 窗口先交付未蒸馏 Native 三组 20 步，将 `fixed` 保留为尺度归因对照。完成 QATFactory 口径的蒸馏评测后，再补两组蒸馏起点的对照。联合配置优先用同一 Native 后端。若只具备 QDQ，先做该后端的冻结回放和有效性核对，整张 QDQ 矩阵按后端独立报告。反向梯度中心化先做同批次 dX、dW 精度消融，再视结果补 A 固定、只切 G 的 20 步。已有 baseline 按实际参数匹配复用，20 步用于验证起步，长期稳定性看跨种子长跑和 checkpoint 固定集评测。 [专项实验矩阵](fp4_fixed_mean_bias16_experiment_plan.md#3-执行顺序与验收)

### 5.1 下游评测协议

下游补测使用五个 EvalScope 任务，共 892 题。数学题为 **AIME 2024、AIME 2025、AMC 2022–2024、MATH-500**，科学推理为 **GPQA-Diamond**。启动时设置 `EVALSCOPE_DATASETS="aime24 aime25 amc math_500 gpqa_diamond"`。由于 ARC 耗时较长，本轮移出补测矩阵，已经完成的历史报告保留。每题贪心生成一条，保持 `do_sample=false`、`temperature=0`、`top_k=0`、`top_p=1.0` 与最多 2048 个新 token，用 EvalScope 的任务专用抽取器与准确率评分。新运行保存 EvalScope 版本、数据集版本和实际 split、题目数、模型模板与精度配置。 [AAAI 文稿的历史评测设置](../AuthorKit27/fp4_post_aaai_draft.tex#L234) · [本地评测入口](../scripts/grpo/run_evalscope.sh)

比较 Direct FP4 与 dynamic local mean16 两种 GRPO 训练配方时，将原始权重和两个第 20 步 checkpoint 全部用同一 BF16 前向解码，以控制推理精度和量化配方。三个状态在同一模型内使用同一实测 batch size。各自 FP4 解码的数据用于观察各配方的端到端表现。 [六模型 BF16 重测](fp4_peak_bypass_dynamic_mean_runs.md#统一-bf16-解码重测)

后续评测先为已有 20 步实验补齐 step 0 和 step 20 的同配置结果，再评选定的蒸馏快照及较长 GRPO checkpoint。FP4 组使用对应的 Native NVFP4 配方和校准，BF16 锚点保留原精度。逐任务报告准确率和相对同模型起点的变化。现有 DeepMath 持出集仍承担域内起步诊断，单列其每题四次采样的结果。 [Native 短跑及持出评测](fp4_native_fixed_grpo_run.md)

毕业论文至少交付四组图表：

1. 原始 BF16 和 direct FP4 的固定 prompt rollout 质量、退化类型及有用奖励组比例。
2. 蒸馏监督 token 与推理质量、RL 起步质量的关系，包含 W4A16/W4A4 同部署口径。
3. 量化上下文变化、scale 干预和端到端 mismatch 尾部的联系。
4. 两因素对照曲线及终点、平台系统图、吞吐/显存和一次复现实验记录。

论文结构建议为绪论与相关工作、NVFP4 与 GRPO 基础、蒸馏及 rollout、训推一致性与均值校正、实验平台设计与实现、总结与局限。会议论文视证据强度决定，优先聚焦超出既有 QAD 流程的贡献，例如量化上下文失配的机制和可验证的干预，再决定是否把蒸馏作为独立贡献一并投稿。

## 6. 毕设系统与验收

参考 QATFactory 的量化配置、训练与部署对齐、checkpoint 流转。项目系统以现有 [仓库架构](architecture.md) 为底座，最小闭环为「配置与数据 → 自蒸馏 → GRPO → checkpoint → 回放与评测 → 报告」。优先交付一个 CLI 入口和可浏览的实验报告，训练继续复用现有入口。 [QATFactory 架构](https://arxiv.org/pdf/2609.39223v2#page=6)

- **配置与产物追踪。** 一份配置声明数据版本、模型、精度、QDQ/native、scale、mean、蒸馏、训练与 rollout 参数。保存环境、版本、种子、checkpoint lineage、退出状态及 reward/质量/TIM 表。
- **后端与回放。** BF16 和 QDQ 作为可移植通路，native 由探测结果决定。统一保存题目 ID、completion token、mask、参数版本和必要 log-prob，使同一轨迹可脱离训练单独回放。
- **评测与展示。** 可按配置和阶段比较 reward、坏样本率、mismatch 分位数、tokens/s、峰值显存与端到端耗时。吞吐比较使用相同采样预算或报告实际 completion token 数。
- **答辩验收。** 演示从配置启动、从 checkpoint 续跑、对同一轨迹做两个后端的回放、导出对照报告。先用已有 0.5B 产物和短作业完成闭环。Web 面板、多节点解耦调度和通用导出列为扩展。

## 7. 算力安排与执行顺序

资源假设是 8 卡 Pro 6000 的窗口可能较短，后续可能使用 8 卡阿里真武 810。Pro 6000 优先保全算法二的 Native 证据，BF16/QDQ 用于蒸馏和可移植对照。真武 810 的软件栈和 Native 算子能力待做实机烟测。各后端分别报告质量和吞吐。冻结轨迹、分位数、绘图、历史审计和日志整理尽量离线执行。所有 GPU 结果同时记录 tokens 与 GPU 小时。

本机近期断网，模型优先取本地共享目录 `/cfs/users/zhangjunyi/fp4-post-models`。Qwen2.5-0.5B-Instruct 现有版本在 [训练资产目录](../outputs/assets/Qwen2.5-0.5B-Instruct)。先复用现有 Python、Transformers、TRL、TE 和本地数据，离线运行。后续遇到必须新增的 Python 包或缺失的模型文件，记录具体缺项与受影响实验，再确认离线 wheel 或迁移方案。

每次验证完成后，按工作项提交代码、参数、解释和精简结果，并在 GitHub 可用时推送。原始激活、checkpoint 和完整日志留在共享盘，仓库记录可回查的路径。

每份实验报告首次出现配置缩写时给出和 CSV 一致的标签，并说明统计来自哪个数据集、覆盖哪些维度和通道、训练与 rollout 是否共享，以及量化和补偿实际如何执行。

QAT 与 GRPO 统一按「卡数 × 每卡 microbatch × 梯度累积」固定每个 optimizer step 的有效全局 batch。先以同一个每卡 microbatch 启动 8、4、2 卡，累积步数按 1∶2∶4 调整。QAT 以 prompts 计数，另记监督 token。GRPO 以 completions 计数，记录每题采样数和每次 rollout 的组数。减少卡数时优先保持每卡 rollout buffer 的体积，并记录由此改变的全局 rollout 批次分段。

| 顺序 | 算力与任务 | 完成条件 |
| --- | --- | --- |
| 1 · P0 | 先保全 Pro 6000 证据。接入固定 scale 与 mean16，完成同轨迹复验、短烟测和 `direct`、`fixed`、`fixed_mean_bias16` 各 20 步。留存 checkpoint 标识、量化尺度、轨迹及环境。 | 能定位动态 scale 的贡献，交付首轮配对 TIM、BF16 保真和在线训练结果。 [专项实验计划](fp4_fixed_mean_bias16_experiment_plan.md) |
| 2 · P0 | 0.5B 两条等监督 token 蒸馏曲线，先跑低预算检查点。只复评少量固定 prompt 再决定是否延长。 | 得到 W4A16/W4A4 在同一 W4A4 路径下的质量与成本曲线。 |
| 3 · P0 | 补齐两因素联合矩阵，复用训练参数匹配的旧结果。Native 用首轮短跑实测估算节点时间，历史 8 卡 QDQ 的 18–22 分钟/20 步作为量级参照。并行核对 AAAI 图表出处。 | 毕业主矩阵、算法单项证据及系统数据闭环可用。 |
| 4 · P1 | Native 首轮通过后，优先补 Qwen3-0.6B-Base 和 Qwen3-1.7B-Base 的三组 20 步，再加关键种子和长跑。蒸馏视预算补第二数据域。7B 优先复用可追溯的 AAAI 结果。 | 对关键结论补跨模型和跨种子证据，形成投稿取舍依据。 |

Pro 6000 窗口关闭后，先在真武 810 上验证 BF16 forward/backward、QDQ 支持、多卡通信、GRPO 两步与 checkpoint 续跑，再安排主矩阵。保留 FP32/BF16 可重放的 token 与选定层激活，必要时用显式模拟复现 E4M3/E2M1 诊断并与 Pro 6000 参考结果比对。若窗口紧，优先完成 **0.5B 的两章证据链、一组关键长跑和系统演示**。

当前待定项为学校对“两项算法＋一个系统”的具体形式和时间节点、可用的老 QAT checkpoint 与原始 rollout 日志、Pro 6000 的剩余窗口，以及真武 810 实机后端能力。
