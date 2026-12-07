# Native NVFP4 固定尺度与 mean16 实验计划

2026-12-06 · 硕士论文算法二 · 待执行

**主方案选 `fixed_mean_bias16`。** 先用 Qwen2.5-0.5B-Instruct 打通从冻结回放到实际 GRPO 的流程，再在 Qwen3-0.6B-Base 和 Qwen3-1.7B-Base 上各跑同一组三个短程对照。用 `direct` → `fixed` 测共享一级尺度对训推失配（training–inference mismatch，TIM）的作用，用 `fixed` → `fixed_mean_bias16` 测稀疏中心化配方的额外收益。各模型的组内对照使用同一个未蒸馏起点，关闭 W-SVD 和 gradient mean。自蒸馏与反向梯度中心化随后独立验证。 [硕士论文总计划](masters_thesis_plan.md)

## 1. 参考文献与可检验假设

| 参考工作 | 本实验采用的口径 |
| --- | --- |
| [FourSight，第 3–5 节](https://arxiv.org/pdf/2611.04887#page=4) | 按 token 和序列观察 mismatch 尾部。FourSight 按方差选通道，用融合 BF16 补偿，并用序列过滤控制更新。本地 `fixed_peak_bypass16` 按峰值选通道、用 FP32 补偿，用作稀疏高精度旁路的数值对照。主实验统一过滤和重要性校正设置，首轮沿用可运行的 Native direct 设置。 |
| [QATFactory v2，第 3.2.3、3.3、4.3 节](https://arxiv.org/pdf/2609.39223v2#page=9) | NVFP4 部署用静态张量级激活尺度和动态块尺度，QATFactory 从训练时的 running amax 得到部署尺度。本实验用独立离线校准集，并记录每层的尺度及其共享范围。自蒸馏单独对比 W4A16 与 W4A4，同监督 token 预算、同 W4A4 部署口径。 |
| [Outlier Suppression+，第 4 节](https://aclanthology.org/2023.emnlp-main.102/) | 通道平移与线性补偿已有 PTQ 先例。这里要测的是稀疏固定均值在 Native NVFP4 中的量化收益，以及它和共享尺度组合后的训推一致性、补偿代价和 RL 表现。 |
| [VeXact](https://arxiv.org/abs/2605.14220v2)、[Thinking Machines 的 batch-invariant 实验](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | 用同一权重版本、同一轨迹隔离数值失配和策略更新。用冻结层输入、改变批形状的对照隔离量化和 GEMM 规约。跨引擎与同引擎两条结果分别报告。 |
| [HiFloat4，第 4.1–4.3 节](https://arxiv.org/pdf/2607.26515#page=4) | 量化噪声和激活归零可能影响采样质量。NVFP4 这边单独测非零映射为零的比例、重复和截断、正确率及有效奖励组，检验本项目的 rollout 是否有对应变化。 |

**已有依据。** Native 独立回放覆盖两个模型、三类输入和 6,125 个有效 completion token。`fixed` 与 `fixed_mean_bias16` 都逐 token 精确一致。相对同组 `direct` 的 BF16 MAE 中位比值在 decode/full 分别为 `0.972/0.985` 与 `0.932/0.906`。固定顺序峰值旁路同样精确一致，且 MAE 比值为 `0.890/0.887`。按本批 prefill 原始峰值定尺度并共享 mean16 时，decode 比值为 `1.028`。这些结果支持选离线配方做下一轮验证，并明确了校准来源和旁路实现的影响。 [独立回放](fp4_scale_mean_study.md) · [旁路规约对照](fp4_prescale_mean_followup.md) · [Prefill 汇总](results/fp4_prefill_logprob_rollup.csv)

1. **尺度与一致性。** 共用一级尺度，应使相同目标激活块的有效反量化尺度与周围 token 解耦。若层输出或 log-prob 仍有差异，先找首个分歧层，区分算子、KV cache、权重同步和其他执行路径。
2. **mean16 与保真。** 固定统计量后，每层中心化 16 个绝对均值最大的通道，应使持出数据上量化重建和相对 BF16 的 log-prob 误差下降，同时保持与 `fixed` 接近的一致性。重建、层输出、模型 log-prob 和 rollout reward 各自检验。
3. **训练迁移。** 验证上述现象能否延续到参数更新后的 checkpoint，并测量对 reward、有效奖励组及吞吐的影响。短跑只衡量起步，长期稳定性用更长训练和多种子确认。

## 2. 主矩阵与方法定义

| 配置 | 张量级激活尺度 | 激活处理与职责 |
| --- | --- | --- |
| 纯 `bf16` | 无 | BF16 full/decode 同轨迹参考和 held-out 质量锚点。完整运行参数匹配时复用已有在线锚点。 |
| Native `direct` | 每次调用对原始激活动态求 | 直接 NVFP4，主基线。 |
| Native `fixed` | 独立校准集上的原始激活峰值 | 共享每层的一级尺度，二级块尺度实时计算，尺度消融。 |
| Native `fixed_mean_bias16` | 同一校准集上中心化残差的峰值 | 每层按非 padding 激活的绝对通道均值排序，固定选 16 个，减去带符号均值后量化残差，在线性输出补回 $\mu_{16}\hat W^\top$。均值、通道和一级尺度由 rollout 与训练重算共用。 |

`fixed` 与 `fixed_mean_bias16` 各自按待量化张量定一级尺度，两者之差反映完整中心化配方的增量。冻结回放里再加一个**共用 `fixed` 原数值尺度、只开或关 mean16** 的小对照，同时报告截幅率，区分均值处理和重新校准的影响。原 FP32 GEMM 与固定顺序峰值旁路沿用已完成的数值对照。两级尺度的具体计算见 [总计划的机制分析](masters_thesis_plan.md#41-机制假设) 和 [回放探针](../tools/study_fp4_scale_mean.py)。

校准先复用原始复验的独立校准样本、分批与统计口径，冻结同一模型整轮使用的通道、均值与 `amax`。记录 checkpoint、样本 ID 与数据版本、模板、mask、padding、层名、dtype、通道索引、带符号均值、`amax` 和校准产物 hash。重用原探针时，mean 只聚合非 padding，`amax` 统计输入投影的整批位置。报告持出集和训练中每层、每阶段的真实 token 越界比例，监看固定尺度随权重更新的适用范围。校准、GRPO 训练与固定评测按样本隔离。

## 3. 执行顺序与验收

| 优先级 | 实验与产物 | 完成条件 |
| --- | --- | --- |
| P0.1 · 接入与烟测 | 先在 1–2 卡上打通独立的固定 scale、激活 mean16 开关和校准文件。用现有 `tools/study_fp4_scale_mean.py` 的冻结真实激活测 pack、主路与补偿，再缩短生成长度验证两步更新和一次同卡数 checkpoint 续跑。 | `direct` 与现有参考对齐。固定路径在同一输入上对齐回放结果，并记录二级块尺度、码字、forward/dX/dW 误差及训练更新。记录两侧实际使用的 kernel，校验校准 hash 和权重版本匹配。 |
| P0.2 · 正式固定轨迹 | 复用现有两模型和普通 DeepMath、长输入 DeepMath、技术问答轨迹。Qwen2.5-0.5B-Instruct 补一批独立数学题的长 completion 回放。固定回答 token，比较 BF16 与三个 Native 配置，同时跑共用原尺度的 mean16 对照。 | 报告 raw TIM、BF16 保真、局部重建及截幅。用冻结层输入改变 token 行数与邻居，确认量化主路和补偿各自的差异。报告精确相等 token 数，核对原有 6,125 token 结果的可重放性。 |
| P0.3 · Native GRPO 20 步 | Qwen2.5-0.5B-Instruct，seed 42，同一种卡数跑 `direct`、`fixed`、`fixed_mean_bias16`。先跑当前已可用的进程内 rollout 路径。保存 0、5、10、20 步快照和首次更新前的 rollout。 | 每个设定完成 20 个 optimizer updates。用同版本权重测在线 TIM，在 step 0、20 做固定题集独立采样。配对报告 20 步曲线、前后各 5 步均值、最高单步 reward、有效组比例和实际吞吐。 |
| P1.1 · 两个 Qwen3 Base 的 Native GRPO | 先跑 Qwen3-0.6B-Base，再跑 Qwen3-1.7B-Base。各自完成离线校准、BF16 与 Native 的固定轨迹回放、两步烟测，再用 seed 42 跑 `direct`、`fixed`、`fixed_mean_bias16` 各 20 步。0.6B 复用已有独立回放轨迹，1.7B 用同一组持出题生成自己的固定轨迹。 | 新增六个短跑结果。每个模型内配对报告 TIM、BF16 MAE、首次与最高单步 reward、前后各五步均值和有效奖励组比例。保留收益弱的模型结果。 |
| P1.2 · 多种子与长跑 | 先用 seed 43、44 复验决定结论的关键对照 `fixed` ↔ `fixed_mean_bias16`。若共享尺度的在线收益是主要结论，同样复验 `direct` ↔ `fixed`。有窗口时选一个完成三组短跑的模型，将主配置和配对基线延长到 84 步。 | 报告逐种子结果及持出得分。若短跑与长跑趋势不同，分别给出两个区间的结果。 |
| P1.3 · 跨引擎 | 若独立 rollout 引擎支持同一校准元数据与补偿，补同版本权重的跨引擎冻结回放。 | 注明 kernel、精度、张量并行方式和尺度共享口径。 |
| P1.4 · 下游评测 | 后续为已完成的 step 0、20 和选定长跑 checkpoint 补 AIME 2024、AIME 2025、AMC 2022–2024、MATH-500、ARC、GPQA-Diamond。复用 [总计划的 AAAI 评测协议](masters_thesis_plan.md#51-下游评测协议)，各配置保留自身 Native 配方。 | 保存逐任务准确率、题目数、相对同配置起点的变化，以及 EvalScope 版本和实际数据 split。 |

**接入要点。** 当前在线 GRPO 入口只有 Native direct 和已有 moving mean 路径的运行校验。原回放探针用显式截幅和附加 amax 行来控制 TE 的动态量化器，这条路径先用于数值对照，单独标注附加行开销。有固定尺度实现后，再对齐其数值并测吞吐。补偿每个权重版本重算，与当前打包权重使用同一份 $\hat W$。在 optimizer update、rollout 同步和 checkpoint 加载后验证缓存刷新。训练前向若缓存补偿，反向仍需校验当前方案的均值项对 `dW` 的贡献。用无量化等价式做基准，再对齐同舍入设置的显式量化参考和超界输入的截幅梯度策略。三个 Native 主组使用同一类反向精度、舍入与梯度处理。 [GRPO 入口](../src/grpo/grpo.py) · [Native forward/backward](../src/Metis/Metis/native_fp4.py) · [校准及截幅说明](fp4_scale_mean_study.md)

**控制变量和批次。** 固定模型版本、数据 split 和顺序、chat template、reward、优化器、生成参数、KV cache 策略、采样组大小和 seed。主跑暂用 0.5B launcher 配置的每卡 microbatch 8、每题 4 条 completion、全局每步 256 条 completion。保持 `steps_per_generation=4` 时，8/4/2 卡分别累积 4/8/16 步，每轮 rollout 分别生成 256/128/64 条 completion。同一组对照用同一 rank 布局和 rollout 切分。默认 completion 上限 1024，prompt 长度记录实际 TRL 是否支持并启用了 1024 token 截断。已有每卡 batch 96 的曲线作历史参照，新主矩阵按实测配置配对。 [跨卡数 batch 协议](fp4_grpo_experiments.md#effective-batch-across-gpu-counts) · [0.5B 默认配置](../configs/grpo/model_env/qwen2_5_0_5b.sh)

**Qwen3 Base 的本地权重与批次。** 已确认 `/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B-Base` 和 `/cfs/users/zhangjunyi/fp4-post-models/Qwen3-1.7B-Base` 都有模型配置、tokenizer 和 `model.safetensors`。接入时给两者各建独立的 `_base` 启动配置，烟测中确认本地加载、模板渲染与答案判分。两模型分别校准并保存各自的 scale、通道与均值，跨模型共用题目 ID 和评测协议。同一模型的三组锁定模板和采样参数。0.6B 从 microbatch 8、`steps_per_generation=4` 起步，1.7B 从 microbatch 4、`steps_per_generation=8` 起步，8/4/2 卡的累积步数分别为 4/8/16 和 8/16/32。两者的目标均为每题 4 条、每次更新 256 条 completion。烟测按显存定最终 microbatch，组内保持实际配置一致。reward、MAE 和 TIM 的改善先在每个模型内相对自己的基线计算。 [现有 1.7B batch 参考](../configs/grpo/model_env/qwen3_1_7b.sh)

## 4. 记录指标与结论口径

### 固定顺序峰值旁路与 advantage 选通道

先在 Qwen2.5-0.5B-Instruct 和 Qwen2.5-Math-1.5B 的 step 0 比较 `direct`、`fixed`、`fixed_mean_bias16` 和逐行按固定顺序累加的 `fixed_peak_bypass16`。共享题目、采样、CUDA Graph 和计时口径。按同权重的实际采样 token 报告 TIM，同时报告显式对齐 position IDs 后的 TIM、准确率、有效奖励组比例和 rollout 耗时。

六模型对照先用独立校准题上的 BF16 多回答轨迹与数学 reward 计算组内 GRPO advantage。四种固定顺序旁路共用一级尺度和每层 16 通道预算。误差敏感度选法在峰值、方差各前 32 通道的并集中，用回答平均 log-prob 的梯度与 Native FP4 反量化误差之积估计局部影响。加权版按回答的 $|A_i|$ 加权，两者共用题目、回答和候选集合。另在同一峰值掩码下测试动态一级尺度与普通 FP32 GEMM 的组合。校准与 step 0 持出题独立，结果记录准确率、有效组比例、TIM 与实际生成耗时。 [六模型方案与结果](fp4_advantage_bypass_step0.md)

早期双模型 step 0 中，Math-1.5B 的峰值旁路比 mean16 多答对 12 条，准确率和有效组比例接近 `fixed`，生成耗时高于 `fixed`。六模型对照已完成，下一阶段用相同补偿实现补纯残差 L1/L2，对照残差乘梯度的增量。另从同一隔离数据和起点对比 `direct` 与 `dynamic_local_mean_16` 的 G8 短跑。持出收益和生成耗时共同决定旁路方案是否进入 20 步 GRPO。 [step 0 运行记录与接续顺序](fp4_peak_bypass_dynamic_mean_runs.md#下次接续)

| 指标 | 记录方式 |
| --- | --- |
| 同轨迹数值 TIM | 对同一 token 前缀、mask、position IDs 与权重版本，计算 $\Delta_t=\log p_\mathrm{train}-\log p_\mathrm{rollout}$。raw log-prob 用相同的 log-softmax 口径，报告 $\lvert\Delta_t\rvert$ 的 P50/P95/P99、最大值、精确相等计数，以及尾部 token 在序列和位置上的集中度。 |
| 实际策略差异 | 对采样策略生效后的行为概率另存 `behavior_logprob`，训练侧保存同一采样口径的重算结果及支持集变化，按完备的配对日志计算 $\exp(\Delta_t)$、尾部与实际裁剪比例。另存 GRPO 更新前后策略比率。键使用权重版本、rollout ID、prompt ID、completion ID 与 token position，先用 BF16 同轨迹校验对齐。 |
| 量化与 BF16 保真 | 分别记录 decode 和 full 相对同路径 BF16 的 token log-prob 平均绝对误差（MAE），以及固定输入的重建相对 L2、层输出误差、E2M1 非零映射为零占比与截幅率。报原值及同组相对 `direct` 的比值。 |
| Rollout 与学习 | 训练 batch 记录逐步 accuracy reward、首次更新前/前五步/末五步均值、最高单步，以及有 reward 方差、全错、全对的 prompt 组比例。用同一份持出 DeepMath 题集在 step 0 和 20 采样，计划 256–512 题，由 smoke 确认预算后固定题数，同时记录重复、空短和长度上限截断率。 |
| 成本与稳定性 | 记录 rollout tokens/s、每步耗时、峰值显存、实际 token 数和 GPU 小时，并区分诊断开销。记录非有限 loss/grad、跳过更新和异常退出。持出集按 prompt 配对汇总及 bootstrap，在线曲线按 seed 报告。 |

若 `fixed` 相比 `direct` 降低尾部 TIM、`fixed_mean_bias16` 相比 `fixed` 进一步降低 BF16 MAE 并维持一致性，就分别陈述尺度和中心化的作用。若 reward 的配对差异只出现于单种子或早期训练，则报告其区间和适用条件。固定尺度后若在线越界随训练上升，先用 step 20 checkpoint 和同一持出轨迹诊断，重新校准作为额外对照单列。20 步的最低交付是三组完整原始数据、差异归因、一份配对汇总及可复跑配置。

## 5. 与自蒸馏、平台和算力安排衔接

- **自蒸馏与梯度。** 保持总计划的 W4A16/W4A4 自蒸馏对照，按同一 W4A4 路径评估。联合矩阵用「未蒸馏/蒸馏」×「`direct`/`fixed_mean_bias16`」，主轮 `fixed` 作为尺度归因证据。gradient mean 先做同批次、同舍入的 `dX/dW` 对照，通过后固定 activation 配置，只切换 G 做短跑。 [自蒸馏与联合实验总计划](masters_thesis_plan.md#5-联合实验与论文图表)
- **GPU 窗口。** Pro 6000 先完成 Native P0.1–P0.3，再优先安排两个 Qwen3 Base 的短跑，然后增加种子和步数。卡数不足按 8→4→2 保持 optimizer batch，先测 rollout 和吞吐再估实际节点时。真武 810 先跑 BF16/QDQ 和通信烟测，通过原生算子及元数据验证后再扩大 Native 矩阵。QDQ 数据按后端单报，因为现有结果显示固定尺度下仍可能有残差。 [QDQ 残差结果](results/fp4_fixed_scale_qdq_logprobs.csv)
- **复现和历史数据。** 平台保存每个 run 的参数、软件版本、校准及权重 hash、题目与轨迹索引、指标表和退出状态，原始日志和权重放共享盘。优先复用可追溯的 AAAI/H100 图表，记录原配置，给旧 log 重新核对指标口径。每个完成的工作项提交代码、文档和精简结果，GitHub 可用时推送。
