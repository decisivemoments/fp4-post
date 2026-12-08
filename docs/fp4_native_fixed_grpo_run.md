# Native 固定尺度与 mean16 的 GRPO 首轮

2026-12-06 · [实验计划](fp4_fixed_mean_bias16_experiment_plan.md)

首轮在 Pro 6000 上用 Native NVFP4 比较 `direct`、`fixed` 和 `fixed_mean_bias16`，统一 seed 42、全局每步 256 条 completion、每题 4 条、completion 上限 1024。三个配置各跑 20 步。Qwen2.5-0.5B-Instruct 先启动，Qwen3-0.6B-Base 与 Qwen3-1.7B-Base 依次排队。训练使用 DeepMath shards 1、2、5–9，校准用 shard 0 与技术问答，独立评测用未参与训练的 shard 3。各模型使用自己的冻结校准。实际 TRL 配置没有 `max_prompt_length`，运行参数可在各配置目录查询。

## 接入验证

固定尺度路径复用回放的显式截幅和附加 amax 行。mean16 补偿在主路舍入到 BF16 后加回，每次权重版本更新都会重建打包权重与补偿向量。反向 dW 补偿包含固定均值项，超出截幅上限的激活输入梯度置零。非零梯度夹具验证了这两项以及修改权重后刷新补偿。Qwen2.5-0.5B-Instruct 的两卡 mean16 烟测完成第 2 步，并从完整 DeepSpeed checkpoint 恢复完成第 3 步。

| 固定轨迹 | 有效 token | `fixed` Decode / Full BF16 MAE 比值 | `fixed_mean_bias16` Decode / Full BF16 MAE 比值 | 两种固定方案的最大 TIM |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 3,053 | 1.037 / 1.057 | 0.948 / 0.922 | 0 |
| Qwen3-0.6B-Base | 3,072 | 0.907 / 0.947 | 0.916 / 0.860 | 0 |
| Qwen3-1.7B-Base | 3,031 | 0.942 / 0.939 | 0.971 / 0.968 | 0 |

MAE 比值是三个输入域分别除以同模型 `direct` 后取中位数。前两模型重新走了接入 GRPO 的 BitLinear 前向，三个配置都与原回放探针逐位相同。1.7B 是本轮新校准的冻结探针结果。在 1.7B 上，mean16 两条路径的 MAE 都低于 `direct`，但都高于 `fixed`。 [分域原始数据](results/native_fixed_grpo_frozen.csv)

## 在线同权重诊断

在线日志直接记录采样时的 raw 和 behavior log-prob，拿到相同 completion 后立即用当时的权重全序列重算。每个记录点取每个 rank 首个 rollout 的前两条样本，按 EOS 去掉后续 padding。原始数值用于诊断，损失沿用现有 GRPO 路径。启动时记录四个未更新到下一步的权重版本，分别对应 optimizer step 0、4、9、19。首批在线样本里两个固定尺度方案仍有可见残差，需要与冻结轨迹结果分别陈述。

对一条实际采样的 Qwen2.5-0.5B mean16 轨迹取前 256 个 completion token，冻结初始权重，在受控的 97 个左 padding 下回放。Full forward 显式使用随 attention mask 生成的 position IDs 后，与动态 KV decode 的误差 P95 为 0，最大值约 $3.35\times 10^{-7}$。改回默认位置编号，同一 full forward 的 log-prob 差异 P95 为 1.044。受控回放的动态 KV 与 CUDA Graph decode 逐 token 相同。 [位置与 cache 对照](results/native_fixed_grpo_position_probe.csv)

进一步用 seed 42 重建首批真实 rollout 的提示。Rank 0 的原始张量形状是 `32×245`，首条有效 prompt 有 96 个 token，与在线日志逐位吻合。在所测的前 128 个 completion token 上，CUDA Graph decode 与在线 rollout 逐个相等，默认位置的 full 重算也逐个复现了在线 train。默认位置造成的差值 P95 为 0.893，最大值为 3.654。让 full 使用相同的 mask 相对位置后，**128 个 token 的差值全部归零**。这个结果把这一条轨迹上的差异定位到了位置编号，其他轨迹和权重版本继续实测。 [实际 32 行提示的对照](results/native_fixed_grpo_position_probe.csv)

## 运行与产物

使用现有离线环境和 [TE/cuDNN 路径](fp4_fixed_trajectory_baseline.md#复现与共享盘产物)。设置两卡 `CUDA_VISIBLE_DEVICES` 后，从仓库根目录运行以下命令。Qwen2.5 首轮使用 `GRPO_GENERATION_CUDA_GRAPH=true`。1.7B 使用 `GRPO_BATCH_SIZE=4`、`GRPO_STEPS_PER_GENERATION=8`，各模式内保持相同采样与训练设置。

```bash
bash scripts/grpo/run_native_fixed_study.sh MODEL DATASET MODE CALIBRATION OUTPUT_DIR
python tools/summarize_native_fixed_grpo.py RUN_ROOT
```

实验根目录是 `outputs/grpo/native-fixed-mean16-2026-12-06/`。`initial/` 保留已完成的 Qwen2.5 三组、停止时的 Qwen3-0.6B eager checkpoint 和日志，以及校准和轨迹。`graph/` 保存 Qwen3-0.6B 和 1.7B 的 CUDA Graph 重跑。`reward-summary.csv` 的 `steps` 和 `complete` 标记覆盖范围，`last5_mean` 在完整 20 步后才作为第 16–20 步均值使用。`same-weight-tim-summary.csv` 按模型、配置和权重版本汇总。持出评测使用 shard 3 的 256 题，每题四条 completion，汇总为 `graph/heldout-summary.csv`。 [持出集评测入口](../tools/eval_native_fixed_grpo.py) · [输出目录约定](../AGENTS.md)

## Qwen3-0.6B 的 rollout 耗时

首轮 Qwen2.5-0.5B 启用了 CUDA Graph，Qwen3-0.6B 使用 eager。两个模型的正式实验每次更新都生成 256 条 completion，拆为四个 rollout batch。`fixed_mean_bias16` 的 Qwen2.5 正式步耗时均值为 85.7 秒，平均完成长度为 747 token。Qwen3 前五步为 345.9 秒、666.5 token。两模型每批的最大生成长度均达到 1024。平均长度低于上限时，批内较长的生成仍会延续 decode 循环。

在同一张卡上，固定 `fixed_mean_bias16`、32 行输入、宽度 245、强制生成 256 token，各执行路径测两次并调换顺序。计时包括 prefill、decode、采样和本次 capture。Qwen3 的 eager dynamic KV、eager static KV 和 CUDA Graph static KV 分别约为 19.90、19.84、5.62 秒。Qwen2.5 的同口径结果约为 16.20、16.16、3.71 秒。Qwen3 单独切到静态 cache 计时近似相同，启用 graph 后 rollout 约快 3.5 倍。两个模型都开 graph 时，本测例的 rollout 耗时比约 1.51。这个单卡固定长度对照衡量 rollout，正式 optimizer step 还包含重算、反向和通信。 [原始计时](results/native_rollout_cuda_graph_bench.csv) · [基准脚本](../tools/bench_native_rollout_cuda_graph.py)

固定尺度实现每次量化前会截幅并附加一行以控制 amax，mean16 额外计算残差并将共享补偿加回输出。在 eager 下，这些算子的 launch 也会随每个 decode token 重复。`fixed_mean_bias16` 的一条 0.6B 冻结轨迹上，eager 和 graph 的 90 个目标 token log-prob 逐个相等。0.6B mean16 已通过生成上限 64、全局 batch 8 的单卡两步 Graph 烟测。正式 Graph 队列用相同的 seed 42 从初始权重重跑 0.6B，每组完成后在对应卡组跑 1.7B，两个模型的三种方案都显式启用 Graph。初始 eager 作业只保存模型权重，旧结果作为独立的部分轨迹归档。 [固定尺度前向](../src/Metis/Metis/bitlinear.py#L785) · [Qwen3 Graph 队列入口](../scripts/grpo/run_qwen3_graph_study.sh)

切换后，0.6B 三组均完成了首个正式 optimizer step。`direct`、`fixed`、`fixed_mean_bias16` 的首步耗时从 eager 的 251.5、312.8、340.5 秒降至 Graph 的 133.7、138.0、145.6 秒，提速分别为 1.88、2.27、2.34 倍。每组的首次 reward 和生成 token 统计都与该组 eager 首步一致。1.7B mean16 也用迁移后的校准文件通过单卡两步 Graph 烟测。完整吞吐和 reward 以 20 步汇总为准。

### 两款模型同开 Graph 后的 `direct` 差距

本地 checkpoint 的结构如下。Q/K/V 投影和注意力的工作量取决于 head 数、head 维度和层数，模型总参数量还受 MLP 宽度及词表权重影响。 [Qwen2.5-0.5B-Instruct 配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/main/config.json) · [Qwen3-0.6B-Base 配置](https://huggingface.co/Qwen/Qwen3-0.6B-Base/raw/main/config.json)

| 结构 | Qwen2.5-0.5B | Qwen3-0.6B |
| --- | ---: | ---: |
| 层数 | 24 | 28 |
| Attention heads / KV heads | 14 / 2 | 16 / 8 |
| 每个 head 的维度 | 64 | 128 |
| 每层 Q 投影宽度 | 896 | 2,048 |
| 每层 K 或 V 投影宽度 | 128 | 1,024 |
| 每个 token 的逻辑 KV cache 元素，所有层合计 | 6,144 | 57,344 |

Graph 复用 GPU 工作提交，捕获后的注意力和投影 kernel 每次 decode 仍会执行。逻辑 cache 的 9.33 倍指存入 K 和 V 的元素数。带 mask 的 SDPA 路径还可能先把 K/V 展开到 Q heads，因此实际 SDPA 的读写量取决于执行路径。按 Q 投影宽度和层数粗估，相同上下文长度下 Qwen3 的 attention 点积规模约为 2.67 倍。Qwen3 还额外对 Q 和 K 做逐 head RMSNorm。

在同一卡上分别 profile 一个 `direct` optimizer step。沿用正式作业的每卡 microbatch 8、累积 16、每批生成 32 条、最多 1024 token。两个模型的四批都到达 1024，每批 replay 1023 次，记录的 eager decode 步数都是 0。

| 分段耗时 | Qwen2.5-0.5B | Qwen3-0.6B |
| --- | ---: | ---: |
| 四批 rollout | 62.19 秒 | 117.42 秒 |
| Rollout 数据准备和 reward | 1.12 秒 | 1.16 秒 |
| 训练微批次，除去 rollout 路径 | 7.18 秒 | 10.86 秒 |
| 分段计时之和 | 70.49 秒 | 129.44 秒 |

整步相差 58.95 秒，其中 rollout 相差 55.23 秒，占约 94%。正式作业是两卡，诊断单卡复现了每卡的本地工作量，省去了两卡通信。 [分段数据](results/native_direct_graph_phase_profile.csv) · [诊断入口](../tools/profile_native_grpo_phases.py)

另用合成 Q/K/V，在 batch 32、cache 长度 1268 的相同 mask、BF16 和 Graph 下测试 Transformers 的带 mask SDPA 路径，计入 K/V 展开。Qwen2.5 的 head 形状用时 0.234 ms/层，Qwen3 用时 0.670 ms/层。乘上各自层数，独立 attention 路径的差值约 13.15 ms/token。按状态固定的 4092 次 decode 粗算约 54 秒，与实际新增的 55 秒 rollout 同量级。这项合成核测量提供了注意力开销的解释，完整模型的逐算子耗时另需在真实 rollout 上抓取。 [attention 形状对照](results/native_graph_sdpa_shape.csv) · [测量脚本](../tools/bench_masked_sdpa_shapes.py)

## Qwen2.5-Math 夜间队列

北京时间 2026-12-06 22:04 提交，按 11 小时的用卡窗口估计。两个本地 Math Base checkpoint 都比较 `direct`、`fixed`、`fixed_mean_bias16`，每组 20 次更新，seed 42，Native FP4 + CUDA Graph，每步总共 256 条 completion。和已有实验共用隔离后的 DeepMath 训练集。1.5B 复用已有独立校准，7B 用同口径重新校准 196 个投影。 [夜间队列入口](../scripts/grpo/run_qwen25_math_overnight.sh)

单卡使用同一份 32 行提示，让每条都生成满 1024 token，测 `fixed_mean_bias16` 最重候选的 rollout。1.5B 单批 28.82 秒、PyTorch 峰值保留显存 6.80 GiB，7B 单批 48.11 秒、24.01 GiB。两卡正式配置每个 rank 每步生成四批，因此纯 rollout 分别约 115 和 192 秒。1.5B 又按正式每卡负载跑了一个完整 optimizer step，实测 135.38 秒，其中 rollout 113.26 秒、训练微批次 21.02 秒。单卡计时省去了两卡通信。显存数字来自推理基准，7B 训练侧由队列中的实机更新确认。 [测量数据](results/qwen25_math_overnight_rollout.csv)

现有 Qwen3 剩余训练和持出评测预计约 2–3 小时。释放卡后，1.5B 三组用六张卡并行，预计约 45–65 分钟。7B 先在两张卡验证完整 effective batch 256、生成上限 1024 的一次 mean16 optimizer update。通过后，三组并行预计约 1.5–2.5 小时。若出现显存不足，改用四卡验证并串行跑三组，预留约 3–4 小时。两种排法都保留现有计划的 20 步和全局 batch，四卡重跑单独归档。11 小时用于估算排期。

Math 的状态和原始产物位于 `outputs/grpo/qwen2.5-math-native-graph-2026-12-06/`。`queue-state.log` 记录调度状态，`diagnostics/` 保存校准日志、性能试跑和 7B 训练烟测。更新计时开关时，旧 Bash 在读取原地重写的脚本尾部时退出。0.6B mean16 的 20 步及 checkpoint 已完整保存，随后接回了 1.7B。另两条旧队列在 1.7B 完成后如出现相同退出问题，会由恢复进程接续持出评测。

### 完成情况

Math 队列于北京时间 2026-12-07 03:47 完成，从提交到结束约 5 小时 44 分钟。1.5B 三组各用两卡并行，7B 的两卡烟测显存不足，随后用四卡串行完成三组。两模型六份 `checkpoint-20` 均已校验，7B 的分片索引和四个权重文件齐全。下表为单 seed 的训练 reward。

| 模型 | 配置 | 最高单步 reward | 第 16–20 步均值 |
| --- | --- | ---: | ---: |
| Qwen2.5-Math-1.5B | `direct` | 0.1563 | 0.1148 |
| Qwen2.5-Math-1.5B | `fixed` | 0.1484 | 0.1133 |
| Qwen2.5-Math-1.5B | `fixed_mean_bias16` | 0.1289 | 0.0773 |
| Qwen2.5-Math-7B | `direct` | 0.2656 | 0.2203 |
| Qwen2.5-Math-7B | `fixed` | 0.2070 | 0.1578 |
| Qwen2.5-Math-7B | `fixed_mean_bias16` | 0.1719 | 0.1328 |

Qwen2.5-0.5B-Instruct、Qwen3-0.6B-Base 和 Qwen3-1.7B-Base 也各有三个完整的 20 步 checkpoint。前期的 Bash 退出码 127 保留在原日志，训练完成以最后的 checkpoint 状态、权重和训练历史核验。三模型的持出评测全部完成，共 18 份，每份 256 题、每题四条。在重建汇总时，修复了 Unicode 行分隔符被误识别为 JSONL 换行的问题，逐份验证了 1024 条记录和每题四个唯一的采样编号。Math 夜间队列的预算覆盖 20 步训练。 [五模型训练汇总](results/native_graph_grpo_20step_reward.csv) · [持出评测汇总](results/native_graph_grpo_heldout.csv)

## 持出和下游准确率补测

2026-12-08 的评测队列复用 0.5B、0.6B 和 1.7B 原有的 `fixed_mean_bias16` 持出结果。Math-1.5B、Math-7B 补测 step 0/20，7B 加载四卡回退运行的分片 checkpoint。五个已有训练 checkpoint 的模型均补五项下游任务 step 0/20。Qwen3-4B 复用独立冻结校准测 `fixed_mean_bias16` step 0，该配方暂无第 20 步训练 checkpoint。

0.5B、0.6B、1.7B 的原始评测在 `outputs/grpo/native-fixed-mean16-2026-12-06/graph/{heldout,downstream}/`，Math 在 `outputs/grpo/qwen2.5-math-native-graph-2026-12-06/{heldout,downstream}/`。Qwen3-4B 的初始评测在 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/{heldout,downstream}/`。 [下游和持出协议、启动命令与结果格式](fp4_peak_bypass_dynamic_mean_runs.md#持出和下游准确率补测)
