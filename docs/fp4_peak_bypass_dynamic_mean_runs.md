# 固定顺序峰值旁路的 step 0 与动态均值短跑

2026-12-07 · [专项实验计划](fp4_fixed_mean_bias16_experiment_plan.md) · [下次接续](#下次接续)

## 固定顺序峰值旁路的 step 0

Qwen2.5-0.5B-Instruct 和 Qwen2.5-Math-1.5B Base 分别比较 Native `direct`、`fixed`、`fixed_mean_bias16` 和 `fixed_peak_bypass16`。前三组复用生产前向，旁路组复用冻结探针的逐行 FP32 固定顺序乘加。主路对独立校准的峰值通道做掩码并固定一级尺度，旁路使用这些通道的原始激活和同一份 FP4 权重的反量化值。两模型复用正式 GRPO 的校准产物。

每组在不更新权重的情况下使用 DeepMath shard 3 的相同 64 道持出题，每题采样四条，复用现有答案判分。题目 seed 为 123，采样 seed 为 42，batch 为 8 题、32 条 completion，temperature 为 1，最多生成 1024 token，全组使用 CUDA Graph。采用 64 题使每组样本量对应一个 GRPO optimizer step 的 256 条 completion。

实际采样 token 的 raw log-prob 与同权重 full-forward 逐 token 配对。TIM 同时报告默认位置编号与显式按 mask 对齐的结果。计时包含 CUDA Graph capture、采样和 rollout log-prob 记录，分开统计生成时长与有效 token 吞吐。Full 重算和答案评分在计时结束后执行。

运行使用 [step 0 启动脚本](../scripts/grpo/run_peak_bypass_step0.sh)、[评测入口](../tools/eval_native_fixed_grpo.py) 和 [汇总脚本](../tools/summarize_peak_bypass_step0.py)。两模型分别使用 GPU 6、7。初始 0.5B 旁路跳过 Metis 参数初始化，改变了 CUDA 采样随机状态。四组统一模型包装的初始化后，通过 tmux `fp4-step0-0p5-paired` 在同卡复跑旁路。初始旁路原始结果保存在 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/superseded-step0/qwen2.5-0p5/`。Math-1.5B 的正式旁路直接使用统一后的初始化路径。

原始输出位于 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/step0/<模型>/<模式>/`，包含 `step-0.jsonl`、`same-weight-logprobs-rank0.jsonl`、`step-0.batches.jsonl`、`run.log` 和 `run.exit`。输出根目录的 `step0-summary.csv` 汇总准确率、有效组比例、耗时和两种 TIM，`paired-comparison.txt` 保存按题做配对 bootstrap 的差异结果。 [精简结果 CSV](results/native_peak_bypass_step0.csv)

| 模型 | 模式 | 准确率 | 有效组比例 | 默认 TIM P95 / P99 | 位置对齐 TIM P95 / P99 | rollout 秒数 | 有效 token/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | `direct` | 7.03% | 21.88% | 1.167 / 2.036 | 1.166 / 2.043 | 125.4 | 1,568 |
| Qwen2.5-0.5B | `fixed` | 3.13% | 10.94% | 1.078 / 1.908 | 0 / 0 | 132.8 | 1,429 |
| Qwen2.5-0.5B | `fixed_mean_bias16` | 6.25% | 17.19% | 1.016 / 1.801 | 0 / 0 | 143.2 | 1,339 |
| Qwen2.5-0.5B | `fixed_peak_bypass16` | 4.69% | 15.63% | 0.905 / 1.622 | 0 / 0 | 215.5 | 840 |
| Qwen2.5-Math-1.5B | `direct` | 12.11% | 28.13% | 0.549 / 1.095 | 0.549 / 1.077 | 208.6 | 878 |
| Qwen2.5-Math-1.5B | `fixed` | 11.72% | 32.81% | 0.469 / 0.943 | 0 / 0 | 218.5 | 796 |
| Qwen2.5-Math-1.5B | `fixed_mean_bias16` | 6.64% | 23.44% | 0.497 / 0.968 | 0 / 0 | 231.3 | 735 |
| Qwen2.5-Math-1.5B | `fixed_peak_bypass16` | 11.33% | 31.25% | 0.431 / 0.868 | 0 / 0 | 321.9 | 558 |

固定顺序旁路在位置对齐后共有 360,546 个 token 逐个相等，单独固定尺度和加共享 mean16 也各自完全对齐。默认位置路径仍有 TIM。旁路的两个准确率点估计都低于 direct，配对差异区间均覆盖 0。Math-1.5B 上旁路相对 mean16 多答对 12 条，有效组多 5 题，与 `fixed` 只差 1 条答对的回答和 1 个有效组。旁路在两个模型上的总生成时间分别为 direct 的 1.72 倍和 1.54 倍。相对 mean16 的 Math 收益适合作为小范围选通道验证的线索，后续一起比较 `fixed` 的质量和耗时。

## Dynamic local mean16 的四卡队列

按 Qwen3-4B、Qwen2.5-Math-7B、Qwen2.5-Math-1.5B、Qwen3-1.7B-Base、Qwen3-0.6B-Base、Qwen2.5-0.5B-Instruct 的顺序，串行运行六组 Native 20 步 GRPO。四卡运行，seed 42，每步全局 256 条 completion，每题八条，生成上限 1024，采用 CUDA Graph、原隔离后的 DeepMath 训练集与 Native FP4 反向。同权重 TIM 记录 optimizer step 0、4、9、19。按模型使用 microbatch 2、2、4、4、8、8，保持每 rank 每次 rollout 32 条。

初始四条版沿用此前五模型的 Native 短跑口径。按要求在 Qwen3-4B 完成四步后停止，Math-7B 在加载阶段停止。该版日志单独保存在 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/dynamic-local-mean16/`，其中 `STOPPED.md` 标注原因。八条版从原始 checkpoint 重开。固定每步 256 条 completion 时，四条与八条分别对应 64 与 32 个独立 prompt。若比较组大小，需另做同训练集、同预算的纯 BF16 四条与八条对照，记录每步有效组数和持出集 step 0→20 的变化。早期纯 BF16 跑的是每题八条、每步 768 条 completion。 [近期 Native 训练](fp4_native_fixed_grpo_run.md) · [早期 BF16 启动参数](../outputs/grpo/0p5b-pure-bf16-seed42-20steps-2026-12-05.GZWbC0/training_arguments.json)

`dynamic_local_mean_16` 在每次线性调用中用全部输入行计算通道均值，选绝对值最大的 16 个通道，用带符号的均值中心化。一级尺度由当次残差动态计算，随后补回同一份 FP4 权重反量化后的均值投影。前向按已打包 FP4 权重稀疏解码选中的列，避免为补偿常驻整块 FP32 权重。反向复用 Native STE 和均值补偿，gradient mean 和 W-SVD 均关闭。

使用 [四卡队列脚本](../scripts/grpo/run_dynamic_local_mean16.sh) 和 [Native GRPO 启动入口](../scripts/grpo/run_native_fixed_study.sh)，tmux 会话为 `fp4-dynamic-mean16-g8`，使用 GPU 1–4。八条版输出位于本轮根目录的 `dynamic-local-mean16-g8/`。

## 同口径 G8 Direct

2026-12-07 21:51（北京时间）启动 `fp4-direct-g8`，使用 GPU 0、5、6、7。六个模型的顺序、初始权重、训练集、种子、microbatch、生成上限、CUDA Graph、优化器以及 FP4 反向均和动态均值队列对应。选项 `NATIVE_GRPO_MODE=direct` 切换到 Native FP4 的普通动态量化前向。已核对首个 Qwen3-4B 两边落盘的训练、数据、模型和脚本参数，实验选项的差异是 `metis_native_fixed_mode`。21:54 核查时 Direct 已完成首个 optimizer step，四张卡均已记录 TIM。

两个队列都使用 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/`。Direct 在 `direct-g8/`，包含 `<模型>/direct/` 中的权重、参数和逐 token TIM。动态均值与 Direct 各自保存 `queue-state.log`、`<模型>-<模式>.log`、`<模型>-<模式>.exit`、`reward-summary.csv` 和 `same-weight-tim-summary.csv`。汇总在每个模型退出后刷新，运行中的 step 以逐模型日志为准。遇到 OOM 自动以 microbatch 1 重试到独立的 `retry-microbatch1/`，保留初次记录，分析时核对实际成功的参数。TIM 在 optimizer step 0、4、9、19 的第一次生成中每卡采两条，报告原始及位置对齐的结果。

### 四卡 G8 的 batch 账目

- `GRPO_NUM_GENERATIONS` 是每道题的 completion 数。底层启动脚本裸跑默认 4，两个 G8 队列显式设 8。TRL 跨 rank 收集奖励，再按同一道题的 8 条 completion 计算组内 advantage。每个组的奖励全相同时，组内 advantage 为零。
- `GRPO_BATCH_SIZE` 是单卡一次训练 microstep 的 completion 数。设卡数为 $R$，单卡 microbatch 为 $m$，指定的全局 optimizer batch 为 $B$，则 `gradient_accumulation_steps = B / (R × m)`。底层脚本算出该值并传给 Trainer。DeepSpeed ZeRO-2 的 `auto` 读取实际 Trainer 参数。有时日志会提示 Accelerate 初始值 1 与 DeepSpeed 不同，随后采用 DeepSpeed 的值。Qwen3-4B 两组实际配置均为 32。
- `GRPO_STEPS_PER_GENERATION` 是一批 rollout 拆成的训练 microstep 数，记为 $S$。生成时单卡采 $m × S$ 条、全局采 $R × m × S$ 条。底层脚本要求 $B$ 是 $R × m$ 的整数倍，同时全局 rollout 能分成完整的 prompt 组。当前四卡队列设 $S=32/m$，每次 rollout 全局 128 条，即 16 题 × 8 条。由于 `num_iterations=1` 且梯度累计步数为 $2S$，每个 optimizer step 消耗两批新 rollout，共 256 条、32 个题组。

| 模型 | 单卡 microbatch | 梯度累计 | 每批 rollout 拆分的 microstep 数 | 全局 rollout / optimizer batch |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B、Qwen2.5-Math-7B | 2 | 32 | 16 | 128 / 256 |
| Qwen2.5-Math-1.5B、Qwen3-1.7B | 4 | 16 | 8 | 128 / 256 |
| Qwen3-0.6B、Qwen2.5-0.5B | 8 | 8 | 4 | 128 / 256 |
| OOM 重试 | 1 | 64 | 32 | 128 / 256 |

独立调用底层脚本换 8、4、2 张卡时，固定 $B$ 会自动调整梯度累计。若还要固定每次生成的全局 completion 数，需同时设 $S=\text{全局 rollout batch}/(R × m)$。例如 $m=8$、全局 rollout 为 128 时，8、4、2 张卡应分别设 `GRPO_STEPS_PER_GENERATION=2/4/8`。GPU 拆分和有效生成长度仍可能改变实际轨迹与耗时，速度结论记录实测卡号和 token 数。

各实验使用 [现有离线环境与 TE/cuDNN 路径](fp4_fixed_trajectory_baseline.md#复现与共享盘产物)。在该环境下，从仓库根目录复跑并给新运行指定新输出目录。

```bash
export PATH="$PWD/.conda-fp4/bin:$PATH"
run_root=outputs/grpo/native-fp4-bypass-dynamic-rerun
CUDA_VISIBLE_DEVICES=6 bash scripts/grpo/run_peak_bypass_step0.sh qwen2.5-0p5 "$run_root/step0"
CUDA_VISIBLE_DEVICES=7 bash scripts/grpo/run_peak_bypass_step0.sh qwen2.5-math-1p5 "$run_root/step0"
CUDA_VISIBLE_DEVICES=1,2,3,4 GRPO_NUM_GENERATIONS=8 bash scripts/grpo/run_dynamic_local_mean16.sh "$run_root/dynamic-local-mean16-g8"
CUDA_VISIBLE_DEVICES=0,5,6,7 GRPO_NUM_GENERATIONS=8 NATIVE_GRPO_MODE=direct \
    bash scripts/grpo/run_dynamic_local_mean16.sh "$run_root/direct-g8"
python tools/summarize_peak_bypass_step0.py "$run_root/step0"
```

## 持出和下游准确率补测

2026-12-08 启动六模型准确率补测。G8 组对比初始权重 + Native Direct、Direct G8 的 `checkpoint-20`、dynamic local mean16 G8 的 `checkpoint-20`。每份训练后 checkpoint 沿用其对应的 Native 前向。DeepMath 复用 shard 3 的 256 道题、选题 seed 123、采样 seed 42、每题四条、temperature 1、最多 1024 token、单卡每批 8 题和 CUDA Graph。逐样本结果放在 `direct-g8/heldout/` 与 `dynamic-local-mean16-g8/heldout/`。

下游采用 [总计划的五任务口径](masters_thesis_plan.md#51-下游评测协议)。EvalScope 1.15.1 复用模型自带对话模板及任务专用判分，贪心生成，每题一条，最多 2048 token，单卡 batch 16。各状态使用 AIME 2024/2025 各 30 题、AMC 2022–2024 共 134 题、MATH-500 共 500 题和 GPQA-Diamond 198 题。公开镜像的提交号、源文件 SHA-256 和条目数在 `outputs/assets/thesis-downstream-evalscope-1.15.1/manifest.json`。清单登记了 2024 AMC 12B 第 15 题参考答案的多余右花括号修正。原始预测、逐题评分和准确率在两组各自的 `downstream/`。

使用 [评测脚本](../scripts/grpo/run_native_accuracy_panel.sh) 启动。队列入口可用 `FP4_ACCURACY_MODELS` 指定模型列表，并为各模型分配一张卡。以下命令同样覆盖 [固定均值补测](fp4_native_fixed_grpo_run.md#持出和下游准确率补测)。

持出队列使用 GPU 0、1、2、3、4、6。首轮下游已完成的三份 Qwen2.5-0.5B ARC 报告留在原目录，其余 ARC 停止。五任务队列 `fp4-accuracy-downstream-5tasks` 在 GPU 0、1 重提，复用同配置且全量判分的任务报告。AMC 随更正后的参考答案重评。后台汇总在每个状态的五项评测全部通过后更新 `downstream-summary.csv`。

```bash
.conda-fp4/bin/python -m pip install --target /tmp/fp4-evalscope-1.15.1 evalscope==1.15.1
.conda-fp4/bin/python tools/prepare_native_downstream_data.py outputs/assets/thesis-downstream-evalscope-1.15.1
bash scripts/grpo/run_native_accuracy_panel.sh queue 0,1,2,3,4,6
FP4_ACCURACY_SUITE=downstream bash scripts/grpo/run_native_accuracy_panel.sh queue 0,1,2,3,4,6
```

汇总使用 `.conda-fp4/bin/python tools/summarize_native_fixed_grpo.py --accuracy-only <实验目录>`，在该目录生成 `heldout-summary.csv` 与 `downstream-summary.csv`。

### 统一 BF16 解码重测

当前下游对照用同一 BF16 推理口径，比较六个模型的原始权重、Direct FP4 训练第 20 步权重和 dynamic local mean16 训练第 20 步权重，共 18 个模型状态。加载训练 checkpoint 时将 Metis 包装里的权重和偏置映射回原始 Transformers 线性层，逐个校验张量名称和形状。保留五项任务的提示、贪心生成、2048 token 上限和 EvalScope 判分。

队列在 GPU 0、1、2、3、4、7 各跑一个模型。每个模型先用 [BF16 batch 基准](../tools/bench_bf16_downstream_batch.py) 对比 batch 16、32、64、96、128、192 的 decode 吞吐，再以 3072 token 输入和 2048 token KV 预算校验长提示的显存。同一模型的三个状态共用通过长提示验证且吞吐最高的 batch，实测数据存入本轮根目录的 `downstream-bf16-batches/`。AMC 使用更正后的独立数据目录和新的评测缓存。

```bash
FP4_ACCURACY_SUITE=downstream-bf16 bash scripts/grpo/run_native_accuracy_panel.sh queue 0,1,2,3,4,7
```

原始权重和 Direct 第 20 步的输出在 `direct-g8/downstream-bf16/`，dynamic 第 20 步在 `dynamic-local-mean16-g8/downstream-bf16/`，各自生成 `downstream-bf16-summary.csv`。此前各自使用 FP4 解码的报告留在原 `downstream/` 目录。

最终对照核对了 checkpoint、BF16 配置、batch 和数据版本。按任务子集与题目编号配对，并核对三组实际提示文本和参考答案。逐模型逐任务记录仅 Dynamic 答对与仅 Direct 答对的题数，使用双侧精确 McNemar 检验，并对六模型五任务的 30 个比较做 Holm 校正。该检验衡量同一批题上的差异，训练种子仍为 42。

Qwen3-4B Dynamic 的 AMC 2023 子集编号 20 在 EvalScope 的 30 秒和 120 秒两次符号判分中超时。题目要求常数 $a_{2023}=-1$，模型抽取的多项式在 $t=0$ 时等于 1，人工复核计错。原始 EvalScope 报告仍保留 26/133，最终表登记这一次复核，使用 26/134。

```bash
g8=outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb
.conda-fp4/bin/python tools/summarize_bf16_downstream_comparison.py "$g8" \
  --qwen3-4b-timeout-attempt "$g8/dynamic-local-mean16-g8/downstream-bf16/qwen3-4b/dynamic_local_mean_16/step-20/attempt.TC0KGB" \
  --output docs/results/fp4_downstream_bf16_comparison.csv
```

六模型 18 个状态共评 16,056 条回答。Dynamic 第 20 步与 Direct 第 20 步相比，在 30 个模型与任务组合中有 12 升、9 平、9 降。MATH-500 的六模型结果 4 升 2 降，合计多答对 33/3,000 题，平均高 1.10 个百分点。最大增幅是 Math-7B 的 66.4% → 70.8%，Qwen3-1.7B 从 60.4% → 63.4%，Math-1.5B 和 Qwen3-0.6B 分别下降 1.2 和 1.4 个百分点。GPQA 两升四降，0.5B 从 12.12% → 21.21%。Holm 校正后最小 $p=0.118$。本轮为单训练种子，结果支持 MATH-500 上的局部收益信号，尚未建立跨任务或跨种子的稳定收益。 [完整正确数和逐题配对结果](results/fp4_downstream_bf16_comparison.csv)

#### GPQA 答案格式复核

EvalScope 1.15.1 的 GPQA 提示要求 `ANSWER: <字母>`。Math-7B 的原始权重、Direct 第 20 步和 Dynamic 第 20 步分别只有 8、9、2 条回答成功抽出选项。以同一规则离线复核六模型 18 份保存的 GPQA 回答，只在原抽取为空时接受以 `\boxed{A}`、`\fbox{A}` 等单一明确选项结束的回答。Math-7B 三个状态的正确数从 1、5、0 变为 21、38、40，分母均为 198。Dynamic 与 Direct 配对后，20 题仅 Dynamic 答对，18 题仅 Direct 答对，双侧精确检验 $p=0.871$。这说明官方格式分数上的 Dynamic 降幅不能代表推理准确率下降。历史 8.59% 见 AAAI 文稿，旧评测版本和逐题记录未核实，无法确定两轮差异全部来自抽取规则。

```bash
g8=outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb
.conda-fp4/bin/python tools/summarize_bf16_downstream_comparison.py "$g8" \
  --gpqa-final-boxed \
  --qwen3-4b-timeout-attempt "$g8/dynamic-local-mean16-g8/downstream-bf16/qwen3-4b/dynamic_local_mean_16/step-20/attempt.TC0KGB" \
  --output docs/results/fp4_downstream_bf16_gpqa_format_audit.csv
```

复核使用上述 BF16 目录内的原始 reviews，官方结果表保留为 EvalScope 1.15.1 口径。 [六模型 GPQA 复核 CSV](results/fp4_downstream_bf16_gpqa_format_audit.csv)

##### Math-1.5B 四选一诊断

Math-1.5B 的自由生成出现格式漏判和大量复读。原始权重、Direct 第 20 步、Dynamic 第 20 步分别有 188、181、182 条回答复读了 GPQA 的开头指令。重新分词后，末尾 256 个 token 中至少有一个六元片段重复八次的回答分别为 47、46、48 条。

| BF16 权重 | 官方自由生成 | 复核末尾 boxed 选项 | 四选一探针 |
| --- | ---: | ---: | ---: |
| 原始权重 | 1/198（0.51%） | 2/198（1.01%） | 68/198（34.34%） |
| Direct 第 20 步 | 2/198（1.01%） | 4/198（2.02%） | 65/198（32.83%） |
| Dynamic 第 20 步 | 1/198（0.51%） | 4/198（2.02%） | 67/198（33.84%） |

四选一探针复用同一批 198 道题、选项顺序和对话模板。在 assistant 起始位置加 `ANSWER:`，按下一 token 的 ` A`、` B`、` C`、` D` logits 取最大值，batch 16，三个状态分别使用 GPU 2、3、4。Dynamic 与 Direct 配对后，4 题仅 Dynamic 答对，2 题仅 Direct 答对（双侧精确 $p=0.6875$）。探针衡量给定答案格式后的选项选择，正式分数继续使用自由生成口径。逐题 logits 和日志位于 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/gpqa-choice-math-1p5.59H9rr/`。 [精简结果 CSV](results/fp4_downstream_bf16_gpqa_math_1p5_choice_probe.csv)

```bash
export PATH="$PWD/.conda-fp4/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
g8=outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb
audit_out=$(mktemp -d "$g8/gpqa-choice-math-1p5.XXXXXX")
model=/cfs/users/zhangjunyi/fp4-post-models/Qwen2.5-Math-1.5B
reviews="$g8/direct-g8/downstream-bf16/qwen2.5-math-1p5/direct/step-0/attempt.q3kleC/reviews/Qwen2.5-Math-1.5B-bf16/gpqa_diamond_default.jsonl"
CUDA_VISIBLE_DEVICES=2 python tools/probe_bf16_gpqa_choice.py --model "$model" --reviews "$reviews" \
  --output "$audit_out/initial.jsonl" > "$audit_out/initial.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python tools/probe_bf16_gpqa_choice.py --model "$model" --reviews "$reviews" \
  --checkpoint "$g8/direct-g8/qwen2.5-math-1p5/direct/checkpoint-20" \
  --output "$audit_out/direct.jsonl" > "$audit_out/direct.log" 2>&1 &
CUDA_VISIBLE_DEVICES=4 python tools/probe_bf16_gpqa_choice.py --model "$model" --reviews "$reviews" \
  --checkpoint "$g8/dynamic-local-mean16-g8/qwen2.5-math-1p5/dynamic_local_mean_16/checkpoint-20" \
  --output "$audit_out/dynamic.jsonl" > "$audit_out/dynamic.log" 2>&1 &
wait
```

## 下次接续

1. **先汇总 G8 同口径短跑。** 在上述根目录查看 `direct-g8/` 与 `dynamic-local-mean16-g8/` 的退出码和两份 CSV。只在两组各有 20 步及最终 checkpoint 时比较末五步 reward、最高单步、有效组、对齐 TIM 和耗时，逐模型标记重试及输出截断异常。各模型 `training_arguments.json` 应核对 `num_generations=8`、`generation_batch_size=128` 和 `gradient_accumulation_steps`。旧 G4 的训练结果和本页前半的冻结 step 0 数值单列。
2. **先检验梯度排序，再决定跑哪一组 GRPO。** [六模型选通道实验](fp4_advantage_bypass_step0.md) 已完成，有全量配置和 [rollout CSV](results/native_advantage_bypass_step0.csv)、[校准 CSV](results/native_advantage_bypass_calibration.csv)。下一张表锁定候选集合、16 通道预算、尺度、补偿内核和校准题，只换方差、纯残差 L1/L2、残差乘梯度。优先保留 Qwen2.5-0.5B、Math-1.5B 和出现反例的 Qwen3-0.6B，再用多采样种子和扩大后的持出题验证。Qwen3-4B 的旧结果全部达到 1024 token 上限，在新对照里单独核查生成终止。只有梯度排序相对纯误差仍有持出收益，才优先跑它的 20 步 GRPO。现有带融合内核的旁路走冻结评测入口，进入训练前须接好训练侧前向和反向。
3. **补持出 step 0/20 和论文可引用结果。** 两条 G8 队列产出训练 reward、checkpoint 和在线 TIM。后续用同一批隔离题比较更新前后的持出 accuracy 和有效组，连同长度、吞吐、截断率落表。单独分片的大模型 checkpoint 要先在评测入口 smoke 读出，目前该入口直接加载 `model.safetensors`。论文表述区分动态均值的训练收益、冻结旁路的通道排序收益，以及相同位置编号下的 TIM。主线见 [硕士论文总计划](masters_thesis_plan.md#42-证据链与验收)。
