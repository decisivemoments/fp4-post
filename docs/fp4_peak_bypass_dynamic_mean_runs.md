# 固定顺序峰值旁路的 step 0 与动态均值短跑

2026-12-07 · [专项实验计划](fp4_fixed_mean_bias16_experiment_plan.md)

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

使用 [四卡队列脚本](../scripts/grpo/run_dynamic_local_mean16.sh) 和 [Native GRPO 启动入口](../scripts/grpo/run_native_fixed_study.sh)，tmux 会话为 `fp4-dynamic-mean16-g8`，使用 GPU 1–4。八条版输出位于 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/dynamic-local-mean16-g8/`，各模型目录保存权重和逐 token TIM，根目录保存 `queue-state.log`、逐模型日志与退出码，以及 `reward-summary.csv` 和 `same-weight-tim-summary.csv`。OOM 时用 microbatch 1 重试到独立的 `retry-microbatch1/`，保持全局 batch 与每 rank rollout 大小。

两组实验都使用 [现有离线环境与 TE/cuDNN 路径](fp4_fixed_trajectory_baseline.md#复现与共享盘产物)。在该环境下，复跑时从仓库根目录执行以下脚本，并为新运行指定新的输出目录。

```bash
export PATH="$PWD/.conda-fp4/bin:$PATH"
run_root=outputs/grpo/native-fp4-bypass-dynamic-rerun
CUDA_VISIBLE_DEVICES=6 bash scripts/grpo/run_peak_bypass_step0.sh qwen2.5-0p5 "$run_root/step0"
CUDA_VISIBLE_DEVICES=7 bash scripts/grpo/run_peak_bypass_step0.sh qwen2.5-math-1p5 "$run_root/step0"
CUDA_VISIBLE_DEVICES=1,2,3,4 GRPO_NUM_GENERATIONS=8 bash scripts/grpo/run_dynamic_local_mean16.sh "$run_root/dynamic-local-mean16-g8"
python tools/summarize_peak_bypass_step0.py "$run_root/step0"
```
