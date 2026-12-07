# 固定顺序峰值旁路的 step 0 与动态均值短跑

2026-12-07 · [专项实验计划](fp4_fixed_mean_bias16_experiment_plan.md)

## 固定顺序峰值旁路的 step 0

Qwen2.5-0.5B-Instruct 和 Qwen2.5-Math-1.5B Base 分别比较 Native `direct`、`fixed`、`fixed_mean_bias16` 和 `fixed_peak_bypass16`。前三组复用生产前向，旁路组复用冻结探针的逐行 FP32 固定顺序乘加。主路对独立校准的峰值通道做掩码并固定一级尺度，旁路使用这些通道的原始激活和同一份 FP4 权重的反量化值。两模型复用正式 GRPO 的校准产物。

每组在不更新权重的情况下使用 DeepMath shard 3 的相同 64 道持出题，每题采样四条，复用现有答案判分。题目 seed 为 123，采样 seed 为 42，batch 为 8 题、32 条 completion，temperature 为 1，最多生成 1024 token，全组使用 CUDA Graph。采用 64 题使每组样本量对应一个 GRPO optimizer step 的 256 条 completion。

实际采样 token 的 raw log-prob 与同权重 full-forward 逐 token 配对。TIM 同时报告默认位置编号与显式按 mask 对齐的结果。计时包含 CUDA Graph capture、采样和 rollout log-prob 记录，分开统计生成时长与有效 token 吞吐。Full 重算和答案评分在计时结束后执行。

运行使用 [step 0 启动脚本](../scripts/grpo/run_peak_bypass_step0.sh)、[评测入口](../tools/eval_native_fixed_grpo.py) 和 [汇总脚本](../tools/summarize_peak_bypass_step0.py)。两模型分别使用 GPU 6、7。初始 0.5B 旁路跳过 Metis 参数初始化，改变了 CUDA 采样随机状态。四组统一模型包装的初始化后，通过 tmux `fp4-step0-0p5-paired` 在同卡复跑旁路。初始旁路原始结果保存在 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/superseded-step0/qwen2.5-0p5/`。Math-1.5B 的正式旁路直接使用统一后的初始化路径。

原始输出位于 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/step0/<模型>/<模式>/`，包含 `step-0.jsonl`、`same-weight-logprobs-rank0.jsonl`、`step-0.batches.jsonl`、`run.log` 和 `run.exit`。输出根目录的 `step0-summary.csv` 汇总准确率、有效组比例、耗时和两种 TIM。精简结果保存到 `docs/results/native_peak_bypass_step0.csv`。

## Dynamic local mean16 的四卡队列

按 Qwen3-4B、Qwen2.5-Math-7B、Qwen2.5-Math-1.5B、Qwen3-1.7B-Base、Qwen3-0.6B-Base、Qwen2.5-0.5B-Instruct 的顺序，串行运行六组 Native 20 步 GRPO。四卡运行，seed 42，每步全局 256 条 completion，每题四条，生成上限 1024，采用 CUDA Graph、原隔离后的 DeepMath 训练集与 Native FP4 反向。同权重 TIM 记录 optimizer step 0、4、9、19。按模型使用 microbatch 2、2、4、4、8、8，保持每 rank 每次 rollout 32 条。

`dynamic_local_mean_16` 在每次线性调用中用全部输入行计算通道均值，选绝对值最大的 16 个通道，用带符号的均值中心化。一级尺度由当次残差动态计算，随后补回同一份 FP4 权重反量化后的均值投影。前向按已打包 FP4 权重稀疏解码选中的列，避免为补偿常驻整块 FP32 权重。反向复用 Native STE 和均值补偿，gradient mean 和 W-SVD 均关闭。

使用 [四卡队列脚本](../scripts/grpo/run_dynamic_local_mean16.sh) 和 [Native GRPO 启动入口](../scripts/grpo/run_native_fixed_study.sh)，tmux 会话为 `fp4-dynamic-mean16`，使用 GPU 1–4。原始输出位于 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/dynamic-local-mean16/`，各模型目录保存权重和逐 token TIM，根目录保存 `queue-state.log`、逐模型日志与退出码，以及 `reward-summary.csv` 和 `same-weight-tim-summary.csv`。OOM 时用 microbatch 1 重试到独立的 `retry-microbatch1/`，保持全局 batch 与每 rank rollout 大小。

两组实验都使用 [现有离线环境与 TE/cuDNN 路径](fp4_fixed_trajectory_baseline.md#复现与共享盘产物)。在该环境下，复跑时从仓库根目录执行以下脚本，并为新运行指定新的输出目录。

```bash
export PATH="$PWD/.conda-fp4/bin:$PATH"
run_root=outputs/grpo/native-fp4-bypass-dynamic-rerun
CUDA_VISIBLE_DEVICES=6 bash scripts/grpo/run_peak_bypass_step0.sh qwen2.5-0p5 "$run_root/step0"
CUDA_VISIBLE_DEVICES=7 bash scripts/grpo/run_peak_bypass_step0.sh qwen2.5-math-1p5 "$run_root/step0"
CUDA_VISIBLE_DEVICES=1,2,3,4 bash scripts/grpo/run_dynamic_local_mean16.sh "$run_root/dynamic-local-mean16"
python tools/summarize_peak_bypass_step0.py "$run_root/step0"
```
