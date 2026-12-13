# 小模型 Native W4A4G4 高 batch 短跑

2026-12-12 23:41 在 Pro 6000 并行启动 Qwen2.5-0.5B-Instruct 和 Qwen3-0.6B-Base 的 Direct 对照。每组 20 步，seed 42，每步 256 条 completion，每题 8 条，上限 1024 token。rollout 使用 KV cache 和 CUDA Graph，一次生成整个优化步的 256 条。起始每卡训练 microbatch 为 64。Qwen2.5-0.5B 用 GPU 1–4，每卡生成 64 条、累积 1 次。Qwen3-0.6B 用 GPU 6–7，每卡生成 128 条、累积 2 次。两组均用 Native FP4 前后向、ZeRO-2 和训练梯度 checkpointing。same-weight log-prob 记录第 0 和第 19 步。出现 CUDA OOM 且尚无 checkpoint 时，启动脚本将每卡训练 microbatch 依次改为 32、16，每次使用独立目录。

Qwen2.5-0.5B 的首步约 29.4 秒，前三步约 30.6 秒/步。Qwen3-0.6B 首步约 95.6 秒，两个运行均已验证 microbatch 64 能完成优化步。两个模型和卡数组合的步速用于排期。

实验根目录为 `outputs/grpo/native-small-fast-2026-12-12/`。启动时把项目源码快照放在 `code/` 并从该目录运行，`outputs` 指向 Pro 6000 的项目输出盘。各模型的 `batch-64/train.log` 写训练指标，`batch-64/train/` 保存 checkpoint 和 same-weight 日志。启动命令在两条独立的服务器 tmux 中运行。

```bash
root=outputs/grpo/native-small-fast-2026-12-12
cd "$root/code"
CUDA_VISIBLE_DEVICES=1,2,3,4 bash scripts/grpo/run_native_small_fast.sh \
  "$root/qwen25-05" outputs/assets/Qwen2.5-0.5B-Instruct direct 64,32,16
CUDA_VISIBLE_DEVICES=6,7 bash scripts/grpo/run_native_small_fast.sh \
  "$root/qwen3-06" /cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B-Base direct 64,32,16
```

[高 batch 启动脚本](../scripts/grpo/run_native_small_fast.sh)

## BF16 moving mean16

Qwen2.5-0.5B 的候选用直接 NVFP4 权重与 BF16 moving mean16 补偿。CUDA Graph 捕获前的预热计算同位置的均值，但累计状态只在正式 decode 时更新。固定两条输入、八个输出 token 的 eager / CUDA Graph 验证中，七次 decode replay 的 logits 逐位相等。全局 16 条、生成上限 64 的原生 W4A4G4 烟测完成一次优化器步并保存 checkpoint，这批短回答的奖励全部是 0。

正式对照在 Direct 结束后复用 GPU 1–4，采用相同 seed、全局 batch、生成上限与训练步数。从 `code-moving/` 快照运行，队列日志为 `qwen25-05-moving.log`，Graph 对照与训练烟测分别在 `moving-graph-parity.log` 和 `moving-smoke.log`。

```bash
root=outputs/grpo/native-small-fast-2026-12-12
cd "$root/code-moving"
CUDA_VISIBLE_DEVICES=1,2,3,4 bash scripts/grpo/run_native_small_fast.sh \
  "$root/qwen25-05-moving" outputs/assets/Qwen2.5-0.5B-Instruct moving_mean_16 64,32,16
```

本轮均值补偿保留 BF16 均值。冻结回放中，moving mean16 的 decode BF16 log-prob MAE 中位数由 0.940 倍 Direct 升至 NVFP4 均值的 1.043 倍。NVFP4 均值版本补偿前要反量化，补偿矩阵乘仍为 FP32。 [冻结回放口径](fp4_mean_svd_replay.md)
