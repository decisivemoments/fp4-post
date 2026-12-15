# Qwen2.5-Math-1.5B Base 的历史 BF16 曲线

110 上的原始归档为 `~/czdata/tensorboard_events_only.tgz`，文件为 `fp4_post/grpo/qwen2_5_math_1_5b_base/bf16_old/runs/events.out.tfevents.1782790257.eagle3--c482cd82f7e4-5v724kqm6u.179678.0`。事件内部 output_dir 为 `outputs/grpo/qwen2_5_math_1_5b_base/bf16`，EOS 为 151643。该次运行开启 BF16，单卡 batch 64，累积 1，学习率 1e-6，每题 8 个回答，最长 1024 token。没有用后续重跑记录补点。

用 TensorBoard EventAccumulator 设置 size_guidance={'scalars':0} 逐标签按 step 导出 [base.csv](base.csv)。24 个逐步指标从 1 至 1529 均连续且有限，另有 5 个结束统计仅记录在末步。最终 epoch 为 1，耗时 49383.375 秒。归档未提供该次运行的激活均值或模型权重。
