# kvcache5 上的 Qwen3-0.6B 联合对齐训练

2026-12-17 上海时间。由 Qwen3-0.6B 基座重新开始，目标使用和 [test 组](ppu_deepmath_boxed_2026-12-16.md) 相同的 1569 步线性衰减计划，保留第 1000 步断点。在第 1000 步截短调度会改变学习率，故保留原计划。

## 代码与控制项

- 64f18c1 在 fixed_all_w_svd_qdq 下同时启用 `--metis_aligned_forward true --metis_aligned_backward true`。沿用 0.6B 固定全通道均值和中心化峰值、W-SVD rank 64、默认 BF16 GEMM。X、W、V 走 sa 的选码和补偿，反向独立量化 G 与 Gᵀ，Wᵀ 最近偶数舍入，按输入复用 Rᵀ 的 SR。rollout 和带梯度前向共用 BitLinear，ZeRO 优化后通过权重版本更新缓存。
- 使用 Qwen3 非思考模板，生成遇到 151645 或 151643 停止，按首个停止符裁剪生成段与相应 log-prob。训练重算按 test 的左填充规则设置 position IDs。相对旧 test 同时更换了 EOS 协议和量化实现，不能按单因素消融解释。
- 八卡 PPU-ZW810，单卡 64，梯度累积 1，G8，每步 64 题，生成上限 1024，seed 和 data_seed 均为 42，初始 LR 1e-6，SDPA，ZeRO-2，BF16，梯度检查点和生成图启用。每 10 步保存，按 test 的 guard 规则保留整百步、最新完整和最终档。
- 直接读取 test/batch-64/command.sh，替换实验目录前缀并追加两个开关。复制 test 的 DeepSpeed 及 Accelerate 配置。使用同一份 boxed train-data 和 test 的 kall.pt，校验 100435 行数据、校准题单摘要、模型对应校准 manifest 与 kall.pt。校准 SHA-256 为 e7f9c62aa6bc606d858766fd9fefbe42da2d07c5379bb0847843cfbbb8232f1f。

## 启动和验证

在 kvcache5 共享仓库下，w 为共享工作目录，r 为独立的 outputs/grpo/ppu-q06-aligned-kvcache5-1217-编号。创建空 r 和 code 目录后按以下方式从指定版本导出，使用服务器 tmux 运行。原始命令与解析后的命令分别在 original.sh 和 command.sh。预检见 inputs.sha256、checked.log、smoke.log，启动和训练见 queue.log、batch-64/run.log，断点确认见 guard.log。

```bash
git archive HEAD src scripts/grpo configs/grpo tools/guard_grpo_checkpoints.py | tar xf - -C "$r/code"
git rev-parse HEAD > "$r/commit"
tmux new-session -d -s "aligned-1217-$i" -c "$PWD" "bash $r/code/scripts/grpo/boxed/aligned.sh $w $r >$r/queue.log 2>&1"
```

编号 1，64f18c1。15:25:14 预检发现 gain 分子使用 new_tensor 导致图捕获期间出现不允许的主机拷贝，未启动八卡。292d5d3 改为设备端 full_like，保留 FP32 张量除法。

编号 2，292d5d3。15:26:29 开始预检，6 号卡 smoke.log 返回 SMOKE_OK 11.708121299743652。独立 sa 计算与有梯度、无梯度前向相同，验证裁剪梯度、权重与补偿缓存刷新、判分、双停止符、预填充、解码、训练位置和生成图 4 次回放。196 个投影的 s、U、V、W 均有有限非零梯度。核对原命令的 96 项，替换实验目录后只追加两个开关和对应的 true。

15:27:39 启动八卡，15:28:09 退出 1。batch-64/run.log 记录 8 次 BOXED_REWARD_OK，rank 1 分配线性层参数时报设备不可用，0 次更新。独立验证 CUDA_VISIBLE_DEVICES=0 到 7，分别在各卡构造 BF16 全 1 的 256 × 256 矩阵并核对平方乘积均值 256。health-0.log 至 health-7.log 中仅 1 号失败，驱动提示 HW under unreliable state。无进程且仅 1 MiB 显存时该卡利用率 100%。15:35:16 核对 ppu-smi -q，仅 1 号卡 00000000:7E:00.0 的 Xid Errors / PPU Reset Correctable 显示 16256，DRAM ECC 可纠正和不可纠正计数均为 0。reset-1.log 记录容器无单卡重置权限。未确认物理损坏。此轮没有进入训练 rollout。

15:35:40 根据其余五组 run.log 末 20 步 step_time 均值估计，未计后续速度变化和额外停顿。按 test 速度从零到 1000 步约 43.7 小时，1569 步约 68.5 小时，新实现速度待测。

| 实例 | 已完成 | 秒/步 | 至 1000 剩余小时 | 至 1569 剩余小时 |
|---|---:|---:|---:|---:|
| post1 | 612 | 152.32 | 16.42 | 40.49 |
| kvcache4 | 610 | 152.60 | 16.53 | 40.65 |
| test | 603 | 157.17 | 17.33 | 42.17 |
| post3 | 595 | 156.77 | 17.64 | 42.41 |
| post2 | 550 | 165.13 | 20.64 | 46.74 |
