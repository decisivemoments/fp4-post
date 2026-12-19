# Qwen3-0.6B 联合对齐训练与 post2 换组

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

## post2 接替 1.7B

12 月 17 日上海时间。旧目录 outputs/grpo/ppu-deepmath-boxed-1216/post2 的 guard.log 于 15:34:32 确认 checkpoint-550，batch-16/run.log 记录 Q17_READY 550 pause False。15:48 在同一文件系统用 cp -al 将整目录保留到 retained-550/checkpoint-550，位于滚动清理范围之外。retained-550/files.txt 记录 38 个文件。用该实验的 guard_grpo_checkpoints.py 对保留路径调用 signature，核实步号、latest 标签和 21 个必需非空文件。这是硬链接保留，适合只读恢复，未进行完整加载测试。15:49:06 对核实过的 boxed-post2 会话发送 Ctrl-C。旧日志最后完成 555 步，queue.log 15:49:10 退出，八卡无残留进程，551–555 的更新不在 550 断点内。

新组从基座初始化。r 为 outputs/grpo/ppu-q06-aligned-post2-1217-1，版本 04845dc，远端 tmux 名 q06-post2-1217-1。沿用上文 git archive 和 aligned.sh 命令，改用 post2 会话与新目录。核对 test 的 command.sh 共 96 项，除目录前缀和新增的两个量化开关外完全匹配。新组使用独立的 0.6B 校准文件副本。旧 1.7B 的 Q17_ROOT 没有传入。

双 EOS 实现核查涵盖 Transformers 生成和 TRL 返回序列两处。TRL 0.26 本地实现先在 im_end 处裁剪，DualStopMixin 仅处理生成段，在 im_end 或 endoftext 首次出现处保留该 token 并删除后缀，裁齐可选 log-prob。之后 TRL 按裁后长度构造 mask，截断统计同时接受 EOS 和 PAD，Qwen3 的 PAD 即 endoftext。提示端左填充不参与检测。

15:51:16 在 post2 卡 6 开始 smoke，验证同批三条强制序列。第一条在第一个 token 命中 im_end，第二条在第二个 token 命中 endoftext，第三条走到长度上限。真实 generate 产生预期的补齐序列，另用模拟 TRL 四元组验证 DualStopMixin 的左填充保留以及有无 log-prob 两种返回值。单投影的有梯度和无梯度计算与独立 sa 参考相等，验证裁剪和缓存刷新。生成图回放 4 次，位置检查通过，196 个投影的四类参数梯度有限且非零。smoke.log 记录 SMOKE_OK 11.708121299743652。15:52:31 queue.log 启动八卡。15:54:05 batch-64/run.log 已有 8 份 BOXED_REWARD_OK、MATCHED_SA_ALIGNED_BACKWARD、Qwen3 non-thinking, dual EOS 及 NONTHINK_PROMPT_OK。


15:56:53 确认八个进程均记录 POSITION_ALIGNED，完成第 1 步。grad_norm 0.332217，reward 0.087891，截断率 0.265625，entropy 0.568848，step_time 155.15 秒。首步内观察到单卡最高占用 94319 MiB，更新后各卡用量回落。对照 test 首步分别为 0.368883、0.101563、0.201172、耗时 112.81 秒。单步速度和训练指标均不足以推断长期表现。guard.log 确认监听新组 batch-64/train，间隔 10 秒，保留策略同 test。

15:59:06 观察到第 2/1569 步完成，grad_norm 0.431474，学习率 9.9936265e-7，前两步共约 307 秒，八进程继续运行，无 Traceback。按此暂估第 1000 步在 12 月 19 日上午，尚未确认新组首个 checkpoint。第 1000 步属于保留的整百档。

## 12 月 19 日 post2 在 950 步断点恢复

18:08:52 上海时间，ppu-q06-aligned-post2-1217-1/queue.log 退出 1。原 batch-64/run.log 已完成 952 步。rank 1 在 TRL 的 logits / temperature 申请 18.55 GiB，剩余 14.89 GiB，发生 OOM。guard.log 最新确认 950，951–952 的原日志保留，恢复时重算，统计时只拼接原 1–950 与恢复后的 951 起。

[专用脚本](../scripts/grpo/boxed/resume_post2_950.sh) eff3399 使用原 04845dc 快照，验证 inputs.sha256 和 checkpoint-950。原模型、ZeRO、RNG 文件由单独目录软链接引用，复制的 trainer_state.json 只改 train_batch_size。每卡训练 32、累积 2、steps_per_generation 2，维持每次生成和更新 8 × 64 条、64 题、G8、总计 1569 步。微批变化可能改变随机舍入和浮点归约结果。因环境的 Transformers 对旧版 torch 加载 scheduler.pt 有版本限制，核对该文件 SHA-256 和 pickletools 显示的全部标量字段，在 DeepSpeed 加载模型和优化器后恢复对应 LambdaLR 状态，校验步号、训练批量、两组学习率。未改共享环境。

```bash
r=$w/fp4-post/outputs/grpo/ppu-q06-aligned-post2-1217-1
tmux new -ds q06-resume -c "$r/resume950" "bash launch.sh $w >queue.log 2>&1"
```

18:47:41 从 resume950/launch.sh 启动，resume950/run.log 中八份 RESUME950 950 512，两组 LR 均为 3.9451880178457613e-07，八份 POSITION_ALIGNED。18:58 已通过原 OOM 步，951–953 梯度为 0.461、0.565、0.458，第 953 步奖励 36.13%，截断率 4.88%。新断点目录 resume950/train，监控 resume950/guard.log。

12 月 19 日 20:22，post2 已完成 978 步。[Math-7B Mean-only 队列](math7_mean_1219.md) 等待恢复目录 resume950/train/checkpoint-1000 完整后暂停本组并切换，未改动正在运行的脚本或学习率调度。

21:35:49 确认第 1000 步完整，21:35:52 交卡，原会话已结束。主表断点为 ppu-q06-aligned-post2-1217-1/resume950/train/checkpoint-1000。
