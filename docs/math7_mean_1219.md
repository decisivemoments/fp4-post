# post2 Math-7B Base 固定均值对照

12 月 19 日上海时间，代码 4463757，PPU 工作树由 17800b1 经 mm71219.bundle 快进。实验快照在 outputs/grpo/ppu-math7-mean-1219/code。下文 d 代表该实验目录的绝对路径，w 是创智共享工作区。

## 配方与校准

从 [post3](math7_base_1218.md) 的 batch-64/command.sh 派生，替换实验目录，关闭权重 SVD，使用 fixed_mean_qdq。直接量化完整权重，固定全通道激活均值和中心化 amax，保留均值补偿、对齐前反向、权重缓存版本刷新、position IDs、生成图和模拟 FP4 QDQ。未启用 Hadamard 或 QAD。Math-7B Base，原生 EOS 151643，DeepMath boxed-v1，seed 42，每卡训练 8 × 累积 8 × 八卡，每步 64 题 × 8 条，最大 1024 token。与 post3 一样按 1569 步线性衰减，初始 LR 1e-6，主表取第 1000 步。本队列的自动切换只针对前序 0.6B。

[校准脚本](../scripts/grpo/boxed/math7_mean/prepare.py) 读取相同 Base 的八份 BF16 profile，重新合并后核对全部均值、原始峰值、中心化峰值。20:20:46 prepare.log 记录 256 题、214465 个有效 token、112 组完全一致，检查数据和题单摘要、奖励正负例、模板和位置。正式使用已核对的 kall.pt 副本，SHA-256 为 7919ab1ba42d8412f7a70cc67c638b41bf7c30ef222c4ec1bdc492e5dcfa19f6。

## 排队与检查

[队列脚本](../scripts/grpo/boxed/math7_mean/queue.sh) 分三次启动。中间实卡检查在 kvcache3 的 0 卡，其他两条在 post2，均使用实例内部 tmux。

```bash
tmux new -ds mean-prepare -c "$d" "bash code/scripts/grpo/boxed/math7_mean/queue.sh $w prepare >prepare.log 2>&1"
tmux new -ds mean-smoke -c "$d" "bash code/scripts/grpo/boxed/math7_mean/queue.sh $w smoke >smoke.log 2>&1"
tmux new -ds mean-after1000 -c "$d" "bash code/scripts/grpo/boxed/math7_mean/queue.sh $w wait >queue.log 2>&1"
```

20:22:02 smoke.log 退出 0。真实 7B 的 196 个未分解投影梯度均非零且有限，单投影对照、缓存刷新、截幅、生成图、位置检查通过。大激活按 1024 行分块、每块带同一固定锚点，两种宽度 3584 和 18944 的结果逐元素相同。单层 down_proj 输入 64 × 1280 × 18944 实测通过。该测试不代表完整八卡训练的显存峰值。

20:22:15 queue.log 确认监听 q06-resume，0.6B 已完成 978 步。等待 resume950/guard.log 确认 checkpoint-1000，再核对断点文件签名稳定和原会话、PID、工作目录，向该 pane 发 Ctrl-C。旧会话退出且设备空闲后才启动八卡。前序异常退出或校验失败时不抢卡。正式日志 batch-64/run.log，断点 batch-64/train/checkpoint-*，guard.log 每 10 秒检查，额外显式保留 100、170、200 步。本地模拟清理测试保留这三档和最新 210，删除 160、180。尚未执行实际交卡。

21:35:49 上海时间，原 post2 resume950/guard.log 确认 checkpoint-1000。21:35:52 新组 queue.log 确认 21 项文件校验，按计划中断旧会话。确认无设备进程后 21:35:58 启动 7B Base Mean-only。21:37 八份 Fixed QDQ Direct、MATCHED_SA_ALIGNED_BACKWARD、NONTHINK_PROMPT_OK，使用 8 × 8 × 8。

21:41:45 核对 batch-64/run.log，八份 POSITION_ALIGNED，已完成第 1/1569 步。梯度范数 0.49946，平均熵 0.42529，奖励 16.21%，截断 35.16%，首步 291.85 秒。
