# Math-1.5B Base 双固定训练与 Hadamard 迁移

2026-12-18 上海时间，创智共享盘。继承[四组基线](ppu_baseline_runs_1218.md)的 boxed-v1 数据、判分、位置对齐、优化器和模型专属校准。目标是补齐原始 Base 初始化、不经 QAD 的 Math-1.5B 实验，与 [Math-7B](math7_base_1218.md) 的双固定方案一致。历史 QAD Full 保持独立。

## 最终任务分配

- test 的 Math-1.5B Base 双固定任务保留。23:54:24 旧 Hadamard 第 20 步获确认，23:54:32 启动新训练。
- kvcache4 的 Math Direct 第 20 步在 23:45:04 获确认，随后暂停。23:54:42 尝试恢复 Math Hadamard，23:55:33 在 Transformers 的 _load_optimizer_and_scheduler 阶段因 PyTorch 2.4 不满足加载版本检查退出，新增更新 0。日志位于新根 kvcache4/batch-64/run.log。未绕过保护。两组 Math 的第 20 步文件均保留，恢复可用性尚未验证。
- 调整安排后，kvcache4 改跑 Qwen3-0.6B Direct + Fixed Amax，详见[基线记录](ppu_baseline_runs_1218.md)。下表记录调整之前的迁移计划。

## 原排程与证据

在仓库的 outputs/grpo 下，旧根为 ppu-baselines-1218，新根为 ppu-math15-base-1218。23:40 两机 prepare.log 的 PLAN_OK 均通过。23:41:26、23:41:45 分别在 test 和 kvcache4 内部 tmux 的 math15-switch 会话启动切换程序。每组以其旧目录 guard.log 确认第 20 步、八个 rank 的文件签名稳定和 launcher 命令逐参数匹配作为停止条件。若等不到完整断点，脚本超时退出。两机没有共享进程空间，使用共享盘文件同步。

|机器|旧任务及保留位置（相对旧根）|新任务（相对新根）|
|---|---|---|
|kvcache4|Direct + Fixed Amax，kvcache4/batch-64/train/checkpoint-20，暂停|kvcache4，Hadamard + Fixed Amax，从旧根 test/batch-64/train/checkpoint-20 恢复|
|test|Hadamard + Fixed Amax，test/batch-64/train/checkpoint-20|test，Qwen2.5-Math-1.5B Base，W-SVD rank 64 + Fixed Mean + Fixed Amax，从零开始|

两组均使用 8 × 16 × 累积 4，steps_per_generation=4，64 题 × G8，1024 token，1569 个优化器步（含迁移前已完成步数），LR 1e-6 线性衰减，种子 42，ZeRO-2、SDPA，FP4 QDQ、BF16 GEMM。Hadamard 使用未中心化的固定峰值，test 使用全通道均值和中心化峰值，启用 metis_aligned_forward 和 metis_aligned_backward。两个校准文件均从旧根 test/cal 取出，SHA256 为 `d29759b343df1632758a1e31a340e2daf6db8bae7eefe413158f6f755f8ab469`。prepare 复用原始峰值的模板进行数据、判分、位置检查，并额外验证 112 组均值和中心化峰值。实际加载的模式以各自 batch-64/run.log 为准。

## 复查方式

在两机各自新根的实例子目录保存 [launch.sh](../scripts/grpo/boxed/math15_base_1218.sh)、commit 与 code。code 为 git archive 17800b1 的 src、scripts/grpo、configs/grpo 和 tools/guard_grpo_checkpoints.py。下面为当次调度命令，n 是该实例子目录绝对路径，w 为创智 zjy_workspace 路径。switch 仅适用于本次旧任务仍在第 20 步之前的状态。

```bash
tmux new -ds math15-prepare "bash $n/launch.sh $w prepare >$n/prepare.log 2>&1"
tmux new -ds math15-switch "bash $n/launch.sh $w switch >$n/queue.log 2>&1"
```

planned.sh 是预定命令，切换后 batch-64/command.sh 保存最终命令，queue.log 记录断点和时间。每组各自的 batch-64/train 保存参数、TensorBoard 和新断点。恢复前后的事件应分段比较。

2026-12-19 00:00 上海时间，test 八个 rank 均打印 Fixed QDQ W-SVD rank=64 mean=all amax=centered、MATCHED_SA_ALIGNED_BACKWARD 和 POSITION_ALIGNED。第 1 步梯度 0.18628，奖励 5.86%，截断 50.20%，用时 161.78 秒。
