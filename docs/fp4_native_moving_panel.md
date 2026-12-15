# Pro 6000 Moving Mean W4A4G4 夜间对照

**历史记录。** 当前安排见[实验状态](experiment_status.md)。0.6B 的 W-SVD＋Moving Mean64 已有 Pro 和 PPU 轨迹，不再按下文旧计划重启。当前主实验为[全通道固定均值四组对照](qwen06_fixed_full_factorial_2026-12-15.md)。

北京时间 12 月 12 日晚至 13 日上午，比较以下两套冻结回放筛出的配方。先每组做 20 步，再根据实测速度和完整 checkpoint 逐对追加，截止预算为 12 月 13 日 10:00。

| 配置 | 激活 | 权重 |
| --- | --- | --- |
| `moving_mean_16` | 因果 Moving Mean Top-16，BF16 均值补偿 | 直接 NVFP4 |
| `moving_mean_64_w_svd` | 因果 Moving Mean Top-64，BF16 均值补偿 | Rank-64 W-SVD，V 和权重残差用 NVFP4，U 和奇异值用 BF16 |

两个配置都走原生 FP4 前后向，U 为普通 BF16 低秩分支。采用 CUDA Graph、ZeRO-2、seed 42、G8、全局每步 256 条，生成上限 1024，固定学习率 1e-6。保留完整的 DeepSpeed checkpoint，每 10 步保存一次。0.6B 初始每卡训练 batch 64、每卡生成 128 条。1.7B 和 Math-1.5B 初始每卡训练 batch 32、每次每卡生成 64 条。OOM 后按同模型配置降低训练 batch 或生成批，保持每步全局 256 条。队列的后续段沿用成功的 batch。

- GPU 1–4 在旧的 Qwen2.5-0.5B Moving Mean16 完成后释放。先让非 Base Qwen3-0.6B 的两个配置各占两卡并行，然后同样跑非 Base Qwen3-1.7B。两对都达到 20 步后按预算交替追加。
- GPU 6–7 跑本地的 Qwen2.5-Math-1.5B，先跑 W-SVD 组，再跑直接量化组。只保存模型的初始直接量化预跑在第三步后停止，保留在 `math15-moving16/`。两组正式对照均从原始权重开始，并保存可续训 checkpoint。原 Qwen3-0.6B-Base 对照停止，旧 checkpoint 留在原实验目录。
- Pro 6000 直连 ModelScope 的文件列表请求超时。Qwen3-0.6B 和 Qwen3-1.7B 改用 Hugging Face 官方 Qwen 仓库下载，分别放在 `/cfs/users/zhangjunyi/fp4-post-models/Qwen3-0.6B` 和 `/cfs/users/zhangjunyi/fp4-post-models/Qwen3-1.7B`，权重文件和 tokenizer 验证后写入 `.huggingface-ready`。下载日志是 `download-*.log`，可参考 [下载启动脚本](../scripts/grpo/download_qwen3_modelscope.sh)。
- Qwen2.5-0.5B 的 W-SVD 烟测比较两条 prompt、八个输出 token。七次 decode CUDA Graph replay 与 eager logits 逐位相等。独立的监督损失烟测验证了 V、权重残差和 U 三条权重梯度非零且有限。日志为 `svd-graph-parity.log`。另外验证了完整 DeepSpeed checkpoint 从第 1 步恢复并保存第 2 步，见 `svd-train-smoke.log` 和 `svd-resume-smoke.log`。

根目录是 `outputs/grpo/native-moving-panel-2026-12-12/`。每个模型的运行按配置和 batch 分目录，训练日志与 checkpoint 位于对应目录。初始和追加训练分别记录日志。`panel-qwen.log`、`panel-math.log` 记录已开始的训练段、目标步数与启用续跑状态。队列从该目录的 `code-panel/` 快照运行。

```bash
root=outputs/grpo/native-moving-panel-2026-12-12
cd "$root/code-panel"
bash scripts/grpo/run_native_moving_panel.sh "$root" qwen 2026-12-13T10:00:00+08:00
bash scripts/grpo/run_native_moving_panel.sh "$root" math 2026-12-13T10:00:00+08:00
```

[队列入口](../scripts/grpo/run_native_moving_panel.sh) · [高 batch 单组入口](../scripts/grpo/run_native_small_fast.sh) · [冻结回放口径](fp4_mean_svd_replay.md)

## Qwen3-0.6B 双卡续训

2026-12-13（北京时间），在 Pro 6000 的 GPU 3、4 启动 `moving_mean_64_w_svd` 续训。从原分支的 `checkpoint-90` 恢复模型、两份 ZeRO-2 优化器分片、调度器及两个 rank 的 RNG 状态。沿用 Native NVFP4、CUDA Graph、seed 42、G8、全局每步 256 条、生成上限 1024 和固定学习率 1e-6。每卡训练 batch 64，每卡每批生成 128 条。DeepMath 训练题单共 72,115 道题，按每步 32 道题使用 2,253 个完整更新。每 100 步保存完整 checkpoint，最后一步另存。

续训目录是 `outputs/grpo/native-moving-panel-2026-12-12/qwen3-06/moving_mean_64_w_svd/resume-90-to-2253/`。远端 tmux 会话是 `qwen06-moving64-svd-resume90`。该目录保留 `launch.sh`、`source.txt` 和 `queue.log`，训练日志在 `batch-64-rollout-128/train-resume-to-2253.log`，checkpoint 在同一批次的 `train/`。源码继续使用原 `code-panel/` 快照。 [复现提交与目录](repository_layout.md#从-github-取回历史源码)

16:57 的首次启动从第 90 步恢复并跑完一轮更新，用时 150.3 秒。当前 Transformers 在恢复时会读取旧 Trainer 状态中的 10 步保存间隔。17:00 从同一 checkpoint 重新启动，使用独立的 `resume-input/checkpoint-90`，其中只有 Trainer 状态的 `save_steps` 更新为 100，其余文件链接到原始快照。首次日志另存为 `train-initial-save-cadence-check.log`。首次恢复验证后，删除第 10、20、30 步的六份旧优化器分片，释放约 22.9 GB，并保留各步评测权重与第 90 步完整状态。逐文件记录见 `cleanup.log`。

17:03 核验正式续训完成第 91 步，用时 150.2 秒，reward 为 0.27344，与首次恢复的同一步一致。从第 91 步到 2,253 步还有 2,162 次更新。按首步与原两卡末五步约 150–152 秒/步估计，剩余约 90–91 小时，预计 12 月 17 日中午完成，实际耗时还受后续生成长度和保存开销影响。

17:53 在完成第 109 步后退出。TRL 计算训练 log-prob 时，温度缩放 logits 额外申请 18.55 GiB，rank 0 当时只有 10.97 GiB 空闲。第 100 步完整 checkpoint 已写入，两份优化器分片齐全。17:58 在 GPU 3、4 从第 100 步恢复，每卡训练 microbatch 改为 32，梯度累积改为 4，仍每卡一次采样 128 条，全局每更新 256 条。开启 PyTorch expandable segments，每 100 步保存一次。重跑目录为 `outputs/grpo/native-moving-panel-2026-12-12/qwen3-06/moving_mean_64_w_svd/resume-100-to-2253-micro32/`，其中 `launch.sh` 记录启动命令，日志位于 `batch-32-rollout-128/train-resume-to-2253.log`。

首次恢复时，Transformers 又从 Trainer 状态加载了旧的 `train_batch_size=64`，TRL 实际生成了 512 条。将该段日志单独归档为 `train-resume-old-batch-metadata.log`。18:04 从原第 100 步再次恢复，独立的 `resume-input/checkpoint-100` 只将 `train_batch_size` 调为 32。18:06 完成修正后的第 101 步，用时 144.2 秒。相对原第 101 步，生成长度、截断率、reward 和累计 token 均一致，确认实际恢复到同一采样批次。其余优化状态和原第 100 步文件保留。
