# Pro 6000 Moving Mean W4A4G4 夜间对照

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
