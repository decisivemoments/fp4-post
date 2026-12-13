# Native NVFP4 局部均值、移动均值与 W-SVD 回放

2026-12-12 在 Pro 6000 上复用六个模型已有的 BF16 冻结回答。每个模型用相同 token、attention mask 和 position IDs 重算 BF16 参考，再回放 24 个配置及一个 Direct 基线。比较三种组合。

| 激活中心化 | 权重路径 |
| --- | --- |
| Dynamic local mean | Rank-64 W-SVD |
| Moving mean | 直接 NVFP4 |
| Moving mean | Rank-64 W-SVD |

每种组合选绝对均值最大的 16、32、64 个通道，另测全部通道。Dynamic 只用当前调用的激活行。Moving 在 prefill 初始化累计和与行数，decode 每步把当前激活加入累计统计后再选通道。Full forward 的一次调用使用完整输入的局部均值。均值统计覆盖实际传入线性层的行，包括 padding，log-prob MAE 只统计有效 completion token。

每种均值方案都用同一个 BF16 均值中心化并打包残差。BF16 均值对照直接补回该均值，NVFP4 均值对照将均值向量单独用 TE NVFP4 量化再反量化，然后补回。两组使用同一份 FP4 权重的反量化值计算补偿。W-SVD 沿用仓库的分支精度，V 和权重残差走 NVFP4，U 和奇异值走 BF16。每个模型仅分解一次。

- `reconstruction.csv` 用同一批 BF16 层输入，报告 prefill、full 和选定 decode 步的激活重建 MAE。取首层、中间层和末层中的 Q、O、Gate 和 Down 投影，与历史重建探针使用一致的层范围。
- `logprobs.csv` 逐域报告 full 和 KV-cache decode 的 BF16 目标 token log-prob MAE。各配置完成后更新。
- `queue.log` 记录六卡分配及结束状态，逐模型日志记录完成量和 ETA。冻结输入来自旧的 prefill 尺度回放，路径写在启动脚本中。 [旧轨迹来源](fp4_scale_mean_study.md#复现和数据)

在 Pro 6000 仓库下的 tmux 中运行以下命令。使用系统 Python 的 PyTorch 2.11 和 `/tmp/fp4-te-runtime` 的 Transformer Engine 2.19。

```bash
root=outputs/grpo/nvfp4-mean-svd-2026-12-12
bash "$root/code/run_nvfp4_mean_svd.sh" "$root" smoke
bash "$root/code/run_nvfp4_mean_svd.sh" "$root" sweep > "$root/queue.log" 2>&1
```

实验目录的 `code/` 保留此次启动脚本和探针的快照。 [仓库启动脚本](../scripts/grpo/run_nvfp4_mean_svd.sh) · [回放探针](../tools/study_nvfp4_mean_svd.py)
