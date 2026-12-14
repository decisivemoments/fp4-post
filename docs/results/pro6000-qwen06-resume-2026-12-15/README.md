# Pro 6000 · Qwen3-0.6B 从 step 200 续训

三条轨迹共用 Moving Mean64 + W-SVD 的 step 200。两张卡，Native NVFP4，rank 64，每卡 microbatch 32，累积 4，全局 256，G8，最多 1024 token，seed 42，常数学习率 1e-6，ZeRO-2。固定组同时对齐位置并冻结激活张量级 amax。旧组与固定组的差值包含多项变化。

| 组 | GPU | 最后存档 | 401–450 平均 reward | 同期触顶率 | 同期梯度范数中位数 | 400 持出正确率 | 450 持出正确率 |
|---|---|---:|---:|---:|---:|---:|---:|
| moving | 3、4 | 480 | 0.1360 | 74.53% | 81.98 | 21.48% | 未保留 |
| mean64 | 1、2 | 450 | 0.3080 | 20.85% | 0.92 | 41.31% | 41.80% |
| amax | 6、7 | 450 | 0.3082 | 7.37% | 1.20 | 41.99% | 42.48% |

moving 原目标 2253 步，收到 SIGINT 后退出，队列状态为 1。保留到 480 的训练记录，可比较 201–450，缺少 450 权重。两个固定组均正常结束。持出集为同一批 128 题，每题 8 条。450 步 mean64 相对 amax 的正确率差为 −0.68 个百分点，按题配对 bootstrap 95% 区间为 [−3.52, 2.05]。触顶率差为 +13.38 个百分点，区间为 [9.47, 17.48]。

## 数据与复现

- [训练逐步日志](steps.csv)取自三个最后存档的 trainer_state.json，共 780 条。[窗口统计](online.csv)、[持出评测](heldout.csv)、[配对差值](paired.csv)、[同权重抽查](traces.csv)由 dc783ba 的 scripts/grpo/fixed_svd/summarize.py 生成。抽查点最后一次为更新前的 449。
- [运行参数](args.json)按组保存去除凭证字段的参数。三个子目录下的日志保留训练数值、队列、守护和可用的评测信息，去除进度条、空行并简化主机名。固定配方以 queue.log.txt 和安装日志为准。server.sha256 记录原日志和 CSV 的哈希，另两份 sha256 对应各自运行目录。
- [原方案命令](../../pro6000_qwen06_save10_2026-12-13.md)使用 8b5db21，目录为 outputs/grpo/native-moving-panel-2026-12-12/qwen3-06/moving_mean_64_w_svd/resume-200-to-2253-save10/。旧持出在同级 heldout-200-300-400-2026-12-14.42XvuW/。
- [固定组命令](../../pro6000_qwen06_fixed_svd_200_450_2026-12-14.md)对应 dc783ba，目录为 outputs/grpo/qwen06-fixed-svd-200-450-2026-12-14/。两组共用 52af68a 校准与 [原始代码快照](https://github.com/decisivemoments/fp4-post/tree/3201a3caf54b7eb696832e28e460f1bd71e66f2e/pro6000/native-moving-panel-2026-12-12/code-panel)。原始日志、回答、模型及优化器分片保留在 Pro 6000 的 CFS。
