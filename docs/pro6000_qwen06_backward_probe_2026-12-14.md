# Pro 6000 Qwen3-0.6B 固定样本反向精度对照

2026-12-14 在 GPU 1、2、6 分别加载 FP4 GRPO 第 200、300、400 步。三个 checkpoint 重放同一批冻结样本，来源为第 300 步的固定持出评测。从该评测按原顺序取前 12 道同时有正确和错误回答的题，每题保留全部 8 个回答及其 reward。按每批 4 道题分成三个 32 条回答的 microbatch。三个批次分别包含 20,844、19,922、15,796 个 completion token。

用组内标准化 reward 计算 advantage，以当前 log-prob 的 detached 副本为 old log-prob，计算 ratio 为 1 时的 token 级策略梯度。每批单独用有效 completion token 数归一化。只计算裁剪前梯度，保留各参数的平方和与点积。这个口径用于精度对照，与线上两卡、累计 4 次的全局更新尺度不同。

每批比较相同 Native FP4 前向下 FP4 反向的两个随机种子与 BF16 反向。两种反向的 completion log-prob 逐位一致。补充对照将 392 个 NVFP4 投影替换成普通 BF16 线性乘法，保留 W-SVD 分支、奇异值和残差的参数结构，比较去掉 FP4 前向后的梯度。

两轮原始产物分别在 `outputs/grpo/native-moving-panel-2026-12-12/qwen3-06/moving_mean_64_w_svd/backward-probe-2026-12-14.CG7wIi/` 和同级 `backward-dense-probe-2026-12-14.JBs7VT/`。补充对照使用 Pro 6000 的 tmux 会话 `qwen06-backward-dense-probe` 执行 `bash "$root/code/grpo/run_pro6000_qwen06_backward_probe.sh" "$root" 1 2 6`。各轮保留冻结源码及其 SHA-256、每组逐参数 `gradients.jsonl`、启动命令和日志。模型代码沿用训练快照，复现提交为 `3201a3caf54b7eb696832e28e460f1bd71e66f2e`。 [启动器](../scripts/grpo/run_pro6000_qwen06_backward_probe.sh) · [诊断入口](../tools/compare_native_grpo_backward.py) · [冻结样本来源](pro6000_qwen06_heldout_200_300_400_2026-12-14.md)

## 相同 FP4 前向的反向对照

下表为三个固定 microbatch 的范数中位数与方向余弦范围。

| Checkpoint | FP4 反向梯度范数 | BF16 反向梯度范数 | 同配置更换 FP4 随机种子的方向余弦 | FP4 与 BF16 反向的方向余弦 |
| --- | ---: | ---: | ---: | ---: |
| 200 | 10.01 | 10.34 | 0.857–0.882 | 0.890–0.899 |
| 300 | 29.10 | 30.02 | 0.823–0.840 | 0.861–0.878 |
| 400 | 135.90 | 140.22 | 0.831–0.856 | 0.863–0.879 |

单换 BF16 反向后，每个 microbatch 的范数都略升。第 400 步相对第 200 步的约 13 倍放大在两种反向中都存在。按层聚合，三个 checkpoint 上范数最大的都是从零编号的第 2 层，残差投影与低秩 U 投影都随训练步数放大。

## BF16 前向与反向

| Checkpoint | 梯度范数中位数 | 相对 FP4 前向的采样 token log-prob MAE 范围 |
| --- | ---: | ---: |
| 200 | 9.58 | 0.54–0.71 |
| 300 | 23.82 | 1.02–1.47 |
| 400 | 90.69 | 2.93–4.44 |

BF16 前反向减小了第 400 步的范数，但相对第 200 步仍增长约 9.5 倍。同一 checkpoint 上 FP4 与 BF16 前向的 log-prob 差异也随训练扩大。固定样本结果显示，把已有 checkpoint 的反向即时换成 BF16 无法消除梯度放大。这项对照反映现有权重及其 W-SVD 参数化的局部梯度。它无法判断历史训练更新中，哪一项首先导致梯度敏感性和前向差异增大。
