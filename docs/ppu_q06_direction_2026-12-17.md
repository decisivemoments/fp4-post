# Qwen3-0.6B 在相同前向下的反向量化方向对照

2026-12-17 10:21:41 上海时间，创智 kvcache5 内部 tmux 会话 direction-1217。八卡均无进程，1 号卡连续显示 1 MiB 及 100% 利用率，因此避开该卡。0 号卡顺序执行逻辑分片 0、1，2–7 号卡各执行对应分片。使用 [post3 默认模板 D](ppu_deepmath_boxed_2026-12-16.md) 的 boxed 训练快照和 checkpoint-100、200、300、400。全通道固定 mean、固定中心化 amax、rank-64 W-SVD。只读权重，零次优化器更新。五组在线训练保持不变。

## 测量方法

以种子 1216 从训练集排除 256 道校准题后抽 64 题。用第 100 步生成 G8，逐分片种子 20261216 加分片编号，温度 1、top-p 1、不启用 top-k、上限 1024。只保留组内奖励有方差的题。锁定题目、回答 token、掩码和组内优势。每题单独反传，按该题回答有效 token 数归一化，当前 log-prob 的 detached 副本作旧策略，ratio 为 1。各断点重新计算前向，断点内各模式的有效 token 所选词 log-prob 要求逐位相同。记录裁剪前所有参数梯度的 L2 范数，按题等权取中位数和均方根。线上范数还包含跨题相消、批次归一化和跨卡归约，绝对值不可直接比较。

以 G 表示传入各分支的输出梯度。原 PPU 反向复用前向量化后的 X、W，G 行向随机舍入一次，两种乘法共享。相对这一基线改动如下。

| 模式 | 改动 |
|---|---|
| w | dX 用 BF16 权重转置后按 1×16 分块确定性量化，转回原方向 |
| x | dW 用转置后沿 token 方向随机舍入的中心化截幅残差，单独补回均值项 |
| g | dW 对转置后的 G 独立随机舍入，dX 保留行向 G |
| pro | 同时实施 w、x、g |
| bf | 保留量化前向，分支反向使用 BF16 G、W 和截幅残差加均值 |
| ppu2、pro2 | 对应主模式的随机舍入种子加 1 |

[Pro 运算](../src/Metis/Metis/native_fp4.py)使用 TE 打包与原生 GEMM。[本次模拟](../scripts/grpo/fixed_svd/q06_direction/direction.py)保留 PPU QDQ 量化器和 BF16 GEMM，X 转置后各分支独立随机舍入，未复刻 Pro 的跨分支打包复用。w 和 g 对照也会受到随机数消费顺序的影响，尤其 g 改变后后续分支的随机数流不同。结果仅检验既有权重下反向路径的即时影响，不能推定从头按另一反向训练的轨迹。

## 复现与原始产物

从共享盘仓库根目录执行。代码 a8dcb01，prepare.sh 复制原训练源码并导出回放脚本和复用的 q17_probe/replay.py。[七卡启动脚本](../scripts/grpo/fixed_svd/q06_direction/isolated.sh)在这次运行时单独保存于实验目录，复现时从含该文件的版本取出。重跑换新目录。kvcache5 使用共享盘 runtime/vendor/tmux-post2-1216 的 tmux 和配套动态库。

```bash
w=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
p=scripts/grpo/fixed_svd/q06_direction
r=$PWD/outputs/grpo/ppu-deepmath-boxed-1216/direction-post3-1217
bash "$p/prepare.sh" post3 "${r##*/}"
# 将七卡启动脚本复制到新实验目录的 isolated.sh 后，在空闲实例内执行
tmux new-session -d -s direction-1217 -c "$r" "bash isolated.sh $w $r post3 $(hostname) > queue.log 2>&1"
```

原始目录内 source-commit.txt、training-commit.txt、inputs.sha256、devices.log 记录快照与设备。queue.log、generate-*.log、panel-*.json、panel.sha256、replay-*.log、rows-*.jsonl 分别保留运行记录、生成记录、冻结回答、摘要、逐模式进度和逐题结果。

## 结果

10:31:18 完成，queue.log 退出码 0，设备检查无运行进程。panel.sha256 的 SHA-256 为 85a20c80fb8b99f0f971241c1f0949a5c2451f141354b9ac26a9c2621676f8cc。64 题 512 条中 23 题有效，四个断点共 92 个题目与断点组合、736 次反向。[逐题梯度范数](results/ppu_q06_direction_2026-12-17.csv)按 step 和题号 idx 排列。

| 反向模式 | 100 步 RMS | 200 步 RMS | 300 步 RMS | 400 步 RMS | 逐题 400/100 中位数 |
|---|---:|---:|---:|---:|---:|
| ppu | 7.04 | 8.39 | 11.95 | 23.35 | 3.404 |
| pro | 7.13 | 8.55 | 12.14 | 24.03 | 3.465 |
| w | 6.99 | 8.40 | 11.88 | 23.54 | 3.402 |
| x | 7.04 | 8.43 | 11.97 | 24.07 | 3.436 |
| g | 7.09 | 8.47 | 12.14 | 24.05 | 3.428 |
| bf | 7.05 | 8.42 | 12.04 | 24.10 | 3.453 |
| ppu2 | 6.99 | 8.41 | 11.93 | 23.44 | 3.476 |
| pro2 | 7.16 | 8.52 | 12.14 | 23.83 | 3.374 |

八种模式各自均有 23/23 道有效题在第 400 步高于第 100 步。仅在已有 PPU 断点的反向中切换操作数量化方向及舍入，无法消除增长。保留相同 QDQ 前向、改用 BF16 分支反向也有增长。不能由范数相近推出梯度方向相同，也未排除长期更新的累积影响。未直接测量 EOS、截断原因或新训练效果。
