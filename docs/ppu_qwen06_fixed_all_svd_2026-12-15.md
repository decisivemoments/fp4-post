# 创智 Qwen3-0.6B 固定全通道均值、固定 amax 与 W-SVD 长跑

## 比较口径

目标是在同一 PPU 平台和同一在线采样预算下，与 post2 BF16、post3 Direct FP4 QDQ、post1 [Hadamard FP4 QDQ](ppu_qwen06_hadamard_2026-12-15.md) 配对。四条均从原始非 Base Qwen3-0.6B 出发，按共同存档步数比较，实际生成 token 和卡时另报。固定组合用到独立的校准成本。历史 Moving Mean64 的 batch 72 轨迹不续跑。

本次复用 [Pro 四组 D](qwen06_fixed_full_factorial_2026-12-15.md) 的 `kall.pt`，取自 `outputs/grpo/qwen06-fixed-full-factorial-2026-12-15/`，与 Pro 的 inputs.sha256 核对。SHA-256 为 `cc5465523afbe95185dd4699e9f4603ca464b8bc21ffb1a2c965d5087284ba29`。校准参数按 112 个输入组覆盖 196 个投影。该文件不随 checkpoint 保存，重载时须同时提供。固定统计量在原始 BF16 权重上采集，后续不更新。

- 以 rank 64 分解权重，V 与残差权重走 FP4 QDQ，U 和奇异值走高精度分支。两路共享量化后的激活，保留低秩和残差两项输出。
- 先减全通道均值，再按中心化残差峰值截幅。增加一行峰值锚定张量级尺度，保留 1×16 块内动态尺度，QDQ 后丢弃该行。沿用 PPU 路径将均值加回 BF16 激活，再做矩阵乘。截幅区外的输入梯度为零。
- 对照目标是 PPU。沿用 PPU 版本的训练位置处理、G4 反向和 CUDA Graph，不附加 Pro 的 position IDs 钩子。Pro 使用原生 NVFP4 算子与单独的均值补偿，且每步 256 条。两平台不合并统计，也不要求逐位一致。

## 配置与复现

八卡 ZeRO-2，100,818 题，G8，每步 64 题、512 条回答，生成上限 1,024 token，完整批次共 1,575 次更新。学习率 1e-6 恒定，beta 0，seed 与 data seed 为 42。首选每卡 64，累积 1。若在首个存档前显存不足，单独目录回退至 32×2 或 16×4，保持全局 batch。每 100 步保存完整 checkpoint。

工作目录为创智共享盘仓库。以下命令在 test 上使用，重跑改用新输出目录。保留旧的守护队列名以便空闲负载让出八卡，会话内窗口为 `fixed-all-qdq`。该任务不涉及 QAD。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
base=outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13
root="$PWD/$base/fixed-all-svd-test-20261215"
rev=009861d52997c19ea7843ccc277ece501b98de40
# 先在 root 放入上述校准文件 kall.pt，重跑可从原目录复制 inputs.sha256
mkdir "$root/code"
git archive "$rev" src configs/grpo/multi_gpu_ds.yaml scripts/grpo/run_ppu_qwen06_grpo.sh scripts/grpo/fixed_svd/ppu_smoke.py | tar -x -C "$root/code"
cp "$base"/direct-qdq-g4-post3-20261214.B9XMOl/code/zero2-fp32-communication.json "$root/code/"
tmux new-session -d -s qad-svd-extension-20261212 -n fixed-all-qdq bash "$root/code/scripts/grpo/run_ppu_qwen06_grpo.sh" "$workspace" "$root" fixed_all_w_svd_qdq test high_batch
tmux set-option -t qad-svd-extension-20261212 destroy-unattached off
```

源码与参数见运行目录下的 code/、source-commit.txt、inputs.sha256、command.sh 及 `batch-*/command.sh`。queue.log 记录启动及退出状态，smoke.log 记录预检，`batch-*/run.log` 记录步数、reward、梯度、耗时及 ETA，`batch-*/observed-ppu-memory-mib.log` 记录启动阶段的显存采样。模型与训练状态写入 `batch-*/train/checkpoint-*`。

## 2026-12-15 运行记录（北京时间）

14:45:34 在 test 的服务器内启动，守护负载于 14:45:38 让出设备。14:46:47 单卡预检通过，随后八卡启动正式训练。预检用原始权重和合成 token 验证数值路径，不作为任务性能评测。固定峰值与独立锚点对照一致，双分支输出与显式计算一致，超界处输入梯度为零。CUDA Graph 回放 4 次。196 个投影各自的 U、V、奇异值和残差权重梯度范数均有限且非零。

八个 rank 均打印相同校准哈希和 112 组统计。逐项比较四个 batch-64 的 command.sh，将模型和数据路径解析为真实路径，配置文件按 SHA-256 核验。除量化参数、输出目录和端口外，公共训练参数一致。14:48 共享盘日志记录 BF16 1,385 步、Direct 390 步、Hadamard 11 步。按共同完成的步数选取后续比较点。

14:55:33 已完成 4/1,575 步，约 111 秒/步。前两步梯度范数 0.101724、0.108299，第 4 步 0.092466。尚无整百步评测。

## 激活 QDQ 数值核验

本次快照的 quant.py 与 Direct、Hadamard 相同。另在 test 的 CPU 上用 BF16 原模型前向，取训练集前两条提示的等长前缀，共 192 token，采集 112 组输入，在同一份中心化残差上比较。原始记录为运行目录下的 audit_cpu.log。以下命令从仓库执行，audit_cpu.py 是仓库脚本的同内容副本。

```bash
cp scripts/grpo/fixed_svd/ppu_qdq_audit.py "$root/audit_cpu.py"
cd "$root"
source "$workspace/runtime/activate-fp4-ppu.sh"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="$root/code/src" "$workspace/runtime/envs/fp4-ppu/bin/python" -u audit_cpu.py "$workspace/Qwen3-0.6B" > audit_cpu.log 2>&1
```

38,535,168 个激活值中无越界截幅。仓库融合 QDQ 与分步取尺度、量化、反量化逐元素相同。使用独立 E2M1 中点查表和 E4M3 块尺度、直接提供固定峰值，得到以下相对 L2 误差。

| 实现 | 与截幅后输入相比 | 仓库输出与该实现相比（分母为该实现范数） |
| --- | ---: | ---: |
| 仓库 QDQ | 7.7630% | 0 |
| BF16 查表 | 7.7504% | 2.4817% |
| FP32 查表 | 7.7570% | 3.2397% |

相对 BF16 查表，194,472 个值不同（0.5047%）。单独把归一化后的分段映射改用 FP32 计算，舍入结果变化的数量也是 194,472，全部位于 BF16 映射产生的半整数处。结果支持中间舍入解释。保留现有实现以便与两条 PPU FP4 基线比较。该检查限于 CPU 激活样本，未对原生 NVFP4、权重或整网梯度做跨设备逐值验证。
