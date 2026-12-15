# 12 月 13 日 Direct QAD 重跑与 Qwen3-0.6B GRPO

**历史记录。** 当前安排见[实验状态](experiment_status.md)。0.6B 的 W-SVD＋Moving Mean64 已有 Pro 和 PPU 轨迹，不再按下文旧计划重启。当前主实验为[全通道固定均值四组对照](qwen06_fixed_full_factorial_2026-12-15.md)。

## 创智四机 32 卡排程

10:20 后按新排程停掉本次 Pro 6000 的两个训练会话并释放 GPU 1、2。创智的两卡 0.6B QAD 保留了第 10 步完整 checkpoint，随后为统一八卡口径从原始权重启动新队列。独立产物根目录为 `outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13/`。

| 实例 | PPU | 任务 | 原始日志目录 |
| --- | --- | --- | --- |
| `test` | 0–7 | Direct G4，全词表 QAD，0.6B → Math-1.5B → 4B Instruct → Math-7B | `direct_g4/` |
| `post1` | 0–7 | Direct G16，同一 QAD 顺序 | `direct_g16/` |
| `post2` | 0–7 | 原始 Qwen3-0.6B，BF16 GRPO | `bf16/` |
| `post3` | 0–7 | 原始 Qwen3-0.6B，PPU FP4 QDQ Moving Mean64＋rank-64 W-SVD GRPO | `moving_mean_64_w_svd/` |

QAD 队列均为全局 batch 512，每模型 100 次更新。每个模型复用已有的八卡教师缓存，教师对相同回答重打全词表分数。正式启动命令为：

```bash
workspace=$(realpath ..)
root=outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13
# test
bash "$root/direct_g4/run_ppu_qad_direct_rerun.sh" "$workspace" "$root/direct_g4" direct_g4 test
# post1
bash "$root/direct_g16/run_ppu_qad_direct_rerun.sh" "$workspace" "$root/direct_g16" direct_g16 post1
```

GRPO 两组共享由全部十个 DeepMath 分片去重、排除开发和持出题后得到的 100,818 道题，计划处理一轮的 3,150 个完整更新，每次更新 G8 × 32 道题。每卡训练 batch 16、累积 2、生成上限 1,024、固定学习率 1e-6、seed 42、CUDA Graph、ZeRO-2，每 100 步保存完整 checkpoint。按原始配置保存启动参数和单步日志。PPU 上的 Moving Mean64 复用逐 token 更新稀疏均值的逻辑，并用 FP4 QDQ 残差和 BF16 均值恢复激活，矩阵乘使用 BF16。它与昨晚 Pro 6000 的原生 FP4 算子存在数值与性能差异。

```bash
workspace=$(realpath ..)
root=outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13
# post2
bash "$root/grpo-code/run_ppu_qwen06_grpo.sh" "$workspace" "$root/bf16" bf16 post2
# post3
bash "$root/grpo-code/run_ppu_qwen06_grpo.sh" "$workspace" "$root/moving_mean_64_w_svd" moving_mean_64_w_svd post3
```

以上命令均从服务器内部 tmux 启动。四个队列分别在自己的目录写入 `queue.log` 和实际 `command.sh`。共享数据准备命令为 `prepare_qad_batch512.py <十个原始分片目录> <原开发和持出目录> <train-data> --all`，样本数和哈希保存在 `train-data/manifest.json`。 [QAD 启动器](../scripts/grpo/run_ppu_qad_direct_rerun.sh) · [GRPO 启动器](../scripts/grpo/run_ppu_qwen06_grpo.sh)

10:28:21 查到四个实例各有八个 PPU 计算进程，均有利用率。10:29 的首批数据如下。修复前后的 Direct G16 都使用相同的 0.6B、八卡、全局 batch 512 和全词表 KL。各窗口为逐优化器步 KL 的均值。

| 0.6B QAD | 更新 1–5 | 更新 11–15 |
| --- | ---: | ---: |
| 修复前 Direct G16 | 0.19748 | 0.19408 |
| 修复后 Direct G16 | 0.19770 | 0.17112 |
| 修复后 Direct G4 | 0.19794 | 0.17210 |

### 0.6B 百步训练完成

Direct G16 于 10:46:08 正常结束，Direct G4 于 10:49:26 正常结束。两组均保存第 10、25、50、100 步完整 checkpoint，随后各自进入 Math-1.5B。0.6B 新快照尚无持出评测。以下 KL 取全词表训练日志。

| 0.6B | 第 10 步 | 第 25 步 | 第 50 步 | 第 100 步 | 前十步均值 | 末十步均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 修复前 Direct G16 | 0.1979 | 0.1921 | 0.1921 | 0.1879 | 0.19585 | 0.19035 |
| 修复后 Direct G16 | 0.1892 | 0.1485 | 0.1255 | 0.1176 | 0.19315 | 0.11739 |
| 修复后 Direct G4 | 0.1877 | 0.1475 | 0.1247 | 0.1155 | 0.19343 | 0.11764 |

BF16 前三步的中位耗时为 49.7 秒，Moving Mean64＋W-SVD 第一步用 73.5 秒，reward 为 0.00391、梯度范数为 0.1617。按实测速度估算，BF16 的 100、500、3,150 步约需 1 小时 23 分、6 小时 54 分和 43 小时 28 分。Moving Mean64＋W-SVD 分别约需 2 小时 02 分、10 小时 12 分和 64 小时 17 分。估算以训练步时外推，未计后续存盘和生成长度变化。

### 插入 Qwen3-1.7B 与三模型持出评测

两个服务器内的交接队列等待各自 Math-1.5B 百步训练写完退出记录，再接非 Base Qwen3-1.7B。1.7B 的两组同为八卡、每卡 microbatch 8、全局 batch 512、100 步全词表 forward KL。共享盘没有可沿用的 1.7B 百步教师缓存。Direct G16 边生成边发布 BF16 教师轨迹，Direct G4 逐批读取同一份轨迹并重打全词表 logits。

新队列和评测产物位于 `outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13/qad-1p7-and-heldout/`。`handoff-direct_g16.log` 和 `handoff-direct_g4.log` 记录切换情况。两台的服务器内 tmux 会话均为 `qad-svd-extension-20261212`。实际脚本、启动参数和源文件哈希保存在该目录。

`test` 评 Math-1.5B，`post1` 评 0.6B 和 1.7B。每款模型评原始量化权重和两组各四个 QAD 快照，共九个评测点。持出集固定 512 题，记录 BF16 教师前缀上的全词表 KL，以及统一 Direct W4A4 推理下 G4 rollout 的正答与有效组。已有的原始权重基线和教师轨迹可复用时沿用，修复后快照单独命名。各实例完成分配的评测后继续训练 4B、7B。 [自动接续脚本](../scripts/grpo/run_ppu_qad_three_model_followup.sh)

12:09 调整了 `test` 的顺序。1.7B Direct G4 暂停，保留第 10 步完整 checkpoint 及八份 ZeRO-2 优化器状态。八张 PPU 先依次跑已有教师缓存的 4B Instruct 和 Math-7B Direct G4。4B 于 12:09:22 启动。1.7B Direct G16 在 `post1` 继续生成教师轨迹和训练。`test` 的 `qad-full-vocab-20261212` 会话等待两项大模型训练结束，用尚余的等待时间做 Math-1.5B 持出评测，待 G16 正常退出且 6,400 份教师缓存齐备后恢复 1.7B Direct G4 第 10 步，并接手 1.7B 持出评测。G4 恢复段输出到 `direct_g4/Qwen3-1.7B/direct_g4/micro-8/after-cache/`。 [续训队列脚本](../scripts/grpo/run_ppu_qad_g4_resume_after_cache.sh)

12:20 将 4B Instruct 与 Math-7B Direct G16 从 `post1` 移到 `test`。`test` 服务器内的 `qad-test-large-priority-20261213` 等当前 4B Direct G4 写完百步退出记录，然后依次启动 4B Direct G16、Math-7B Direct G16、Math-7B Direct G4，再接回 1.7B G4 续训及持出评测。迁移前验证 4B 和 7B 的教师缓存分别有 3,200 和 6,400 份。`post1` 继续 1.7B Direct G16 和 0.6B 持出评测，共享的 `large-g16-moved-to-test` 标记让旧队列跳过两个大模型的 G16。新队列写入 `$root/test-priority/queue.log`，训练输出分开写入 `$root/test-priority/direct_g16/` 和 `$root/test-priority/direct_g4/`，使用原冻结代码和训练参数。 [迁移后的队列脚本](../scripts/grpo/run_ppu_qad_test_large_priority.sh)

### 高 batch 重启

10:39 左右从原始模型重启两组 GRPO，原 batch 16 运行目录和日志均保留。新目录为 `bf16-high-batch/` 和 `moving_mean_64_w_svd-high-batch/`。每卡训练和生成 batch 先试 64，梯度累积与每个生成批次的训练步骤均为 1，全局每步 512 条 completion、64 道题。一轮共有 1,575 个完整更新，继续每 100 步保存。保留题目、seed、G8、生成上限、静态 KV 与 CUDA Graph。显存不足且尚无 checkpoint 时依次试 56、48、40、32，各档重新按每步题量计算全量步数。

各档的 `observed-ppu-memory-mib.log` 记录启动后的 PPU 显存采样，`command.sh` 保留实际生效的 batch 参数。两台服务器内 tmux 继续使用原会话名。 [高 batch 启动器](../scripts/grpo/run_ppu_qwen06_grpo.sh)

两组的 batch 64 首步均完成。BF16 的首步为 87.1 秒、随后观察到 92.7 GiB 采样峰值，保留 64 档。Moving Mean64＋W-SVD 的首步为 117.6 秒，首次检查采样峰值 81.6 GiB。其下一次运行在独立目录 `moving_mean_64_w_svd-high-batch-72/` 先试每卡 72 条，即全局 576 条、每步 72 道题、全量 1,400 步。72 档显存不足时自动退到 64 档，全量恢复为 1,575 步。

10:46 的核查中，BF16 在 64 档已完成 5 步，中位 84.4 秒，采样峰值 93.33 GiB。Moving Mean64＋W-SVD 在 72 档完成首步，用时 130.3 秒，采样峰值 91.13 GiB，梯度范数 0.0764。保留两档继续训练。按现有步时，全量约为 36.9 和 50.7 小时；到第 500 步约为 11.7 和 18.1 小时。不同 batch 的 500 步覆盖不同题量。

## 创智两卡 Direct QAD

12 月 13 日在 `post1` 的 PPU 0、1 重跑。训练在 ZeRO-2 成功更新后刷新 Metis 权重版本，使下一次前向重新量化更新后的权重。训练使用现有八卡教师缓存，按全局样本位置拆给两卡，逐批匹配缓存中的 prompt 与 mask。冻结 BF16 教师对已保存的回答重算全词表 logits。两组都用全词表 forward KL、全局 batch 512、100 次更新和 seed 42，快照在 10、25、50、100 步保存。每组先执行两次有限值更新并保存完整状态，再续跑。

原排程从 7B 开始。优先级更新后保留 7B 热身日志，将 Qwen3-0.6B 提到队首，之后按 7B、4B Instruct、Math-1.5B 顺序执行。模型内依次运行 Direct G16、Direct G4。启动器为 [两卡 Direct QAD](../scripts/grpo/run_ppu_qad_direct_rerun.sh)。实例内会话沿用守护进程识别的 `qad-full-vocab-20261212` 名称，守护负载据此让出设备。

```bash
workspace=$(realpath ..)
root=outputs/grpo/ppu-qad-direct-rerun-2026-12-13/priority-06
# 从 post1 服务器内 tmux 窗格运行
bash "$root/run_ppu_qad_direct_rerun.sh" "$workspace" "$root"
```

新队列状态为 `$root/queue.log`。每组两个阶段分别保留 `command.sh`、`run.log`、`walltime.txt` 及 checkpoint。代码从上一轮全词表实验快照复制并应用 `qad.patch`，父目录保存来源记录。阶段持续记录有限值检查、逐步 KL、监督 token、训练耗时和剩余时间。

0.6B 的 Direct G16 前两次更新分别用 46.4、47.7 秒，监督 token 为 524,138 和 524,221。完整恢复第 2 步状态后，第 3 步用 47.5 秒，监督 524,223 token。三步均无非有限 rank，全词表训练 KL 分别为 0.1987、0.1966、0.1955。按当前步时估计，前 10 步用约 8 分钟，25 步约 20 分钟，100 步约 80 分钟，另外计入热身保存和续跑加载。前三步不足以判定训练趋势。

## Pro 6000 双单卡 GRPO

从原始非 Base `Qwen3-0.6B` 分别训练纯 BF16 和昨晚的 Moving Mean64＋rank-64 W-SVD。GPU 1 跑 BF16，GPU 2 跑 Moving Mean64＋W-SVD。配置为每卡 batch 64、每批生成 128 条、累计 4 次、每更新 256 条、G8、最多 1024 token、seed 42、固定学习率 1e-6、ZeRO-2。BF16 使用普通生成，Moving Mean64＋W-SVD 使用训练配方所需的 CUDA Graph。昨晚每组两卡，本次每组一张卡。两组使用昨晚的同一数据目录，共七个分片、72,115 道题，按每次更新 32 道题计划 2,253 次更新，达到 100 和 500 步时均会保存完整 checkpoint。

```bash
root=outputs/grpo/qwen06-bf16-moving64-svd-2026-12-13
cd "$root/code"
CUDA_VISIBLE_DEVICES=1 bash scripts/grpo/run_pro6000_qwen06_grpo.sh "$root/bf16/retry-01" bf16
CUDA_VISIBLE_DEVICES=2 bash scripts/grpo/run_pro6000_qwen06_grpo.sh "$root/moving_mean_64_w_svd" moving_mean_64_w_svd
```

两个会话为 `qwen06-1213-bf16`、`qwen06-1213-moving-mean-64-w-svd`。运行时沿用昨晚的 `code-panel` 源码快照，替换启动脚本，在 `source-commit.txt` 保留来源和脚本哈希。BF16 初次启动的参数错误保存在 `bf16/`，该目录下的 `retry-01/` 保存正式训练。训练日志按优化器步保存 reward、梯度范数、生成长度、截断率和单步耗时。 [夜间对照](fp4_native_moving_panel.md) · [单卡启动脚本](../scripts/grpo/run_pro6000_qwen06_grpo.sh)

10:14 的初步计时中，BF16 前三步的中位耗时为 149.7 秒，Moving Mean64＋W-SVD 前两步的均值为 288.8 秒。按当前速度推算，BF16 的 100、500、2,253 步分别约 4.2 小时、20.8 小时、3.9 天，同样的目标对 Moving Mean64＋W-SVD 分别约 8.0 小时、40.1 小时、7.5 天。估算未计后续 checkpoint 写入和生成长度变化。Moving Mean64＋W-SVD 的第 2 步 reward 为 0.03516，梯度范数为 0.4555。昨晚两卡组的第 1–10 步和第 61–80 步平均 reward 为 0.0301、0.1855。

## 12 月 15 日复核 0.6B 历史组合

创智 post3 的 `outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13/moving_mean_64_w_svd-high-batch-72/` 于 12 月 14 日 22:23 收到 SIGTERM，queue.log 记录 status=1。batch-72/run.log 记录 signal 15，walltime.txt 为 128399 秒。每步 576 条，原目标 1400 步。batch-72/train 中有 100 至 700 的七个整百 checkpoint，核实最后一份模型存在且 trainer_state.json 的 global_step=700。最后存档不能当作实际退出步。未安排续跑或从头重跑。与每步 512 条的 PPU 基线比较要列出实际采样预算。
