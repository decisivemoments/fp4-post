# 创智 post3 · Qwen2.5-Math-7B Base 双固定 GRPO

2026-12-18 上海时间。目标是独立验证从原始 Base 开始的 D 配方。历史 QAD 初始化的 [Full](math_full_audit_1218.md) 单列。PPU 采用模拟 FP4 QDQ、BF16 GEMM。单组训练可检验可训练性，不能单独判断 D 相对 B 的优势。

## 换组依据

22:03:26 读取五组 Qwen3-0.6B 的 batch-64/run.log 和 guard.log。末 20 步取梯度中位数和其他均值。B 为 Direct，D 为 W-SVD rank 64，均固定全通道 mean 与中心化 amax，目标 1569 步。旧组在 outputs/grpo/ppu-deepmath-boxed-1216/实例名，新组在 outputs/grpo/ppu-q06-aligned-post2-1217-1。

| 实例 | 配方 | 步 / 断点 | 梯度 | 训练奖励 | 截断 | 熵 |
|---|---|---:|---:|---:|---:|---:|
| post1 | 旧 B 非思考 | 1308 / 1300 | 0.253 | 36.51% | 32.03% | 0.510 |
| kvcache4 | 旧 B 默认 | 1305 / 1300 | 0.260 | 35.90% | 39.51% | 0.545 |
| test | 旧 D 非思考 | 1281 / 1280 | 7.254 | 30.50% | 23.41% | 0.145 |
| post3 | 旧 D 默认 | 1275 / 1270 | 196.481 | 12.54% | 86.06% | 0.124 |
| post2 | 新 D 非思考双 EOS | 588 / 580 | 0.456 | 34.14% | 3.26% | 0.353 |

22:04–22:05 各实例 ppu-smi 瞬时显存 MiB，按 0–7 排列。除 kvcache4 卡 2、3、7 利用率分别 72%、60%、54%，其余均 100%，各卡不可纠正 ECC 计数为 0。

| 实例 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| post1 |24663|35421|26233|43997|22155|22189|24487|32199|
| kvcache4 |25719|35065|26605|43785|22927|22169|23843|30983|
| test |25103|36425|26221|36417|22179|22291|24515|34871|
| post3 |25267|36329|26705|43807|22677|22665|24927|31109|
| post2 |35333|34663|38315|36253|35127|33339|35815|41861|

22:08:41–43 经确认用 switch.py 核验两次八 rank 完整签名后仅停 post3。进度条 1277，保留 post3/batch-64/train/checkpoint-1270，未试恢复。其余四组未调整。

## 配方与复现

共享工作目录 w 见[实例说明](inspire_ppu_workspace.md)。r 为 $w/fp4-post/outputs/grpo/ppu-math7-base-1218。post3 八张 ZW810，远端 tmux math7-base。原始模型 $w/Qwen2.5-Math-7B，无 QAD。原生 ChatML assistant 前缀，EOS 和 pad 均为 151643。DeepMath boxed v1 共 100435 题，accuracy_reward。BF16 校准与训练均最多生成 1024 token。D 使用 W-SVD rank 64，固定全通道 mean 与固定中心化 amax，前反向对齐，SDPA、ZeRO-2、梯度检查点，学习率 1e-6 线性，seed 42。

- 2428fa5 的 prepare.log 已验证数据和题单 SHA-256、模板、判分正负例及左填充位置编号。switch.log 保存切换记录。
- 55c0cfc 的 calibration/code 和 calibration/queue.log 对应首次 run，22:11:21 前八卡各生成 32 条，cal/0.log 至 7.log、panel-*.pt 和 profile-*.pt 齐全。为加入实测，分片完成后终止原启动脚本，未开始更新。
- c8bf0dc 的 code 快照与前次校准脚本逐字节一致。用 profiled 合并已有分片，再在 probe-*/run.log 独立试跑一次优化器更新。每卡微批量依次候选 8、4、2、1，与梯度累积次数乘积固定 64，steps_per_generation 等于累积次数。各卡峰值已分配显存距总量至少 10 GiB 且指标有限方可入选。试跑不保存模型。正式从 Base 重载，8 卡每次更新生成 512 条，G8 即 64 题，丢尾共 1569 次更新。每 10 步保存，保留整百和最新完整断点。
- 复现时在新实验目录用 git archive 导出 src、scripts/grpo、configs/grpo 和 tools/guard_grpo_checkpoints.py 到 code，记录 commit。完整新跑用 run 替换 profiled。实际远端命令如下。

```bash
tmux new -ds math7-base "bash $r/code/scripts/grpo/boxed/math7.sh $w $r profiled >$r/queue.log 2>&1"
```

正式命令见 batch-64/command.sh，日志见 batch-64/run.log 和 guard.log，产物在 batch-64/train。试跑数据不得计入论文曲线。

## 实际进度

22:12:53 queue.log 显示 112 组，214465 个有效 token。kall.pt 的 SHA-256 为 `7919ab1ba42d8412f7a70cc67c638b41bf7c30ef222c4ec1bdc492e5dcfa19f6`。22:14:01 probe-8/run.log 通过 BOXED_REWARD_OK 并加载四片权重，八卡初始化 W-SVD。probe-8/command.sh 核实每卡 8、累积 8、生成间隔 8、G8、上限 1024、1569 步。正式 0 步，试跑尚未返回峰值。22:14:12 在远端 tmux math7-watch 启动每分钟采样，startup.log 记录时间、队列阶段和各卡 ppu-smi，至首个十步断点或队列退出。最终峰值以 probe-*/train/peak-0 至 peak-7 为准，分别记录已分配、预留和设备总字节。一次通过不能保证后续所有序列长度下都不会超显存。

22:35:51 上海时间，post3 的 probe-8/run.log 完成独立一步，梯度 0.73865，奖励 18.36%，截断 32.42%，耗时 312.74 秒。queue.log 和八份 peak 文件显示最大已分配 51.57 GiB、预留 70.68 GiB。选择每卡 8、累积 8、生成间隔 8。正式训练从 Base 重载，batch-64/command.sh 核实 1569 步，22:44:14 batch-64/run.log 仍在初始化，无 Traceback，正式更新 0。按试跑步耗约 136.3 小时、1090 卡时，不含初始化与存盘，待稳态核对。

2026-12-19 00:00 上海时间，post3 的 batch-64/run.log 完成 12/1569 步，guard.log 于 18 日 23:46:06 确认 checkpoint-10。前 10 步梯度中位数 0.64175，奖励均值 27.03%，截断均值 27.13%，平均步耗 305.92 秒。日志出现两条 Timeout during comparison，之后继续更新，第 12 步梯度 0.54778，奖励 41.60%，截断 25.39%，步耗 378.32 秒。尚不能判断长程稳定性。

## 12 月 19 日第 170 步断点与回放准备

上海时间 15:17:49，post3 的 math7-base 仍按原参数训练。在 outputs/grpo/ppu-math7-base-1218 内由服务器 tmux keep170 执行以下操作。使用独立目录的硬链接保留原文件，防止滚动删除。两个路径共享文件内容，不能防止原地写入或存储故障。

```bash
mkdir retained-170
cp -al batch-64/train/checkpoint-170 retained-170/
```

keep170.log 显示 116 GiB。所有原文件与保留文件的 inode 相同，guard_grpo_checkpoints.signature 核对第 170 步、四片模型、八份 RNG、八份 ZeRO 优化器及其他必要状态，retained-170/verified.log 为 VERIFIED 25。没有做优化器恢复。第 164、170 步裁剪前梯度 3.267、3.079，第 171 步 1.030。200 步是复查点，训练目标仍为 1569，不自动暂停或启动回放。

[回放脚本](../scripts/grpo/fixed_svd/math7_probe)放在共享盘 outputs/grpo/math7-grad-1219/probe，使用原训练的 c8bf0dc 快照和 kall.pt。probe.sha256 核对脚本。首次 CPU 预检发现残差层类型错误，见 check-original.log，修正为 LinearLowbit 并保留 QKV 偏置。15:22:16 check.log 退出 0。核对 boxed-v1、256 道校准题摘要、固定统计、奖励正负例、位置、模板、100 与 170 步各 927 个张量的名称和形状。未执行整模型实卡回放。200 步待生成。report.py 本地合成测试通过 720 行。

在共享工作区 w 下，p 为上述 math7-grad-1219 的绝对路径。仅执行了第一条命令。第二条须等后续决定且在空闲八卡上执行，会检查第 200 步断点及三组参数形状。

```bash
tmux new -ds m7-check -c "$p" "bash probe/run.sh $w check >check.log 2>&1"
tmux new -ds m7-replay -c "$p" "bash probe/run.sh $w run >queue.log 2>&1"
```

用第 100 步模型对 64 道固定训练池题目各采 8 条，排除校准题。种子 1219，最大长度 1024，EOS 151643。冻结题目、回答、掩码、奖励及组内标准化优势。只反传奖励有差异的题。逐题按有效回答 token 数归一化，比较 BF16、对齐的 FP4 前向配 BF16 反向乘法（保留截幅导数）、训练版 FP4 前反向及改随机舍入种子的重复。每种方法比较当前输出梯度与固定第 100 步 FP4 输出梯度。无优化器，记录分层能量和裁剪前范数。这是固定样本敏感性诊断，无法复现当时第 164 或 170 步整批随机轨迹。预期文件为 panel-*.json、generate-*.log、replay-*.log、rank-*.jsonl 和 summary.csv。

## 12 月 19 日 18:45 上海时间，kvcache3 三卡回放

post3 原训练继续。guard.log 于 18:10:08 确认 checkpoint-200。第 185–204 步裁剪前梯度中位数 1.992，20/20 步超过 1，平均奖励 59.23%，截断率 6.44%。206 步梯度 1.625。

kvcache3 的 1 卡空显存且利用率 100%，4–7 卡运行原 BF16。0、2、3 卡空闲，三卡单独通过 BF16 矩阵乘法。使用 0551431 的 [run.sh](../scripts/grpo/fixed_svd/math7_probe/run.sh)，保留上述 8 个分片的题目和种子，按卡分别处理 0/3/6、1/4/7、2/5，每片独立生成再回放。每卡一个进程。共享盘 math7-grad-1219/check-kc3.log 及 kc3/queue.log 验证三个断点各 927 个张量。18:45:24 开始生成，首轮三卡均已产出回答。

```bash
p=$w/fp4-post/outputs/grpo/math7-grad-1219/kc3
tmux new -ds m7-replay -c "$p" "bash probe/run.sh $w run kc3 >queue.log 2>&1"
```

在 kc3 下查看 queue.log、generate-*.log 和 replay-*.log。最终以 SUMMARY_OK 和 summary.csv 为准。

18:58:29，前三片已生成 24 题，其中 16 题有组内奖励差异。rank-0/1/2.jsonl 各 39/41/32 条，前两片进入 170 步，尚无完整对照。

## 12 月 19 日 19:53 上海时间，post3 生成阶段 OOM

batch-64/run.log 已完成 218 步，梯度 1.6427，奖励 60.55%，截断 5.08%。第 219 步 rank 0 的 _generate_single_turn 调用 MLP 前向，在 bitlinear.py:856 的共享激活量化进入 aligned_backward.py:19 的确定性 operand，申请 10.96 GiB 时仅剩 7.16 GiB，另有 PyTorch 保留未分配 15.06 GiB。queue.log 19:53:23 退出 1。guard.log 19:08:25 确认 210，211–218 需重算。保留 batch-64 原目录。

[恢复脚本](../scripts/grpo/boxed/resume_post3_210.sh) a388b2c 在独立 resume210 下复制 c8bf0dc 快照，沿用同一批量、学习率调度、校准及数据。仅对大于 33554432 个元素的固定中心化激活按 1024 行分块，每块复用原峰值锚点，维持 1×16 分组与确定性舍入。queue.log 中两组 BF16 输入 9379×3584、1788×18944 逐元素 EQUAL。未改反向、权重量化和训练批量。DeepSpeed 加载原模型和优化器，校验 scheduler.pt 摘要后使用已核对的 LambdaLR 标量状态，核对 210 步两组学习率 8.661567877629063e-7。原训练日志与续跑日志按 210 步切分。

```bash
r=$w/fp4-post/outputs/grpo/ppu-math7-base-1218
tmux new -ds m7-resume -c "$r/resume210" "bash launch.sh $w >queue.log 2>&1"
```

19:57:05 kvcache3 的 math7-grad-1219/kc3/queue.log 报 SUMMARY_OK 42，退出 0，汇总 summary.csv。42 道组内奖励有差异的题目，按 rank-*.jsonl 对每题固定 100 步 FP4 输出梯度，170/100、200/100、200/170 的参数梯度范数逐题比值中位数，FP4 为 3.25、4.55、1.41，重复为 3.50、4.38、1.34，FP4 配 BF16 反向乘法为 3.54、4.51、1.44，BF16 为 10.32、4.01、0.37。该结果是固定轨迹诊断，与本次生成显存峰值分开解释。

20:00 八进程 BOXED_REWARD_OK，仍在初始化。远端 m7-verify 运行 resume210/verify.sh，写入 verify.log，依次检查 RESUME210、211、219、guard 确认 220；不干预训练。

20:17:01 resume210/verify.log 记录 RESUME210 210 512，20:22 已观察到 resume210/run.log 完成第 211 步，尚待 219 验证。原 100、200 和 retained-170 三份断点的 signature 各返回 25 项。
