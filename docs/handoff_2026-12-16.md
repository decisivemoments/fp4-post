# 12 月 16 日交接｜FP4 GRPO 论文、post2 队列与权重归档

上海时间 2026-12-16 07:45–07:47 实查。面向新对话。冲突时以用户最新指令和实时日志为准。先读[实验状态](experiment_status.md)、[论文计划](masters_thesis_plan.md)和对应运行记录。本页所有进度均有时间边界。

## 先看这四件事

1. **用户正在用手机热点，已明确叫停本机中转。** Mac 四个下载会话 bfrelay0–3 和上传会话 bfrelay-up 已停止，已复查无相关转发进程。不要自动恢复，不要测试大流量，也不要改走 Pro 中转。保留两端 395 个分片，110 还没有验收任何一档 BF16 完整模型。必须等用户明确让恢复再做。
2. **post2 八卡 Qwen3-1.7B 正在训练，勿重复开队。** 07:46 为 192/1000，已有第 3、100 步完整断点标志。0.6B 五档权重已齐，预计在第 200 步保存后自动切到 300、400、450 步配对诊断，再自动恢复 1.7B。下次先核查是否真的完成了切换、恢复和后续更新。尚未观察到实际恢复成功。
3. **Pro 6000 四组原始权重训练已全部完成 450 步。** 截断率排序在后期变化很大。末 20 步 B 最低，D 已反弹，C 训练奖励最高。不能提前认定 D 最优。后续训练和诊断均在创智 PPU，Pro 保留原始现场。
4. **论文收敛优先。** 不启动 7B，不恢复 0.6B Moving Mean64，不开优化器步数与 batch 消融，不接管另一位 agent 负责的 QAD。不因卡空闲自行扩题。正式下游等主训练和诊断收齐后统一安排。

## 接手时的只读检查

参见[创智工作区](inspire_ppu_workspace.md)和[终端说明](inspire_terminal.md)。本机 tmux 只连终端，先看窗格是否空闲，不复用旧窗格号作假设。长任务使用目标服务器内的 tmux。断开本机中转不影响 post2 训练。以下在 post2 内执行，输出只取末尾几行。

```bash
w=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$w/fp4-post"
g=$PWD/outputs/grpo
b=$g/ppu-32way-direct-and-grpo-2026-12-13
r=$b/q17-nothink-fixed-post2-1215
d=$g/q06-pro-import-1215
date; hostname; tmux ls
tail -10 "$r/queue.log"
tail -8 "$d/control/paired.log"
tail -3 "$d/control/pull.log"
find "$r" -name resume-ready.json | sort -V
ls -l "$r"/{pause.path,diagnostics.done} 2>/dev/null
for f in "$r"/batch-16/{train,resume-*}.log; do
    if test -f "$f"; then echo "$f"; tail -c 280 "$f"; echo; fi
done
wc -l "$d"/paired/*.jsonl
```

每档应有 8 份正式 jsonl，每份 1024 行，partial 不算完成。旧 q06-pair 等待进程已正常退出，后续由 q17-nothink 内部调用。q06-pull 已于 06:51:38 写 DONE，退出正常。若 1.7B 暂停，先看 paired.log 的启动及完成码，再看 queue.log、resume 日志和新步数。pause.path 会保留，单凭它不能判定训练停了。若评测失败，队列优先恢复训练，1000 步后再试。先核实旧队列和占卡情况，确需手动恢复时按[恢复说明](ppu_qwen17_fixed_2026-12-15.md)操作。

## post2 的 1.7B 任务

- 非 Base Qwen3-1.7B，明确关闭 thinking，原始 BF16 校准，W-SVD rank 64，固定全通道均值和固定中心化残差张量级 amax，块尺度动态，PPU FP4 QDQ、G4 反向。每步 64 题、G8、512 条回答，1024 新 token，八卡每卡 microbatch 16 累积 4，ZeRO-2，恒定学习率 1e-6，seed 和 data seed 均为 42。目标 1000 次更新。不是从 QAD 权重开始。
- 12 月 15 日 23:21:41 完成 0.6B 的 100 步诊断。1.7B 用 100818 题训练集抽取 256 题，每题一条 BF16 生成，260274 个有效 token，112 组统计。23:26:34 进入正式训练。前三步计入总步数。12 月 16 日 07:46 最近一步约 164 秒。训练源快照 cc438da，初版 0e45eb3 只到等待阶段，已修正 tmux 窗格寻址。实际启动参数见 r/start.sh、r/batch-16/command.sh。
- 每 100 步加第 3 步留完整断点。恢复依赖整个 r、相邻 train-data、初始模型、r/code、kall.pt 和 inputs.sha256。每档检查模型、ZeRO 模型状态、8 个优化器分片、8 份 RNG、调度器、Trainer 状态、latest，另存校准、抽样索引和命令。检查器写 resume-ready.json。核验恢复后的 global_step、学习率、梯度、奖励和截断率，不把文件齐全等同于数值连续。
- 选非思考的依据来自[历史 512 题复验](results/ppu_qad_512_2026-12-15.md)。在原上限 2048 的 2048 条回答中，BF16 有 1078 条超过 1024，Direct step 0 有 1233 条，step 20 有 1216 条，QAD step 20 有 1130 条。关闭思考仍有长度压力。这些是已有轨迹长度统计，不能当作新配方在 1024 下的实测准确率。1.7B 单组可支持跨规模可行性，不能替代同模型消融。

## Pro 四组终点与论文解释

[原始四组记录和脚本](qwen06_fixed_full_factorial_2026-12-15.md)。Pro 仓库 /home/zhangjunyi/pro/fp4-post，outputs 指向 /cfs/users/zhangjunyi/fp4-post-outputs。实验为 outputs/grpo/qwen06-fixed-full-factorial-2026-12-15。四组从原始 Qwen3-0.6B 非 Base 独立初始化，快照 ad68e2f。每组两卡，Native NVFP4 前反向，每卡 microbatch 16，累积 8，每步 32 题、G8、256 条，1024 新 token，恒定学习率 1e-6，seed 42。记录位置为各组 batch-16-rollout-128/train.log 和 train/ 下的 checkpoint、activation_stats、same-weight-logprobs。07:45 四组均有 450 条更新记录、训练完成信息和 3、100、200、300、400、450 存档。

| 组 | 配方 | GPU | 81–100 截断 | 181–200 | 281–300 | 381–400 | 431–450 | 末 20 步 reward | 末 20 步 grad norm |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Direct，无均值 | 0、5 | 88.77% | 36.33% | 36.80% | 71.72% | 82.50% | 27.79% | 0.289 |
| B | Direct，全通道均值 | 1、2 | 71.52% | 38.12% | 32.32% | 27.62% | 18.48% | 29.43% | 0.421 |
| C | W-SVD，无均值 | 3、4 | 53.93% | 49.67% | 42.13% | 64.04% | 60.90% | 30.90% | 0.549 |
| D | W-SVD，全通道均值 | 6、7 | 41.78% | 26.09% | 24.98% | 30.80% | 41.33% | 30.49% | 0.565 |

按 train.log 同步数连续 20 条的 completions/clipped_ratio、reward、grad_norm 算术平均。不能误用 PPO clip_ratio 或激活裁剪计数。D 的最低 20 步均值为 18.24%（截至 267 步），末段确有反弹。单看 0.6 左右的梯度没有统一的爆炸阈值。第 239–258 步 A/B/C/D 的 reward 为 28.95/28.81/28.26/28.79%，同期截断率 25.33/44.14/54.92/19.06%。不能将中途一个窗口外推到终点。

比较 B−A、D−C、C−A、D−B 及交互项 (D−C)−(B−A)。只有单种子。无均值组固定原激活峰值，均值组固定中心化残差峰值，因此包含相应尺度变化。位置对齐指 attention mask 累计减一，忽略 padding，确保训练重算和生成时有效 token 的相对位置一致。不同平台的历史运行需核对其位置处理。PPU QDQ 的反量化矩阵乘和 Pro 原生算子、均值补偿实现分列。

## 同权重生成诊断

Pro → post2 自动拉取的五档权重、配置、日志、激活抽查步、题单和校准均在 d，按 control/*.sha256 标记。450 于 06:51:27 收齐。此包用于评测，未复制 Pro 全部优化器状态。首次诊断快照 d8f98ca，见[脚本](../scripts/grpo/fixed_svd/ppu_paired.py)。每档 128 道固定持出题，每题 8 条，四组各用同权重 BF16 与 QDQ 两路生成。默认模板，未显式关闭 thinking，温度 1、top_p 1、top_k 0，上限 1024。每行下列数字均以 1024 条为分母。

| 步 | 组 | BF16 得分 / 未遇 EOS | QDQ 得分 / 未遇 EOS | QDQ 重复 | 其中重复前后都得分且同题非全对 |
|---|---|---:|---:|---:|---:|
| 100 | A | 271 / 880 | 286 / 743 | 34 | 11 |
| 100 | B | 343 / 771 | 318 / 603 | 106 | 32 |
| 100 | C | 341 / 690 | 334 / 525 | 103 | 13 |
| 100 | D | 363 / 696 | 357 / 402 | 154 | 39 |
| 200 | A | 422 / 397 | 382 / 338 | 129 | 22 |
| 200 | B | 427 / 480 | 371 / 457 | 268 | 47 |
| 200 | C | 415 / 585 | 396 / 429 | 102 | 24 |
| 200 | D | 405 / 607 | 388 / 488 | 255 | 52 |

- 按 paired/*.jsonl 汇总 reward、非 terminated、loop_start 非空，以及 prefix_reward 和 reward 均为 1 且 group_hits 小于 8 的计数。连续四个相同的 16–64 token 块才算命中。上表 BF16 八行都未命中，不能排除其他重复。BF16 也有较多未遇 EOS，故截断不能直接代替重复率。
- 二元正确性奖励没有显式重复惩罚。先答对再重复可能仍被判对；若组内也有失分答案，按普通 GRPO 组内中心化可获得正优势。全错或全对的零方差组通常无相对奖励信号。持出轨迹没有参与训练，最后一列只能说明风险存在，不能证明真实训练因果。需同时检查长度压力、停止行为、判分、低精度解码及权重变化。
- 先完成 300/400/450，再比较配对差和样例。正式下游使用一致题单、模板、解码设置和判分，主口径 1024。不要直接把 PPU 模拟结果写作原生 FP4 成绩。

## 方法选择、历史证据和不再安排的实验

- 论文三条主线为初始策略校准与同题重采样、固定全通道均值与 W-SVD 的 FP4 GRPO、系统与算子融合。按现有计划 2027-01-15 前冻结主实验和图表。后续优先补证据、做图和写正文。QAD 由另一位 agent 维护，历史 2048 token 复验保留原口径。
- 固定均值的理由是简单、可复现，免去 K、EMA、更新窗口等额外设计。没有证明理论上永远优于上一批均值。参考分布均值为 μ 时，使用中心 c 相对最优常数中心多出的残差能量为 ‖μ−c‖²。它解释中心化效果，不直接预测 FP4 误差、策略正确率或 RL 稳定性。W-SVD 以 rank 64 高精度分支保留部分权重结构，U 和奇异值高精度，V 和残差低精度。64 为秩。NeMo 共享校准统计与全程固定是两个命题，不以外部共享 amax 的说法推导本实验固定 mean。见[理论边界](nvfp4_mean_theory_2026-12-14.md)和[相关工作](thesis_evidence_2026-12-14.md)。
- 0.6B 的 Pro 校准为独立 BF16 初始权重、256 条、286340 个有效 token，训练中固定张量峰值与均值，块内尺度动态。漂移另用未受 W-SVD 或均值训练干预的[BF16 轨迹](bf16_mean_2026-12-15.md)做固定 token 回放，A/B 各 256 题、286312/286133 个有效 token。跨题固定保留率在 400、500、1000、1575 步为 99.21%、99.09%、98.39%、96.85%，1575 重估 99.90%，注意力输出投影固定保留 89.77%。仅测了均值与能量，未完成全程 amax 溢出和实际 QDQ 误差对照。[旧量化轨迹](qwen06_calibration_drift_2026-12-15.md)的演化动力学已被干预，不能替代独立 BF16 证据。
- [旧 1024 下游](qwen06_downstream1024_2026-12-15.md) 46/46 完成，MATH-500 与 AMC 134 贪心单次。Step 0、已受 W-SVD 训练的 200 步和旧 450 续训分开看。K=0/16/32/64/全通道各有优劣，选择全通道不代表处处最优。[旧 200→450 续训](results/pro6000-qwen06-resume-2026-12-15/README.md)仅 amax 和 mean64 有 450 权重，moving 最后存档 480。不能将旧结果填入本次四组。
- 旧创智 0.6B W-SVD + Moving Mean64 八卡每步 576 条，保留到 700，任务已退出，不恢复。b/moving_mean_64_w_svd-high-batch-72/batch-72/train/checkpoint-700/trainer_state.json 中 76–100 步平均截断 82.27%，101–125 步 93.35%，251–275 步 99.91%。501–600 和 601–700 平均梯度为 2.814、23.972。截断反弹早于梯度异常。优化器更新次数与累计样本量是待验证解释，平台、量化配方和批量有混杂，不再单开训练消融。
- 创智另一套 0.6B 四条长跑每步 512 条，目标 1575。07:47 共享盘中 post2 BF16 已完成，退出码 0，耗时 215300 秒；post3 Direct 779，post1 Hadamard 397，test 固定全通道 W-SVD 408。见[配方](ppu_qwen06_fixed_all_svd_2026-12-15.md)。若按 1000 步比较，只用真实可比的共同窗口，另列完整曲线、总 token、卡时和异常分支。不能把所有训练都写成只训了 1000 步。
- [Math-1.5B BF16 曲线](results/math15-bf16-20261215/README.md)完整 1529 步，未找到权重，画曲线无需重训。[Math-7B 历史 Full](results/math_full_110_2026-12-14.md)有多次重试。事件 1783564600 的 951–1000 和 1001–1099 步 reward 分别 47.22%、47.26%，另两个恢复事件同期为 36.36%、33.82%。不能把分段拼接当作已证实的连续训练，不能归因为 1000 步必崩。
- 110 的 ~/czdata/qwen2_5_7b.tgz 已于 12 月 15 日 23:14:34 完整读完，检索结果在 ~/czdata/ppu-archive/q06-bf16-1215/{math7-index.txt,archive.done}。找到 full-merged 三片和 qat_fp4/checkpoint-1400，未匹配到 checkpoint-1000。evalscope 的两份 checkpoint-1000-merged 名称对应评测记录。已查位置尚无可验证的 7B Full step 1000 续训断点，不代表任何位置都没有。7B 不训练。

## 归档、网络与恢复边界

长期存储优先 110，其次创智共享盘，最后 Pro。Git 存代码、文档和精简统计。权重、原始日志和大数据不提交。以下三条传输必须区分。

| 方向 | 现状 |
|---|---|
| Pro → 110 历史归档 | [首批核心 43.43 GB](results/pro6000-storage-20261215/handover-110.md)，110 的 ~/czdata/pro6000-archive/2026-12-15/control/ 已有 COMPLETE。排除可重下的原始 DeepMath 和当时在跑的四组。不能认定今天新四组也已进 110。 |
| Pro → 创智 | 已完成，最终限速 3 MiB/s，见 d/control/pull.log 和清单。Pro 的 450 原始训练目录暂不删除。 |
| 创智 BF16 → Mac → 110 | **用户叫停，禁止自动恢复。** 截至 07:45，Mac 有 395 片，110 的 parts 约 396 MiB，完整验收 0/16。仅分片完成不等于权重可用。 |

BF16 原件在 b/bf16-high-batch/batch-64/train，100 至 1500 每百步及 1575 共 16 档。模型每档约 1.50 GB，另有配置与训练信息，整批模型约 24 GB。中转方案不含完整 ZeRO 状态，保留源目录。110 虽是 Inspire Desktop 接入机，两个方向直连 SSH 测试超时。官方目录传输曾报 Jupyter 500，单文件和终端直传中断；110 的 incoming.tmp 是废弃的早期片段。曾发现直传发送端在接收关闭后仍存活，已核对来源后结束旧进程。后经用户明确授权改为本机转发，最新暂停指令优先。历史首片 SHA-256 在 Mac 和 110 一致，未核验完整终点。初期四路合计约 120 KiB/s 的估计未能持续，夜间中断，勿沿用凌晨 ETA。

**仅当用户重新授权且离开热点后**，先检查 Mac 私有临时目录 /private/tmp/q1215/relay 是否仍在，特别是 cli.cjs、terminal.cjs、serve.py、chunks、upload.sh、sha-all.txt、node_modules 链接。110 目录 ~/czdata/ppu-archive/q06-bf16-1215 包含 parts、merge.py、sha-all.txt 和 handover.txt。每片 1 MiB，四路按序号模 4 分配，优先 1575、1000，其余降序。每档 1434 个模型片和一份 meta。每路源端上限 320 KiB/s，rsync 上限 1400 KiB/s。先看 lane0.log 至 lane3.log 和 upload.log 中断原因。当前流程只按本机已有文件跳过分片，若本机临时文件丢失，应先对照 110 清单，避免重复下载。检查是否有同名会话，避免重复。重新授权后的入口如下，需在 Mac 的交互终端中使用。

```bash
cd /private/tmp/q1215/relay
# 只在明确恢复后，且确认没有同名任务时执行
for i in 0 1 2 3; do
    tmux new-session -d -s "bfrelay$i" -c "$PWD" "LANE=$i node cli.cjs --instance post2 --workspace 创智自主智算-PPU"
    tmux pipe-pane -t "bfrelay$i" "cat >> $PWD/lane$i.log"
done
tmux new-session -d -s bfrelay-up -c "$PWD" 'bash upload.sh >>upload.log 2>&1'
```

若停用，须同时停止四路下载和上传会话并确认没有自动重试。不要关闭 post2 的训练 tmux。只有 110 的 checkpoint-N/verified 存在且模型 SHA-256 与原件一致才算完成。不要删除已存在的分片、源模型或其他 agent 文件。临时目录不保证跨重启保留。切换对话无需重新登录或恢复任何下载。

## 版本与协作

本地 /Users/simmir/new_pro/fp4-post，Pro 与创智共享盘使用同一分支 codex/fp4-thesis-diagnostics。交接前最近同步提交 5317c03。先查分支与工作树，只做 fast-forward，独有改动先单独保存和审查。[布局、bundle 和复现分支](repository_layout.md)。活跃实验按运行目录下的源码快照复现，主分支更新不改变正在运行的脚本。不要原地改写后台 Bash 正在读取的文件。
