# Qwen3-0.6B 全通道固定均值和 W-SVD 的四组独立 GRPO 训练

2026-12-15 12:48:18 上海时间在 Pro 6000 启动。四组均从原始 Qwen3-0.6B 非 Base 权重独立初始化，不加载之前的 GRPO checkpoint。比较各自的学习轨迹。只有一个训练种子，不能估计跨种子的方差。

| 组 | GPU | 权重前向 | 激活均值 | 张量级 amax |
|---|---|---|---|---|
| A | 0、5 | Direct | 无 | 原激活峰值 |
| B | 1、2 | Direct | 全通道 | 中心化残差峰值 |
| C | 3、4 | W-SVD | 无 | 原激活峰值 |
| D | 6、7 | W-SVD | 全通道 | 中心化残差峰值 |

原生 NVFP4 前反向，rank 64 的 W-SVD 保留 BF16 的 U 和奇异值，V 与权重残差使用 NVFP4。原启动脚本 moving_mean_64_w_svd 仅用于开启分解，安装器在训练前将移动宽度设为零。四组共用相对位置和独立于评测题的初始 BF16 校准。校准来自 DeepMath 分片 1 的 256 条记录，286,340 个有效 token，见[生成和校准入口](../tools/qwen06_step0_panel.py)。k0.pt 与 kall.pt 来自[宽度回放](qwen06_svd200_width_2026-12-14.md)。前者零均值，后者覆盖全通道，两者分别锁定原激活及中心化残差的张量级峰值。块内尺度动态。均值组与无均值组的差异也包含相应的峰值变化。

## 训练与验证

训练数据 outputs/grpo/native-fixed-mean16-2026-12-06/initial/train。ZeRO-2，AdamW，常数学习率 1e-6，seed 42，CUDA Graph，G8，最多 1024 个新 token。每卡每轮生成 128 条，每卡 microbatch 16，累积 8 次，两卡每次更新 256 条，对应 32 题。四组配置相同。0 和 5 号卡启动前已有进程，分别约有 94 和 84 GiB 可用。前三次更新计入 450，检查实际样本数、组大小、梯度、loss、reward 和激活统计，第三步加存完整 checkpoint，验证通过后原进程继续。每 10 步保存，整百步及 450 用于后续分析。

## 产物与口径

根目录 outputs/grpo/qwen06-fixed-full-factorial-2026-12-15，位于 Pro 6000。commit 和 inputs.sha256 为训练版本和文件校验值。A.log 至 D.log 为启动记录。各组 batch-16-rollout-128/train.log 为训练日志。对应 train/ 有训练参数、checkpoint、same-weight-logprobs-rank*.jsonl 及 activation_stats/。

- steps.jsonl 每次更新一条，step 为完成更新的序号，weight_step 为采集时的权重步数。第 1 条对应原始权重，最后一条对应 449。记录题单哈希、题数、有效 token 数、均值相对初始值的变化、相对上批的变化、中心化能量保留比例、截幅数、累计耗时和 ETA。memory_mib 的每行依次为各 rank 自启动以来的最大分配、最大预留和步末设备空闲量，后者不是最小空闲量。
- 每步两个 rank 文件按题目 token 哈希保存组内激活和、条数、有效 token 数和逐序列均值平方的汇总。rank 0 另存 112 组全局逐通道均值、上下界、各组能量和截幅数。统计覆盖当前策略采样后在训练前向中实际看到的输入和回答，排除 padding、rollout、无梯度轨迹重算和反向检查点重算。只读，不回写量化器。训练期间固定的原始均值与中心化峰值保存在 kall.pt。
- 对每个批次均值 m，报告 1 − ‖m − μ₀‖²/‖m‖²。该值相对当前批次最优中心化，使用拼接的 112 组向量。批间差异包含题目、生成轨迹和权重变化，不能单独归因为权重漂移。需在各保存步用固定 token 面板复核。[历史离线诊断](qwen06_calibration_drift_2026-12-15.md)仅供方法参考。
- 在同权重抽查步 0、1、2、49、99、149、199、249、299、349、399、449 保存每卡前两个样本的轨迹。按题哈希比较四组的训练题单，校验两卡激活和、优化器步数和 Trainer token 数。四组独立运行，前台关闭不会中断训练。

## 复现与检查

以下在 Pro 6000 仓库根目录执行。新运行需改用独立目录与会话名。启动器复制 [双分支续训](pro6000_qwen06_fixed_svd_200_450_2026-12-14.md)使用的 code 快照及 guard，覆盖固定统计安装器和观察器，并从 qwen06-direct200-width-2026-12-14 复制校准档案。无需切换服务器工作树。

```bash
set -euo pipefail
d=outputs/grpo/qwen06-fixed-full-factorial-2026-12-15
p=scripts/grpo/fixed_svd
mkdir "$d"
git archive ad68e2f "$p/factorial" "$p/fixed_svd.py" | tar -xf - -C "$d"
git rev-parse ad68e2f > "$d/commit"
bash "$d/$p/factorial/run.sh" "$d" prepare
for a in A B C D; do
    tmux new-session -d -s q06-full-$a "bash $d/$p/factorial/run.sh $d $a >$d/$a.log 2>&1"
done
mkdir "$d/audit"
git show 0f37925:scripts/grpo/fixed_svd/factorial/audit.py > "$d/audit/audit.py"
git rev-parse 0f37925 > "$d/audit/commit"
# 等四组均写完 checkpoint-3
"$d/code/.conda-fp4/bin/python" "$d/audit/audit.py" "$d" --verify-pilot --csv "$d/audit/first3.csv"
```

后续可用 --end N --csv 路径 读取所有组都完成的前 N 步。fixed_error_sq 和 previous_error_sq 分别是当前批次均值与初始、上一批均值之差的平方范数。prompt_dispersion 按各题有效 token 数加权，计算题均值相对本批均值的平方距离。该统计包含同题多回答的相关性，不能把全部生成视为独立样本。累计存储按首步每组约 28 MiB 估算，四组合计约 49 GiB 激活统计，不含模型及优化器。

四组沿用实验存档守护策略。保留第 3 步、整百步和第 450 步。每个输出目录的最新十步存档连续两次检查完整且稳定后，才移除本目录已被替代的非整百十步临时存档。激活统计与轨迹独立保存，不随滚动存档清理。

```bash
for a in A B C D; do
    tmux new-session -d -s q06-guard-$a "$d/code/.conda-fp4/bin/python $d/checkpoint-guard.py $d/$a/batch-16-rollout-128/train --ranks 2 --final-step 450 >$d/$a/guard.log 2>&1"
done
```

## 前三步验证

12:54:30 四组均已通过前三步验证并继续运行。[逐步检查表](results/qwen06_fixed_full_first3_2026-12-15.csv)来自 audit/first3.csv。12 次更新各包含 32 题、256 条生成，同一步跨组题单哈希相同，双卡统计的有效 token 数与 Trainer 一致。运行快照 code/src/grpo/fixed_svd.py 在训练前向用 attention mask 累加减一并将 padding 位置填为 1，八个 rank 均打印实际对齐日志。每组 3 步各抽查 12,288 个有效 token，共 49,152 个，position_aligned_raw 与 rollout_behavior 的逐项差均为零。该结果限同权重抽样重算。

单卡 PyTorch 峰值预留最高 43,822 MiB。A 第 1 步和 B 第 1、3 步全零奖励，组内优势均为零，梯度范数为零。四组第 2 步均有非零梯度。前三步平均用时 A 99.4、B 103.0、C 106.6、D 111.5 秒。检查了四份 checkpoint-3 的全局步数、模型、ZeRO-2 双分片、调度器和 RNG 文件完整性，未中断训练进行恢复试验。

## 共同前 50 步

12 月 15 日 14:28 进度为 55、54、52、50 步。[逐步标量](results/qwen06_fixed_full_first50_2026-12-15.csv)取各组 train.log 前 50 条优化器更新，核实每步双 rank 的 activation_stats 文件存在。下表为第 41–50 步逐步等权均值。D 组在此窗口的训练奖励最高，截断率最低。持出和下游表现仍待终点评测。

| 组 | Reward | 截断率 | 平均生成长度 | 零方差组比例 |
|---|---:|---:|---:|---:|
| A | 0.02266 | 99.73% | 1023.1 | 90.94% |
| B | 0.04102 | 97.46% | 1017.9 | 84.69% |
| C | 0.10508 | 86.52% | 982.8 | 73.75% |
| D | 0.15977 | 72.85% | 929.9 | 67.50% |

## 创智配对生成诊断

2026-12-15 22:35 在 post2 的 tmux 会话 q06-pair 启动。根目录 d 为创智共享盘仓库的 `outputs/grpo/q06-pro-import-1215`。Pro 原始训练继续运行。q06-pull 传送原题单、训练与持出分片、校准文件、每组 100、200、300、400、450 步的模型、Trainer 状态与对应激活统计。各档收到后以 control 下的 sha256 清单标记，22:35 已有 100 和 200。仅作评测，未转存 Pro ZeRO 优化器。

从 d8f98ca 的 src 和 scripts/grpo/fixed_svd 导出到 d/diagnostic，启动命令为 `bash "$d/diagnostic/scripts/grpo/fixed_svd/run_ppu_paired.sh" "$w" "$d" >>"$d/control/paired.log" 2>&1`，w 为共享工作区。八张卡依次为 A、B、C、D 各两张，分别 BF16 和 PPU QDQ。W-SVD 保留分支，加载训练后的参数。各档顺序为 200、100、300、400、450。在 paired 下保存各臂进度、token、EOS、奖励、组内命中数和首次重复之前的判分。每组 128 道持出题、G8、1024 新 token，左填充，检查有效位置，温度 1，top_p 1，top_k 0。

连续四个相同的 16–64 token 块记作重复，可能漏掉短段或非精确重复。仅在完整回答和重复前缀都判对时计为重复前已获分。组内命中数可推算二元奖励下相对优势方向，持出样本没有实际参与训练。PPU QDQ 使用反量化后矩阵乘，不能直接等同于 Pro 原生 NVFP4。两种解码都异常时仍需考虑题目、模板和长度预算。

### 200 步配对结果

2026-12-15 22:58:48 post2 八路完成。每行 1024 条，以下均为条数。最后一列要求检测到重复，重复前缀与全文均获 1 分，并且该题 8 条中至少有一条得 0 分。只有在按相同规则用于 GRPO 时，才能据此推断组内正优势。重复与截断应分开看，部分 BF16 解码虽然有较多截断，仍未命中该重复规则。

| 组 | 推理 | 得分 | 未遇 EOS | 重复 | 重复前后得分且组内非全对 |
|---|---|---:|---:|---:|---:|
| A | BF16 | 422 | 397 | 0 | 0 |
| A | QDQ | 382 | 338 | 129 | 22 |
| B | BF16 | 427 | 480 | 0 | 0 |
| B | QDQ | 371 | 457 | 268 | 47 |
| C | BF16 | 415 | 585 | 0 | 0 |
| C | QDQ | 396 | 429 | 102 | 24 |
| D | BF16 | 405 | 607 | 0 | 0 |
| D | QDQ | 388 | 488 | 255 | 52 |

23:07 排程变更。第 100 步完成后，按 [1.7B 交接](ppu_qwen17_fixed_2026-12-15.md)切换。300/400/450 全部传齐后在完整百步断点集中评测。

### 12 月 16 日 08:30 补查 Pro 与 post2

Pro 同权重抽查文件每组双卡共 48 条，按行比较 train_raw、position_aligned_raw 与 rollout_behavior。A/B/C/D 的 43853、40665、45646、39313 个有效 token 上两种差均为零。抽查仅覆盖 12 个权重步的少量样本。第 351–450 步按 trainer_state.json 逐步均值，A/B/C/D 非零奖励方差题组比例为 34.81/32.66/31.78/35.47%。按 activation_stats/steps.jsonl 的 clipped 总和除以有效输入与回答 token 总数及 200704 个通道，激活截幅分别为 0.07848/0.05967/0.02054/0.05494 ppm。总体比率不能排除局部通道异常。

post2 的 paired.log 在 08:29:26 记录 finished 300 status=0 并启动 400。300 档八份文件各 1024 行。下表依据 paired/300-*.jsonl，末列为探索性统计，同时要求 reward=1、terminated 和 loop_start 为空，不改变原判分。

|组|BF16 得分|QDQ 得分|QDQ 未遇 EOS|QDQ 重复|QDQ 重复涉及题数|QDQ 得分且正常结束且未命中重复|
|---|---:|---:|---:|---:|---:|---:|
|A|463|381|503|360|107|255|
|B|458|410|494|344|108|263|
|C|412|399|286|22|20|332|
|D|437|402|241|30|23|353|

BF16 四组均未命中重复。QDQ D−B 以 prompt_id 和 generation 配对，每题汇总 8 条差值，按文件首次出现顺序对 128 题有放回抽样。Python random.seed(42)，依次对得分、重复、末列各做 10000 次 random.choices，差值总和排序取下标 250 和 9749，除以 1024。差及 95% 区间为 −0.78［−3.61，2.15］、−30.66［−35.16，−26.07］、+8.79［5.37，12.40］个百分点。仅量化题目抽样波动。第 200 步 C 与 D 的重复数为 102 和 255，第 300 步的排序不能直接推广至其他步数、原生训练和其他种子。

## 12 月 16 日 D 组从 450 续训到 1000 的独立目录

12:26:06（上海时间）Pro 6000 GPU 6、7，在服务器 tmux q06-D-1000 启动。原四组正式配对仍截止 450。D 额外 550 步用于看后期退化。原 381–400、431–450 两个窗口 reward 为 32.07%、30.49%，截断率为 30.80%、41.33%，梯度范数中位数为 0.584、0.550。

[续训入口](../scripts/grpo/fixed_svd/factorial/resume_bd.sh)（D 使用 8053366 中的 resume_d.sh）从原 ad68e2f 实验复制 code 和 kall.pt，保留原始 inputs.sha256 和新 resume.sha256。训练部分不改，观察器更新步数、ETA、启动断言，继续每 50 步抽查同权重 log-prob。沿用全通道固定均值、中心化残差峰值、相对位置、W-SVD 64、Native FP4 前反向、恒定 1e-6、两卡每步 256 条和每 10 步完整保存。独立新目录以符号链接引用旧 checkpoint-450。校验 trainer_state、latest、模型、ZeRO 两份优化器分片、两卡 RNG、scheduler 等，原现场不写入。通用诊断提示缺单文件 optimizer.pt 和 rng_state.pth，这里用分片和分 rank 文件。未验证与不间断训练逐位一致。

以下为启动记录，已有目录勿重复启动。原始启动日志位于 r/queue.log，训练日志位于 r/D/batch-16-rollout-128/train-resume-to-1000.log，断点及 activation_stats 在同级 train/ 中。

```bash
r=outputs/grpo/qwen06-D-resume450-1000-2026-12-16
mkdir "$r"
git show 8053366:scripts/grpo/fixed_svd/factorial/resume_d.sh > "$r/resume_d.sh"
git rev-parse 8053366 > "$r/resume.commit"
tmux new-session -d -s q06-D-1000 -c "$PWD" "bash $r/resume_d.sh $r >$r/queue.log 2>&1"
```

## 12 月 16 日 B 组配对续训

12:29:15 Pro 6000 GPU 1、2，在 tmux q06-B-1000 从 B 自己的 checkpoint-450 恢复。B 为 Direct 加全通道固定均值，关闭 W-SVD。与 D 共用同一校准档案和相对位置处理。B 的 381–400、431–450 两个窗口 reward 为 31.17%、29.43%，截断率为 27.62%、18.48%，梯度范数中位数为 0.408、0.419。两组均以 1000 为目标，900 为中间保存点。续训脚本统一为 84d641e 的 resume_bd.sh，D 已启动的快照未改动。B 的日志及断点相对位置与 D 一致，子目录名为 B。

```bash
r=outputs/grpo/qwen06-B-resume450-1000-2026-12-16
mkdir "$r"
git show 84d641e:scripts/grpo/fixed_svd/factorial/resume_bd.sh > "$r/resume_bd.sh"
git rev-parse 84d641e > "$r/resume.commit"
tmux new-session -d -s q06-B-1000 -c "$PWD" "bash $r/resume_bd.sh $r B >$r/queue.log 2>&1"
```

12:31:13 核验。两组两卡均记录从 450 恢复至目标 1000、196 投影、112 组 meanall、相同校准 SHA-256 cc5465523afbe95185dd4699e9f4603ca464b8bc21ffb1a2c965d5087284ba29 和相对位置标志。第 451 步题单哈希 8af9b32b11b75a55ecc8bc18599b9544e88a445c7334231e388c4d1915e058f1，32 题，256 条，提示词共 24016 token，两组一致。B 与 D 该步奖励分别 24.61%、28.52%，截断 15.63%、35.94%，梯度范数 0.375、0.480，用时 103.79、112.23 秒。D 第 452 步已写出，110.82 秒。续训初期单步数据仅用于核对。

## 续训滚动存档与数据量核验

12 月 16 日 13:51:35（上海时间），[Pro 6000 B、D 续训](qwen06_fixed_full_factorial_2026-12-15.md)的两个 guard.log 均确认 490，已清理 460、470、480，保留 450 链接和后续整百档。两组 Native FP4 固定均值恒定 1e-6，目标 1000。实际训练目录 7 个 Parquet 分片共 72,115 题，按每步 32 题计一轮 2,253 个完整更新。 13:50:42 从仓库根目录启动，d 为原四组目录。两次间隔 10 秒确认双卡恢复文件大小和修改时间稳定才清理。忽略符号链接，保留最新完整断点，1000 步确认后退出。两组训练参数记录指向上文 initial/train，按 PyArrow ParquetFile.metadata.num_rows 求和，分片为 10303 加六份 10302。1000 步处理 32000 个题位，约 44.37%。

```bash
d=outputs/grpo/qwen06-fixed-full-factorial-2026-12-15
for a in B D; do
    r=outputs/grpo/qwen06-$a-resume450-1000-2026-12-16; t=$r/$a/batch-16-rollout-128/train;
    cp -n "$d/checkpoint-guard.py" "$r/checkpoint-guard.py"
    echo "132765a67be95da98dfca4adb8d671a407067a13853fb8e5abb9af0c9612a69f  $r/checkpoint-guard.py" | sha256sum -c -
    tmux new-session -d -s q06-guard-$a-1000 -c "$PWD" "exec $(command -v python3) $r/checkpoint-guard.py $t --ranks 2 --final-step 1000 --interval 10 >>$r/guard.log 2>&1"
done
```
