# D450 自由生成、选码消融与 TE 数值复核

2026-12-17，上海时间。延续[前向对齐计划](q06_forward_1217.md)。所有实验只读 checkpoint，模型为 Qwen3-0.6B，固定全通道均值和中心化 amax，D 有 rank 64 W-SVD，B 无低秩分支。旧训练的模板与本轮非思考双 EOS 回放不同。

## 五组自由生成

快照 111d083 的 Pro 6000、kvcache5 两端 q06-free-1217/queue.log 分别于 11:56:18、12:07:31 退出 0，原始目录与命令见[队列](q06_forward_1217.md#d450-长回答队列)。5 × 128 题 × 8 次采样，验证题号、组内顺序、首个 EOS、长度和组内奖励。[完整对照](results/q06_free_1217.csv) 的区间按题配对、有放回抽取 128 题、重复一万次。每个区间只描述本题单与本次采样的统计不确定性，没有校正多重比较。

PPU 组合版相对原版，触顶减少 5.86 个百分点，95% 区间为 [−8.79, −3.03]。重复减少 4.49 个百分点 [−6.54, −2.54]。判对且正常结束且未检出重复的比例增加 4.39 个百分点 [1.66, 7.23]。单看判对率增加 2.34 个百分点 [−0.29, 4.88]。Pro 同方向的四项变化为 −5.27、−4.10、+4.49、+2.64 个百分点，判对率区间也包含零。Pro Native 触顶率为 3.13%，与 PPU 组合版的差距区间覆盖零，不能由此证明等效。

## 仅换选码分母

快照 976c125。code_only.py 保留旧 QDQ 的 BF16、1e-9、原分块、FP8 尺度、反量化、均值加回位置、矩阵乘和低秩支路。只把选码的分母换成 FP8 舍入后还原的尺度，对下溢为零的尺度作保护，超范围按 E2M1 上限饱和。对照组 rounded 同时更换精度和补偿方式。两端 r 为 outputs/grpo/q06-code-1217，沿用 q06-free-1217 的源数据和链接，git archive 导出 src、scripts/grpo/fixed_svd，commit 文件保存来源。

Pro 12:08:03 执行 `bash scripts/grpo/fixed_svd/code_only.sh "$r" pro`。kvcache5 服务器 tmux 先由 gate.sh 等前两组退出、检查条数和归档，于 12:07:39 执行 `bash "$r/scripts/grpo/fixed_svd/code_only.sh" "$r" ppu "$w"`。均为远端 tmux q06-code-1217，2、3、4、7 号空闲卡各两批，维持每批 16 题、每题 8 条、原题序和 42 加题目偏移的种子。对照改为四进程拆批，采样不保证逐 token 复现。日志 queue.log、code-*.log，原始结果 shards/、paired/450-D-code.jsonl、boxes.csv。

Pro 12:11:26 和 PPU 12:13:41 退出 0。各臂 1024 条，以下都是条数。正常判对列要求遇到两种 EOS 之一、判对且无连续四个相同的 16–64 token 块。完整 boxed 只核对括号闭合。

| 平台 | 前向 | 触顶 | 重复 | 完整 boxed | 判对 | 正常判对 |
|---|---|---:|---:|---:|---:|---:|
| Pro | Native | 32 | 8 | 1014 | 388 | 384 |
| Pro | 原 QDQ | 76 | 46 | 1015 | 375 | 349 |
| Pro | 仅选码 | 60 | 35 | 1015 | 386 | 374 |
| Pro | 组合版 | 22 | 4 | 1013 | 402 | 395 |
| PPU | 原 QDQ | 95 | 62 | 1012 | 380 | 352 |
| PPU | 仅选码 | 43 | 26 | 1013 | 387 | 375 |
| PPU | 组合版 | 35 | 16 | 1016 | 404 | 397 |

把两端各自 q06-code-1217 的 paired/450-D-code.jsonl 与 q06-free-1217 的 manifest.json 和 paired 放进同一分析目录，运行 `python3 scripts/grpo/fixed_svd/compare_free.py "$pro" "$ppu"`，[七组统计](results/q06_code_1217.csv)。boxed 来自两端 `answer_structure.py "$r" "$base"`。PPU 仅改选码相对原版，触顶差为 −5.08 个百分点 [−7.81, −2.34]，重复差为 −3.52 个百分点 [−5.57, −1.56]。PPU 组合版相对仅选码的触顶差为 −0.78 个百分点 [−2.25, 0.78]，Pro 为 −3.71 个百分点 [−6.15, −1.56]。两平台仅改选码的判对率变化区间都含零。

## 追踪选码和舍入

Pro 同机的固定前缀来自 q06-logits-1217，每组前 16 题，复用 seq、mask 和 valid。诊断均从各自 r 的快照执行 `PROBE="$probe" bash scripts/grpo/fixed_svd/forward_probe.sh "$r" "$gpu" "$arm" "$step"`。原始日志、CSV 均在对应 r，以下时间为上海时间。

1. 12:08:03–12:08:57，q06-code-1217，976c125。tmux q06-factors-1217 卡 1，factor_prefix 依次 D450、D1000、B1000，[固定前缀逐项开关](results/q06_factors_1217.csv)。X、W、V 表示只在对应操作数更换选码分母，W 是残差权重，V 是低秩下投影。全开与直接替换 QDQ 的 logits 一致。D450 的 KL 依次为原始 0.1165、仅 X 0.1105、仅 W 0.1026、仅 V 0.1079、全开 0.0835、组合版 0.0647。D1000 同序为 0.1269、0.1183、0.1182、0.1090、0.1120、0.0759。单项收益随 checkpoint 变化，各项也并不相加。
2. 同目录 tmux q06-te-1217 卡 6，te_residual D1000。[同输入误差](results/q06_residual_1217.csv)按所有元素合并平方和开根，与前一轮逐投影中位数不同。TE 操作数和 mean 补偿固定，主乘积先转 BF16 再乘全局尺度，最后再转 BF16。prefill 相对误差从 0.338% 降到 0.00135%，897318912 个输出只差 562 个，单步 decode 的 5505024 个全相同。该统计包含填充位置。给定 TE 尺度字节，所测除法和倒数乘法的非零选码差异全部落在中点附近 2e-6 内。
3. 12:10:36–12:11:34，q06-depth-1217，92fb672。tmux q06-scale-1217 卡 6，scale_sweep D1000，比较 TE 内部行尺度字节、FP4 幅度位。[尺度和选码](results/q06_sweep_1217.csv)中 rn_mul 的尺度零不符，给定实际尺度 rn_recip_rn 的幅度码零不符。覆盖预填充 X 747765760、单步 X 4587520、W 440401920、V 18350080 个元素，不计定标行和补齐行。没有检查负零符号位，不能外推所有输入。
4. 同目录 tmux q06-depth-1217 和 q06-depth-rest，卡 1，depth_probe D450、D1000、B1000。[替换不同层的主乘法](results/q06_depth_1217.csv)保留真实 TE 的编码和补偿。D450、B1000 的全部 28 层改为 BF16 主乘法后，重复前向的有效位置隐藏态和 log-softmax 一致。D1000 有一条样本的隐藏状态变化，首层保留 Native 后消失。小误差有可能在后续量化中放大，本例不能确定具体由哪一步累加引起。
5. 12:13–12:16，q06-match-1217 的 b66cb8f 先测四种补偿，q06-order-1217 的 cede4cf 增加两种并重测。Pro 卡 1 的 matched_prefix 依次 D450、D1000、B1000，kvcache5 卡 6 的 `bash "$r/scripts/grpo/fixed_svd/match_ppu.sh" "$w" "$r"` 跑 D450，使用 q06-cross-1217/D450.pt。各端 tmux 同目录名。原始 *-match.csv、*.log、PPU 的各模式 JSON。[Pro 完整对照](results/q06_order_1217.csv)和[PPU 对 Pro Native 的固定前缀](results/q06_ppu_order_1217.csv)。后者用 compare_order.py 依次传入 Pro 和 PPU 的 q06-cross-1217、PPU 的 q06-order-1217。最后的 Pro 任务 12:16:15、PPU 任务 12:16:22 均以 0 退出。

## 当前最接近 TE 的计算顺序

参见 scripts/grpo/fixed_svd/matched_prefix.py 的 Matched 和 sa。下列式子表述实测匹配的实现，未断言 TE 内部使用相同指令。乘除顺序有意义。A 为当前张量绝对峰值，X 已通过校准峰值截幅和定标行固定 A，p 为每 16 元素绝对峰值。

- 以 FP32 张量除法计算 gain = 2688 / A，s = E4M3(p × (gain × FP32(1/6)))。
- 按 abs(x) × reciprocal(s × reciprocal(gain)) 在 E2M1 中点就近取偶，得到符号码 c。零尺度作安全处理。
- 主乘法用 BF16(c × s)，先将矩阵乘结果舍入到 BF16，再乘两侧的 (A / 2688) 之积并舍入到 BF16。
- 权重补偿用 FP32 的 c × ((s × A) / 2688) 与均值相乘，最后与主项相加并舍入。若写成 (c × s) × (A / 2688)，D450 有 193688 个补偿值不同，尽管数学上等价。

三组 sa 的反量化权重和均值补偿全部逐元素匹配。Pro 同机 D450 的 1013 个、B1000 的 1024 个有效位置 logits 均相同。D1000 的 1024 个位置有 64 个 logits 向量变化，1 个首选词改变，KL 为 0.00289。PPU 的 D450 所选词平均绝对 log-prob 差由 0.16190 降至 0.10789，首选词一致率从 90.42% 到 92.69%。组合版为 0.11671 和 92.89%。PPU 上 ci 的两项指标优于 sa，但 ci 的 Pro 补偿没有匹配 TE，不能把本批最优指标当成实现正确的证据。

## D450 跨设备的首层差异

快照 a80c01f，双方目录 outputs/grpo/q06-first-1217，tmux q06-first-layer。Pro 卡 1 的 `PROBE=first_layer bash scripts/grpo/fixed_svd/forward_probe.sh "$r" 1 D 450` 12:18:31 退出 0，kvcache5 卡 6 的 `bash "$r/scripts/grpo/fixed_svd/first_ppu.sh" "$w" "$r"` 12:19:21 退出 0。沿用上一组 D450.pt，同用 sa。日志 d450.log、queue.log。运行 `python3 scripts/grpo/fixed_svd/compare_first.py "$pro/first.csv" "$ppu/first.csv"`，逐个核对 192 个张量的元素数、类型和原始字节 SHA-256。[核对结果](results/q06_first_1217.csv)。grid 为两台设备独立构建的相同 BF16 网格输入。完全一致是逐位结论，不一致只指至少一个字节有差异，不能说明误差大小。

输入 token、mask、位置和 embedding 相同，但第一层输入 RMSNorm 后已经存在差异。Q/K/V 的中心化输入不同，量化后的 X 却相同。Q/K/V 六个分支的主乘积都能匹配，加入补偿后都出现差异。首层 14 个分支的 W/V 主权重、未乘全局尺度的值、全局尺度和反量化权重全都一致，设备计算的 FP32 均值补偿全都存在差异，双方各自用单线程 CPU 重算的补偿又都一致。额外的 BF16 网格输入下 14 个主乘法有 9 个不逐位匹配。设备端的浮点归约和乘法还需要与编码误差分开讨论。

## PPU 直接替换 Pro 的均值补偿

快照 de43ada，两端 outputs/grpo/q06-offset-1217，服务器 tmux q06-offset-1217，输入仍为 D450.pt。Pro 卡 1 于 12:21:04–12:21:14 执行 `PROBE=offset_replay bash scripts/grpo/fixed_svd/forward_probe.sh "$r" 1 D 450`，见 d450.log。offsets.pt 保存 392 组原生校准补偿向量、均值和 sa 反量化权重的摘要以及原生预测参照，SHA-256 为 fc13325ef0fea589e5a3008a7766d6494b9aa82aa689788e21403f66277e69b4。kvcache5 卡 6 校验文件后执行 `bash "$r/scripts/grpo/fixed_svd/offset_ppu.sh" "$w" "$r"`，日志 queue.log。只替换补偿，主乘积仍由 PPU 上的 sa 计算。W、V、first、all 分别为仅残差权重、仅低秩投影、仅第一个 Transformer 层和全部补偿。最后恢复原始补偿并检查复现。

12:22:30 kvcache5 退出 0，见 offset-diffs.csv 和[替换结果](results/q06_offset_1217.csv)。全部 392 组 sa 反量化权重的跨设备摘要相同，mean 也相同。补偿向量有 294055/356608 个数不逐位相同，但合并相对 L2 仅 1.46e-7。全部补偿换成 Pro 的值后，1013 个有效位置有 73 个首选词变化，45 个转为与 Native 一致，27 个转为不一致，1 个换成另一不一致词。首选词一致率 92.69% → 94.47%，平均绝对 log-prob 差 0.10789 → 0.09646。仅换 W 为 0.10128，仅换 V 为 0.10165，仅换首层为 0.10925。恢复原补偿后两项逐位置预测完全复现。

这项干预在该固定前缀上支持补偿归约误差会沿后续计算放大，仍有 56 个位置首选词不一致。没有对每种浮点内核做归因。最终 sa 只做了短前缀复核，七组长回答中的组合版为先前的 rounded 配方，不能把其结果记给 sa。后续优先在相同 PPU 状态下核对采样与训练重算的 log-prob 和梯度，再做固定反向、优化器、数据与学习率的分叉。保留当前训练快照，不将前向回放用作长期训练稳定性结论。
