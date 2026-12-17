# Qwen3-0.6B 前向对齐与验证计划

2026-12-17 上海时间。以 Pro 6000 的实际 TE 前向为数值参考。[旧回放](q06_cos_pair_1217.md)显示 B、D 训练达到 1000 步，但 D1000 在默认思考模板下严重异常。能跑完并不能证明生成质量稳定。PPU 上切换一次反向仍有梯度增长，梯度方向也有差别，暂不排除长期反向效应。

1. 统一新实验协议。关闭思考，生成端接受 im_end 151645 和 endoftext 151643，首个结束符计入有效长度。151643 同时用作 PAD，按生成段首个结束位置构造掩码，排除随后填充。验证两种结束、无结束、混合批次、位置和判分。保留旧快照与旧数据口径。
2. 同机隔离算子差异。以 Pro D1000 为首个样本，固定校准全通道 mean、中心化 amax、W-SVD rank 64，使用相同输入检查 X、残差 W、V 的尺度、FP4 码、反量化值。比较原 QDQ、逐项对齐、TE 解码后矩阵乘与实际 Native 输出。分别观察 prefill 和 decode，检查均值补偿和舍入次序。
3. 在相同权重、题目和 token 前缀下，从首层到 logits 比较误差、KL、top-1 和所选词 log-prob。先试 D1000，复验 D450、B1000。只有对齐版持续缩小误差才进入大批量验证。
4. 两端先复用一份输入与权重核验 PPU 实机，再按固定 128 题每题 8 条、长度上限 1024、温度 1、top-p 1、top-k 0 配对生成。分列两种结束、触顶、重复、完整 boxed、正确且正常结束、组内有效率和长度。按题重采样计算差值区间。单独报告各平台 rollout 与训练重算 log-prob 差。
5. 经上述验证后，从相同 PPU 状态分叉，固定数据、学习率、反向和优化器，只切换前向。先看 50–100 步的裁剪前梯度、方向、截断和 reward，再决定是否延长至 1000 步。若差距保留，交叉切换反向并复查位置、注意力与优化器。旧实验与新协议分表，不把短跑记为论文结果。

所有诊断只读已有 checkpoint，按新目录保存命令、版本、校准来源、日志和精简结果。不得占用训练卡。

## Pro 算子实测

12 月 17 日 11:33:39–11:33:52，Pro 6000 卡 6，tmux q06-fwd-1217，快照 ca11b04。目录 r 为 outputs/grpo/q06-forward-1217。用 git archive 导出 src、scripts/grpo/fixed_svd，记录 commit。B、D、data、manifest.json、kall.pt 只读链接自 outputs/grpo/q06-native-pair-1217，.conda-fp4 链接自其 code 目录。执行 `bash "$r/scripts/grpo/fixed_svd/forward_probe.sh" "$r" 6`。原始 probe.log、D1000.csv，精简表由 summarize_forward.py 读取后生成。[分项结果](results/q06_forward_1217.csv)。

Qwen3-0.6B D1000，面板前 16 题。强制同批生成 im_end、普通 token 后 endoftext、无结束三种情况，首段长度分别为 1、2、4，模板尾部核对通过。两版 TRL 的返回格式用 tests/test_qwen_protocol.py 验证，尚未做训练更新测试。新默认适用于仓库 grpo.py 的 Qwen3 Transformers 路径和 ppu_paired.py，旧快照与历史专用脚本保留原协议。

下表为相同 Native 输入下，196 个投影相对 L2 的中位数。prefill 包含左侧填充位置，decode 为单步。X 排除人为追加的定标行。TE 解码行用相同解码操作数做 FP32 矩阵乘，仍有累加和舍入差异。

| 变体 | prefill | decode |
|---|---:|---:|
| 原 QDQ | 9.49% | 8.82% |
| 原编码，分开计算均值补偿并改用 FP32 矩阵乘 | 9.50% | 8.82% |
| 同上，FP32 算尺度，用舍入前尺度编码 | 9.36% | 8.67% |
| 同上，用 FP8 舍入后还原的尺度编码 | 1.04% | 0.99% |
| TE 解码操作数 | 0.35% | 0.34% |

prefill 的 X、残差 W、V 码值不一致率中位数分别从 4.70%、4.95%、4.92% 降至 0.085%、0.064%、0.070%。仅更换选码分母就解释了主要改善，剩余差异仍需检查临界舍入。这里直接比较 TE 输出，没有假设内核内部具体指令。

## 固定前缀

11:35:59–11:36:50，Pro 卡 6，tmux q06-prefix-1217。快照 ab93220，r 为 outputs/grpo/q06-logits-1217，导出与链接同上。首次调度的 D1000.log 参数展开错误，未加载权重，已改用显式参数。依次对 D 1000、D 450、B 1000 执行 `PROBE=aligned_pair bash "$r/scripts/grpo/fixed_svd/forward_probe.sh" "$r" 6 "$arm" "$step"`，以 *-run.log、*.pt、*-logits.csv 为准。合并各表得到[固定前缀结果](results/q06_logits_1217.csv)。h0 为输入嵌入，h28 为最后归一化后的隐藏状态。

每组前 16 题，由该组 Native 贪心生成至多 64 个新 token，在相同左填充、位置、有效回答前缀下并行重算。KL 方向为 Native 到候选分布，按有效 token 平均。rounded 同时使用 FP32、舍入后尺度和独立均值补偿。

| 组 | 有效 token | KL 原版 → rounded | top-1 一致率 | 所选词平均绝对 log-prob 差 |
|---|---:|---:|---:|---:|
| D1000 | 1024 | 0.1269 → 0.0759 | 90.33% → 92.58% | 0.1775 → 0.1257 |
| D450 | 1013 | 0.1165 → 0.0647 | 90.92% → 93.19% | 0.1719 → 0.1159 |
| B1000 | 1024 | 0.1279 → 0.0823 | 90.33% → 90.92% | 0.1830 → 0.1385 |

这里只验证短前缀上的分布误差。没有测长回答正确率或梯度增长，FP32 诊断实现也没有接入在线训练。

## D450 的 PPU 实机复核

12 月 17 日，快照 d653d87，Pro 6000 卡 6 于 11:38:44–11:38:54、kvcache5 卡 6 于 11:39:53–11:39:58 完成，均为服务器 tmux q06-cross-1217，退出码 0。两端 r 均为 outputs/grpo/q06-cross-1217。Pro 链接沿用前述来源，PPU 从同级 q06-pro-import-1215 链接 D、kall.pt。D450 的 model.safetensors 和 kall.pt 两端 SHA-256 分别一致，为 af917ac2a8c4a8642b566ceaa4c697057a562ccd83703d013bd2e70a21bfa7d1 和 cc5465523afbe95185dd4699e9f4603ca464b8bc21ffb1a2c965d5087284ba29。两端读取同一份 q06-logits-1217/D450.pt，脚本检查摘要。

Pro 执行 `PROBE=cross_prefix bash "$r/scripts/grpo/fixed_svd/forward_probe.sh" "$r" 6 D 450`，PPU 执行 `bash "$r/scripts/grpo/fixed_svd/cross_ppu.sh" "$w" "$r"`，w 为创智共享工作区。原始 cross.log、old.json、rounded.json，另有 Pro 的 native.json。用 `python3 scripts/grpo/fixed_svd/summarize_cross.py "$pro" "$ppu"` 读两端 JSON 目录，得到[实机对照](results/q06_cross_1217.csv)。

对同样 1013 个有效位置，PPU 对 Pro Native 的 top-1 一致率从 90.42% 升至 92.89%，所选词平均绝对 log-prob 差从 0.1619 降至 0.1167。即使两端同用 rounded，互相之间也只有 92.20% 的 top-1 一致率。不能把设备和运行环境造成的剩余差异都归给量化器。

## D450 长回答队列

12 月 17 日，快照 111d083，服务器 tmux q06-free-1217。两端 r 都是 outputs/grpo/q06-free-1217，沿用跨机复核的链接方式，加上对应来源的 data、manifest.json。题单和第 3 号分片 SHA-256 两端一致。Pro 11:41:43 在 4、6、7 号卡执行 `bash "$r/scripts/grpo/fixed_svd/free_d450.sh" "$r" pro`。kvcache5 11:43:02 在 6、7 号卡执行 `bash "$r/scripts/grpo/fixed_svd/free_d450.sh" "$r" ppu "$w"`。均已核对空闲状态。

Pro Native、两台机器各自的原 QDQ 和 rounded 共五组。每组 128 题，每批 16 题，每题 8 条，种子为 42 加题目偏移。统一非思考、双结束符、1024 新 token，采样参数见计划第 4 项。记录在 queue.log、各模式日志和 paired/450-D-*.partial。完成后会原子改名为 .jsonl。每台机器保持同一目录结构，最终运行 `python3 scripts/grpo/fixed_svd/free_summary.py "$pro" "$ppu"` 校验并给出按题配对的 10000 次重采样区间。跨机只按题比较，随机种子相同不保证设备的抽样序列一致。完整 boxed 结构还需按 token 解码单独核对。

首批检查以 manifest.json 的前 16 题和每题 0–7 序号为准，验证首个 EOS 之后无填充、未结束样本长度为 1024。Pro 于 11:44:02 核验三组各 128 条，按 im_end、endoftext、触顶顺序，Native 为 121、3、4，原 QDQ 为 120、0、8，rounded 为 120、0、8。只用于协议验收。最终 boxed 统计可对两端目录分别运行 `python3 scripts/grpo/fixed_svd/answer_structure.py "$r" "$base"`，读取 box 字段，base 为 Qwen3-0.6B 模型目录。

kvcache5 首批检查另由服务器 tmux q06-first-1217 执行目录中的 check_first.py，结果写入 first.log。11:46:11 首批各 128 条均通过。按 im_end、endoftext、触顶顺序，原 QDQ 为 105、3、20，rounded 为 123、0、5。仅覆盖 16 道题，等全量配对统计后再判断。
