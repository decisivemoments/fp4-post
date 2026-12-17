# Qwen3-0.6B 的反向梯度方向和同权重生成

2026-12-17 上海时间。两项均不更新参数。前者用 PPU 训练得到的 post3 权重，后者用 Pro 训练得到的权重。两者回答不同问题，不能合并成一次跨机器因果实验。

## PPU 分支梯度方向

kvcache5 10:41:13–10:43:20，tmux cos-1217，使用 0、2–7 号卡。快照 421fa05，原始目录 outputs/grpo/ppu-deepmath-boxed-1216/direction-cos-1217，queue.log 退出码 0。沿用[反向量化方向回放](ppu_q06_direction_2026-12-17.md)的 post3 D 默认模板、校准和已冻结的 23 道有效题，每题 8 条回答。比较第 100、400 步的同前向、不同反向，前向所选词 log-prob 逐位一致。原始数据 cos-*.jsonl 和 cos-*.log。[逐题结果](results/q06_cos_1217.csv)共 46 组、每组 9 对。

对每题的所有参数梯度按 FP32 点积求和，计算拼接向量的余弦。relative L2 用两者差向量的范数除以配对中第一个梯度的范数。各分支合并所有层和投影后独立计算余弦。下表为题间中位数。模拟 Pro 的反向仍在 PPU 上计算，BF16 参考保留 QDQ 前向及截幅导数。随机舍入复验用相邻种子。

| 全模型梯度对 | 100 | 400 |
|---|---:|---:|
| PPU 与模拟 Pro | 0.8281 | 0.7966 |
| 第二种子 PPU 与模拟 Pro | 0.8222 | 0.7935 |
| PPU 两次 | 0.8954 | 0.8765 |
| 模拟 Pro 两次 | 0.8647 | 0.8504 |
| PPU 与 BF16 反向 | 0.9101 | 0.8983 |
| 模拟 Pro 与 BF16 反向 | 0.9010 | 0.8810 |

两档各有 22/23 题的跨实现余弦低于两种实现各自更换种子的余弦。第 400 步跨实现相对 L2 中位数为 0.643，U、S、V、R 余弦分别为 0.805、0.780、0.775、0.795。相对 BF16 分支反向，PPU 在两档分别有 20、21 题余弦高于模拟 Pro。范数相近不能排除方向差异。两颗种子不代表完整噪声分布，逐题梯度也不等于 DAPO 跨题聚合和 AdamW 实际更新。

复现时在空闲 kvcache5 上从共享仓库根目录执行，复用共享盘 tmux 依赖，重跑换新目录。

```bash
w=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
p=scripts/grpo/fixed_svd/q06_direction
b=$PWD/outputs/grpo/ppu-deepmath-boxed-1216
d=$b/direction-cos-1217
bash "$p/prepare.sh" post3 direction-cos-1217
cp "$b/direction-post3-1217"/panel{.sha256,-?.json} "$d"
tmux new-session -d -s cos-1217 -c "$d" "bash $p/cos.sh $w $d post3 $(hostname) >queue.log 2>&1"
```

## Pro 6000 生成对照

[原训练](qwen06_fixed_full_factorial_2026-12-15.md)的 B、D 在 09:42:28、10:35:53 由 guard.log 确认 checkpoint-1000。第 951–1000 步，B、D 的训练 reward 分别为 34.48%、34.34%，截断率为 36.37%、99.38%，梯度中位数为 0.437、0.488。仅说明这两个实例在该预算下完成训练。

10:42:55 在独立目录 outputs/grpo/q06-native-pair-1217 启动，tmux q06-pair-1217。脚本提交 4dac104，code/src 复制自 D 的续训快照，环境链接到同一快照的 .conda-fp4。B、D 链接到各自 qwen06-组名-resume450-1000-2026-12-16 的组目录，D 的 450 断点沿用原始链接。两组 kall.pt 经 cmp 一致。manifest.json 来自 qwen06-step0-quality-2026-12-14，data 链接 outputs/assets/deepmath-grpo。取第 3 片的历史 128 题面板，属于曾用诊断题，不作全新测试集。

同一 Pro 主机，Native 用 TE 打包、torch._scaled_mm 和独立均值补偿，QDQ 用训练快照的模拟量化器、BF16 加回均值及矩阵乘法。相同模型权重、固定全通道中心和中心化峰值、SDPA、默认思考模板、CUDA Graph、每批 16 题、G8、采样种子 42 加题目起始偏移、温度 1、top-p 1、top-k 0、上限 1024。GPU 1/2、6/7、3/4 分别负责 D450、D1000、B1000 的 Native/QDQ。QDQ 在 NVIDIA 上重现模拟算式，未测 PPU 硬件差异。自由生成允许首个不同 token 后的轨迹分岔。

从 Pro 仓库根目录准备上述快照后运行。原始日志及回答在该目录下的 queue.log、各组日志和 paired/*.jsonl。

```bash
r=$PWD/outputs/grpo/q06-native-pair-1217
tmux new-session -d -s q06-pair-1217 "bash $r/scripts/grpo/fixed_svd/native_pair.sh $r > $r/queue.log 2>&1"
python3 scripts/grpo/fixed_svd/pair_stats.py "$r"
```

统计脚本 e61de7e，git archive HEAD:scripts/grpo/fixed_svd answer_structure.py score_pair.sh pair_stats.py prefix_score.py 解包至上述实验目录的 analysis/，通过 tmux score-pair-1217 执行 bash analysis/score_pair.sh "$r"，输出 score.log、prefix.csv、structure.csv、pair.csv。按题聚合 G8，对 128 个题号配对重抽 10000 次，取 Native 减 QDQ 差值的 2.5% 和 97.5% 分位数，仅覆盖题目抽样波动。loop 按连续四个相同的 16–64 token 块检测。clean_hit 需得分、遇到 im_end 且未命中上述重复规则，未要求结束思考。命中规则和未命中规则均不能直接判定推理质量。

## PPU 补充生成

kvcache5 的 tmux eos400-1217 于 10:49:22–10:53:03 完成。将 direction-cos-1217 的 code、scripts、两个来源提交记录和 arm 复制到同级新目录 direction-eos400-1217。仅在新副本的 panel.py 将 model = load(100) 改为 model = load(400)，取 isolated.sh 在 replay 阶段之前的部分为 generate400.sh 并重算 inputs.sha256。在新目录服务器 tmux 中运行 bash generate400.sh "$w" "$PWD" post3 "$(hostname)"，见 queue.log、generate-*.log 和 panel-*.json。沿用 0、2–7 号卡，退出码 0。核对 512 条记录的题目 ID、prompt token 逐一相同。第 100、400 步分别得分 170、200 条，遇到 im_end 的有 442、401 条，含 endoftext 的有 23、12 条，含结束思考标签的有 471、483 条，平均长度 638、732。此处为实际 PPU 硬件和 post3 训练权重，题单与 Pro 不同，不能作跨机器配对检验。

## 配对结果和终止符审计

生成在 10:55:56、判分在 10:56:19 以状态 0 退出。六份各 1024 条，核验题号、组内序号和长度。[配对统计](results/q06_pair_1217.csv) · [思考和答案结构](results/q06_structure_1217.csv) · [首个结束符重判](results/q06_prefix_1217.csv)。

| 组 | 后端 | reward | 遇到 im_end | 重复 | 得分且遇到 im_end 且未命中重复 |
|---|---|---:|---:|---:|---:|
| D450 | Native | 40.53% | 66.31% | 5.66% | 34.28% |
| D450 | QDQ | 40.92% | 57.91% | 9.28% | 30.86% |
| D1000 | Native | 45.02% | 0.20% | 1.86% | 0.20% |
| D1000 | QDQ | 44.43% | 0.20% | 3.91% | 0.00% |
| B1000 | Native | 45.02% | 76.27% | 0.00% | 39.45% |
| B1000 | QDQ | 43.95% | 54.98% | 3.42% | 27.93% |

三组 reward 的配对差区间都包含零。D450、B1000 的 im_end 比例差分别为 +8.40［4.30，12.30］、+21.29［17.19，25.39］个百分点。D1000 两边均只有 2 条 im_end。Pro 训练出的 D 后期终止异常在两个前向都出现。

原模型 generation_config.json 含两个结束 ID。实际回放与所查 Pro TRL 训练配置使用 tokenizer 的 im_end（151645）为唯一 EOS，endoftext（151643）为 PAD。生成回答只截到首个 im_end，核对其中提前出现的 151643。D1000 Native 有 983 条含 151643，947 条出现多次，首次出现位置中位数为第 344 个 token，QDQ 分别是 977、914 和 335。Native 全序列仅 1 条结束思考，459 条截断得分回答全部包含完整 boxed 且未结束思考。按原模型双结束符截取首段、以原判分函数重判后 Native 461 → 449（丢 17、新增 5），QDQ 455 → 438。Native 首段无一结束思考。该反事实只改变已生成回答的截取位置，不代表改变训练后结果。不能把双结束符命中率当成有效最终答案率，也不能由此判定 PPU 有实现错误。
