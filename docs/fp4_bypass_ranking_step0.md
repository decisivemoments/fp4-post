# Native NVFP4 旁路通道排序对照

2026-12-08 · [上一轮六模型筛选](fp4_advantage_bypass_step0.md)

比较 Qwen2.5-0.5B-Instruct、Qwen2.5-Math-1.5B、Qwen2.5-Math-7B、Qwen3-0.6B-Base、Qwen3-1.7B-Base 和 Qwen3-4B 的初始权重。每个模型有四组，固定尺度无旁路、方差选通道、纯残差 L2 选通道，以及残差乘回答 log-prob 梯度选通道。三组旁路都在每个投影保护 16 个输入通道，使用同一个固定一级尺度和固定顺序的 FP32 补偿内核。

校准复用上一轮 DeepMath shard 0 的 BF16 轨迹、用于计分的题组、候选集合、峰值尺度以及方差和梯度掩码。只新增候选通道的残差平方和，按非 padding token 累加。它与残差 L2 范数给出相同排序，无需反向计算。原始校准和新配置分别落盘。 [残差校准代码](../tools/calibrate_bypass_residual_l2.py)

持出题由 DeepMath shard 3 生成。排除旧筛选的 32 个题目 ID、校准与旧筛选题目文本，并按 user 消息归一化空白后去重。对剩余题目使用选题种子 20261208 抽取 128 题，所有模型、模式和采样种子共用落盘清单。每题 4 条，采样种子为 42、43、44，每批 16 题，CUDA Graph。Qwen3-4B 的四组生成上限均为 2048 token，其余模型为 1024 token。生成沿用评测入口的模型模板和生效的模型生成默认值。

主指标为逐回答准确率、同时存在对错回答的题组比例及有效生成 token/s。另记录全错组、EOS 终止比例和生成时长。生成计时包含 CUDA Graph capture，排除判分。配对差值按题平均三个种子的结果，然后对题目重采样 10,000 次，并单列各采样种子的差值。

## 校准掩码

逐投影核对了原固定尺度和已保存的掩码，以及新增 L2 掩码的 top-16。表中为各投影平均共选的通道数。

| 模型 | L2 与方差 / 16 | L2 与残差乘梯度 / 16 |
| --- | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 9.98 | 11.54 |
| Qwen2.5-Math-1.5B | 9.96 | 11.81 |
| Qwen2.5-Math-7B | 10.42 | 11.33 |
| Qwen3-0.6B-Base | 10.80 | 13.31 |
| Qwen3-1.7B-Base | 10.52 | 11.85 |
| Qwen3-4B | 9.81 | 12.88 |

## 运行与结果

原始产物位于 `outputs/grpo/native-bypass-ranking-2026-12-08.OSmoZS`。该目录保存 `prompts.json`、`calibration/<模型>/`、`rollout/<模型>/seed-<种子>/<模式>/`、逐模型日志和退出码。每个模式保存逐回答和逐批次耗时。汇总生成 `per-seed.csv`、`summary.csv` 和 `paired.csv`。

全量计划包含 72 个模型、模式和种子组合，共 36,864 条回答。`per-seed.csv` 随已验证的组合刷新，`summary.csv` 与 `paired.csv` 只纳入符合三个种子要求的组合。Qwen3-4B 无旁路首批 16 题走满 2048 个 decode 位置，生成耗时约 351 秒，整轮用时主要由实际 rollout 和现有评测的 GPU 排队决定。

从仓库根目录运行。使用新的输出根并复用已有持出清单可以复跑。

```bash
source_root=outputs/grpo/native-bypass-ranking-2026-12-08.OSmoZS
run_root=outputs/grpo/native-bypass-ranking-rerun
mkdir -p "$run_root"
cp "$source_root/prompts.json" "$run_root/prompts.json"
CUDA_VISIBLE_DEVICES=6 bash scripts/grpo/run_bypass_ranking_step0.sh "$run_root" qwen3-4b
.conda-fp4/bin/python tools/summarize_bypass_ranking_step0.py "$run_root"
```

正式 rollout 的每个模型固定在同一张卡。Qwen3-4B 和 Qwen2.5-0.5B 分别使用 GPU 6、5。Math-7B、Math-1.5B、Qwen3-1.7B 和 Qwen3-0.6B 分别使用 GPU 7、2、3、4，在原准确率队列释放对应 GPU 后启动。完整面板通过校验后，将精简汇总与配对差值分别写入 `docs/results/native_bypass_ranking_step0.csv` 和 `docs/results/native_bypass_ranking_step0_paired.csv`。

部分模型的预校准首次启动时遇到 cuDNN 混用，使用正式启动脚本的 `CUDNN_HOME` 重试后六个模型均完成校准。失败日志保存在对应 `calibration/<模型>/run.cudnn-mismatch.log`。另用 Qwen3-0.6B 做了四个模式的生成及计时烟测，四组初始 CUDA RNG 摘要一致。

### 首个完整种子

Qwen2.5-0.5B-Instruct、seed 42 的四个模式通过题目、样本编号、初始 CUDA RNG 和计时账目校验。

| 模式 | 答对 / 512 | 有效组 / 128 | 有效 token/s |
| --- | ---: | ---: | ---: |
| 固定尺度无旁路 | 17 | 15 | 2111 |
| 方差 | 28 | 24 | 1569 |
| 纯残差 L2 | 35 | 25 | 1540 |
| 残差乘梯度 | 27 | 25 | 1609 |

在这个种子上，残差乘梯度相对 L2 的准确率差为 −1.56 个百分点，逐题配对 95% 区间为 [−4.49, +1.17]。有效组比例差为 0.00 个百分点，区间为 [−7.81, +7.81]。完整结论使用六模型、三个种子的配对汇总。

## 退化标签能否指导同题补采

2026-12-08 离线重放。纳入当时拥有 seed 42、43、44 完整输出的 19 个模型与模式组合。四个模型各有四种模式，Math-7B 有三种，Qwen3-4B 尚无三种子齐全的模式。只研究首轮四条回答全错的题组，固定用 42→43、43→44、44→42 的另一种子第 0 条回答模拟一次同题补采。每个标签与同模型、同模式、同首轮种子下的无标签全错组比较，修正模型与配方构成差异。

按题以种子 310 拆成 64 道筛选题和 64 道复核题，分别有 2,936 和 2,877 个全错题组记录。比较 12 个简单标签，包括过短、截断、连续重复、尾部短语循环、异常字符、中英混用、emoji、缺少 `\boxed{}` 和组合信号。筛选半区保留至少覆盖 3 个模型且有至少 80 个可比较标记组的标签，按差值绝对值选前三。复核区的 95% 区间用 10,000 次共同的按题重采样估计。

| 标签 | 筛选差值（百分点） | 复核差值（百分点） | 复核 95% 区间 |
| --- | ---: | ---: | ---: |
| 四条中至少三条截断 | +2.40 | −1.49 | [−3.41, +0.48] |
| 至少一条截断 | +1.15 | −0.71 | [−3.60, +1.97] |
| 至少一条尾部短语循环 | +0.76 | +1.87 | [−1.88, +6.35] |

尾部短语循环按文本分词，检测完成文本末尾 2–20 个词元构成的片段是否连续重复至少 4 次。复核中这类组仅 112 个，补采成功 6 个。两个截断标签在复核区变号。常见的单词元循环按连续至少 7 个相同文本词元定义，筛选与复核差值分别为 +0.16、+0.22 个百分点。这份重放估计完整回答标签的分配价值。提前触发的速度收益和 BF16 对照需要单独测量。

原始汇总及日志在 `outputs/grpo/native-bypass-resampling-audit-2026-12-08.kuwJKp/`。以下命令可对原始 rollout 重跑，新增完成的模型模式会自动进入审计。

```bash
PYTHONPATH="$PWD/src/grpo" OPENBLAS_NUM_THREADS=1 .conda-fp4/bin/python -u \
  tools/screen_bypass_resampling_labels.py \
  outputs/grpo/native-bypass-ranking-2026-12-08.OSmoZS \
  outputs/grpo/native-bypass-resampling-audit-rerun/candidate-labels.csv
```

[启动脚本](../scripts/grpo/run_bypass_ranking_step0.sh) · [汇总脚本](../tools/summarize_bypass_ranking_step0.py)
