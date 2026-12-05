# 固定 NVFP4 尺度与激活均值校正

## 实验设计

首轮使用四个本地模型（Qwen2-0.5B-Instruct、Qwen2.5-0.5B-Instruct、Qwen3-0.6B-Base、Qwen2.5-Math-1.5B）。每个模型覆盖三种输入，每种 12 条、最多生成 32 token。常规 DeepMath 来自 shard 1，长 DeepMath 来自 shard 2 中按字符长度筛过的样本，技术问答由本仓库文档片段构造。后者是本地技术文本压力测试。四个模型的基准去掉 EOS 后 padding 共 4,608 个有效 completion token。

独立复验选 Qwen2.5-0.5B 和 Qwen3-0.6B，每个模型每种输入 16 条，生成上限 64。复验换用 DeepMath shards 3 和 4，并使用不重叠的技术片段，最终有 6,125 个有效 completion token。校准始终使用 shard 0 的 12 条 DeepMath 和另一组 12 条技术片段。对同一模型逐项校验了首轮与复验的均值向量及上限相同。旁路和零附加行对照分别与首轮逐 token 核对，使用完全相同的轨迹。

同一个 BF16 checkpoint 生成固定回答，随后在同一 Transformers 引擎分别做 full-forward 和 KV-cache 增量回放。报告相同 completion token 的原始 log-prob 绝对差，以及各路径相对于对应 BF16 路径的误差。冻结权重直接量化，关闭 W-SVD。用一条长度缩短的四题回放对比仓库正式实现，实验复现的 direct QDQ 和 native 两条路径与正式实现的 log-prob 完全相等。

固定 scale 用每层、每种残差配置在校准集上的最大值。运行时将超界值截到上限，附加一行来使 TE 的动态量化器采用这个校准上限，并丢弃附加行的 GEMM 输出。另有同尺寸的零附加行对照，保留动态 scale。当前实现用于数值干预，性能需用实际固定尺度 kernel 评估。

## 实验模式与 CSV 标签

设线性层输入为 $X\in\mathbb{R}^{N\times H}$，其中 $N$ 是此次调用中展平后的 token 行数，$H$ 是输入通道数。mean 向量沿 token 行逐通道求得。除 `local_mean` 外，均值、峰值和选中的通道都在独立校准集的非 padding 激活上统计，按线性层保存。回放时 full-forward、prefill 和 decode 共用这份校准结果。

| 结果中的 `mode` | 均值来源和通道选择 | 量化与补偿 |
| --- | --- | --- |
| `local_mean` | 每次线性层调用重新计算所有通道的均值。当前实现使用传入的全部 token 行，包括存在时的 padding。 | 全通道减当前均值，量化残差，再补回均值的投影。单步 decode 和全序列重算各算各的。 |
| `mean_all` | 独立校准集上的逐通道均值，使用全部通道。 | 全通道减同一个固定均值向量，量化残差，再补回均值的投影。 |
| `mean_bias16` | 按校准集的**绝对均值** $|\operatorname{mean}(X_j)|$ 排序，每层选最大的 16 个通道。 | 只对这 16 个通道减去各自的**带符号均值**，再量化全部残差并补回对应的均值投影。其余通道直接量化。 |
| `mean_peak16` | 按校准集的**绝对峰值** $\max|X_j|$ 排序，每层选最大的 16 个通道。 | 仍然减这 16 个通道各自的**带符号均值**。峰值只用于挑选通道。 |
| `peak_bypass16` | 使用和 `mean_peak16` 相同的 16 个峰值通道。 | 把这些通道置零后送入 FP4 激活量化。每个 token 在这些通道上的原始激活用 FP32 乘以同一份 FP4 权重的反量化值，结果加回输出。 |

对四种减均值的方法，补偿在线性输出上是 $\mu\hat W^\top$，其中 $\hat W$ 是 FP4 权重的反量化值。只减部分通道时，未选通道的 $\mu$ 为零。`local_mean` 只使用本次调用的激活，历史 moving mean 则会累积 prefill 和已生成 token 的统计量。

上表五个裸标签均用动态张量级 scale。`fixed_` 前缀表示使用同一种激活处理方法，并固定该层该配置的张量级 scale。16 元素块的 scale 仍按当前残差计算。`direct` 是动态 scale 的直接激活量化基线，`fixed` 单独固定张量级 scale。

## 全模型 mismatch 与 BF16 保真

每个指标都针对**同一条轨迹的同一个有效 completion token**。给定相同前缀，取模型赋给该 token 的自然对数概率（raw log-prob，直接对 logits 做 log-softmax）。`full` 一次重算整个序列，`decode` 用 KV cache 逐 token 重算。

| 指标 | 逐 token 比较 | 单组如何统计 | 原始结果 CSV 列 |
| --- | --- | --- | --- |
| Mismatch P95 | 同一配置的 `full` 和 `decode` 的 log-prob 绝对差 | 第 95 百分位，约 95% 的 token 差值在这个值以内 | `mismatch_p95` |
| Mismatch P99 | 同上 | 第 99 百分位，更关注误差最大的尾部 token | `mismatch_p99` |
| Decode 对 BF16 的 MAE | 量化 `decode` 和纯 BF16 `decode` 的 log-prob 绝对差 | 对所有有效 token 取平均 | `decode_bf16_mae` |
| Full 对 BF16 的 MAE（见 CSV） | 量化 `full` 和纯 BF16 `full` 的 log-prob 绝对差 | 对所有有效 token 取平均 | `full_bf16_mae` |

**如何读下表。** 两个模型乘三类输入得到六组。先在每组内算出原始指标，再除以同模型、同输入、同后端的 `direct` 指标，最后取六个比值的中位数。`direct` 使用动态张量级 scale，激活直接量化，因此作为分母对应 1.000。比如 QDQ 固定尺度的 P95 比值 0.839 表示该比值的中位数比基线低 16.1%。显示为 0.000 的格子按表格精度舍入，逐 token 是否完全相等由原始差异最大值确认。

Native（CSV 中 `native`）使用 TE 打包 NVFP4 并执行原生 FP4 GEMM。QDQ（CSV 中 `qdq`）模拟量化与反量化，再用 BF16 计算主矩阵乘。各行的 `mode` 对应上方术语表。带 `fixed_` 的配置固定张量级 scale，仍逐块计算块尺度。

| 后端与配置 | CSV `mode` | Mismatch P95 比值 | Mismatch P99 比值 | Decode BF16 MAE 比值 |
| --- | --- | ---: | ---: | ---: |
| Native 固定尺度 | `fixed` | 0.000 | 0.000 | 0.972 |
| Native 全通道共享 mean | `mean_all` | 0.885 | 0.848 | 0.996 |
| Native 最大绝对均值 16 通道 | `mean_bias16` | 0.958 | 0.828 | 0.934 |
| Native 固定尺度＋最大绝对均值 16 通道 | `fixed_mean_bias16` | 0.000 | 0.000 | 0.932 |
| Native 固定尺度＋峰值 16 通道高精度旁路 | `fixed_peak_bypass16` | 0.479 | 0.523 | 0.876 |
| QDQ 固定尺度 | `fixed` | 0.839 | 0.907 | 0.991 |
| QDQ 全通道共享 mean | `mean_all` | 0.983 | 0.912 | 0.951 |
| QDQ 最大绝对均值 16 通道 | `mean_bias16` | 0.991 | 0.972 | 0.958 |
| QDQ 固定尺度＋最大绝对均值 16 通道 | `fixed_mean_bias16` | 0.802 | 0.845 | 0.945 |
| QDQ 固定尺度＋峰值 16 通道高精度旁路 | `fixed_peak_bypass16` | 0.724 | 0.759 | 0.869 |

在 native 独立复验中，固定尺度和固定尺度加 mean16 的逐 token 差异最大值均为 **0**，覆盖全部 6,125 个有效 token。首轮四模型十二组中，两种固定配置的 P95 与 P99 在所有组均有下降。固定尺度单独使用时有 7/12 组 P99 为 0，其余组存在残差。对两个代表模型的三类输入进行同尺寸零附加行控制，QDQ 与 native 的 P95、P99 和 BF16 误差均与普通 direct 一致。固定 scale 的效果依赖量化器实现，QDQ 仍有明显残余。即使 native 两侧完全一致，它与 BF16 的原始 log-prob 仍有差距。

**截幅率**（`clip_fraction`）是固定尺度的回放中，量化前绝对值超过校准上限的激活残差元素占比。ppm 表示每百万个元素中的个数。在六组复验中，固定尺度和固定尺度加 mean16 的最大截幅率分别约 1.9 ppm 和 1.6 ppm。峰值通道旁路的固定配置最多约 32 ppm，且 native 剩下可见的训推差。旁路保留 16 个激活通道的原始值，用反量化后的同一 FP4 权重在 FP32 补回，因而比将这些通道的均值补回更贵。首轮对比中，**在同一次调用内重新估计全通道 mean** 的 QDQ P95 比值为 1.107，12 组中有 4 组改善。后续若用动态均值，需要单独验证两侧统计量对齐。

### 为什么固定 scale 后 QDQ 还有残余

固定全局 scale 能消除同一个输入块对周围 token 的尺度依赖。整条模型路径逐位相等还要求激活输入、算子及其舍入效果都一致。QDQ 先把量化值反量化成 BF16，再调用 BF16 `F.linear`。Native 把 FP4 码值与块尺度交给 `torch._scaled_mm`，再乘张量级尺度。全序列和增量 decode 的矩阵高度不同，GEMM 可以采用不同的归约策略。 [PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

在 Qwen2.5-0.5B 的第 0、12 层，固定目标 token 的 BF16 激活，让它分别进入不同高度的矩阵。两种矩阵中的目标行在各自后端反量化后逐元素相等。对 14 个投影共 405,504 个输出元素，默认 QDQ GEMM 有 **11,439** 个元素不同，集中于两个 `down_proj`。关闭 BF16 低精度归约后剩 **30** 个，替换为 FP32 GEMM 再转回 BF16 后剩 **27** 个。Native 的投影输出在这个对照中全部相等。

完整回放沿用同一模型的独立复验轨迹。这里的 P95 是绝对 log-prob 差的原始分位数。

| 回放配置 | DeepMath | 长 DeepMath | 技术问答 |
| --- | ---: | ---: | ---: |
| 纯 BF16 | 0.052 | 0.058 | 0.087 |
| 固定 scale 的默认 QDQ | 0.741 | 0.860 | 1.066 |
| 固定 scale 的 QDQ，关闭 BF16 低精度归约 | 0.680 | 0.756 | 1.024 |
| 固定 scale 的 QDQ，线性 GEMM 用 FP32 | 0.867 | 0.747 | 1.219 |
| 固定 scale 的 native FP4 | 0.000 | 0.000 | 0.000 |

例如普通 DeepMath 的首个增量步，第 0 层 `down_proj` 的对应输入完全相等，输出已有 5,559 个元素不同。第 1 层 `q_proj` 输入随后也出现差异，局部块统计和 E2M1 舍入都可能继续放大它。关闭 BF16 低精度归约只消除了部分端到端误差，FP32 GEMM 也未消除残余。这说明 BF16 GEMM 的归约差异是可直接验证的一项来源。固定 native 的精确一致性限于本次模型、算子和矩阵形状。

[定位脚本](../tools/probe_fixed_scale_qdq.py) · [冻结操作数对照](results/fp4_fixed_scale_qdq_isolated.csv) · [完整回放](results/fp4_fixed_scale_qdq_logprobs.csv) · [层间跟踪](results/fp4_fixed_scale_qdq_layers.csv)

复现时沿用下文的离线及 TE 环境，给定位脚本传入本实验独立复验的 `validation/Qwen2.5-0.5B-Instruct/replay-inputs.pt` 作为 `--input`，用 `--output` 指定结果目录。原始输出在 `outputs/grpo/fixed-scale-qdq-probe.c9OruG`。

## 谁决定了全局尺度

在首轮每个模型的首、中、末层，各选 q、o、gate、down 四个线性层输入，用同一个 BF16 checkpoint 捕获。每组记录 full、prefill 和四个 decode 位置的激活峰值及其通道和 token 来源。在 144 个 full 矩阵中：

- full 的 amax 除以四个 decode 位置 amax 的中位数，再在 144 组取中位数，结果为 **1.70×**。full 对 prefill 的比值中位数为 **1.00×**。最大偏移主要在增量 decode 与包含 prompt 的矩阵之间。四种线性层输入中，down_proj 的组级中位数最大，为 **2.26×**。
- full 的峰值出现在非 padding prompt 上 **120/144**，出现在 padding 上 **7/144**，其余 **17/144** 出现在 completion。46 个峰值对应特殊 token。prompt 占矩阵的大部分行，此统计描述峰值位置，token 类型的富集还需按出现频率归一化。
- 峰值通道落在校准集 **top16 峰值通道**中的有 **124/144**，落在 **top16 绝对均值通道**中的有 **69/144**。移除当下最大通道使全局 amax 中位数下降 **12.0%**，减共享均值只使它中位数下降 **2.9%**。当下峰值通道的校准绝对均值仅为该峰值的 **3.6%**（中位数）。
- 一个反复出现的实例是 Qwen3-0.6B 第 27 层 gate_proj 输入的通道 1。三种输入都由 `<|im_start|>` 打出 **640** 的峰值，校准均值只有 **7.5**。在技术输入中，full/prefill 的峰值约是所采样 decode 位置典型值的 **9.98×**。这个通道的均值会调整日常分量，尖峰仍会决定全局 scale。

## Mean 对量化本身的作用

下表固定 BF16 激活输入，量化后按配置补回均值，再与原始 BF16 激活比较。在 12 个模块和三种输入上逐项与 direct 配对。下降比例用配对相对 L2 误差比值的中位数计算。表为 native，QDQ 方向一致。

| 比较 | 首轮 full：下降，改善组数 | 独立复验 full：下降，改善组数 |
| --- | --- | --- |
| 全通道共享 mean | 8.2%，135/144 | 8.4%，69/72 |
| 最大绝对均值 16 通道 | 5.1%，140/144 | 5.5%，72/72 |
| 最大峰值 16 通道减 mean | 2.7%，131/144 | 未复验 |
| 固定尺度 | 约 0%，49/144 | 约 0%，16/72 |
| 固定尺度＋峰值 16 通道旁路 | 12.7%，137/144 | 16.7%，68/72 |

从一个激活通道减去它在校准集上的均值，可减少该通道以零为原点的平均平方能量；重建时将同一均值补回，近似误差来自残差量化。若只允许选固定数量的通道，按绝对均值排序可最大化校准集上被移除的均值能量。量化网格由块极值与尺度舍入共同决定，因此减少均值能量能改善许多块的重建，同时仍可能留有尖峰和端到端误差。

这组结果支持将 **共享固定 scale** 用于训推一致性，将 **按绝对均值选通道的 mean16** 用于降低量化误差。第一轮 GRPO 候选可固定权重路径并比较 direct、固定 scale、固定 scale 加 mean16。峰值旁路作为精度上限及机制对照。这里没有做 GRPO 更新，跨引擎、真实在线采样概率和梯度 mean 仍需单独验证。

## 复现和数据

另有补充对照定位了 FP32 峰值旁路的残余 mismatch，并比较了固定尺度加局部均值、全局缩放前后均值和 E2M1 归零统计。 [固定尺度旁路与缩放后均值](fp4_prescale_mean_followup.md)

四模型偏移实验比较了中位数、分位数中点和量化误差驱动校准。Full 与 decode 等权的共享通道均值，在独立复验中能进一步改善 decode 激活重建。 [每通道偏移统计](fp4_channel_offset_study.md)

[逐组 log-prob](results/fp4_scale_mean_logprobs.csv) · [跨组统计](results/fp4_scale_mean_logprob_rollup.csv) · [固定激活重建](results/fp4_scale_mean_reconstruction.csv) · [amax 来源](results/fp4_scale_mean_amax_sources.csv)

使用 [实验入口](../tools/study_fp4_scale_mean.py) 和 [结果汇总入口](../tools/summarize_fp4_scale_mean.py)。默认运行首轮，加 `--bypass-only` 运行峰值旁路，加 `--shape-control-only` 运行零附加行对照。独立复验使用 `--validation --count 16 --tokens 64`。安装和离线路径沿用[单卡回放说明](fp4_fixed_trajectory_baseline.md)，启用 `METIS_NATIVE_FP4_QUANTIZER=te`。原始轨迹、校准参数、分阶段激活统计和完整日志位于共享输出目录 `outputs/grpo/scale-mean-study-2026-12-05.14RFE5`。
