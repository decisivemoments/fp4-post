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

### 从本批 prefill 获取固定尺度

沿用两模型、三类输入和原来的 6,125 个有效 token，每个模型和数据组有 16 条轨迹。回放先做该配置自身的 prefill，再走 KV-cache decode，最后用同一份 prefill 统计量做 full-forward。每个线性投影从当前批 prefill 的输入取峰值，固定一级 scale 到该批回放结束。主表从原始 prefill 激活取峰值，补充对照在 prefill 先减 mean 再取峰值。两套固定尺度的二级块尺度都实时计算，超出 prefill 校准范围的残差会截幅。

| CSV `mode` 的命名 | 一级 scale 来源 | 均值来源 |
| --- | --- | --- |
| `prefill_fixed` | 本批原始 prefill | 直接量化激活 |
| `prefill_fixed_prefill_mean_{k}` | 本批原始 prefill | 用 prefill 有效 token 算一次并共享 |
| `prefill_fixed_local_mean_{k}` | 本批原始 prefill | 每次线性层调用各算各的 |
| `dynamic_local_mean_{k}` | 本次调用减均值后的残差 | 每次线性层调用各算各的 |
| `prefill_residual_fixed_prefill_mean_{k}` | 本批 prefill 减共享均值后的残差 | 用 prefill 有效 token 算一次并共享 |
| `prefill_residual_fixed_local_mean_{k}` | 本批 prefill 减当次局部均值后的残差 | 每次线性层调用各算各的 |

`{k}` 取 `all`、`16`、`32`、`64`。数字表示按绝对均值排序选出的通道数，实际减去带符号均值。局部均值使用该次调用传入的所有行，包括 padding，Top-K 通道也在每次调用重新选。共享均值和补偿保持整批固定。取峰值时包含实际进入量化器的 padding 行，与原实验的校准峰值口径一致。

本批 prefill 补测沿用原表的配对比值。P95、P99 和 Decode BF16 MAE 分别按各组的同后端 direct 指标归一化，再取六组中位数。Native 相等 token 数用原始差异统计，分母都是 6,125。

| CSV `mode` | Native P95 / P99 比值 | Native Decode BF16 MAE 比值 | Native 相等 token 数 | QDQ P95 / P99 比值 | QDQ Decode BF16 MAE 比值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prefill_fixed` | 0.000 / 0.000 | 1.016 | 6,125 | 0.852 / 0.905 | 0.979 |
| `prefill_fixed_prefill_mean_all` | 0.000 / 0.000 | 1.049 | 6,125 | 0.759 / 0.840 | 1.010 |
| `prefill_fixed_prefill_mean_16` | 0.000 / 0.000 | 1.028 | 6,125 | 0.773 / 0.882 | 0.959 |
| `prefill_fixed_prefill_mean_32` | 0.000 / 0.000 | 1.005 | 6,078 | 0.796 / 0.859 | 1.029 |
| `prefill_fixed_prefill_mean_64` | 0.000 / 0.000 | 1.036 | 6,063 | 0.771 / 0.880 | 1.004 |
| `prefill_fixed_local_mean_all` | 1.154 / 1.037 | 1.053 | 3 | 1.145 / 1.216 | 1.009 |
| `prefill_fixed_local_mean_16` | 0.984 / 0.984 | 0.954 | 4 | 1.031 / 1.030 | 0.941 |
| `prefill_fixed_local_mean_32` | 0.964 / 0.942 | 0.958 | 4 | 1.009 / 1.076 | 0.935 |
| `prefill_fixed_local_mean_64` | 0.970 / 0.899 | 0.989 | 4 | 1.009 / 1.043 | 0.973 |
| `dynamic_local_mean_all` | 0.992 / 1.060 | 0.942 | 1 | 1.357 / 1.481 | 1.084 |
| `dynamic_local_mean_16` | 0.963 / 0.958 | 0.883 | 3 | 0.992 / 0.932 | 0.923 |
| `dynamic_local_mean_32` | 0.993 / 0.859 | 0.966 | 2 | 0.935 / 0.924 | 0.927 |
| `dynamic_local_mean_64` | 0.939 / 0.912 | 0.941 | 9 | 1.145 / 1.153 | 0.911 |

Native 只固定尺度、再加全通道共享 prefill mean、再加共享 Top-16 mean，这三组均逐 token 相等。共享 Top-32 和 Top-64 的 P95/P99 比值中位数也为 0，但仍分别有 47 和 62 个 token 的 log-prob 不同。QDQ 共享 prefill mean 的四组均降低了配对 P95 中位数。使用局部均值时，即使共享一级 scale，full 和 decode 仍会算出不同的均值和 Top-K，Native 的原始 P95 中位数回到 0.737–0.869。

#### 用 prefill 残差的峰值定尺度

下面八组固定的是 prefill 减去当次对应均值后残差的峰值，其他设置沿用上表。

| CSV `mode` | Native P95 / P99 比值 | Native Decode BF16 MAE 比值 | Native 相等 token 数 | QDQ P95 / P99 比值 | QDQ Decode BF16 MAE 比值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prefill_residual_fixed_prefill_mean_all` | 0.000 / 0.000 | 0.989 | 6,112 | 0.827 / 0.905 | 1.027 |
| `prefill_residual_fixed_prefill_mean_16` | 0.000 / 0.000 | 1.049 | 6,125 | 0.763 / 0.822 | 1.003 |
| `prefill_residual_fixed_prefill_mean_32` | 0.000 / 0.000 | 1.016 | 6,125 | 0.809 / 0.831 | 1.040 |
| `prefill_residual_fixed_prefill_mean_64` | 0.000 / 0.000 | 1.021 | 6,125 | 0.747 / 0.766 | 1.034 |
| `prefill_residual_fixed_local_mean_all` | 1.107 / 1.028 | 0.955 | 2 | 1.303 / 1.266 | 1.065 |
| `prefill_residual_fixed_local_mean_16` | 0.993 / 1.017 | 0.898 | 3 | 0.984 / 1.014 | 0.933 |
| `prefill_residual_fixed_local_mean_32` | 0.950 / 0.991 | 0.948 | 5 | 1.042 / 1.069 | 0.960 |
| `prefill_residual_fixed_local_mean_64` | 0.962 / 0.891 | 0.951 | 3 | 1.001 / 1.176 | 0.960 |

用残差定尺度后，Native 共享 Top-16、Top-32、Top-64 都逐 token 相等，共享全通道 mean 则有 13 个 token 残留差异。固定尺度的取峰值位置会影响极少数 token 的端到端一致性。这里的回放保持 checkpoint 和 batch 不变。

[逐模型与输入的 log-prob 原始结果](results/fp4_prefill_logprobs.csv) · [全组配对汇总](results/fp4_prefill_logprob_rollup.csv)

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

### 本批 prefill 固定尺度的重建误差

冻结 BF16 模型，捕获同一个批次的 prefill 激活和待量化激活。在相同激活上测试尺度与均值，补回均值后比较相对 L2。每个矩阵的误差除以匹配的 direct FP4 误差，再取中位数。Full 有 72 个配对矩阵，decode 有 288 个。单独的 prefill、误差绝对值和改善观测数见 CSV。

| CSV `mode` | Native Full | Native Decode | QDQ Full | QDQ Decode |
| --- | ---: | ---: | ---: | ---: |
| `prefill_fixed` | 1.000 | 1.000 | 1.000 | 1.000 |
| `prefill_fixed_prefill_mean_all` | 0.907 | 0.913 | 0.907 | 0.913 |
| `prefill_fixed_prefill_mean_16` | 0.945 | 0.944 | 0.945 | 0.946 |
| `prefill_fixed_prefill_mean_32` | 0.935 | 0.933 | 0.938 | 0.936 |
| `prefill_fixed_prefill_mean_64` | 0.928 | 0.927 | 0.929 | 0.930 |
| `prefill_fixed_local_mean_all` | 0.944 | 0.781 | 0.944 | 0.786 |
| `prefill_fixed_local_mean_16` | 0.949 | 0.887 | 0.951 | 0.890 |
| `prefill_fixed_local_mean_32` | 0.944 | 0.872 | 0.946 | 0.873 |
| `prefill_fixed_local_mean_64` | 0.943 | 0.855 | 0.944 | 0.856 |
| `dynamic_local_mean_all` | 0.943 | 0.777 | 0.943 | 0.782 |
| `dynamic_local_mean_16` | 0.949 | 0.887 | 0.951 | 0.891 |
| `dynamic_local_mean_32` | 0.943 | 0.870 | 0.946 | 0.872 |
| `dynamic_local_mean_64` | 0.942 | 0.853 | 0.945 | 0.853 |
| `prefill_residual_fixed_prefill_mean_all` | 0.906 | 0.914 | 0.907 | 0.917 |
| `prefill_residual_fixed_prefill_mean_16` | 0.942 | 0.943 | 0.944 | 0.946 |
| `prefill_residual_fixed_prefill_mean_32` | 0.934 | 0.935 | 0.938 | 0.936 |
| `prefill_residual_fixed_prefill_mean_64` | 0.928 | 0.929 | 0.928 | 0.930 |
| `prefill_residual_fixed_local_mean_all` | 0.944 | 0.781 | 0.944 | 0.789 |
| `prefill_residual_fixed_local_mean_16` | 0.949 | 0.887 | 0.950 | 0.890 |
| `prefill_residual_fixed_local_mean_32` | 0.943 | 0.873 | 0.946 | 0.873 |
| `prefill_residual_fixed_local_mean_64` | 0.942 | 0.854 | 0.943 | 0.855 |

只固定 prefill 尺度对局部重建影响很小。Native 共享全通道 prefill mean 时，full 和 decode 重建误差分别下降 9.3% 和 8.7%。固定尺度加全通道局部均值将 decode 重建误差降了 21.9%，同时保留了端到端 mismatch。两项读数分别反映局部量化精度和整条计算路径的一致性。

[逐配置重建误差及比较次数](results/fp4_prefill_reconstruction.csv)

## 复现和数据

另有补充对照定位了 FP32 峰值旁路的残余 mismatch，并比较了固定尺度加局部均值、全局缩放前后均值和 E2M1 归零统计。 [固定尺度旁路与缩放后均值](fp4_prescale_mean_followup.md)

四模型偏移实验比较了中位数、分位数中点和量化误差驱动校准。Full 与 decode 等权的共享通道均值，在独立复验中能进一步改善 decode 激活重建。 [每通道偏移统计](fp4_channel_offset_study.md)

[逐组 log-prob](results/fp4_scale_mean_logprobs.csv) · [跨组统计](results/fp4_scale_mean_logprob_rollup.csv) · [固定激活重建](results/fp4_scale_mean_reconstruction.csv) · [amax 来源](results/fp4_scale_mean_amax_sources.csv)

使用 [实验入口](../tools/study_fp4_scale_mean.py) 和 [结果汇总入口](../tools/summarize_fp4_scale_mean.py)。默认运行首轮，加 `--bypass-only` 运行峰值旁路，加 `--shape-control-only` 运行零附加行对照。独立复验使用 `--validation --count 16 --tokens 64`。安装和离线路径沿用[单卡回放说明](fp4_fixed_trajectory_baseline.md)，启用 `METIS_NATIVE_FP4_QUANTIZER=te`。原始轨迹、校准参数、分阶段激活统计和完整日志位于共享输出目录 `outputs/grpo/scale-mean-study-2026-12-05.14RFE5`。

本批 prefill 补测复用原独立复验的 `replay-inputs.pt`。[回放与重建脚本](../tools/study_nvfp4_prefill_fixed.py)通过 `--backend` 选择 Native 或 QDQ，用 `--residual-bound-only` 单独跑 prefill 残差定尺度分支。[汇总脚本](../tools/summarize_nvfp4_prefill_fixed.py)通过 `--residual-runs` 合并这一分支。主实验和残差对照的原始输出分别在 `outputs/grpo/nvfp4-prefill-fixed-2026-12-06.nKUt77` 和 `outputs/grpo/nvfp4-prefill-fixed-2026-12-06.nKUt77-residual`。
