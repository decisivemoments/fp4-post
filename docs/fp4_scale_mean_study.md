# 固定 NVFP4 尺度与激活均值校正

## 实验设计

首轮覆盖七个本地模型。原四个模型为 Qwen2-0.5B-Instruct、Qwen2.5-0.5B-Instruct、Qwen3-0.6B-Base 和 Qwen2.5-Math-1.5B，补测 Qwen3-1.7B-Base、Qwen2.5-Math-7B Base 和 Qwen3-4B。每个模型覆盖三种输入，每种 12 条、最多生成 32 token。常规 DeepMath 来自 shard 1，长 DeepMath 来自 shard 2 中按字符长度筛过的样本，技术问答由本仓库文档片段构造。七个模型共 8,064 个有效 completion token。

独立复验覆盖 Qwen2.5-0.5B-Instruct、Qwen3-0.6B-Base、Qwen3-1.7B-Base、Qwen2.5-Math-7B Base 和 Qwen3-4B。每个模型每种输入 16 条，生成上限 64。复验换用 DeepMath shards 3 和 4，并使用不重叠的技术片段，共 15,213 个有效 completion token。校准始终使用 shard 0 的 12 条 DeepMath 和另一组 12 条技术片段。补测复用存档的原始题面、顺序和校准样本，逐项核对了首轮、复验、旁路和零附加行的校准向量及上限相同。旁路、零附加行与首轮的回答 token 和有效掩码也完全相同。Qwen3-4B 的独立复验与下文从本批 prefill 定尺度的回放使用同一批回答 token。

Qwen3-0.6B 的首轮和旁路复跑重现了原轨迹及全部已有指标，用于补齐原 CSV 中 63 行的 `mismatch_max` 和 `near_exact_fraction`。独立复验沿用原结果。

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
| Full 对 BF16 的 MAE | 量化 `full` 和纯 BF16 `full` 的 log-prob 绝对差 | 对所有有效 token 取平均 | `full_bf16_mae` |
| 最大 mismatch | 同一配置的 `full` 和 `decode` 的 log-prob 绝对差 | 取所有有效 token 中的最大值 | `mismatch_max` |
| 近似相等比例 | 同一配置的 `full` 和 `decode` 的 log-prob 绝对差 | 绝对差小于 $10^{-5}$ 的有效 token 占比 | `near_exact_fraction` |

两份逐组 log-prob CSV 都在原始 MAE 后附上 `decode_bf16_mae_ratio_to_direct` 和 `full_bf16_mae_ratio_to_direct`。分母为同一实验阶段、模型、输入组及后端的 direct FP4 路径对应的 MAE。比值小于 1 表示量化路径更接近 BF16。纯 BF16 参考行的分母为 0，比值留空。

下表汇总独立复验的五个模型与三类输入，共 15 组。先在每组内算出原始指标，再除以同模型、同输入、同后端的 `direct` 指标，最后取配对比值的中位数。`direct` 使用动态张量级 scale 并直接量化激活，因此作为分母对应 1.000。显示为 0.000 的格子按表格精度舍入，逐 token 是否完全相等由原始差异最大值确认。

Native（CSV 中 `native`）使用 TE 打包 NVFP4 并执行原生 FP4 GEMM。QDQ（CSV 中 `qdq`）模拟量化与反量化，再用 BF16 计算主矩阵乘。各行的 `mode` 对应上方术语表。带 `fixed_` 的配置固定张量级 scale，仍逐块计算块尺度。

| 后端与配置 | CSV `mode` | Mismatch P95 比值 | Mismatch P99 比值 | Decode BF16 MAE 比值 | Full BF16 MAE 比值 |
| --- | --- | ---: | ---: | ---: | ---: |
| Native 固定尺度 | `fixed` | 0.000 | 0.000 | 1.012 | 0.984 |
| Native 全通道共享 mean | `mean_all` | 0.918 | 0.917 | 0.994 | 0.994 |
| Native 最大绝对均值 16 通道 | `mean_bias16` | 0.980 | 0.984 | 0.986 | 0.974 |
| Native 固定尺度＋最大绝对均值 16 通道 | `fixed_mean_bias16` | 0.000 | 0.000 | 0.962 | 0.957 |
| Native 固定尺度＋峰值 16 通道高精度旁路 | `fixed_peak_bypass16` | 0.524 | 0.616 | 0.909 | 0.892 |
| QDQ 固定尺度 | `fixed` | 0.830 | 0.909 | 1.006 | 1.004 |
| QDQ 全通道共享 mean | `mean_all` | 0.983 | 0.961 | 0.968 | 1.003 |
| QDQ 最大绝对均值 16 通道 | `mean_bias16` | 0.976 | 0.972 | 0.962 | 0.942 |
| QDQ 固定尺度＋最大绝对均值 16 通道 | `fixed_mean_bias16` | 0.785 | 0.828 | 0.952 | 0.949 |
| QDQ 固定尺度＋峰值 16 通道高精度旁路 | `fixed_peak_bypass16` | 0.727 | 0.755 | 0.871 | 0.875 |

Native 独立复验中，固定尺度和固定尺度加 mean16 的逐 token 差异最大值均为 **0**，各覆盖五个模型的全部 15,213 个有效 token。首轮七个模型的 21 组中，两种配置的 P95 与 P99 均下降，各有 9/21 组的 P99 为 0。五个模型的 15 组零附加行对照中，QDQ 和 Native 的 P95、P99 及 BF16 MAE 均与普通 direct 一致。QDQ 独立复验中，固定尺度加 mean16 的配对 P95/P99 为 direct 的 0.785 / 0.828。

**截幅率**（`clip_fraction`）是固定尺度回放中，量化前绝对值超过校准上限的激活残差元素占比。ppm 表示每百万个元素中的个数。独立复验中，两个后端合计的最大截幅率分别为固定尺度 1.9 ppm、固定尺度加 mean16 2.3 ppm、固定尺度加峰值旁路 31.8 ppm。旁路保留 16 个激活通道的原始值，用反量化后的同一 FP4 权重在 FP32 补回，因而比将这些通道的均值补回更贵。首轮中，**在每次调用内重新估计全通道 mean** 的 QDQ P95 比值为 1.115，21 组中有 4 组改善。

### 独立校准的逐模型复验

每个模型用三类输入分别与同后端 direct 配对。比值取三组中位数。Native mismatch 最大值是三个输入组中最大的原始 log-prob 绝对差。

| 模型 | CSV `mode` | Native mismatch 最大值 | Native Decode / Full BF16 MAE 比值 | QDQ Mismatch P95 / P99 比值 | QDQ Decode / Full BF16 MAE 比值 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | `fixed` | 0 | 1.037 / 1.057 | 0.848 / 0.927 | 1.008 / 1.060 |
| Qwen2.5-0.5B-Instruct | `fixed_mean_bias16` | 0 | 0.948 / 0.922 | 0.821 / 0.863 | 0.958 / 1.003 |
| Qwen2.5-0.5B-Instruct | `fixed_peak_bypass16` | 2.2831 | 0.922 / 0.892 | 0.784 / 0.886 | 0.858 / 0.939 |
| Qwen3-0.6B-Base | `fixed` | 0 | 0.907 / 0.947 | 0.812 / 0.706 | 0.974 / 1.004 |
| Qwen3-0.6B-Base | `fixed_mean_bias16` | 0 | 0.916 / 0.860 | 0.745 / 0.783 | 0.932 / 0.926 |
| Qwen3-0.6B-Base | `fixed_peak_bypass16` | 2.704 | 0.843 / 0.839 | 0.657 / 0.655 | 0.880 / 0.844 |
| Qwen3-1.7B-Base | `fixed` | 0 | 0.941 / 0.939 | 0.810 / 0.790 | 1.020 / 0.980 |
| Qwen3-1.7B-Base | `fixed_mean_bias16` | 0 | 0.970 / 0.968 | 0.748 / 0.763 | 0.914 / 0.949 |
| Qwen3-1.7B-Base | `fixed_peak_bypass16` | 1.7366 | 0.863 / 0.877 | 0.685 / 0.755 | 0.876 / 0.875 |
| Qwen2.5-Math-7B | `fixed` | 0 | 1.020 / 1.053 | 0.796 / 0.708 | 0.924 / 0.933 |
| Qwen2.5-Math-7B | `fixed_mean_bias16` | 0 | 0.958 / 1.011 | 0.773 / 0.671 | 0.952 / 0.922 |
| Qwen2.5-Math-7B | `fixed_peak_bypass16` | 1.3861 | 0.986 / 1.025 | 0.743 / 0.631 | 0.860 / 0.837 |
| Qwen3-4B | `fixed` | 0 | 1.012 / 0.958 | 0.996 / 1.002 | 1.006 / 0.932 |
| Qwen3-4B | `fixed_mean_bias16` | 0 | 1.071 / 1.034 | 1.042 / 1.060 | 0.996 / 1.005 |
| Qwen3-4B | `fixed_peak_bypass16` | 5.003 | 0.968 / 0.930 | 0.942 / 0.881 | 0.800 / 0.905 |

Qwen3-0.6B、Qwen3-1.7B 和 Math-7B 在首轮使用 Native 固定尺度时，最大差异分别为 0.901、0.758 和 0.183。加共享 mean16 后分别为 0.882、0.135 和 0.383。三个模型在独立复验的这两种配置下均逐 token 相等。在独立复验中，相比只固定尺度，加入 mean16 后 Qwen3-0.6B 的 full BF16 MAE 和 Math-7B 的两项 BF16 MAE 均下降，Qwen3-1.7B 的两项比值均上升。

Qwen3-4B 的首轮 Native 最大差异为 1.552（固定尺度）和 1.302（固定尺度加 mean16），独立复验中两组均为 0。独立复验加入 mean16 后，Decode / Full BF16 MAE 分别为 direct 的 1.071 / 1.034。固定尺度加峰值旁路的两项比值为 0.968 / 0.930，最大 mismatch 为 5.003。

### 从本批 prefill 获取固定尺度

回放覆盖 Qwen2.5-0.5B-Instruct、Qwen3-0.6B-Base、Qwen3-1.7B-Base、Qwen3-4B、Qwen2.5-Math-1.5B Base 和 Qwen2.5-Math-7B Base。六个模型共用三组原始 prompt，每组 16 条。`deepmath` 是从 DeepMath 的 03 分片随机抽取的数学题，`deepmath_long` 是从 04 分片抽样后按 prompt 字符数排序选出的长题，`technical` 是根据仓库里的两份技术文档生成的英文解释问答。各 checkpoint 用自身 tokenizer 和 BF16 贪心生成固定轨迹，最多 64 个新 token，共有 18,269 个有效 completion token。Qwen3-4B 的 48 条回答均达到 64 token 上限。

回放先做该配置自身的 prefill，再走 KV-cache decode，最后用同一份 prefill 统计量做 full-forward。每个线性投影从当前批 prefill 的输入取峰值，固定一级 scale 到该批回放结束。主表从原始 prefill 激活取峰值，补充对照在 prefill 先减 mean 再取峰值。两套固定尺度的二级块尺度都实时计算，超出 prefill 校准范围的残差会截幅。

| CSV `mode` 的命名 | 一级 scale 来源 | 均值来源 |
| --- | --- | --- |
| `prefill_fixed` | 本批原始 prefill | 直接量化激活 |
| `prefill_fixed_prefill_mean_{k}` | 本批原始 prefill | 用 prefill 有效 token 算一次并共享 |
| `prefill_fixed_local_mean_{k}` | 本批原始 prefill | 每次线性层调用各算各的 |
| `dynamic_local_mean_{k}` | 本次调用减均值后的残差 | 每次线性层调用各算各的 |
| `prefill_residual_fixed_prefill_mean_{k}` | 本批 prefill 减共享均值后的残差 | 用 prefill 有效 token 算一次并共享 |
| `prefill_residual_fixed_local_mean_{k}` | 本批 prefill 减当次局部均值后的残差 | 每次线性层调用各算各的 |

`{k}` 取 `all`、`16`、`32`、`64`。数字表示按绝对均值排序选出的通道数，实际减去带符号均值。局部均值使用该次调用传入的所有行，包括 padding，Top-K 通道也在每次调用重新选。共享均值和补偿保持整批固定。取峰值时包含实际进入量化器的 padding 行，与原实验的校准峰值口径一致。

Mismatch P95/P99 来自同一回答 token 的 FP4 full 与 decode log-prob 绝对差。Decode / Full BF16 MAE 分别以相同路径上的 BF16 log-prob 为参照。四项指标都先按该模型、输入和后端的 direct FP4 指标归一化，再取 18 组中位数。比值低于 1 表示读数小于配对 direct。Native 相等 token 数直接汇总原始差异等于 0 的 token，分母是 18,269。

| CSV `mode` | Native P95 / P99 比值 | Native Decode / Full BF16 MAE 比值 | Native 相等 token 数 | QDQ P95 / P99 比值 | QDQ Decode / Full BF16 MAE 比值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prefill_fixed` | 0.000 / 0.000 | 0.996 / 0.969 | 18,269 | 0.833 / 0.926 | 1.004 / 1.003 |
| `prefill_fixed_prefill_mean_all` | 0.000 / 0.000 | 1.090 / 1.042 | 18,269 | 0.775 / 0.822 | 0.981 / 0.967 |
| `prefill_fixed_prefill_mean_16` | 0.000 / 0.000 | 1.025 / 0.991 | 18,269 | 0.777 / 0.882 | 0.959 / 0.981 |
| `prefill_fixed_prefill_mean_32` | 0.000 / 0.000 | 0.979 / 0.957 | 18,222 | 0.819 / 0.842 | 0.969 / 0.962 |
| `prefill_fixed_prefill_mean_64` | 0.000 / 0.000 | 1.027 / 0.990 | 18,207 | 0.790 / 0.873 | 0.957 / 0.992 |
| `prefill_fixed_local_mean_all` | 1.036 / 1.057 | 0.992 / 1.062 | 856 | 1.167 / 1.223 | 0.922 / 1.036 |
| `prefill_fixed_local_mean_16` | 0.965 / 1.100 | 0.943 / 0.957 | 843 | 0.999 / 1.099 | 0.942 / 0.953 |
| `prefill_fixed_local_mean_32` | 0.996 / 1.038 | 0.984 / 1.003 | 855 | 1.016 / 1.107 | 0.952 / 0.959 |
| `prefill_fixed_local_mean_64` | 0.995 / 0.926 | 1.001 / 0.997 | 848 | 1.078 / 1.062 | 0.947 / 0.959 |
| `dynamic_local_mean_all` | 1.058 / 1.099 | 0.989 / 1.003 | 814 | 1.232 / 1.252 | 0.963 / 1.036 |
| `dynamic_local_mean_16` | 0.986 / 1.002 | 0.920 / 0.966 | 858 | 1.029 / 1.042 | 0.923 / 0.953 |
| `dynamic_local_mean_32` | 0.993 / 1.002 | 0.967 / 0.987 | 867 | 1.091 / 1.106 | 0.947 / 0.970 |
| `dynamic_local_mean_64` | 0.999 / 1.054 | 0.980 / 0.969 | 869 | 1.112 / 1.096 | 0.961 / 0.920 |

Native 只固定尺度、加共享全通道 mean、加共享 Top-16 mean 这三组均在六个模型上逐 token 相等。共享 Top-32 和 Top-64 的 P95/P99 比值中位数也为 0，仍分别有 47 和 62 个 token 的 log-prob 不同，均来自 Qwen2.5-0.5B-Instruct。QDQ 加共享 Top-16 后，配对 mismatch P95/P99 的中位数仍为 direct 的 0.777 / 0.882。固定尺度加局部 Top-16 mean 的 Native Decode BF16 MAE 降到 direct 的 0.943，mismatch P95/P99 比值为 0.965 / 1.100。

#### 用 prefill 残差的峰值定尺度

下面八组固定的是 prefill 减去当次对应均值后残差的峰值，其他设置沿用上表。

| CSV `mode` | Native P95 / P99 比值 | Native Decode / Full BF16 MAE 比值 | Native 相等 token 数 | QDQ P95 / P99 比值 | QDQ Decode / Full BF16 MAE 比值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prefill_residual_fixed_prefill_mean_all` | 0.000 / 0.000 | 0.985 / 0.988 | 18,256 | 0.827 / 0.905 | 0.956 / 1.012 |
| `prefill_residual_fixed_prefill_mean_16` | 0.000 / 0.000 | 1.049 / 0.966 | 18,269 | 0.767 / 0.845 | 0.960 / 0.964 |
| `prefill_residual_fixed_prefill_mean_32` | 0.000 / 0.000 | 1.001 / 0.980 | 18,269 | 0.791 / 0.855 | 0.976 / 0.988 |
| `prefill_residual_fixed_prefill_mean_64` | 0.000 / 0.000 | 1.021 / 0.978 | 18,269 | 0.835 / 0.797 | 0.976 / 0.987 |
| `prefill_residual_fixed_local_mean_all` | 1.106 / 1.127 | 0.968 / 1.040 | 828 | 1.248 / 1.210 | 0.960 / 1.028 |
| `prefill_residual_fixed_local_mean_16` | 1.004 / 1.050 | 0.945 / 0.998 | 855 | 1.037 / 1.026 | 0.946 / 0.948 |
| `prefill_residual_fixed_local_mean_32` | 0.971 / 1.035 | 0.953 / 0.985 | 856 | 1.062 / 1.056 | 0.949 / 0.960 |
| `prefill_residual_fixed_local_mean_64` | 0.970 / 0.986 | 0.972 / 0.952 | 865 | 1.059 / 1.119 | 0.972 / 0.958 |

用残差定尺度后，Native 共享 Top-16、Top-32、Top-64 在六个模型上都逐 token 相等。共享全通道 mean 的 13 个差异 token 来自 Qwen2.5-0.5B-Instruct 的技术问答。加入 Qwen3-4B 后，共享 Top-32 的整体 Decode / Full BF16 MAE 比值从 0.965 / 0.966 变为 1.001 / 0.980，分别有 9/18 和 10/18 个模型与输入组合较 direct 下降。Qwen3-4B 在这个配置下的两个比值为 1.206 / 1.097。

#### 逐模型的 Native 结果

相等 token 数按「只固定原始尺度 / 原始尺度加共享 Top-16 mean / 残差定尺度加共享 Top-16 mean」排列。后三列为各配置的 Decode / Full BF16 MAE 比值，先在模型内按同一输入组的 direct 归一化，再取三组中位数。

| 模型 | 有效 token | Native 相等 token 数 | 只固定原始尺度 | 原始尺度加共享 Top-16 mean | 残差尺度加共享 Top-16 mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 3,053 | 3,053 / 3,053 / 3,053 | 1.034 / 1.004 | 1.028 / 1.001 | 1.054 / 1.020 |
| Qwen3-0.6B-Base | 3,072 | 3,072 / 3,072 / 3,072 | 0.997 / 0.992 | 1.028 / 0.950 | 1.045 / 0.932 |
| Qwen3-1.7B-Base | 3,031 | 3,031 / 3,031 / 3,031 | 0.973 / 0.969 | 0.990 / 0.959 | 0.938 / 0.901 |
| Qwen2.5-Math-1.5B | 3,056 | 3,056 / 3,056 / 3,056 | 0.996 / 0.963 | 1.047 / 0.953 | 1.156 / 1.043 |
| Qwen2.5-Math-7B | 2,985 | 2,985 / 2,985 / 2,985 | 0.968 / 1.018 | 1.022 / 1.059 | 1.067 / 1.106 |
| Qwen3-4B | 3,072 | 3,072 / 3,072 / 3,072 | 0.995 / 0.922 | 1.034 / 1.053 | 1.075 / 0.919 |

残差尺度加共享 Top-16 在 Qwen3-1.7B-Base 上的 Decode / Full BF16 MAE 比值均小于 1，在两个 Math Base 上均大于 1。Qwen3-4B 用原始 prefill 尺度加共享 Top-16 时，两项比值为 1.034 / 1.053。改用残差尺度后，两项比值为 1.075 / 0.919。两个配置都在 Qwen3-4B 的 3,072 个 token 上保持 full 与 decode 一致，Native direct 有 774 个相等 token。Qwen3-4B 的 QDQ 在原始 prefill 尺度加共享 Top-16 时，mismatch P95/P99 为同后端 direct 的 0.894 / 0.966。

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

在首轮每个模型的首、中、末层，各选 q、o、gate、down 四个线性层输入，用同一个 BF16 checkpoint 捕获。每组记录 full、prefill 和四个 decode 位置的激活峰值及其通道和 token 来源。七个模型共得到 252 个 full 矩阵。

- full 的 amax 除以四个 decode 位置 amax 的中位数，再在 252 组取中位数，结果为 **1.91×**。full 对 prefill 的比值中位数为 **1.00×**。四种线性层输入中，down_proj 的 full 对 decode 比值中位数最大，为 **2.26×**。
- full 的峰值出现在非 padding prompt 上 **218/252**，出现在 padding 上 **7/252**，其余 **27/252** 出现在 completion。88 个峰值对应特殊 token。prompt 占矩阵的大部分行，此统计描述峰值位置，token 类型的富集还需按出现频率归一化。
- 峰值通道落在校准集 **top16 峰值通道**中的有 **223/252**，落在 **top16 绝对均值通道**中的有 **141/252**。移除当下最大通道使全局 amax 中位数下降 **16.2%**，减共享均值使它中位数下降 **3.0%**。当下峰值通道的校准绝对均值为该峰值的 **3.9%**（中位数）。
- 一个反复出现的实例是 Qwen3-0.6B 第 27 层 gate_proj 输入的通道 1。三种输入都由 `<|im_start|>` 打出 **640** 的峰值，校准均值只有 **7.5**。在技术输入中，full/prefill 的峰值约是所采样 decode 位置典型值的 **9.98×**。这个通道的均值会调整日常分量，尖峰仍会决定全局 scale。

## Mean 对量化本身的作用

下表固定 BF16 激活输入，量化后按配置补回均值，再与原始 BF16 激活比较。在 12 个模块和三种输入上逐项与 direct 配对。下降比例用配对相对 L2 误差比值的中位数计算。表为 native，QDQ 方向一致。

| 比较 | 首轮 full（降幅、改善组数） | 独立复验 full（降幅、改善组数） |
| --- | --- | --- |
| 全通道共享 mean | 8.5%，233/252 | 8.6%，167/180 |
| 最大绝对均值 16 通道 | 5.0%，245/252 | 5.0%，177/180 |
| 最大峰值 16 通道减 mean | 2.5%，223/252 | 未复验 |
| 固定尺度 | 0.0%，85/252 | 0.0%，52/180 |
| 固定尺度＋峰值 16 通道旁路 | 9.5%，237/252 | 10.6%，163/180 |

从一个激活通道减去它在校准集上的均值，可减少该通道以零为原点的平均平方能量；重建时将同一均值补回，近似误差来自残差量化。若只允许选固定数量的通道，按绝对均值排序可最大化校准集上被移除的均值能量。量化网格由块极值与尺度舍入共同决定，因此减少均值能量能改善许多块的重建，同时仍可能留有尖峰和端到端误差。

这组结果支持将 **共享固定 scale** 用于训推一致性，将 **按绝对均值选通道的 mean16** 用于降低量化误差。第一轮 GRPO 候选可固定权重路径并比较 direct、固定 scale、固定 scale 加 mean16。峰值旁路作为精度上限及机制对照。这里没有做 GRPO 更新，跨引擎、真实在线采样概率和梯度 mean 仍需单独验证。

### 本批 prefill 固定尺度的重建误差

冻结 BF16 模型，捕获同一个批次的 prefill 激活和待量化激活。在相同激活上测试尺度与均值，补回均值后比较相对 L2。每个矩阵的误差除以匹配的 direct FP4 误差，再取中位数。每种后端和配方各有 216 个 full 配对矩阵和 864 个 decode 配对矩阵，覆盖六个模型和三组输入。单独的 prefill、误差绝对值和改善观测数见 CSV。

| CSV `mode` | Native Full | Native Decode | QDQ Full | QDQ Decode |
| --- | ---: | ---: | ---: | ---: |
| `prefill_fixed` | 1.000 | 1.001 | 1.000 | 1.000 |
| `prefill_fixed_prefill_mean_all` | 0.915 | 0.927 | 0.916 | 0.928 |
| `prefill_fixed_prefill_mean_16` | 0.952 | 0.955 | 0.954 | 0.955 |
| `prefill_fixed_prefill_mean_32` | 0.940 | 0.946 | 0.942 | 0.947 |
| `prefill_fixed_prefill_mean_64` | 0.932 | 0.942 | 0.934 | 0.943 |
| `prefill_fixed_local_mean_all` | 0.944 | 0.779 | 0.945 | 0.784 |
| `prefill_fixed_local_mean_16` | 0.957 | 0.904 | 0.958 | 0.907 |
| `prefill_fixed_local_mean_32` | 0.947 | 0.884 | 0.948 | 0.887 |
| `prefill_fixed_local_mean_64` | 0.944 | 0.862 | 0.946 | 0.865 |
| `dynamic_local_mean_all` | 0.943 | 0.778 | 0.943 | 0.782 |
| `dynamic_local_mean_16` | 0.955 | 0.905 | 0.957 | 0.905 |
| `dynamic_local_mean_32` | 0.946 | 0.884 | 0.949 | 0.886 |
| `dynamic_local_mean_64` | 0.944 | 0.861 | 0.946 | 0.864 |
| `prefill_residual_fixed_prefill_mean_all` | 0.915 | 0.929 | 0.916 | 0.930 |
| `prefill_residual_fixed_prefill_mean_16` | 0.951 | 0.955 | 0.953 | 0.956 |
| `prefill_residual_fixed_prefill_mean_32` | 0.940 | 0.946 | 0.942 | 0.948 |
| `prefill_residual_fixed_prefill_mean_64` | 0.930 | 0.942 | 0.934 | 0.944 |
| `prefill_residual_fixed_local_mean_all` | 0.944 | 0.779 | 0.944 | 0.783 |
| `prefill_residual_fixed_local_mean_16` | 0.956 | 0.903 | 0.958 | 0.905 |
| `prefill_residual_fixed_local_mean_32` | 0.946 | 0.884 | 0.948 | 0.887 |
| `prefill_residual_fixed_local_mean_64` | 0.944 | 0.861 | 0.945 | 0.864 |

只固定原始 prefill 尺度对局部重建影响很小。Native 再加共享全通道 mean，full 和 decode 的重建误差中位数分别下降约 8.5% 和 7.3%，加共享 Top-16 mean 则分别下降约 4.8% 和 4.5%。全通道局部均值让 decode 重建误差下降约 22%，同时仍有端到端 mismatch。

局部相对 L2 测量冻结的 BF16 激活经过一次量化后的误差，整模型 MAE 衡量误差经过所有层后对单个回答 token 的 log-prob 影响。使用原始 prefill 尺度加共享 Top-16 时，Math-7B 的这两项 decode 比值为 0.968 / 1.022，Qwen3-4B 为 0.971 / 1.034。

[逐配置重建误差及比较次数](results/fp4_prefill_reconstruction.csv)

## 复现和数据

另有补充对照定位了 FP32 峰值旁路的残余 mismatch，并比较了固定尺度加局部均值、全局缩放前后均值和 E2M1 归零统计。 [固定尺度旁路与缩放后均值](fp4_prescale_mean_followup.md)

四模型偏移实验比较了中位数、分位数中点和量化误差驱动校准。Full 与 decode 等权的共享通道均值，在独立复验中能进一步改善 decode 激活重建。 [每通道偏移统计](fp4_channel_offset_study.md)

[逐组 log-prob](results/fp4_scale_mean_logprobs.csv) · [跨组统计](results/fp4_scale_mean_logprob_rollup.csv) · [固定激活重建](results/fp4_scale_mean_reconstruction.csv) · [amax 来源](results/fp4_scale_mean_amax_sources.csv)

使用 [实验入口](../tools/study_fp4_scale_mean.py) 和 [结果汇总入口](../tools/summarize_fp4_scale_mean.py)。默认运行首轮，加 `--bypass-only` 运行峰值旁路，加 `--shape-control-only` 运行零附加行对照。独立复验使用 `--validation --count 16 --tokens 64`。用 `--prompts-from` 指向相应阶段存档的 `replay-inputs.pt`，复用其中的校准题和回放题。安装和离线路径沿用[单卡回放说明](fp4_fixed_trajectory_baseline.md)，启用 `METIS_NATIVE_FP4_QUANTIZER=te`。初始输出位于 `outputs/grpo/scale-mean-study-2026-12-05.14RFE5`，Qwen3-1.7B 和 Math-7B 的补测位于 `outputs/grpo/scale-mean-study-2026-12-07-extension.BqjyNd`，Qwen3-4B 位于 `outputs/grpo/scale-mean-study-2026-12-07-qwen3-4b.tPRabd`。汇总时以初始输出为主目录，依次用 `--additional-runs` 传入补测目录。

本批 prefill 补测复用原独立复验的 `replay-inputs.pt`。新增模型使用 [轨迹生成脚本](../tools/study_fp4_scale_mean.py) 的 `--trajectories-from` 和 `--tokens 64`，沿用同一批 prompt 的内容及顺序。[回放与重建脚本](../tools/study_nvfp4_prefill_fixed.py) 通过 `--backend` 选择 Native 或 QDQ，用 `--residual-bound-only` 运行残差定尺度分支。原两模型的主实验和残差对照分别位于 `outputs/grpo/nvfp4-prefill-fixed-2026-12-06.nKUt77` 和 `outputs/grpo/nvfp4-prefill-fixed-2026-12-06.nKUt77-residual`。Qwen3-1.7B-Base 和两个 Math Base 的轨迹、主实验与残差对照位于 `outputs/grpo/nvfp4-prefill-fixed-2026-12-07.WrNwnX`。Qwen3-4B 的输出位于 `outputs/grpo/nvfp4-prefill-fixed-2026-12-07-qwen3-4b.X9fPoR`，同样使用 `trajectories/`、`main/` 和 `residual/` 子目录。[汇总脚本](../tools/summarize_nvfp4_prefill_fixed.py) 以两份旧输出和可重复传入的 `--additional-runs`、`--additional-residual-runs` 指定的新输出生成三张 CSV。
