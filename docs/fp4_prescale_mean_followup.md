# NVFP4 固定尺度旁路与缩放后均值的补充实验

在同一张卡的同一引擎内回放 Qwen2.5-0.5B-Instruct 和 Qwen3-0.6B-Base。沿用前一轮的独立复验轨迹，包括常规 DeepMath、长 DeepMath 和技术问答。六个模型与输入组合共 6,125 个有效 completion token。权重继续直接量化，W-SVD 关闭。

## 峰值通道旁路的 mismatch 来源

原方法把 16 个峰值通道从低精度激活矩阵移出。主路走固定全局 scale 的 packed FP4 GEMM，旁路用原始激活和反量化权重做 **FP32 GEMM**，两路相加后转回 BF16。本次明确关闭 TF32。

固定输入和权重，只改变矩阵高度时，两模型的主路均完全相等。FP32 旁路在 798,720 个投影结果中有 319,336 个元素不同，最大绝对差约 $9.54\times10^{-7}$。加回主路并转回 BF16 后仍有 48 个输出元素不同。把旁路改成每行固定顺序累加 16 项后，旁路和合并输出在这个对照中都完全相等。

| CSV `mode` | 旁路处理 | Mismatch P95 | Decode 对 BF16 的 MAE |
| --- | --- | ---: | ---: |
| `fp32_gemm` | 原 FP32 GEMM | 0.3843 | 0.1740 |
| `rowwise_fp32` | FP32 每行以相同顺序做 16 次乘加 | 0.0000 | 0.1766 |
| `mask_only` | 保留相同 FP4 主路，省去旁路修正，用于隔离来源 | 0.0000 | 13.6615 |

表中是六组原始统计量的中位数，mismatch 仍为同一 token 的 full 和 decode log-prob 绝对差。固定顺序的旁路使 **6,125 个 token 逐个相等**，对 BF16 的误差与原旁路接近。这个对照把本次 mismatch 的来源定位到了 **FP32 旁路求和对矩阵形状的依赖**。逐项乘加实现用于诊断，吞吐和融合方案待测。

[固定操作数结果](results/fp4_followup_bypass_frozen.csv) · [完整旁路回放](results/fp4_followup_bypass.csv)

## 全局缩放和归零的位置

NVFP4 的全局尺度 $g$ 是张量级 FP32 因子。将 $X$ 除以 $g$ 得到高精度的归一化值。本轮的显式实现用 FP32，原生 kernel 可以融合计算。随后，每 16 个元素共享一个以 E4M3 存储的局部尺度，块内每个元素各自舍入为 E2M1。小值若更接近 E2M1 的零，便在此处归零。E4M3 块尺度自身也可能舍入为零。 [NVIDIA NVFP4 格式说明](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.13/user-guide/features/low_precision_training/nvfp4/nvfp4.html)

我们读取了 TE 实际存储的码值和块尺度。对约 4.19 亿个有效 full-forward 激活元素，FP32 全局归一化未把任何非零值变成零，也未发现含非零操作数的块因 E4M3 块尺度归零。仅固定尺度时，**17.97%** 的元素是量化前非零、E2M1 舍入为零。固定 scale 后再做局部 mean，这一比例为 **15.25%**。首个增量 decode 中相应比例是 **17.68%** 和 **13.56%**。分母均为对应阶段全部有效激活元素。 [归零阶段明细](results/fp4_followup_zero_stages.csv)

## 均值在全局缩放前后计算

只要同一次计算使用相同的标量 $g$，并对相同 token 集合做算术平均，
$\operatorname{mean}(X/g)=\operatorname{mean}(X)/g$，所以
$X/g-\operatorname{mean}(X/g)=(X-\operatorname{mean}(X))/g$。
张量级缩放对峰值和均值乘以同一个系数，两者的相对大小保持不变。局部均值按调用中展平后的所有行计算，包括 padding。校准局部中心化尺度时，用独立校准样本的 full-forward 激活，先按调用减局部均值，再取每层的残差峰值。以下对照区分了尺度来源和减均值的顺序。

| CSV `mode` | 全局尺度的来源 | 均值怎么计算 |
| --- | --- | --- |
| `fixed` | 固定，来自校准集原始激活的峰值 | 直接量化激活 |
| `local_mean` | 动态，来自本次减均值后的残差峰值 | 从本次调用的所有 token 行算逐通道均值，按原 BF16 路径做减法 |
| `fixed_local_mean` | 固定，来自校准集的局部中心化残差峰值 | 每次调用各算各的局部均值，按 BF16 路径做减法 |
| `fixed_raw_local_mean` | 固定，来自校准集原始激活的峰值 | 每次调用各算各的局部均值，按 BF16 路径做减法 |
| `fixed_fp32_pre_local_mean` | 同一原始固定尺度 | FP32 算本次局部均值，先减后缩，再转 BF16 给量化器 |
| `fixed_prescale_local_mean` | 同一原始固定尺度 | 先在 FP32 缩放，再算本次局部均值并减掉，随后转 BF16 |
| `fixed_raw_mean_bias16` | 同一原始固定尺度 | 用共享校准向量，在原始 BF16 单位减绝对均值最大的 16 个通道 |
| `fixed_prescale_mean_bias16` | 同一原始固定尺度 | 先做 FP32 缩放，再减同一个共享向量的缩放值 $\mu/g$，随后转 BF16 |
| `rawscale_local_mean` | 动态，来自本次减均值之前的原始峰值 | 先在原始 BF16 路径减局部均值 |
| `prescale_local_mean` | 动态，来自本次减均值之前的原始峰值 | FP32 先缩放，再算本次局部均值并减掉，随后转 BF16 |

以下 mismatch 是六组绝对 log-prob 差 P95 的中位数。重建误差是在各模块上固定同一 BF16 激活，量化残差并补回均值之后，与原激活比较的相对 L2 中位数。Full 覆盖 72 项配对观测，decode 覆盖 288 项。

| 后端 | CSV `mode` | Full 重建误差 | Decode 重建误差 | Mismatch P95 |
| --- | --- | ---: | ---: | ---: |
| Native | `fixed` | 0.09206 | 0.09170 | 0.000 |
| Native | `fixed_local_mean` | 0.08557 | 0.07114 | 0.850 |
| Native | `fixed_fp32_pre_local_mean` | 0.08550 | 0.07116 | 0.817 |
| Native | `fixed_prescale_local_mean` | 0.08550 | 0.07116 | 0.853 |
| Native | `fixed_prescale_mean_bias16` | 0.08559 | 0.08490 | 0.000 |
| QDQ | `fixed` | 0.09394 | 0.09374 | 0.665 |
| QDQ | `fixed_local_mean` | 0.08766 | 0.07312 | 0.843 |
| QDQ | `fixed_fp32_pre_local_mean` | 0.08751 | 0.07304 | 6.549 |
| QDQ | `fixed_prescale_local_mean` | 0.08751 | 0.07304 | 0.879 |
| QDQ | `fixed_prescale_mean_bias16` | 0.08721 | 0.08662 | 0.594 |

固定 scale 加局部均值后，native 的逐项重建误差相对固定尺度基线，full 中位数降低 **5.6%**、decode 降低 **22.4%**。但 full 和 decode 当次计算出的局部均值不同，native 的 mismatch 回来了。

在匹配原始固定尺度和 FP32 计算的先减、先缩两组中，固定激活上逐项重建误差差值的中位数均为零，两种后端的最大差值也都小于 **0.000018**。端到端对有限精度路径更敏感，QDQ 的 `fixed_fp32_pre_local_mean` 在部分样本的 full 或 decode 重算中出现大误差，这一情况已保留在逐组结果中。缩放后减**共享** mean16 的 native 路径六组仍逐 token 一致，局部量化也有收益。上轮直接在原单位减共享均值，再按中心化数据校准尺度的 `fixed_mean_bias16` 同样实现了精确一致。当前结果支持共享校准统计量，重建收益集中在均值校正本身。

[全部重建汇总](results/fp4_followup_reconstruction.csv) · [端到端逐组结果及截幅率](results/fp4_followup_logprobs.csv)

### 重建汇总 CSV 的误差差值

这两列共用基准 `fixed_fp32_pre_local_mean`，即在原始单位以 FP32 求局部均值、先减均值再按固定的原始全局尺度缩放。对同一个模型、数据类别、层、后端和具体回放位置，分别计算当前模式和基准模式的相对 L2 重建误差 $e=\|\hat X-X\|_F/\|X\|_F$，再取 $d=|e_{\mathrm{mode}}-e_{\mathrm{baseline}}|$。

- `median_absolute_l2_difference_from_fp32_pre_local` 是该行所有配对观测的 $d$ 的中位数。
- `max_absolute_l2_difference_from_fp32_pre_local` 是相同配对集合中最大的 $d$。

例如 native decode 的 `fixed_prescale_local_mean` 有 288 个配对，中位差为 0，最大差为 $1.72\times10^{-5}$。这是两种方法**相对 L2 误差标量之间的绝对差**，绝对值不保留哪一方误差更低的信息。逐元素一致性需要另外比较两种方法重建的激活。CSV 的 `median_ratio_to_fixed` 使用另一基准 `fixed`，表示当前误差除以只固定尺度时的误差，再取配对中位数。

## 复现

[旁路定位脚本](../tools/probe_native_peak_bypass.py)、[均值顺序实验](../tools/study_nvfp4_prescale_mean.py)和[汇总工具](../tools/summarize_nvfp4_followups.py)复用前一轮的 `validation/<model>/replay-inputs.pt`。均值实验分别传 `--backend native` 和 `--backend qdq`。检查归零码值时使用 `--backend native --zero-stages-only`。环境沿用[单卡回放说明](fp4_fixed_trajectory_baseline.md)。原始日志、层间跟踪和逐捕获量化结果保存在 `outputs/grpo/nvfp4-followups.M2ggIA`。
