# NVFP4 每通道偏移统计与激活重建误差

## 样本与比较口径

首轮覆盖 Qwen2-0.5B-Instruct、Qwen2.5-0.5B-Instruct、Qwen3-0.6B-Base、Qwen2.5-Math-1.5B。用同一批独立校准 prompts 拟合每个模型的偏移，再在常规 DeepMath、长 DeepMath、技术问答回放上评测。每个模型取首、中、末层各四个投影（q_proj、o_proj、gate_proj、down_proj）。Qwen2.5-0.5B 和 Qwen3-0.6B 另用独立的 64-token 回放复验。复验包括 72 个 full 矩阵、288 个 decode 矩阵，来自每批的四个增量位置，以及单列的 prefill 矩阵。排除 padding 后计算重建误差。

保持输入为同一份 BF16 激活 $X$。每个配置应用预先校准的偏移 $c$，对残差 $X-c$ 做 NVFP4 量化并反量化，然后补回 $c$。报告相对 L2 重建误差 $\|\hat X-X\|_F/\|X\|_F$，以及固定投影权重、各层抽 32 个输出通道的投影误差。Native 用 TE 量化器，QDQ 用仓库的量化模拟。分别测试按原始激活校准的固定全局尺度（`fixed_raw`），以及随当前残差重算的动态尺度（`dynamic`）。所有模式都保持每 16 元素的块量化。这里的读数来自冻结激活，尚未检验端到端 mismatch 和 GRPO 收益。

## 各统计量与校准方法

| CSV `offset` | 每通道偏移的定义 |
| --- | --- |
| `direct` | 偏移为 0 |
| `mean` / `median` | 独立校准集的算术均值 / 中位数 |
| `trimmed_mean_5pct` | 剔除低于 P05 和高于 P95 的值后求均值 |
| `midpoint_p05_p95` / `midpoint_p01_p99` | 用相应上下分位数的中点 |
| `midrange` | 校准集的最小值与最大值的中点 |
| `mean_midpoint_blend` | mean 与 P01/P99 中点等权平均 |
| `mean_bias16` | 只使用绝对均值最大的 16 个通道的带符号均值 |
| `residual_mean4` | 从 mean 出发，四轮把校准集上的带符号重建残差 $X-\hat X$ 的均值加回偏移 |
| `block_search` | 用校准集的实际 NVFP4 MSE 为每个 16 通道块选一个偏移向量。候选包括简单统计量和四轮残差修正 |
| `block_search16` | 至多从 16 个不同量化块各选一个通道。以实际 MSE 降幅选通道，在该通道上用 mean 或 dense block search 的偏移 |
| `decode_mean` / `decode_residual_mean4` | 用校准轨迹的四个增量位置估计 mean / 再做四轮残差修正 |
| `phase_balanced_mean` / `phase_balanced_residual_mean4` | Full 和 decode 两阶段各占一半权重。先求两阶段均值的平均，需要时再按相同权重做四轮残差修正。最终共享一份偏移向量 |

若暂时固定一轮量化后的残差 $\hat R$，使 $\|X-\hat R-c\|_F^2$ 最小的通道偏移就是 $\operatorname{mean}(X-\hat R)$。残差均值修正用这个解更新下一轮，再重新量化。它保留了与普通静态 mean 相同的推理表示。

极值中点是 Outlier Suppression+ 使用过的通道移位。这里单独考察这一统计量在 NVFP4 上的作用。另外，按量化后重建误差拟合校准参数与 OmniQuant 的方法方向相关。 [Outlier Suppression+](https://aclanthology.org/2023.emnlp-main.102/) · [OmniQuant](https://arxiv.org/abs/2308.13137)

## 算术均值、稳健位置统计量与量化残差修正

表中每一格先对同一个 held-out 矩阵计算重建误差相对基准的比值，再对所有矩阵取中位数。密集偏移的基准是 `mean`，稀疏 `block_search16` 的基准是 `mean_bias16`。下表为 native、固定原始 scale、独立复验。

| 偏移 | Full 误差比 | Decode 误差比 | Full 改善观测 |
| --- | ---: | ---: | ---: |
| `direct` | 1.0895 | 1.0950 | 3/72 |
| `median` | 1.0003 | 1.0001 | 32/72 |
| `trimmed_mean_5pct` | 0.9995 | 0.9988 | 50/72 |
| `midpoint_p05_p95` | 1.0188 | 1.0233 | 1/72 |
| `midpoint_p01_p99` | 1.1449 | 1.1764 | 0/72 |
| `midrange` | 1.3200 | 1.3444 | 0/72 |
| `residual_mean4` | 0.9962 | 0.9988 | 71/72 |
| `block_search` | 0.9953 | 0.9983 | 65/72 |
| `block_search16` | 1.0006 | 1.0029 | 30/72 |

四模型首轮和 QDQ 复验方向一致。四轮残差修正在四模型 native 固定尺度的 full 阶段改善了 143/144 个观测，独立复验仍改善了 71/72 个，误差中位数只比 mean 低约 **0.38%**。逐块搜索相近，稀疏搜索未稳定超越现有 mean16。

48 个校准层的通道统计也解释了部分结果。逐通道的 $|\mathrm{mean}-\mathrm{median}|/\mathrm{RMS}$ 先按层取中位数，再跨层取中位数，约为 **0.050**。峰值最高的 16 个通道上，$|\mathrm{mean}|/\mathrm{peak}$ 的对应中位数是 **0.064**。典型中心位置与中位数相近，峰值通道上的尖峰却远大于持久偏移。极值中点在独立复验的 full 矩阵中把残差峰值中位数压到了原来的 **71.1%**，而重建误差比 mean 高 **32.0%**。把偏移拉向少数尖峰会让大量普通激活远离原本的中心。进位时共享块尺度也会受同块其他通道影响，因此最大值和 E2M1 归零率都只覆盖量化误差的一部分。

## 让校准统计包含 decode

在原校准 prompts 上另外捕获四个 decode 位置，其余评测保持不变。Decode 和 full 分别估计后各占半权，校准完成后两个阶段共用最终偏移。下表以只看 full 校准数据的 `mean` 为共同基准，仍是独立复验、固定原始 scale 的配对中位数。

| 后端 | 偏移 | Full 误差比 | Decode 误差比 | Decode 投影误差比 | Decode 改善观测 |
| --- | --- | ---: | ---: | ---: | ---: |
| Native | `decode_mean` | 1.0230 | 0.9810 | 0.9713 | 188/288 |
| Native | `phase_balanced_mean` | 1.0041 | 0.9790 | 0.9793 | 226/288 |
| Native | `phase_balanced_residual_mean4` | 1.0018 | 0.9762 | 0.9700 | 245/288 |
| QDQ | `phase_balanced_mean` | 1.0044 | 0.9789 | 0.9764 | 224/288 |
| QDQ | `phase_balanced_residual_mean4` | 1.0017 | 0.9756 | 0.9682 | 241/288 |

Native 的阶段等权均值让 decode 重建误差中位数下降 **2.1%**，加入残差修正后下降 **2.4%**，对应 full 上升约 **0.18%**。两种模型各自的 decode 中位数都改善，动态尺度下也有类似收益。单看 decode 校准会让 full 误差上升约 2%。因此若只需要一个容易解释的通道统计量，现有数据支持先用 $(\mu_\mathrm{full}+\mu_\mathrm{decode})/2$。量化残差修正可以进一步提高覆盖面，仍然只保存一份静态偏移。

## 复现与结果

[实验脚本](../tools/study_nvfp4_channel_offsets.py)读取上一轮的 `replay-inputs.pt`，复验用 `--validation` 指定独立回放，阶段均衡补测追加 `--phase-calibration`。[汇总脚本](../tools/summarize_nvfp4_channel_offsets.py)对阶段补测使用 `--phase`。使用此前的 TE 与离线配置。原始数据位于 `outputs/grpo/nvfp4-channel-offsets-2026-12-06.NP2wvZ` 和 `outputs/grpo/nvfp4-channel-phase-2026-12-06.fUVBML`。

[主要统计量汇总](results/fp4_channel_offsets_rollup.csv) · [分模型结果](results/fp4_channel_offsets_by_model.csv) · [通道分布](results/fp4_channel_offsets_distributions.csv) · [逐块选择](results/fp4_channel_offsets_search.csv) · [阶段均衡结果](results/fp4_channel_offsets_phase_rollup.csv) · [阶段均衡分模型](results/fp4_channel_offsets_phase_by_model.csv)
