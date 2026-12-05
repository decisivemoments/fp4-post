# NVFP4 固定轨迹与尺度反事实首轮结果

2026-12-05 · 单卡 Pro 6000 · Qwen2.5-0.5B-Instruct

## 固定轨迹回放

从本地 DeepMath 第一片取前 8 条 prompt，由 BF16 贪心生成，每题 48 个 completion token。对同一批 token 做完整 teacher-forced forward 和 KV-cache 逐 token 回放。BF16、direct QDQ 和 TE native NVFP4 使用同一 checkpoint、输入、mask 和位置。FP4 权重均直接量化，关闭 W-SVD、activation mean 和 gradient mean。

| 方法 | token 数 | \|Δ raw log-prob\| P50 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 384 | 0.000016 | 0.04872 | 0.11049 |
| Direct QDQ | 384 | 0.003429 | 0.72703 | 1.50330 |
| TE native NVFP4 | 384 | 0.003552 | 0.64951 | 1.16554 |

BF16 也有重算差异，两个 FP4 路径的尾部更大。这里比较的是单卡、同引擎、eval 模式下的原始 log-prob。采样变换、跨引擎以及对 GRPO 更新的影响待验证。384 个 token 来自 8 条关联轨迹，当前用于机制诊断。

## 同一个激活块换量化上下文

在第 0、11、23 层各取 q_proj、o_proj、gate_proj 和 down_proj。保存 BF16 prefill、首个增量 decode 和 full-forward 的输入及各线性层前 64 个输出通道的权重。固定第一个样本的 decode 目标激活行，把其他行分别换成其余 decode 行或真实 prefill/full 激活。固定尺度的反事实用同一个 amax 锚来对齐两侧张量级 scale。共有 12 个模块观测。

| 方法 | 比较 | 动态 scale 的目标激活相对 L2 变化中位数 | 加共享 prefill mean 后 | 固定 scale 后 |
| --- | --- | ---: | ---: | ---: |
| QDQ | decode / prefill | 3.47% | 3.72% | 0% |
| QDQ | decode / full | 3.51% | 3.93% | 0% |
| TE native NVFP4 | decode / prefill | 6.72% | 6.89% | 0% |
| TE native NVFP4 | decode / full | 6.61% | 6.81% | 0% |

动态 scale 下，decode/full 的 64 通道投影相对 L2 变化中位数为 QDQ **2.79%**、native **6.28%**。QDQ 投影对反量化操作数做 FP32 乘法，native 投影走 packed FP4 GEMM。固定 scale 后，两条路径的激活重建和投影变化都为零。共享 prefill mean 单独使用时，decode/full 的目标重建变化在 QDQ 的 **3/12**、native 的 **6/12** 模块变小，整体中位数小幅变大。这个结果支持动态量化上下文可以改变相同输入的量化与 GEMM 输出。全模型概率差异中由 scale 单独引起的比例，以及 activation mean、gradient mean 在更大样本和训练中的作用，需要后续对照。

[尺度反事实明细](results/fp4_fixed_trajectory_scale.csv) · [逐 token log-prob](results/fp4_fixed_trajectory_logprobs.csv) · [运行环境](results/fp4_fixed_trajectory_environment.json)

## 复现与共享盘产物

原始 trajectory、激活、日志保存在共享输出目录 outputs/grpo/fp4-fixed-trajectory-2026-12-05.GoT22l。初次启动发现两个 cuDNN 安装发生混用，指定与系统 Torch 匹配的现有 cuDNN 路径后成功。

```bash
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages"
CUDA_VISIBLE_DEVICES=7 METIS_NATIVE_FP4_QUANTIZER=te OMP_NUM_THREADS=4 \
  .conda-fp4/bin/python tools/replay_fp4_trajectories.py \
  --model outputs/assets/Qwen2.5-0.5B-Instruct \
  --shard outputs/assets/deepmath-grpo/train-00000-of-00010.parquet \
  --output outputs/grpo/fp4-fixed-trajectory-reproduction
```

## AAAI 旧资产首轮核对

| 旧资产 | 当前可确认范围 |
| --- | --- |
| [0.5B bad-rate 曲线](../AuthorKit27/Figures/rollout_bad_ratio_qwen_0_5b.pdf)、[坏样本类型](../AuthorKit27/Figures/direct_fp4_bad_types_qwen_0_5b.pdf)、[reward 曲线](../AuthorKit27/Figures/rollout_reward_qwen_0_5b.pdf) | 旧稿描述为一组 0.5B direct QDQ 与完整 Mean 方案的对照。分析协议描述了 JSONL 和画图入口。需补回这些具体图表的原始 rollout 文件与 run 对应关系后才能重算 bad-rate。 |
| [AAAI 下游表](../AuthorKit27/fp4_post_aaai_draft.tex) | 完整 Mean 方案包括蒸馏、activation/gradient mean 和 W-SVD，按历史组合结果引用。当前无 W-SVD 方法需独立评测。 |
| [H100 0.5B direct QDQ 事件](../outputs/fp4_post/grpo/qwen2_5_0_5b/direct_fp4/runs) | 1784448858 有 step 500 的训练完成指标，最后 50 步平均 reward 0.0304。1784302157 到 step 275，最后 50 步平均 reward 0.1508，停止原因未核实。 |
