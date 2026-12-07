# Advantage 选通道的 Native NVFP4 step 0 对照

2026-12-07 · [专项实验计划](fp4_fixed_mean_bias16_experiment_plan.md#固定顺序峰值旁路与-advantage-选通道)

## 校准与选通道

六个模型使用同一批 DeepMath shard 0 的 48 道独立校准题，按原始难度字段从两档预先抽样。BF16 冻结权重，每题生成 8 条，再用正式数学 reward 计算组内标准化 advantage。用于选通道的 8 个问题优先纳入最多 6 个正确率有方差的组，再补原顺序问题。所有选法共用这批轨迹，实际使用的题目与有方差组数随模型记录。有效组为 0 时，advantage 选法回退为未加权选法，汇总单独标记。

每层从非 padding 激活的峰值与方差分别取前 32 个，候选取并集。对每条回答的平均 token log-prob 在 BF16 路径反向，得到投影输入敏感度 $g_{i,t,c}$。令 $x$ 为原始激活，$\hat x$ 为固定一级尺度下 Native FP4 反量化后的激活。对候选通道 $c$ 计算 $\sum_i w_i\sum_{t\,\text{有效}} |(x_{i,t,c}-\hat x_{i,t,c})g_{i,t,c}|$。未加权版的 $w_i=1$，advantage 版的 $w_i=|A_i|$。两种选法共用同一候选集合，各取分数最大的 16 个通道。这一阶代理估计局部量化误差对校准 log-prob 的影响。持出题用于单独检验实际采样质量。

## 持出评测

DeepMath shard 3 的 32 道持出题只用于评测，每题 4 条，生成上限 1024，seed 42，CUDA Graph。去除空白后与 48 道校准题的题目文本没有重复。启动时记录 CUDA RNG 摘要，同一模型的六种配置共享题目与初始化路径。各模型使用自身模板与 Transformers 生效的模型生成默认值。每配置共 128 条回答。准确率按回答统计，有效组按题统计，4 条回答同时有答对和答错时计一个有效组。

| 模式 | 通道选择 | 一级尺度、补偿 |
| --- | --- | --- |
| `fixed` | 无旁路 | 固定校准峰值 |
| `fixed_peak_bypass16` | 峰值 | 共用 `fixed` 的原始校准峰值，固定顺序 FP32 补偿 |
| `fixed_variance_bypass16` | 方差 | 同上 |
| `fixed_error_bypass16` | 未加权误差敏感度 | 同上 |
| `fixed_advantage_bypass16` | Advantage 加权误差敏感度 | 同上 |
| `dynamic_peak_bypass16` | 与固定峰值组相同 | 掩码后动态一级尺度，普通 FP32 GEMM 补偿 |

固定一级尺度的配置共用每个投影的校准峰值。FP4 路径将激活裁剪到这个范围并追加一个峰值锚点行，量化后丢弃锚点对应的输出。所有旁路先将选中通道的激活从 FP4 主路径移出，用原始激活与 FP4 权重的反量化值计算补偿。固定顺序补偿使用融合后的 FP32 FMA，K 维按相同顺序累加，已与原逐项实现在不同矩阵尺寸上逐元素校验。融合内核在计时前按投影输出宽度预热。动态峰值旁路同时变更一级尺度与补偿内核，衡量整套配置。TIM 按实际采样 token 的 log-prob 做同权重对照，分别报告训练默认位置与显式对齐位置下的 full 重算绝对差。生成耗时计入 CUDA Graph capture 和 rollout log-prob 记录，full 重算与奖励解析在计时区间之外。

## 校准结果

六个模型都采到了混合奖励组，加权选法均成功使用了真实的 GRPO advantage。加权有效样本量按 $(\sum_i |A_i|)^2 / \sum_i |A_i|^2$ 计算，用于量化权重集中程度。三个重合列是逐投影的平均共享通道数，每组预算为 16。

| 模型 | 混合校准组 / 48 | 用于计分的混合组 / 8 | 加权有效样本量 | 掩码改变投影数 | 与峰值重合 / 16 | 与方差重合 / 16 | 与未加权重合 / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 18 | 6 | 31.9 | 81/168 | 8.32 | 9.01 | 15.38 |
| Qwen3-0.6B-Base | 13 | 6 | 31.9 | 65/196 | 7.38 | 9.67 | 15.65 |
| Qwen3-1.7B-Base | 25 | 7 | 43.9 | 112/196 | 7.64 | 9.28 | 15.30 |
| Qwen3-4B | 2 | 2 | 15.0 | 171/252 | 7.10 | 8.62 | 14.91 |
| Qwen2.5-Math-1.5B | 25 | 6 | 30.6 | 91/196 | 7.80 | 9.46 | 15.35 |
| Qwen2.5-Math-7B | 23 | 7 | 42.9 | 110/196 | 7.31 | 9.44 | 15.29 |

Advantage 平均只替换未加权方案的 0.35 到 1.09 个通道。Qwen3-4B 的权重来自 2 道混合校准题，加权有效样本量为 15。 [校准 CSV](results/native_advantage_bypass_calibration.csv)

## 脚本与产物

从仓库根目录在 [现有离线环境](fp4_fixed_trajectory_baseline.md#复现与共享盘产物) 中运行。四条队列复用同一输出根，每个模型的六种配置留在同一张卡上。

```bash
run_root=outputs/grpo/native-advantage-bypass-rerun
CUDA_VISIBLE_DEVICES=6 bash scripts/grpo/run_advantage_bypass_step0.sh "$run_root" qwen2.5-math-7b
CUDA_VISIBLE_DEVICES=7 bash scripts/grpo/run_advantage_bypass_step0.sh "$run_root" qwen3-4b
CUDA_VISIBLE_DEVICES=0 bash scripts/grpo/run_advantage_bypass_step0.sh "$run_root" qwen2.5-math-1p5 qwen3-1p7
CUDA_VISIBLE_DEVICES=5 bash scripts/grpo/run_advantage_bypass_step0.sh "$run_root" qwen2.5-0p5 qwen3-0p6
python tools/summarize_peak_bypass_step0.py "$run_root/step0" --count 32
python tools/summarize_advantage_bypass.py "$run_root/calibration"
```

正式输出在 `outputs/grpo/native-advantage-bypass-2026-12-07.NXGVVk`。`calibration/<模型>/` 保存 BF16 轨迹 `bf16-rollouts.jsonl`、`profiles.pt`、`calibration.json` 和日志。`step0/<模型>/<模式>/` 保存逐回答、逐 token TIM、批次耗时与退出码。精简结果与校准汇总放在 `docs/results/`。 [启动脚本](../scripts/grpo/run_advantage_bypass_step0.sh) · [校准代码](../tools/calibrate_advantage_bypass.py)
