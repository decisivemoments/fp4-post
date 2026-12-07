# Advantage 选通道的 Native NVFP4 step 0 对照

2026-12-07 · [专项实验计划](fp4_fixed_mean_bias16_experiment_plan.md#固定顺序峰值旁路与-advantage-选通道)

## 校准与选通道

六个模型使用同一批 DeepMath shard 0 的 48 道独立校准题，按原始难度字段从两档预先抽样。BF16 冻结权重，每题生成 8 条，再用正式数学 reward 计算组内标准化 advantage。用于选通道的 8 个问题优先纳入最多 6 个正确率有方差的组，再补原顺序问题。所有选法共用这批轨迹，实际使用的题目与有方差组数随模型记录。有效组为 0 时，advantage 选法回退为未加权选法，汇总单独标记。

每层从非 padding 激活的峰值与方差分别取前 32 个，候选取并集。未加权与 advantage 选法使用相同候选。对每条回答的平均 token log-prob 在 BF16 路径反向，得到投影输入敏感度。候选通道分数是 Native FP4 反量化误差乘输入敏感度的绝对值，在有效位置聚合。Advantage 选法再按回答的 `abs(advantage)` 加权。两种选法各取分数最大的 16 个通道。这一阶代理衡量局部量化误差对校准 log-prob 的影响，真实采样质量在持出题单独验证。

## 持出评测

DeepMath shard 3 的 32 道持出题与校准分开，每题 4 条，生成上限 1024，seed 42，CUDA Graph。启动时显式记录 CUDA RNG 摘要，同一模型的六种配置共享题目与初始化路径。各模型使用自身模板与 Transformers 生效的模型生成默认值。每组共 128 条回答，用于比较起点的采样质量。

| 模式 | 通道选择 | 一级尺度、补偿 |
| --- | --- | --- |
| `fixed` | 无旁路 | 固定校准峰值 |
| `fixed_peak_bypass16` | 峰值 | 共用 `fixed` 的原始校准峰值，固定顺序 FP32 补偿 |
| `fixed_variance_bypass16` | 方差 | 同上 |
| `fixed_error_bypass16` | 未加权误差敏感度 | 同上 |
| `fixed_advantage_bypass16` | Advantage 加权误差敏感度 | 同上 |
| `dynamic_peak_bypass16` | 与固定峰值组相同 | 掩码后动态一级尺度，普通 FP32 GEMM 补偿 |

固定顺序补偿使用融合后的 FP32 FMA，K 维按相同顺序累加。与原逐项实现已在不同矩阵尺寸上逐元素校验。融合内核在计时前按投影输出宽度预热。动态峰值旁路同时变更一级尺度与补偿内核，衡量整套配置。TIM 报告默认位置和显式对齐位置的实际采样 token/full 重算差异。耗时包含 CUDA Graph capture 和 rollout log-prob 记录。

## 脚本与产物

从仓库根目录在 [现有离线环境](fp4_fixed_trajectory_baseline.md#复现与共享盘产物) 中运行。三条队列复用同一输出根，模型之间各自保存。

```bash
run_root=outputs/grpo/native-advantage-bypass-rerun
CUDA_VISIBLE_DEVICES=6 bash scripts/grpo/run_advantage_bypass_step0.sh "$run_root" qwen2.5-math-7b
CUDA_VISIBLE_DEVICES=7 bash scripts/grpo/run_advantage_bypass_step0.sh "$run_root" qwen3-4b qwen3-0p6
CUDA_VISIBLE_DEVICES=0 bash scripts/grpo/run_advantage_bypass_step0.sh "$run_root" qwen2.5-math-1p5 qwen3-1p7 qwen2.5-0p5
python tools/summarize_peak_bypass_step0.py "$run_root/step0" --count 32
python tools/summarize_advantage_bypass.py "$run_root/calibration"
```

正式输出在 `outputs/grpo/native-advantage-bypass-2026-12-07.NXGVVk`。`calibration/<模型>/` 保存 BF16 轨迹 `bf16-rollouts.jsonl`、`profiles.pt`、`calibration.json` 和日志。`step0/<模型>/<模式>/` 保存逐回答、逐 token TIM、批次耗时与退出码。精简结果与校准汇总放在 `docs/results/`。 [启动脚本](../scripts/grpo/run_advantage_bypass_step0.sh) · [校准代码](../tools/calibrate_advantage_bypass.py)
