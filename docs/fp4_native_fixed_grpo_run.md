# Native 固定尺度与 mean16 的 GRPO 首轮

2026-12-06 · [实验计划](fp4_fixed_mean_bias16_experiment_plan.md)

首轮在 Pro 6000 上用 Native NVFP4 比较 `direct`、`fixed` 和 `fixed_mean_bias16`，统一 seed 42、全局每步 256 条 completion、每题 4 条、completion 上限 1024。三个配置各跑 20 步。Qwen2.5-0.5B-Instruct 先启动，Qwen3-0.6B-Base 与 Qwen3-1.7B-Base 依次排队。训练使用 DeepMath shards 1、2、5–9，校准用 shard 0 与技术问答，独立评测用未参与训练的 shard 3。各模型使用自己的冻结校准。实际 TRL 配置没有 `max_prompt_length`，运行参数可在各配置目录查询。

## 接入验证

固定尺度路径复用回放的显式截幅和附加 amax 行。mean16 补偿在主路舍入到 BF16 后加回，每次权重版本更新都会重建打包权重与补偿向量。反向 dW 补偿包含固定均值项，超出截幅上限的激活输入梯度置零。非零梯度夹具验证了这两项以及修改权重后刷新补偿。Qwen2.5-0.5B-Instruct 的两卡 mean16 烟测完成第 2 步，并从完整 DeepSpeed checkpoint 恢复完成第 3 步。

| 固定轨迹 | 有效 token | `fixed` Decode / Full BF16 MAE 比值 | `fixed_mean_bias16` Decode / Full BF16 MAE 比值 | 两种固定方案的最大 TIM |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 3,053 | 1.037 / 1.057 | 0.948 / 0.922 | 0 |
| Qwen3-0.6B-Base | 3,072 | 0.907 / 0.947 | 0.916 / 0.860 | 0 |
| Qwen3-1.7B-Base | 3,031 | 0.942 / 0.939 | 0.971 / 0.968 | 0 |

MAE 比值是三个输入域分别除以同模型 `direct` 后取中位数。前两模型重新走了接入 GRPO 的 BitLinear 前向，三个配置都与原回放探针逐位相同。1.7B 是本轮新校准的冻结探针结果。在 1.7B 上，mean16 两条路径的 MAE 都低于 `direct`，但都高于 `fixed`。 [分域原始数据](results/native_fixed_grpo_frozen.csv)

## 在线同权重诊断

在线日志直接记录采样时的 raw 和 behavior log-prob，拿到相同 completion 后立即用当时的权重全序列重算。每个记录点取每个 rank 首个 rollout 的前两条样本，按 EOS 去掉后续 padding。原始数值用于诊断，损失沿用现有 GRPO 路径。启动时记录四个未更新到下一步的权重版本，分别对应 optimizer step 0、4、9、19。首批在线样本里两个固定尺度方案仍有可见残差，需要与冻结轨迹结果分别陈述。

对一条实际采样的 Qwen2.5-0.5B mean16 轨迹取前 256 个 completion token，冻结初始权重，在受控的 97 个左 padding 下回放。Full forward 显式使用随 attention mask 生成的 position IDs 后，与动态 KV decode 的误差 P95 为 0，最大值约 $3.35\times 10^{-7}$。改回默认位置编号，同一 full forward 的 log-prob 差异 P95 为 1.044。受控回放的动态 KV 与 CUDA Graph decode 逐 token 相同。 [位置与 cache 对照](results/native_fixed_grpo_position_probe.csv)

进一步用 seed 42 重建首批真实 rollout 的提示。Rank 0 的原始张量形状是 `32×245`，首条有效 prompt 有 96 个 token，与在线日志逐位吻合。在所测的前 128 个 completion token 上，CUDA Graph decode 与在线 rollout 逐个相等，默认位置的 full 重算也逐个复现了在线 train。默认位置造成的差值 P95 为 0.893，最大值为 3.654。让 full 使用相同的 mask 相对位置后，**128 个 token 的差值全部归零**。这个结果把这一条轨迹上的差异定位到了位置编号，其他轨迹和权重版本继续实测。 [实际 32 行提示的对照](results/native_fixed_grpo_position_probe.csv)

## 运行与产物

使用现有离线环境和 [TE/cuDNN 路径](fp4_fixed_trajectory_baseline.md#复现与共享盘产物)。设置两卡 `CUDA_VISIBLE_DEVICES` 后，从仓库根目录运行以下命令。Qwen2.5 首轮使用 `GRPO_GENERATION_CUDA_GRAPH=true`。1.7B 使用 `GRPO_BATCH_SIZE=4`、`GRPO_STEPS_PER_GENERATION=8`，各模式内保持相同采样与训练设置。

```bash
bash scripts/grpo/run_native_fixed_study.sh MODEL DATASET MODE CALIBRATION OUTPUT_DIR
python tools/summarize_native_fixed_grpo.py RUN_ROOT
```

本轮原始权重、环境、训练日志与 token 轨迹位于 `/cfs/users/zhangjunyi/fp4-mean16-2026-12-06.xPGYOz`。`reward-summary.csv` 的 `steps` 和 `complete` 标记当前覆盖范围，`last5_mean` 在完整 20 步后才作为第 16–20 步均值使用。`same-weight-tim-summary.csv` 按模型、配置和权重版本汇总。持出集评测在训练后排队运行，使用 shard 3 的 256 题，每题四条 completion，汇总为 `heldout-summary.csv`。 [持出集评测入口](../tools/eval_native_fixed_grpo.py)
