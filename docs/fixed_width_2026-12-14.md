# 离线校准固定 amax 下的均值通道数消融

2026-12-14，Pro 6000。目的是检验选 16 个通道能否兼顾激活重建、BF16 保真和同权重概率一致性。这里的宽度是每个投影参与中心化的输入通道数，独立于 NVFP4 的 16 元素块大小。原 [Mean16 计划](fp4_fixed_mean_bias16_experiment_plan.md)在训练前选定 K=16。本次回放是事后敏感性检验。

## 对照设计

1. 原六模型沿用[历史回放](fp4_scale_mean_study.md)的冻结 BF16 序列。另为 Qwen3-0.6B 非 Base 用同一题面和自身聊天模板生成 BF16 贪心轨迹，作为与长跑架构相同的扩展。每模型普通数学、长题、技术文本各 16 条，最多 64 个新 token。
2. 每模型用独立的 12 条 DeepMath 与 12 条技术文本、最多 32 个贪心回答 token 做校准。由 BF16 非 padding 行的逐通道均值取 BF16 后按绝对值选 Top-K，保留符号。Amax 用该宽度的中心化残差在校准前向实际线性层输入行中的最大绝对值，沿用旧代码的含 padding 峰值口径。均值和峰值在测试前锁定。仅权重直接量化，无 W-SVD、蒸馏或策略更新。
3. 比较动态 Direct、固定尺度无均值 K=0、8、16、32、64、128 和全通道。固定的是激活张量级尺度，块尺度仍动态。用截幅与附加峰值行控制 TE 原生量化，固定均值补偿用反量化权重计算。整段与增量两路都显式使用 mask 相对位置。不会修改线上 GRPO 的配置。
4. 每个模型和输入域的 BF16 误差为有效回答 token 的目标 log-prob 平均绝对误差。以同模型同域的 K=0 为分母，再对各组比值取中位数。训练式整段重算与逐 token 解码的差值用来检查一致性。越界按两路原始条件概率比落在 [0.8,1.2] 之外计数。这里没有 PPO 更新。
5. 重建误差取首、中、末三层 Q/O/Gate/Down 的 BF16 输入，报告有效行相对 L2。按同投影同阶段除以 K=0，先在域内取中位数，再跨域取中位数。decode 抽第 1、8、16、24 步。能量为每层 Q/O/Gate/Down 四个代表投影各自保留的均值平方和占比，跨投影报告中位数。截幅按实际进入各投影的元素数汇总，包括 full 和 KV 两路，未计附加行。

## 复现

运行时版本为 dcb25dfb35d512e08b29d39ad3f954d4b8475faa。原目录在 Pro 6000 仓库 outputs/grpo/fixed-width-2026-12-14。commit、code/ 与 3.log、4.log 记录来源和执行过程。每个模型目录保留 profiles.pt、energy.csv、reconstruction.csv、logprobs.csv、done.json。非 Base 另存 samples.pt。复用服务器原离线模型及环境，重跑请用新的输出目录。

```bash
root=outputs/grpo/fixed-width-2026-12-14
# 将实验提交的 src/、tools/{replay_fixed_width,replay_fp4_trajectories,study_fp4_scale_mean}.py
# 以及 scripts/grpo/run_fixed_width.sh 按原层级放在 $root/code 下。从仓库根目录在两个 tmux 分别运行
bash "$root/code/scripts/grpo/run_fixed_width.sh" "$root" 3 Qwen3-0.6B-Base Qwen2.5-Math-1.5B Qwen2.5-Math-7B
bash "$root/code/scripts/grpo/run_fixed_width.sh" "$root" 4 Qwen2.5-0.5B-Instruct Qwen3-0.6B Qwen3-1.7B-Base Qwen3-4B
# 将各模型的 CSV 和 done.json 按目录取回后，在含汇总脚本的分支运行
python3 tools/summarize_fixed_width.py "$root" docs/results
```

## 结果

21:18:45 启动，21:30:21 最后一条回放完成。两张卡并行共 11 分 36 秒。七模型 × 三域 × 八种配置，共 168 条汇总。五个已有独立校准档案的模型，K=0、16 校准均值与上限逐张量复核无差异。对照旧表的 Direct、K=0、K=16 共 90 项 full/decode MAE，最大绝对差为 0。

[各域原始指标](results/fixed_width_domains.csv) · [模型与整体汇总](results/fixed_width_summary.csv) · [能量与误差图](results/fixed_width.svg)。用 python3 tools/plot_fixed_width.py docs/results 重新生成图。图中保留原六模型主面板，另列非 Base 扩展。下表为 pooled 七模型 21 组，负数表示相对 K=0 误差减小。每种配置覆盖相同的 21,341 个 token，Direct 动态尺度越界 3,451 个。

| K | 均值能量 | Decode 重建变化 | Decode 对 BF16 变化 | Full 对 BF16 变化 | Decode 改善组 | 越界 token | 截幅 ppm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0% | 0% | 0% | 0% | — | 0 | 0.66 |
| 8 | 61.0% | −4.18% | −0.93% | −0.36% | 11/21 | 11 | 1.53 |
| 16 | 71.1% | −5.09% | +0.08% | +0.08% | 10/21 | 0 | 1.18 |
| 32 | 77.5% | −6.19% | 约 0% | 约 0% | 11/21 | 21 | 1.12 |
| 64 | 82.4% | −6.81% | +1.20% | +1.20% | 8/21 | 15 | 1.30 |
| 128 | 86.5% | −7.36% | +2.76% | +2.59% | 8/21 | 0 | 1.04 |
| 全部 | 100% | −8.51% | +3.01% | +3.01% | 9/21 | 0 | 1.47 |

原六模型 K=16 的 Decode 误差变化为 +0.51%，8/18 组降低。加入非 Base 后总体仍接近持平。固定尺度组中全部越界来自 Qwen2.5-0.5B-Instruct 的长数学题或技术问答，未定位首个数值分歧。K=0 和 K=16 的两路得分逐 token 相等，限本实验形状和前缀。

## 研究决策

- 以 K=0 作为简单主对照。K=16 是本轮产生零越界的最小非零候选，适合保留已有短程消融。不能凭此认定 16 最优。Math-1.5B 的 Mean16 局部 Decode 重建改善 3.1%，整模型 Decode 误差上升 14.7%。Math-7B 整模型误差下降 6.7%。
- 当前 Qwen3-0.6B 非 Base 的初始权重上，K=16 覆盖 85.2% 均值能量，Decode MAE 对 K=0 下降 2.2%，K=64 上升 5.9%。各固定组均逐 token 一致。短前缀上选择 K 不等于独立持出验证。直接量化结果不能替代 W-SVD 或训练后权重对照。
- 优先用已启动的 W-SVD 两分支比较持出和稳定性。新增训练先补同样从 step 200 分叉、对齐位置、关闭均值、保留 W-SVD、动态 Amax 的对照，隔离固定尺度干预（包括截幅）。不为各 K 各跑长训练。若改研究 Direct Weight 的长期效果，需从一致的 Direct 起点重新对照。
