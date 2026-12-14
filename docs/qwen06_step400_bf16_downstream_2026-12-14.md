# Qwen3-0.6B 第 400 步权重的统一 BF16 下游评测

## 评测问题

从同一第 200 步完整训练状态出发，两条 Native W-SVD 分支都使用固定激活 amax 和 mask 相对位置。amax 分支没有均值补偿，用原始激活峰值。mean64 分支减固定的 64 通道均值，按中心化残差峰值定尺度。具体参数见[续训记录](pro6000_qwen06_fixed_svd_200_450_2026-12-14.md)。

本次只测训练后权重的迁移。对 196 个投影额外保留的低秩分支使用仓库[合并函数](../tools/convert_bitlinear_to_standard.py)，以 FP32 计算 W = R + U diag(s) V，关闭 TF32，再舍入至 BF16。两边均以 strict=True 加载到相同的稠密模型，校验 311 项状态。推理关闭 FP4 和激活补偿。该操作不恢复 FP4 执行路径，不能推断部署时的 FP4 分数。统一 BF16 下仍包含两条续训轨迹自身的差异。单次训练不估计跨种子方差。

## 第 400 步结果

12 月 14 日 21:56:20 至 22:21:25，GPU 3、4 各一组，并行耗时约 25 分钟。两组各完成 634 题，无缺题。[逐题结果](results/qwen06_step400_bf16_paired.csv)和[汇总](results/qwen06_step400_bf16_summary.csv)由[配对脚本](../scripts/grpo/fixed_svd/paired_downstream.py)生成。差值为 Mean64 组减去无均值组，区间单位为百分点。

| 任务 | Amax | Mean64 + Amax | 差值及 95% 区间 | 仅 Amax 对 / 仅 Mean64 对 | 无 EOS 数 Amax / Mean64 |
|---|---:|---:|---:|---:|---:|
| MATH-500 | 269/500 (53.80%) | 279/500 (55.80%) | +2.00 [−1.80, +5.80] | 42 / 52 | 47 / 41 |
| AMC 2022–2024 | 24/134 (17.91%) | 32/134 (23.88%) | +5.97 [−1.49, +13.43] | 9 / 17 | 26 / 23 |

两项点估计同向，区间均覆盖零。结果支持保留固定均值方案继续验证，尚不能认定稳定提升，也不能确定 64 是最优宽度。推理统一用 BF16，因而这里没有直接测量 FP4 rollout 质量。相关理论假设与验证方法见[研究笔记](nvfp4_mean_theory_2026-12-14.md)。

## 与 80/90 步夜间面板的关系

[原实验](fp4_native_moving_panel.md)在 12 月 12 日晚至 13 日上午运行，[两组启动参数](../scripts/grpo/run_native_moving_panel.sh)同时改变权重路径和 Moving Mean 宽度。由[逐步表](results/2026-12-12-night/pro6000/grpo-step-metrics.csv)按 run 筛选正式组，末 20 步对 reward 和 completions/clipped_ratio 分别取算术平均。两列顺序均为直接量化 + Moving Mean16、W-SVD + Moving Mean64。

| 模型 | 步数 | 全程 reward | 末 20 步 reward | 末 20 步长度触顶率 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 90 | 6.09% / 12.23% | 14.88% / 22.05% | 88.52% / 49.51% |
| Qwen2.5-Math-1.5B | 90 | 17.47% / 22.90% | 26.70% / 31.97% | 32.77% / 27.66% |
| Qwen3-1.7B | 80 | 0.44% / 2.81% | 1.07% / 7.99% | 99.80% / 97.46% |

这里按训练步匹配，生成长度和耗时不同。三个模型的组合方案均得到更高的训练 reward。1.7B 两组仍有很高的触顶率。固定 Mean64 的第 400 步评测与此面板回答不同问题。若检验 W-SVD 的独立作用，需要固定均值宽度和其他执行条件。

### 为什么挑选 16 和 64

[原计划](fp4_native_moving_panel.md)说明两种配方来自冻结回放筛选。[早期短跑记录](fp4_native_small_fast.md)明确引用 BF16 均值补偿的 Mean16 的 decode 比值 0.940。没有找到预先写下的完整排名规则。下面是依据[原始 CSV](results/2026-12-12-night/pro6000/frozen-logprobs.csv)复核的一种解释。

剔除 smoke，取 moving、均值补偿保留 bf16。按相同模型和域匹配无中心化的 direct，分别计算 decode 和 full 目标 token log-prob 对 BF16 的 MAE 除以 direct 对 BF16 的 MAE。六模型三域 18 对的中位数如下，越小越好。

| Moving Mean 宽度 | Direct 权重 decode / full | W-SVD 权重 decode / full |
|---|---:|---:|
| 16 | **0.940 / 0.966** | 1.136 / 1.155 |
| 32 | 0.955 / 0.987 | 1.153 / 1.164 |
| 64 | 0.983 / 0.969 | **1.122 / 1.116** |
| 全通道 | 1.034 / 1.003 | 1.238 / 1.119 |

两个入选宽度在各自的权重路径内同时取得最低的两个中位数。两组使用的激活均值都是移动统计，张量级 amax 动态更新。与后来的离线固定尺度实验分开。冻结回放中的 Qwen3-0.6B 和 1.7B 是 Base，GRPO 对应模型为非 Base，模型与任务域也未全部匹配。Math-1.5B 三域 decode 比值中位数分别为 0.904 和 0.946，较低的那组在此短跑上 reward 反而较低。只用作提醒，未系统检验 MAE 的预测能力。

## 复现

服务器为 Pro 6000。运行目录 outputs/grpo/qwen06-svd400-bf16-2026-12-14 内有源码版本 commit，两个分支的 input.sha256、native-eval.json、configs/task_config.yaml、reviews、reports、accuracy.csv 和顶层日志。最初试启动的 FP4 下游任务已中止，目录 qwen06-svd400-downstream-2026-12-14 不参与统计。训练和原定 FP4 持出任务保持不变。

代码版本 dcdcb94，依赖原训练目录中 code/ 的环境、模型加载和图捕获函数。EvalScope 1.15.1 使用仓库离线 manifest 的 MATH-500 与修订参考答案版 AMC 2022–2024。默认聊天模板、贪心一次、最多 2048 个新 token、batch 上限 128。比较题面及参考答案的 SHA-256，按题配对。区间为固定题量下 20,000 次题目配对重采样的百分位区间，随机种子 42。无 EOS 按每条实际生成 token 的检查结果计数，避免 EvalScope 以全批张量宽度上报生成长度。

```bash
d=outputs/grpo/qwen06-svd400-bf16-2026-12-14
# 从仓库根目录使用独立的新目录，将以下文件按原层级归档到该目录
# tools/{eval_native_downstream,convert_bitlinear_to_standard}.py
# scripts/grpo/fixed_svd/{downstream.py,run_downstream.sh}
# 两个独立 tmux 会话分别执行
bash "$d/scripts/grpo/fixed_svd/run_downstream.sh" "$d" amax 3 > "$d/amax.log" 2>&1
bash "$d/scripts/grpo/fixed_svd/run_downstream.sh" "$d" mean64 4 > "$d/mean64.log" 2>&1
# 评测完成后用包含分析脚本的版本执行
python scripts/grpo/fixed_svd/paired_downstream.py "$d"
```
