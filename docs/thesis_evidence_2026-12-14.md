# NVFP4 GRPO 论文证据与最小补实验

**历史记录。** 当前安排见[实验状态](experiment_status.md)。0.6B 的 W-SVD＋Moving Mean64 已有 Pro 和 PPU 轨迹，不再按下文旧计划重启。当前主实验为[全通道固定均值四组对照](qwen06_fixed_full_factorial_2026-12-15.md)。

2026-12-14。建议题目《面向大语言模型强化学习后训练的 NVFP4 策略一致性与训练稳定性研究》。本次只读核查仓库和 110 归档，重算已有 CSV，记录 Pro 6000 两条在跑分支。没有为本次盘点启动训练。保留[原计划](masters_thesis_plan.md)和[论文草稿](../AuthorKit27/fp4_post_aaai_draft.tex)供追溯。

## 1. 把三个可观测量分开

| 研究问题 | 已有证据 | 能得出的结论 |
|---|---|---|
| 对同一前缀，低精度模型离 BF16 多远？ | [五模型独立校准](fp4_scale_mean_study.md)、[六模型回放](fp4_mean_svd_replay.md)、[短程蒸馏](results/ppu_qad_rerun_2026-12-13.md) | 报告 BF16 目标 token 的 log-prob MAE 或全词表 KL，分别注明。自由生成仍需独立评测。 |
| 相同权重与 token 下，采样和训练重算能否复现相同概率？ | [在线记录器](../src/grpo/same_weight_logprobs.py)、[受控位置回放](fp4_native_fixed_grpo_run.md)、[三因素对照](pro6000_qwen06_ratio_2026-12-14.md) | 对齐原始分布与采样变换，比较 log-prob 差、尾部及训练概率与行为概率之比越出 [0.8,1.2] 的频率。它与 PPO 按优势方向实际发生裁剪的比例不同。 |
| 进入退化窗口之前改变执行方式，能否保住学习效果？ | [持出结果](pro6000_qwen06_heldout_200_300_400_2026-12-14.md)、[同批反向对照](pro6000_qwen06_backward_probe_2026-12-14.md)、下文续训 | 主终点为同一步、同题持出正答率；另报有效组、长度触顶、裁剪前梯度范数和吞吐。单种子仅说明这一条轨迹。 |

最强的反例来自五模型、三域的 Native 复验。固定尺度与固定尺度加 Mean16 各自覆盖 15,213 个 token，整段与逐 token 重算的最大绝对差均为零。两者对 BF16 的 decode MAE 相对 Direct 的配对中位数却为 1.012 和 0.962。峰值旁路的比值更低至 0.909，但双端差异 P99 仍为 Direct 的 0.616。三者按两个目标排序不同。首轮七模型结果、QDQ 和独立复验应分表，避免外推零误差。

[Metis](https://github.com/sii-research/Metis) 的分解、[Averis](https://arxiv.org/abs/2603.10444) 的均值处理、[miniTE](https://arxiv.org/abs/2610.23928) 的逐 token 缩放与 [NeMo QARL](https://docs.nvidia.com/nemo/rl/latest/guides/quantization-aware-rl.html) 的校准同步均需列作相关工作。可以独立答辩的重点是多因素干预及其在原生前反向 GRPO 上的验证。固定量、位置修正和每步更新都不单列为首创。

## 2. 复算后应收缩的主张

从[冻结表](results/2026-12-12-night/pro6000/frozen-logprobs.csv)排除 smoke，保留 BF16 均值补偿，以模型路径与输入域配对。固定 Moving Mean64，比较加减 W-SVD。18 对中，加入 W-SVD 后 full 对 BF16 的 MAE 有 6 对降低，decode 有 4 对降低。逐对取新增方案 MAE 除以原方案 MAE，两个中位数分别为 1.159 和 1.141。保持 W-SVD，宽度 64 对 16 的 decode 改善 11/18，full 改善 5/18。六模型含 Qwen3 Base，与当前 0.6B 非 Base 续训分开。不能据此宣布 64 最优。[Step 0 生成](pro6000_qwen06_step0_quality_2026-12-14.md)中 W-SVD 单独使用的正答数高于 Direct，但几乎都触顶。

[补采训练](results/fp4_online_repair_summary.csv)按每个模型同一 repair 分支计算，补前用首轮有效组除首轮 token，补后用最终有效组除首轮与重试 token 之和。每百万回答 token 的有效组如下。

| 模型 | 补前 | 补后 | 变化 |
|---|---:|---:|---:|
| 0.5B | 37.97 | 34.64 | −8.78% |
| Math-1.5B | 75.61 | 66.10 | −12.57% |
| 1.7B | 41.51 | 40.95 | −1.37% |

这只衡量当批额外生成的效率。三个模型的[持出正答率配对区间](results/fp4_online_repair_heldout_paired.csv)均跨零。保留为成本分析，暂不扩跑。五模型 Direct QAD 已有 1,000 条训练记录，G4/G16 末十步 KL 很接近。仅在独立题单有收益时突出冷启动。系统章复用[图捕获计时](results/native_rollout_cuda_graph_bench.csv)和[跨后端数值探针](results/ppu_grpo_precision_probe_2026-12-13.md)，区分生成吞吐与整步吞吐。

## 3. 110 的旧方案及草稿修订

在 110 的 ~/czdata 下，检查 qwen*/*/{script,model,training}_arguments.json、qat/*/*/qat_script_arguments.json、fp4_post/grpo/*/*/runs 和 evalscope/grpo-*/*/{configs/task_config.yaml,reports/*/math_500.json}。未解包大归档。解压目录仅发现 checkpoint 转换 Python 脚本。旧训练提交、事件与最终权重的逐一对应仍需溯源。

三个 Qwen2.5 Full 系列配置均指向对应 qat/.../full/final-merged，rollout 合并开关关闭，moving_mean 目录从原模型起步且合并开关开启。旧 Full 蒸馏使用 Top-100 KL，rank 64，激活和反向开关均开。不能把目录间差异直接归于均值或 SVD。配置名与实际后端需要分开核验。

| EvalScope MATH-500，百分数 | BF16 目录 | Full 合并目录 | Hadamard 合并目录 |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 32.2 | 6.0（3090） | 5.8 |
| Qwen2.5-Math-1.5B Base | 70.4 | 68.0 | 71.8 |
| Qwen2.5-Math-7B Base | 78.2 | 77.6 | 78.0 |
| Qwen3-1.7B | 76.4 | 4.4（full_old 为 0.8） | 未核实 |

以上任务配置 max_tokens 2048，temperature 与 top_p 均为 1。只作历史描述。7B 依据 task_config 的实际路径区分，BF16 checkpoint-1000 为 78.0，Full checkpoint-1000 和 1400 分别为 64.4、78.0。草稿 78 对 78 需标注快照。Hadamard 空栏有候选结果。Direct 7B 有 1201–1529 的日志段，不能仅凭缺评测填训练失败。

TensorBoard 按文件分段，排除 merged 重复与短于 250 条的记录。Qwen3-1.7B Full 的三段从 601 开始的重试，末 50 步梯度范数中位数分别为 23.46、12.24、28.29，触顶率约 21%。Math-7B Full 两段从 1001 开始的记录末 50 步 reward 为 0.009 和 0.385。重叠日志不能拼接，也不能视作独立种子。

## 4. 最少新增在线对照

保留第 200 步同一优化器状态、样本顺序、W-SVD、学习率、前反向精度和相对位置。以无均值固定 amax 分支为参照，优先只补一个无均值动态 amax 分支。按 135–180 秒每步、双卡 250 步约 19–25 GPU 小时，另计评测和长回答波动。若需分离旧配方的位置效应，再补 Moving Mean64 加动态 amax 且对齐位置。旧原始分支位置未对齐，不能替代这两项。

第 400 步用共同持出题跨旧、新分支比较，第 450 步仅比较有快照的新分支。按题做配对区间，训练种子不确定性另报。若同样稳定，收缩固定尺度必要性的主张。若动态组退化，优先复验关键一对。仅当固定尺度随步数出现截幅或保真度恶化，再试在线更新。若声称优于逐 token 缩放，需要同实现对照。

[续训快照与阶段记录](pro6000_qwen06_fixed_svd_200_450_2026-12-14.md)
