# Qwen3-0.6B PPU 前向与反向整合核对

2026-12-17 上海时间，更新至 292d5d3。目标为 D 组 W-SVD rank 64、固定全通道校准均值 μ、固定中心化 amax。**前向和反向已接入同一训练入口，[联合单卡预检](q06_aligned_1217.md)通过。** 固定均值不能写成逐步更新的均值。以下对照均为零更新，训练快照不会自动跟随主工作树。

| 项目 | 已提交实现 | 训练状态与证据 |
|---|---|---|
| 非思考、双 EOS | ca11b04、ab93220，src/grpo/qwen_protocol.py、grpo.py | 当前 Qwen3 非 vLLM 入口设置 enable_thinking=False，按 151645、151643 首个停止符截断生成段和 log-prob。历史快照单独核实。 |
| 前向选码、矩阵乘和补偿 | 976c125、b66cb8f、cede4cf，scripts/grpo/fixed_svd/code_only.py、matched_prefix.py | 64f18c1、292d5d3 已将 sa 接入 BitLinear，需同时打开 metis_aligned_forward 和 metis_aligned_backward。见[前向计划](q06_forward_1217.md)、[舍入与自由生成](q06_rounding_1217.md)、[Attention 与 RMSNorm](q06_norm_1217.md)。 |
| 反向 SR | e864cd7，src/Metis/Metis/quant.py | 单开 metis_te_backward_sr 只替换量化器，保留旧方向。[采样概率](q06_sr_1217.md)已验证，随机数流未复刻。 |
| 反向方向、复用、舍入和补偿 | 7428abc，src/Metis/Metis/aligned_backward.py、bitlinear.py、src/grpo/grpo.py | fixed_all_w_svd_qdq 模式下加 `--metis_aligned_backward true` 自动选新版 SR，默认关闭。[梯度方向与逐层追踪](q06_grad_1217.md)。 |
| GEMM 归约 | d835e6e、81b3edb、2803878 | [PPU 与 Pro 对照](q06_mm_1217.md)支持保留 PPU 默认 BF16。Pro 上做 BF16 模拟时单独检查低精度归约。 |

## 目标计算路径

1. 记 R 为 X 减去 μ 后按校准峰值截断的残差。激活用一次性定标行固定全局峰值，乘法前去掉。W、V 各自定标。沿最后一维每 16 个值分块，按 E4M3 舍入后的尺度选 E2M1 码，中点取偶。用 BF16 的码值乘块尺度作为乘数，矩阵乘先舍入 BF16，再以 FP32 乘两侧全局因子之积并舍入 BF16。sa 按 c × ((s × amax) / 2688) 还原权重，FP32 计算均值补偿，加回后转 BF16。残差支路与低秩支路分别处理。
2. dX 对 G 做 SR，对转置权重确定性选码，乘后应用裁剪遮罩。dW、dV 对 Gᵀ 和 Rᵀ 分别做 SR，同输入各支路共享一次 Rᵀ 采样。主乘积舍入 BF16 后以 FP32 还原尺度，用同一次采样的 Gᵀ 反量化行和与 μ 做外积，补偿后转 BF16。
3. 接入时需让 rollout、旧策略 log-prob 重算和带梯度前向执行同一套运算，更新权重后刷新权重及补偿缓存。合并前先对照 Matched(sa) 的固定前缀，检查有梯度和无梯度路径、共享分支与权重更新前后，再做短训练验证。单卡预检已完成，八卡训练状态见联合实验记录。

## 证据边界

- D450 自由生成 1024 条中，PPU 原版、只改选码、rounded 组合版、Pro Native 触顶分别为 95、43、35、32。35 对应 rounded，后续 sa 另做固定前缀验证，PPU 首选词一致率 92.69%，所选词平均绝对 log-prob 差 0.10789。显式 FP32 Attention 和借用 Pro 补偿分别属于诊断干预。
- 固定 Pro 原生前向，四批各八种子，全模型余弦原生换种子 0.8420、新模拟 0.8426。跨设备只验证了局部梯度和主乘积。同种子追踪中局部 dX 尾差可被逐层量化放大。不能由此推断 PPU 长期 grad norm 或千步表现。
