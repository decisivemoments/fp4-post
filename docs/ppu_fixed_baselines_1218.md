# 创智 PPU 的 Direct 与 Hadamard 固定 amax 对照

2026-12-18 上海时间 22:38–22:44，post3 上独立快照，零次基线优化器更新。开发分支快进至 7a69401（实现、测试）和 17800b1（启动器）。未修改在跑的 Math-7B 快照。产物根目录为 outputs/grpo/ppu-fixed-baselines-1218。

## 实现

- [训练入口](../src/grpo/grpo.py) 的 fixed_amax_qdq 从 kall.pt 每组 (mean, raw, centered) 中读取 raw，检查宽度、覆盖、有限正值。7 个投影共用 4 组输入峰值，Q/K/V 和 gate/up 分别共享。零中心，不做均值补偿。rollout 与训练同用 [BitLinear](../src/Metis/Metis/bitlinear.py) 的固定全局激活尺度，块内 1×16 尺度随输入变化，超过校准峰值的输入截断，超限输入梯度为零。
- 两组均关闭 SVD，模拟 QDQ 与 BF16 GEMM，沿用 Direct 反向路径，使用 TE 风格随机舍入。Hadamard 启用仓库 NV recipe、torch_gemm、tile 16，在权重量化和权重梯度操作数路径使用旋转。前向激活本身未旋转。与 D 共享固定尺度和位置协议；D 使用中心化峰值和单独的 aligned 前反向算子，比较完整配方时需披露该差异。
- raw 模式自动注册 align_positions。BF16 可显式传 --align_position_ids true。无缓存、无显式位置时按二维 mask 累加减一，padding 填 1。解码保留生成器提供的位置与缓存。Qwen3 非思考双 EOS，Qwen2.5-Math Base 用原生模板和 EOS 151643。

## 验证和启动

- 7a69401/cpu.log 和 cuda.log 均为 SMOKE_OK。post3 卡 7 上执行 [fixed_baseline_smoke.py](../scripts/grpo/boxed/fixed_baseline_smoke.py) cuda。单层小型 Qwen2、Qwen3 × 两种配方，检查 raw 与 centered 区分、固定尺度参照、饱和区梯度、七个权重梯度、NaN 拒绝、左填充及缓存位置。四组短输入的末位 logits 最大绝对差均为 0。不能外推为全尺寸训练完全一致。
- 17800b1-direct 和 17800b1-hadamard 的 prepare.log 在 22:43:58 均退出 0，含真实 0.6B 校准摘要 e7f9c62a…，meta 模型验证 196 个投影、112 组，训练集和 256 题摘要、判分和位置检查通过。各自 command.sh 保存命令。17800b1/math15-template.log 通过 Math-1.5B 原始 tokenizer 的 256 题检查；未生成 1.5B 模型专属统计。开跑前用 [校准脚本](../scripts/grpo/fixed_svd/q17_calibrate.py) 对该模型分八卡生成 0–7 分片再 merge，在校准目录生成 kall.sha256，禁止复用其他模型峰值。
- 远端 tmux 中，w 为共享工作目录，j 为独立实验目录，含 commit 和从该提交 git archive 的 code/{src,scripts/grpo,configs/grpo,tools/guard_grpo_checkpoints.py}。以下为两组实际预检入口。run 才启动八卡训练。每卡微批与累积乘积 64，512 条、G8、最长 1024、线性 1e-6、seed 42、1569 步。

```bash
for arm in direct hadamard; do
    j=$w/fp4-post/outputs/grpo/ppu-fixed-baselines-1218/17800b1-$arm
    bash "$j/code/scripts/grpo/boxed/fixed_baseline.sh" "$w" "$arm" Qwen3-0.6B "$w/fp4-post/outputs/grpo/ppu-deepmath-boxed-1216/cal-0.6" 64 prepare
done
```

## 论文范围

建议同协议的 Direct、Hadamard 对照集中在 Qwen3-0.6B 和 Qwen2.5-Math-1.5B。7B 仅检验从 Base 出发的规模可行性，报告训练进度、稳定性和同协议起点到训练后的变化。按 D 单步成本估算一轮约 1090 PPU 卡时。其他方法步耗未实测，不能据此断言无法运行，也不能声称 7B 优于这些基线。
