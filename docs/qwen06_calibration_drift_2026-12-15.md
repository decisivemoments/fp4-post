# Qwen3-0.6B 校准漂移诊断

2026-12-15，Pro 6000，冻结权重。建议四组消融共用一次离线校准，暂不增加逐步更新。权重变化后重估全通道均值及残差峰值能改善局部重建，整模型预测却没有稳定改善。四组新训练均未启动。

## 设计与结果

比较原始模型、共同的 step 200、[两条固定配方续训](results/pro6000-qwen06-resume-2026-12-15/README.md)各自的 300、400、450。文件名 amax-200 表示从 amax 目录读取共用起点。每份权重均测原生 W-SVD 的无均值和全通道均值，原始、200 和两个 450 还测 Direct。共用起点和 Mean64 续训另测历史 K=64。FP32 合并低秩和残差权重，关闭 TF32，舍入到 BF16 作为每个 checkpoint 自身的参考。对照 Direct 使用同一稠密权重。原训练都经过 W-SVD，尚无全通道训练轨迹。

- static 沿用初始 BF16 的 256 条校准序列，112 组输入，196 个投影。refresh 在同一批 token 和 mask 上用当前 BF16 权重重算，隔离权重漂移。Step 0 的三套统计逐张量相等。
- batch1、batch2 用该 checkpoint 的历史生成序列分别重放两个不重叠的批次，各 32 题 × 8 条。在相应 FP4 路径的静态配置下收集有效 token 的均值和通道极值，再一次性替换统计。原始模型使用 BF16 回答，其余使用原续训配方回答。这检验单批估计的迁移性，未模拟连续更新、反传或不同权重下的真实相邻训练步。前 64 题已用于诊断校准，不作为此对照的测试题。
- 测试用其后 64 题每题第 1 条回答，沿回答相对长度等距取 32 个预测位置，短回答可能重复位置。计算 KL(BF16 || FP4)，单位为 nat，越小越好。相同 checkpoint 各方案使用同一前缀，不跨 checkpoint 直接比较绝对 KL。截幅按 112 组输入有效元素计，排除 padding 和锚点。局部重建使用相同 BF16 输入、原生 TE NVFP4 量化解码并加回均值，误差为全部有效元素的误差 L2 范数与输入 L2 范数之比。

| 权重 | 全通道均值相对漂移 | 原始峰值绝对相对变化 | 中心化峰值绝对相对变化 |
|---|---:|---:|---:|
| 共用 200 | 14.45% | 0.82% | 1.24% |
| Amax 300 | 15.72% | 0.82% | 1.49% |
| Amax 400 | 15.94% | 0.98% | 1.25% |
| Amax 450 | 16.04% | 0.92% | 1.30% |
| Mean64 300 | 15.77% | 1.24% | 1.54% |
| Mean64 400 | 16.46% | 1.30% | 1.47% |
| Mean64 450 | 16.96% | 1.39% | 1.91% |

表内为 112 组中位数。均值漂移以差向量的 L2 范数除以初始向量范数。训练后七份权重的局部重建相对误差在 refresh 后平均下降 0.10%（无均值）及 2.16%（全通道）。整模型上两种宽度各包含七个 W-SVD、三个 Direct 对照。下表等权平均每个对照相对 static 的 KL 变化，负值表示改善。

| 配置 | 同输入重校准 | 两批模拟更新合计 | 更新后 KL 下降次数 |
|---|---:|---:|---:|
| 无均值 | −0.51% | +0.93% | 11/20 |
| 全通道 | +0.58% | +0.71% | 7/20 |

20 个训练后静态配置的截幅率中位数约 0.035 ppm，最高 0.157 ppm。Mean64 450 采用历史 K=64 时 refresh 将 KL 从 0.3892 降至 0.3663，配对差 −0.0229，近似 95% 区间 [−0.0687, +0.0228]。不能据此将其生成触顶回升归因于统计漂移。各配置复用权重和题目，计数为描述性结果。区间以题为单位，均值 ± 2 个标准误，未作多重校正。没有测重新生成的正确率或训练长期稳定性。

[汇总](results/qwen06-drift-2026-12-15/summary.csv) · [逐题 KL](results/qwen06-drift-2026-12-15/questions.csv) · [局部重建](results/qwen06-drift-2026-12-15/reconstruction.csv)

## 复现

原始结果在 Pro 6000 的 outputs/grpo/qwen06-calibration-drift-2026-12-15/run1/，父目录保留首次 aminmax 参数错误的日志。依赖原 1024 队列的 code、Step 0 校准与生成、固定双分支的权重和回答。重跑时更换目录。每个阶段在服务器 tmux 中启动，第二阶段复用第一阶段的 fresh.pt 文件。八个进程与 GPU 0–7 一一对应，顺序见 run.sh。

```bash
d=outputs/grpo/qwen06-calibration-drift-2026-12-15/run1
p=scripts/grpo/fixed_svd/drift
mkdir -p "$d/local"
git archive 9eb03ce "$p" scripts/grpo/fixed_svd/fixed_svd.py | tar -xf - -C "$d"
git rev-parse 9eb03ce > "$d/commit"
bash "$d/$p/run.sh" "$d" > "$d/queue.log" 2>&1
git archive 245fcf5 "$p" | tar -xf - -C "$d/local"
git rev-parse 245fcf5 > "$d/local/commit"
bash "$d/local/$p/local.sh" "$d" > "$d/local/queue.log" 2>&1
python3 "$d/local/$p/summarize.py" "$d" docs/results/qwen06-drift-2026-12-15
```
