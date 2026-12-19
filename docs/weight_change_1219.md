# 双固定训练的权重变化放大

12 月 19 日 15:51–15:53 上海时间，post3 内部 tmux 的 amp7、ampmath15、ampq06，CPU 只读，零次训练更新。[六行汇总](results/weight_change_1219.csv)来自 outputs/grpo/q06-math-amplification-1219 下三个同名 CSV，逐投影结果、日志和脚本保留在该目录。各训练使用相同 aligned_backward.py。CPU 对照训练快照 operand(x,False) 的 BF16 中间值乘以全局尺度，随机 BF16 矩阵宽 1024、1536、3584、18944 均逐元素相同。未模拟实际 GEMM 和校正项的舍入。

每模型按分支拼接 196 个完整矩阵计算 Frobenius 范数。rel_bf16 为两端点权重差除以起点范数，rel_fp4 对两个端点按各自矩阵的 amax 和每 16 元素块尺度重构后同样计算。relative_gain 为后者除以前者。absolute_gain 直接用两个差量范数相除。changed_fraction 统计重构值不同的元素比例，包括尺度变化，不能当成纯量化码翻转率。R 对应 warmup_linear.weight，V 对应 vlinear.weight，不含 U、s，不能外推合成权重变化。

|模型及训练机|步数|R 放大|V 放大|R 的 FP4 相对变化|V 的 FP4 相对变化|
|---|---|---:|---:|---:|---:|
|Qwen3-0.6B post2|100→200|11.29|11.49|0.4084%|0.4025%|
|Math-1.5B test|100→200|13.36|9.96|0.2881%|0.5901%|
|Math-7B post3|100→170|11.72|9.47|0.3884%|0.8052%|

小模型已无 170 档，7B 第 170 步来自 retained-170，其他均从 batch-64/train 取。区间不同，不能按步数线性外推。两个稳定组也有约十倍放大，单看倍数不足以解释 7B 的梯度。7B 的 V 重构变化最大，零基第 17 层 down_proj 为 1.619%，R 最大在第 27 层 k_proj 为 0.769%。两组小模型同样由 down_proj 和 k_proj 分别居首。不能据此定位梯度来源。

在上述输出目录内使用[脚本](../tools/measure_fp4_change.py)，py 为共享工作区 runtime/envs/fp4-ppu/bin/python。复跑使用新目录，脚本拒绝覆盖同名 CSV。

```bash
export CUDA_VISIBLE_DEVICES=''
OMP_NUM_THREADS=10 nice -n 10 "$py" -u probe/measure_fp4_change.py ../ppu-math7-base-1218 math7 170 >math7.log 2>&1
OMP_NUM_THREADS=5 nice -n 10 "$py" -u probe/measure_fp4_change.py ../ppu-math15-base-1218/test math15 200 >math15.log 2>&1
OMP_NUM_THREADS=5 nice -n 10 "$py" -u probe/measure_fp4_change.py ../ppu-q06-aligned-post2-1217-1 q06 200 >q06.log 2>&1
```
