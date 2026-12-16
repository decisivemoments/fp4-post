# 创智 kvcache3 上 Qwen3-1.7B 冻结样本梯度诊断

2026-12-16 上海时间。[post2 非思考 D](ppu_qwen17_fixed_2026-12-15.md)在 151–200、201–250 的训练梯度范数中位数为 2.261、3.197。用第 100 步模型生成一次，锁定题目、回答、长度、掩码与奖励，比较 100、200、300 步的裁剪前参数梯度。实验不更新权重，不改变 post2 的训练。

## 口径

- 在 100818 题中排除 256 道校准题，固定随机种子 1216 抽取 64 题。每题 8 个回答，非思考、温度 1、top-p 1、top-k 0、上限 1024。按训练判分器打分。只对有对有错的题反传，同组全对或全错的优势均为零。题目来自训练池，本诊断不评估泛化。
- 每题单独反传，组内样本标准差加 1e-4 归一化优势，以当前 log-prob 的 detached 值作旧 log-prob，ratio 为 1，beta 为零。按该题有效 completion token 数归一化。右侧 padding 不进入损失和激活统计。记录全部参数梯度的 L2 范数。按题等权计算平方均值再开根，另报中位数。该值不等于线上 64 题合并后全局范数，组间相消和跨题长度权重不同。
- g4 与 g4b 使用训练时 QDQ 前向及 G4 反向，两次随机舍入种子相邻。saved 保持前向 Xq、Wq，反向用 BF16 dY，三次的有效 token log-prob 必须逐位一致。bf16 保留 W-SVD 参数化、关闭投影的前反向量化和激活截幅，同样本重新前向。bf16 与 saved 的差异包含前向函数和截幅导数变化。所有模式都使用相对 position IDs。回放时直接按分支形状建层，严格加载所有参数，避免重复对已被断点覆盖的基础权重分解。
- 按零基层号汇总，层贡献为该层梯度平方均值增量除以全模型增量，可为负。词嵌入、最终归一化和输出头在分母中单列。表中参数、投影、模块、层相互嵌套，只在同一级求和。每层 q、o、gate、down 的输入代表四组共享统计。偏移为各题各组均值偏差平方和与固定均值平方和之比的平方根，截幅按所有有效元素的百万分比统计。

## 快照与远端命令

在 kvcache3 的共享仓库根目录执行。代码取 post2 的 cc438da 加 81b2a2e 恢复快照。[生成](../scripts/grpo/fixed_svd/q17_probe/panel.py)、[回放](../scripts/grpo/fixed_svd/q17_probe/replay.py)、[汇总](../scripts/grpo/fixed_svd/q17_probe/report.py)均由独立目录启动。12:40:09 启动采样，12:43:45 启动队列。依赖沿用[方案二](ppu_plan2_2026-12-16.md)中的 tmux 路径。

```bash
w=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
b=$PWD/outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13
q=$b/q17-nothink-fixed-post2-1215
r=$b/q17-layer-probe-1216
p=scripts/grpo/fixed_svd/q17_probe
mkdir "$r"
git archive 961f984 "$p" | tar xf - -C "$r"
cp -a "$q/resume-81b2a2e" "$r/code"
git rev-parse cc438da 81b2a2e 961f984 > "$r/source.txt"
(cd "$r" && sha256sum code/src/grpo/{grpo,q06_positions,q17_checkpoint}.py code/src/Metis/Metis/{bitlinear,quant}.py "$p"/* > inputs.sha256)
tmux new-session -d -s q17-panel "bash $r/$p/generate.sh $w $r >$r/generate.log 2>&1"
git archive c15a346 "$p"/{replay.py,report.py,run.sh} | tar xf - -C "$r"
git rev-parse c15a346 >> "$r/source.txt"
(cd "$r" && sha256sum "$p"/{replay.py,report.py,run.sh} > replay.sha256)
tmux new-session -d -s q17-probe "bash $r/$p/run.sh $w $r >$r/queue.log 2>&1"
```

原始文件在 r 下。panel-*.json 及 panel.sha256 冻结样本，generate*.log、queue.log、replay-步数-卡号.log 记录进展。step-步数/rank-*.jsonl 保存逐题结果，summary.txt、各模式 CSV 和 activation.csv 汇总，done 表示该步完成。队列每 30 秒检查 resume-ready.json 和空卡。加载时再核对 trainer_state、latest、19 个文件大小、校准 SHA-256 及参数键。

## 12:47 结果

12:44:52 采样完成，64 题共 512 条，其中 13 题的 104 条轨迹进入反向。100 步于 12:45:29 完成，200 步于 12:46:02 完成。12:47:11 队列 q17-probe 正在等待 post2 第 300 步完整断点。以下为 100 → 200，未包含第 300 步。见[全部 28 层](results/ppu_q17_layers_100_200_2026-12-16.csv)。

|精度|按题范数 RMS 100 → 200|按题范数中位数 100 → 200|第 2 层平方增量贡献|
|---|---|---|---:|
|训练 G4|41.55 → 79.34|24.14 → 52.66|33.56%|
|第二次 G4|40.98 → 76.22|24.38 → 52.82|33.30%|
|保存的 Xq、Wq 配 BF16 dY|39.76 → 74.54|24.91 → 51.69|32.11%|
|BF16 前反向|31.57 → 47.37|15.89 → 28.97|35.87%|

- 每种模式 13 题均增长。第一种 G4 中，贡献最大的单题占平方增量 30.5%。同批回答下 BF16 与 QDQ 的 token log-prob MAE 按题均值 0.438 → 0.742。即时切换 BF16 dY 仍明显增长，完整 BF16 下也增长。不能据此排除历史 FP4 更新的累积影响。
- G4 各层 RMS 都上升。层 1、2、3、4 共解释 56.54% 的全模型平方增量。层 2 从 24.71 升至 46.30，层 15 倍数最大，为 2.147 倍。全模型 MLP 占 81.38%，注意力占 18.37%。层 2 的 down_proj 占 22.66%（warmup_linear 12.05%、vlinear 9.81%），gate_proj 占 9.82%（ulinear 9.68%）。层 1、3 的 gate_proj 各占 8.74%、6.04%。层 2 的 down_proj 在 BF16 下仍占 32.5%。层 2 在第 100 步本身已占较大份额，贡献高不证明它触发了其他层增长。
- 层 2 均值偏移 1.223 → 1.199，采样有效元素两次均无截幅。层 27 偏移 1.167 → 1.927。两档最大逐层截幅率均低于 0.17 ppm。尚无证据支持第 2 层截幅增多导致梯度上升。13 题选自第 100 步策略，后续断点按固定优势回放，不能解释所有在线样本或直接判定稳定性。
