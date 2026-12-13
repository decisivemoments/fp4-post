# 创智按自由生成选择 QAD 初始化的 20 步 GRPO 对照

三个小模型比较原始权重和从修正后 QAD 快照中选出的单个起点。在既有 512 道题的自由生成结果上比较 G4、G16 各第 10、25、50、100 步。选择按正答数降序，其次按有效组数降序，再选蒸馏步数较少的快照。仍相同则选 G4。主比较在查看过部分 QAD 结果后从固定 G4 第 50 步改为上述规则。两个大模型在有余量时用固定 G4 第 50 步接续，作为固定预算扩展。教师前缀 KL 用于解释训练过程。 [QAD 重跑结果](results/ppu_qad_rerun_2026-12-13.md)

每个模型的两路用相同的 Direct W4A4G4 GRPO、题池和种子，跑 20 次优化更新。训练沿用 G8、每步 8 道题及 64 条生成、最多 1,024 token、每卡 batch 1、累积 8、ZeRO-2、学习率 1e-6 和训练种子 42。保留输入数据哈希、逐步日志和第 20 步权重。训练所用量化权重缓存使用含 ZeRO 参数版本刷新回调的源码。

0.6B、Math-1.5B、Math-7B 和 4B Instruct 的原始 Direct 训练复用旧的第 20 步权重，旧训练路径由启动器校验并记录。四份旧训练数据的 SHA-256 相同，本轮两路共用这份已归一化的训练题池。1.7B 原始 Direct 和五个模型的 QAD 初始化重新训练。复用的权重仍用本轮统一设置重新评测。旧基线和本轮训练使用各自源码快照。 [旧基线结果](results/ppu_qad_results_2026-12-13.md#20-步-grpo)

两路在第 0、20 步各用相同的 128 道原开发集题重新评测，设置为 Direct W4A4 QDQ、G4、种子 43、最多 2,048 token。启动前按题 ID 和 prompt 检查此面板、512 道选点题和训练题池互不重叠。原开发集曾用于早期探索，因此这轮终点只独立于本轮选点。记录每题样本，用题为抽样单位报告配对区间。主表给出第 0 步两组差值、第 20 步两组差值及其变化，同时报告有效组、实际生成 token、QAD 额外监督 token 和运行卡时。论文计划中的 0.6B 和 Math-1.5B 是优先主对照。

实验目录沿用共享盘仓库下的 `outputs/grpo/ppu-qad-step50-grpo-2026-12-13/`。源码快照记录在 `source-commit.txt`，归档的训练与评测源码来自 `52cc594a51c6aab78eced2414f554b05d8ce2ef2`，启动参数保存在该目录的 `launch-small-first.sh` 和各阶段的 `command.sh`。各模型的 `selected.txt` 记录选中的快照路径及选点指标。

现有小模型评测完成后，两个队列在各自服务器内的 `qad-step50-grpo-20261213` tmux 会话接上。旧评测调度器在大模型派发前挂起，运行中的小模型评测继续。GRPO 完成或退出时恢复旧调度器，另有 tmux 守护会话在 GRPO 进程被终止时恢复调度。

| 实例 | 小模型 GRPO 顺序 | 有余量时接续 |
| --- | --- | --- |
| post1 | Qwen3-0.6B → Qwen2.5-Math-1.5B | Qwen2.5-Math-7B |
| test | Qwen3-1.7B | Qwen3-4B-Instruct-2507 |

大模型 GRPO 只在北京时间 12 月 14 日 08:00 或之前有空时启动，为 10:00 之前预留两小时。已经启动的训练和评测继续到结束。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
run=outputs/grpo/ppu-qad-step50-grpo-2026-12-13
# On the destination instance, set role to post1 or test.
tmux new-session -d -s qad-step50-grpo-20261213 \
  bash "$PWD/$run/launch-small-first.sh" "$workspace" "$PWD/$run" "$role"
```

 [仓库启动器](../scripts/grpo/run_ppu_qad_step50_grpo.sh)
