# 创智 QAD 第 50 步初始化的 20 步 GRPO 对照

五个模型统一比较原始权重和修正后的 Direct G4 QAD 第 50 步权重。固定蒸馏步数和精度用于跨模型复现。第 50 步为用户提出的预算点，协议确定时已看到部分 0.6B 和 1.7B 持出结果。已有的 512 题持出曲线用于描述 QAD 阶段和检查 KL 与正确率是否一致。 [QAD 重跑结果](results/ppu_qad_rerun_2026-12-13.md)

每个模型的两路用相同的 Direct W4A4G4 GRPO、题池和种子，跑 20 次优化更新。训练沿用 G8、每步 8 道题及 64 条生成、最多 1,024 token、每卡 batch 1、累积 8、ZeRO-2、学习率 1e-6 和训练种子 42。保留输入数据哈希、逐步日志和第 20 步权重。训练所用量化权重缓存使用含 ZeRO 参数版本刷新回调的源码。

0.6B、Math-1.5B、Math-7B 和 4B Instruct 的原始 Direct 训练复用旧的第 20 步权重，旧训练路径由启动器校验并记录。四份旧训练数据的 SHA-256 相同，本轮两路共用这份已归一化的训练题池。1.7B 原始 Direct 和五个模型的 QAD 初始化重新训练。复用的权重仍用本轮统一设置重新评测。旧基线和本轮训练使用各自源码快照。 [旧基线结果](results/ppu_qad_results_2026-12-13.md#20-步-grpo)

两路在第 0、20 步各用相同的 128 道持出题重采样，评测为 Direct W4A4 QDQ、G4、种子 43、最多 2,048 token。记录每题样本，用题为抽样单位报告配对区间。主表给出第 0 步两组差值、第 20 步两组差值及其变化，同时报告有效组、生成 token 和运行卡时。128 题取自既有 512 题面板，换种子只改变生成样本。五模型单训练种子的结果是固定配方下的复现，论文计划中的 0.6B 和 Math-1.5B 是优先主对照。

实验目录是共享盘仓库下的 `outputs/grpo/ppu-qad-step50-grpo-2026-12-13/`。源码快照记录在 `source-commit.txt`，归档的训练与评测源码来自 `52cc594a51c6aab78eced2414f554b05d8ce2ef2`，启动参数保存在该目录的 `launch-reuse-direct.sh` 和各阶段的 `command.sh`。两个队列在各自服务器内的 `qad-step50-grpo-20261213` tmux 会话等待现有持出队列释放设备。

| 实例 | 等待的评测会话 | GRPO 模型顺序 |
| --- | --- | --- |
| post1 | `qad-eight-card-post1` | Qwen3-0.6B → Qwen2.5-Math-1.5B → Qwen2.5-Math-7B |
| test | `qad-eight-card-test` | Qwen3-1.7B → Qwen3-4B-Instruct-2507 |

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
run=outputs/grpo/ppu-qad-step50-grpo-2026-12-13
# On the destination instance, set role to post1 or test.
tmux new-session -d -s qad-step50-grpo-20261213 \
  bash "$PWD/$run/launch-reuse-direct.sh" "$workspace" "$PWD/$run" "$role"
```

 [仓库启动器](../scripts/grpo/run_ppu_qad_step50_grpo.sh)
