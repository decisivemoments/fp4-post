# PPU DeepMath boxed v1

[固定数据提交 2151894](https://github.com/decisivemoments/fp4-post/tree/21518940980567d7b3b7289152f96dc4118891be) 位于 codex/deepmath-boxed-v1。包含训练 Parquet、manifest、256 题校准索引和 ID、隔离记录、两个旧索引映射和来源声明。训练只读 train-data/。保留原 PPU 提示词，参考答案使用 `$\boxed{…}$`，配合项目 custom_accuracy_reward。详见[清洗记录](../../docs/ppu_deepmath_boxed_2026-12-16.md)和 [NOTICE](NOTICE.md)。

在 Linux 服务器仓库根目录运行以下命令。目标必须不存在。恢复按固定提交取出，不切换工作树。缺少对象时从 origin 获取数据分支。

```bash
bash data/deepmath-boxed-v1/restore.sh outputs/grpo/deepmath-boxed-v1
python3 src/grpo/boxed_guard.py outputs/grpo/deepmath-boxed-v1/train-data
```

如有原始 10 片，可在 PyArrow 25.0.1 环境下独立复建。selection.json 中 holdout 是按规范化题目哈希排序后的零基索引，其余是旧训练集 shuffle 后的零基索引。脚本检查原始分片、旧版和最终 Parquet 哈希。

```bash
python3 data/deepmath-boxed-v1/rebuild.py outputs/assets/deepmath-103K/data outputs/grpo/boxed-rebuilt
python3 src/grpo/boxed_guard.py outputs/grpo/boxed-rebuilt/train-data
```

新训练用 scripts/grpo/boxed/prepare.py 和独立的 launch.sh 快照。校准需另行生成，不能把旧行号或旧 kall.pt 用于新题单。旧 plan2 脚本只用于按历史提交复现。archive.sh 为首次归档脚本，恢复不需要重新发布。
