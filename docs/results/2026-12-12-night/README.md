# Pro 6000，12 月 12 日夜间实验记录

这一目录包含被冻结轨迹回放、两款小模型的高 batch 烟测与 Direct 基线，以及三款模型的 Moving Mean GRPO 正式对照。当前归档状态和快照时间见 [snapshot.json](pro6000/snapshot.json)。原队列结束后，归档任务会在同一路径发布完整快照。

三批 Pro 6000 实验使用 `report_to=none`，实验目录内没有 TensorBoard event 文件。逐步记录从原始终端日志与 Hugging Face Trainer 状态提取。对每次尝试，以已保存 checkpoint 的 `log_history` 为准，并补入终端日志中已打印的更新。保留中止与烟测的原路径，以便筛选正式组。

| 文件 | 论文用途 |
| --- | --- |
| [grpo-step-metrics.csv](pro6000/grpo-step-metrics.csv) | 逐优化器步的 reward、loss、梯度范数、学习率、累计 token、每步耗时、生成长度、截断率和奖励零方差组比例。 |
| [grpo-run-summary.csv](pro6000/grpo-run-summary.csv) | 各次尝试的记录数、最后步数、checkpoint 步数和末五步均值。 |
| [same-weight-logprob-summary.csv](pro6000/same-weight-logprob-summary.csv) | 逐 rank、样本及 optimizer step 的 decode/full log-prob 差异，包含显式位置对齐前后的 MAE 和分位数。逐 token 数据保存在原始归档中。 |
| [frozen-logprobs.csv](pro6000/frozen-logprobs.csv) 与 [frozen-reconstruction.csv](pro6000/frozen-reconstruction.csv) | 六模型三输入域上的回放 log-prob MAE 与激活重建误差，保留 Direct 对照、配置、域和来源。筛掉来源为 `smoke/` 的行可得正式结果。 |
| [run-configurations.json](pro6000/run-configurations.json) | 模型、数据、训练和启动参数的结构化汇总。包括 seed、生成上限、batch、梯度累积、ZeRO、CUDA Graph 和保存策略。 |
| [raw-evidence.tar.gz](pro6000/raw-evidence.tar.gz) 与 [raw-inventory.csv](pro6000/raw-inventory.csv) | 精确保存终端和队列日志、checkpoint 中的 Trainer 元数据、原始回放 CSV、逐 token 诊断和参数。清单含原相对路径、字节数和 SHA-256。 |

三组实验的详细口径、样本来源和命令分别见 [冻结回放](../../fp4_mean_svd_replay.md)、[小模型高 batch 对照](../../fp4_native_small_fast.md) 和 [Moving Mean 夜间对照](../../fp4_native_moving_panel.md)。历史运行源码可以从 [GitHub 复现分支](https://github.com/decisivemoments/fp4-post/tree/3201a3caf54b7eb696832e28e460f1bd71e66f2e/pro6000) 取回。

服务器的原始实验目录继续保存模型 checkpoint 和数据。论文日志归档另存在 CFS 的 `outputs/archive/paper-logs-2026-12-12/`。原始归档内部路径相对于 `outputs/grpo/`。在 Pro 6000 仓库根目录用下列命令复取，输出目录使用独立新路径。

```bash
/usr/bin/python3 tools/archive_paper_logs.py --host pro6000 --status final \
  --output outputs/archive/paper-logs-2026-12-12/manual-export \
  nvfp4-mean-svd-2026-12-12 native-small-fast-2026-12-12 native-moving-panel-2026-12-12
```

夜间收尾脚本等两个正式队列退出后再导出最终证据，并把更新提交到 GitHub 开发分支。后续 Native GRPO 启动可设置 `GRPO_REPORT_TO=tensorboard` 保存原生 events，运行环境需安装 TensorBoard。 [一次性归档脚本](../../../scripts/grpo/finalize_native_night_logs.sh)
