# 12 月 13 日实验归档

| 记录 | 状态 | 精简结果 | 持久盘原始日志 |
| --- | --- | --- | --- |
| 创智 12 月 12 日 QAD、GRPO 和诊断 | 最终快照，含失败记录 | [快照](inspire-night/snapshot.json)、[QAD 曲线](inspire-night/qad-step-metrics.csv)、[GRPO 曲线](inspire-night/grpo-step-metrics.csv) | `outputs/archive/ppu-evidence-2026-12-13-sync/night/raw-evidence.tar.gz` |
| 创智 12 月 13 日 Direct QAD 和两条长程 GRPO | 11:29 运行中快照 | [快照](inspire-current/snapshot.json)、[QAD 曲线](inspire-current/qad-step-metrics.csv)、[GRPO 曲线](inspire-current/grpo-step-metrics.csv) | `outputs/archive/ppu-evidence-2026-12-13-sync/current/raw-evidence.tar.gz` |
| Pro 6000 12 月 13 日单卡 GRPO | 两条任务已停止 | [快照](pro6000-stopped/snapshot.json)、[GRPO 曲线](pro6000-stopped/grpo-step-metrics.csv) | `outputs/archive/pro6000-evidence-2026-12-13-sync/stopped-grpo/raw-evidence.tar.gz` |
| Pro 6000 12 月 12 日夜间实验 | 最终快照 | [夜间实验归档](../2026-12-12-night/README.md) | `outputs/archive/paper-logs-2026-12-12/` |

时间为北京时间。表中原始日志路径相对于对应服务器的项目工作树。各快照的 `raw-inventory.csv` 逐文件记录相对路径与 SHA-256，`raw-evidence.sha256` 校验完整归档。正在运行的实验继续写各自的原始目录。模型、训练数据和 checkpoint 保存在服务器持久盘。

本次实际使用的运行源码、启动脚本和逐文件哈希已补到 [复现分支固定提交](https://github.com/decisivemoments/fp4-post/tree/246b22b043ec28b510dc5ca4455b1fa5ca7bc753)。QAD 的既有结论及缓存问题见 [历史 QAD 汇总](../ppu_qad_results_2026-12-13.md)，修复后训练与长程 GRPO 的配置见 [运行记录](../../qad_direct_rerun_and_qwen06_grpo_2026-12-13.md)。
