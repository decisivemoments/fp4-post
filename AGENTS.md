# AGENTS.md

## 实验状态与排程

讨论论文进度、建议新增对照或排程前，先读 [当前实验状态](docs/experiment_status.md) 和对应实验记录。日期较早的排程只用于追溯。更新实验状态时同步修改该索引及论文计划，注明机器、配方、步数、证据和时间。

## 代码版本与实验快照

- 本地开发提交到 `codex/fp4-thesis-diagnostics`，通过仓库的 GitHub `origin` 同步。Pro 6000 主工作树和创智共享盘工作树使用同一分支。另一个环境有独有改动时，先单独提交并检查差异，再合并。
- 同步前检查工作树和分支，只允许 fast-forward。创智无法访问 GitHub 时，用已发布分支的 Git bundle 同步。[工作树、数据位置与同步命令](docs/repository_layout.md)
- 服务器长跑从实验目录下的源码快照启动。记录来源 commit，保留随实验使用的脚本和参数。源码、精简结果与实验记录通过 Git 同步。模型、环境、原始日志和 checkpoint 按各服务器的持久化目录管理。
- 历史运行源码按实验归档在 GitHub 的独立复现分支。从仓库的复现索引查找固定提交，再取出对应目录。[复现索引与取回命令](docs/repository_layout.md#从-github-取回历史源码)

## 实验输出与本地存储

- 仓库根目录的 `outputs` 是符号链接。在当前 Pro 6000 主机上，它指向 `/cfs/users/zhangjunyi/fp4-post-outputs`，容量和用量按 CFS 计算。其他主机上可用 `readlink -f outputs` 确认实际路径。
- 启动实验时，让脚本、命令和文档统一使用仓库下的 `outputs/...` 路径。GRPO 训练、checkpoint、原始日志、回放和评测按实验组织在 `outputs/grpo/<实验名>/`，重跑放在独立子目录。初始记录和新配置应分别保存。
- 原始输出走 `outputs/`，可提交的精简结果和实验说明放在 `docs/results/` 与 `docs/`。本地额外模型位于 `/cfs/users/zhangjunyi/fp4-post-models`，该目录用于读取模型资产。
- 执行实验尽量用仓库里的 `.sh` 启动脚本。每次实验在对应文档中记录实验内容和参数、启动脚本或完整命令，以及原始产物与最终结果文件的位置。
- 预计耗时较长的实验，应在日志中合理记录进度事件。框架未自带进度或耗时信息时，按合适的阶段或批次记录时间戳、已完成量与总量、累计耗时，并在可估算时记录剩余时间。
- 更新仍被后台 Bash 进程读取的启动脚本时，用同目录临时文件原子替换。原地重写会让 Bash 在子进程退出后按旧文件偏移继续读，可能让已经保存 checkpoint 的队列退出。

## 创智 PPU 实例

- PPU DeepMath GRPO 新实验使用[已归档的 boxed 数据](data/deepmath-boxed-v1/README.md)。启动前核对训练集和校准题单摘要，按模型重算或核对固定 mean 与中心化 amax，并检查判分正负例和 position IDs。旧裸答案数据仅用于历史复现与诊断。

- 用户讨论创智 PPU 工作区，或用 `test`、`post1`、`post2`、`tmux 0/1/2` 或 `public/zjy_workspace` 指代其中的实例、连接或目录时，先读 [创智 PPU 实例与共享盘](docs/inspire_ppu_workspace.md)。
- 创智 PPU 的长时间训练、评测队列和大文件下载必须在目标服务器内部的 tmux 会话启动。本机网络有时会中断，本机 tmux 仅用于连接和查看。启动前确认会话所在实例并把实验日志写到共享盘。 [远端 tmux 操作](docs/inspire_ppu_workspace.md#长时间实验在服务器内部启动)
