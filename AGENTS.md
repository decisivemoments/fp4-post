# AGENTS.md

## 实验输出与本地存储

- 仓库根目录的 `outputs` 是符号链接。在当前 Pro 6000 主机上，它指向 `/cfs/users/zhangjunyi/fp4-post-outputs`，容量和用量按 CFS 计算。其他主机上可用 `readlink -f outputs` 确认实际路径。
- 启动实验时，让脚本、命令和文档统一使用仓库下的 `outputs/...` 路径。GRPO 训练、checkpoint、原始日志、回放和评测按实验组织在 `outputs/grpo/<实验名>/`，重跑放在独立子目录。初始记录和新配置应分别保存。
- 原始输出走 `outputs/`，可提交的精简结果和实验说明放在 `docs/results/` 与 `docs/`。本地额外模型位于 `/cfs/users/zhangjunyi/fp4-post-models`，该目录用于读取模型资产。
- 执行实验尽量用仓库里的 `.sh` 启动脚本。每次实验在对应文档中记录实验内容和参数、启动脚本或完整命令，以及原始产物与最终结果文件的位置。
- 更新仍被后台 Bash 进程读取的启动脚本时，用同目录临时文件原子替换。原地重写会让 Bash 在子进程退出后按旧文件偏移继续读，可能让已经保存 checkpoint 的队列退出。
