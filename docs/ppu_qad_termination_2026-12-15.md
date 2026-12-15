# 0.6B 与 4B 的 QAD 截断分析和 BF16 对照

2026-12-15 09:33（北京时间）在创智服务器内排队。test 在 0.6B 非思考模式 512 题复验后运行 Qwen3-0.6B，post1 在已有队列结束后运行 Qwen3-4B-Instruct-2507。只新增原始 BF16 教师推理，量化结果复用 Direct 和 QAD 在 GRPO 第 0、20 步的日志。两组分别沿用对应 original-step0 的评测脚本、提示模板和判分逻辑。DeepMath 复验 512 题，每题 4 次生成，8 卡，batch 4，seed 43，生成上限 2048 token。

共享盘根目录为 `outputs/grpo/ppu-qad-termination-20261215/`。沿用源码 52cc594a51c6aab78eced2414f554b05d8ce2ef2 的实验快照和各自补丁。该目录保留 launch.sh、compare.py、source-commit.txt 以及 test-command.sh 和 post1-command.sh。启动方式如下，role 在对应实例取 test 或 post1，仅在全新输出目录启动。

```bash
root=outputs/grpo/ppu-qad-termination-20261215
tmux new-session -d -s qad-teacher-replay-20261212 bash "$PWD/$root/launch.sh" "$role"
tmux set-option -t qad-teacher-replay-20261212 destroy-unattached off
```

每个模型子目录内 command.sh 保存完整评测和汇总命令，queue.log 和 run.log 记录进度，rank-*.jsonl 保留样本，summary.json 与 comparison.jsonl 为预期产物。后者先列第 20 步和起点的对照，再列 BF16 统计。量化输入位于共享盘 outputs/grpo 下的以下目录。

- 4B 使用 `ppu-qad-grpo-replication-2026-12-14.DqRcDy/Qwen3-4B-Instruct-2507/`。
- 0.6B 使用 `ppu-qad-nonthinking-grpo20-2026-12-14.JWbD2f/test/replication512-20261215/`，早期 128 题见其父目录。

## 排队时的逐题结果

原始分析见根目录 4b-initial.jsonl 和 06b-128.jsonl。每题统计四次生成中 QAD 相对 Direct 的截断次数变化，按截断次数减少、持平、增加分组。下表每格为题数和净增正答条数。

| 模型与步数 | 截断减少 | 持平 | 截断增加 | 总净增 |
|---|---:|---:|---:|---:|
| 4B 512 题，第 0 步 | 165 / +171 | 304 / −2 | 43 / −20 | +149 |
| 4B 512 题，第 20 步 | 177 / +169 | 290 / −10 | 45 / −30 | +129 |
| 0.6B 128 题，第 0 步 | 51 / +10 | 75 / −1 | 2 / 0 | +9 |
| 0.6B 128 题，第 20 步 | 52 / +7 | 70 / −3 | 6 / −2 | +2 |

按题 ID 和采样序号对齐，4B 第 20 步由错转对 226 条，其中 216 条原先截断，189 条同时变为未截断。由对转错 97 条，其中 47 条从未截断答对变为截断答错。0.6B 第 20 步由错转对 44 条，其中 10 条原先截断，由对转错 42 条。不同模型的采样序号无法保证相同的生成轨迹。按截断变化分组也依赖于实际生成结果，两种统计均仅描述关联，无法识别截断对正确率的因果贡献。

## 1.7B 接续评测

2026-12-15 10:11 在 post1 的服务器端 tmux 会话 `qad-grpo-replication-20261214` 排队。沿用守护进程已保护的会话名。预检已确认 512 个不同题号、原 128 题前缀、权重和非思考模板。等 4B 教师会话退出且八卡空闲后，依次评原始和 QAD 的第 20 步、原始和 QAD 的第 0 步、原始 BF16 教师。QAD 使用 G16 第 100 步。每组沿用 seed 43、batch 4、每题生成 4 次、上限 2,048 token。仅推理，不重新训练。

共享盘目录为 `outputs/grpo/ppu-qad-nonthinking-grpo20-2026-12-14.JWbD2f/post1/replication512-20261215/`。该目录的 `command.sh` 记录启动命令，`launch.sh` 和 `run.py` 控制队列，`code` 链接到原始冻结快照（来源 52cc594a51c6aab78eced2414f554b05d8ce2ef2，补丁见 `eval-nonthinking.patch`）。`commands.json` 保存五组参数，`queue.log` 与各组的 `run.log` 记录进度。保留各组逐题日志和汇总。预期产物为全量 `paired-results.json`、`first128.json`、`new384.json` 和含教师统计的 `comparison.jsonl`。前 128 题已用于初步分析，新增 384 题单独报告。
