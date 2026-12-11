# Qwen3-0.6B 的 PPU 蒸馏预算实验

2026-12-11 · [硕士论文计划](masters_thesis_plan.md#4-第二章面向-w4a4g4-grpo-的短程自蒸馏初始化)

## 数据与设置

共享盘仓库位于 `/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace/fp4-post`。模型取相邻目录 `Qwen3-0.6B`。缓存的 DeepMath 分片按规范化题干哈希去重后有 10,300 题。seed 123 固定划出训练 8,192 题、开发 512 题、持出 512 题。首次 rollout 比较用开发集前 128 道，每题四条，seed 42，生成上限 1024。BF16 和 Direct QDQ 共用题目、模板、采样设置与判分。Direct QDQ 的 W-SVD、激活均值和反向输出梯度均值都关闭。

QAD 用冻结 BF16 教师，学生采用 Direct QDQ。每个训练题生成一条教师回答，Top-100 KL 只监督回答 token。8 卡、每卡 4 个 prompt、累积 1，全局 32 个 prompt/更新，学习率 `1e-6`。两步烟测把教师生成上限设为 128，正式上限为 1024。step 0 指向原始模型，后续保存 10、25、50、100。训练日志逐步记录损失和累计监督 token。

实际生成日志显示 Transformers 采用 Qwen3 模型默认的温度 0.6、`top_p=0.95`。评测显式设采样 `top_k=0`，教师生成日志继承 `top_k=20`。两者与 KL 蒸馏中的 `kl_top_k=100` 独立。

## 启动命令与产物

从 PPU 共享工作目录激活环境，再进入仓库。实际运行的 Python 和 Bash 脚本保存在实验的 `code-v2/`。各实例把启动脚本复制到 `/tmp` 再运行，避免跨实例读取更新后的 Bash 脚本时遇到共享盘句柄失效。每个作业目录的 `command.sh` 记录实际命令，`walltime.txt` 记录墙钟秒数和退出码，`run.log` 记录原始日志。

```bash
cd /inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
source runtime/activate-fp4-ppu.sh
cd fp4-post
root=outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11
export QAD_CODE_DIR="$root/code-v2"
export PYTHONPATH="/tmp/fp4-qad-20261211-deps${PYTHONPATH:+:$PYTHONPATH}"
runner=/tmp/fp4-qad-20261211-run.sh
cp "$QAD_CODE_DIR/run-current.sh" "$runner"
bash "$runner" "$root" prepare
# test
bash "$runner" "$root" bf16
# post1
bash "$runner" "$root" direct_qdq
# post2
bash "$runner" "$root" smoke
bash "$runner" "$root" train
# 两个基线节点各跑同一 64 道题的 2048-token 敏感性检查
bash "$runner" "$root" baseline_long bf16
bash "$runner" "$root" baseline_long direct_qdq
# 基线释放的节点上，分别等对应 checkpoint 就绪
bash "$runner" "$root" snapshot 10
bash "$runner" "$root" snapshot 25
```

| 产物 | 实验目录内路径 |
| --- | --- |
| 数据划分和源文件哈希 | `data/manifest.json`、`data/*.parquet` |
| BF16 与 Direct QDQ 原始 rollout | `baseline/bf16/`、`baseline/direct_qdq/` |
| 2048-token 截断敏感性 | `baseline2048/bf16/`、`baseline2048/direct_qdq/` |
| 第二生成种子复验 | `baseline-seed43/bf16/`、`baseline-seed43/direct_qdq/` |
| 两步 QAD 和读回验证 | `smoke/`、`smoke/readback/` |
| 正式 QAD、快照与损失曲线 | `step-0`、`top100/` |
| 第 10、25 步固定题评测 | `rollout/step-10/`、`rollout/step-25/` |

## 执行记录

三台机器各释放一个经命令行和占卡表核验的空转进程，共释放 24 张卡。三个节点的 E4M3FN GPU cast 探测均成功。分片源文件 SHA-256 为 `b00cd9638167cde8d26ca91d0f73c35e936ab0f6e769e92ccc9ceeac35dd5d62`。首次尝试发现容器缺少 `/usr/bin/time`，三个启动日志保存在 `attempts/no-usr-bin-time/`。重启改用 Bash 内置计时。八卡卡时按 `wall_seconds × 8 / 3600` 计算。

使用各节点 Conda 的 Python 启动 `torch.distributed.run` 与 Accelerate，避免系统入口加载不匹配的 Transformers/TRL。判分器由离线 wheel 安装到各容器的 `/tmp/fp4-qad-20261211-deps`。PPU 环境缺少 TensorBoard 时，训练 loss 和回答 token 写入 `run.log`。Qwen3 的共享输入输出词嵌入在 safetensors 中只存一份，读回时仅允许这一既有别名缺省。首次严格读回日志保存在 `attempts/tied-weight-readback/`。

| 1024-token 基线 | 正答 / 512 | 有效奖励组 / 128 | 达长度上限 / 512 | 达上限且无答案标记 / 512 | 八卡墙钟 | PPU 卡时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 7 | 4 | 511 | 461 | 85 秒 | 0.189 |
| Direct QDQ | 13 | 8 | 508 | 413 | 128 秒 | 0.284 |

当前面板中，Direct QDQ 的正确率未低于 BF16。两组均接近全量截断。取同一开发面板的前 64 题做 2048-token 敏感性检查，BF16 正答 5/256、截断 248/256，Direct QDQ 正答 7/256、截断 245/256。八卡墙钟分别为 134 秒和 212 秒（0.298 和 0.471 PPU 卡时）。两步 QAD 与正式 rollout 主方案保持各自预设长度，基线补测单独登记。

同样的 128 题、1024 上限以生成 seed 43 复验，BF16 与 Direct QDQ 分别正答 7/512、4/512，有效奖励组均为 3/128。八卡墙钟分别为 84 秒和 122 秒（0.187 和 0.271 PPU 卡时）。两次种子的正确率排序发生翻转。

两步烟测用时 59 秒（0.131 PPU 卡时）。抽查 40,960 个参数值，其中 883 个发生变化。随后用 8 张卡严格读回 checkpoint 并生成了 32 条回答，读回烟测用时 25 秒（0.056 PPU 卡时）。正式 Top-100 已在 `post2` 开始。`test` 和 `post1` 的后台评测分别等待第 10、25 步的 `qat_resume_state.json`，准备好后接力运行。

| Top-100 快照 | 累计监督回答 token | QAD 循环累计秒数 | 八卡 PPU 卡时 | 1024-token 正答 / 512 | 有效组 / 128 | 达上限 / 512 | rollout 八卡墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| step 10 | 327,680 | 268.1 | 0.596 | 8 | 5 | 512 | 124 秒（0.276 卡时） |
| step 25 | 819,109 | 676.6 | 1.504 | 10 | 9 | 505 | 125 秒（0.278 卡时） |

QAD 循环计时包含在线教师生成、教师打分和学生训练，表中每行在写出该步 checkpoint 前记录。第 10 步与同种子 Direct 起点相比少 5 条正答、少 3 个有效组。第 25 步比 Direct 起点少 3 条正答，多 1 个有效组，重复回答由 2/512 增至 10/512。训练继续按原日程保存第 50、100 步，正式总墙钟与退出状态将在 `top100/walltime.txt` 留存。

| 补测 | Direct 起点正答 | QAD 快照正答 | 有效组，起点 → QAD | rollout 八卡墙钟 |
| --- | ---: | ---: | ---: | ---: |
| step 10，seed 43，1024 token | 4/512 | 4/512 | 3 → 3 / 128 | 124 秒（0.276 卡时） |
| step 10，seed 42，2048 token | 7/256 | 13/256 | 6 → 7 / 64 | 213 秒（0.473 卡时） |
| step 25，seed 42，2048 token | 7/256 | 21/256 | 6 → 15 / 64 | 218 秒（0.484 卡时） |

补测路径为 `rollout/step-10-seed43/`、`rollout/step-10-2048/`、`rollout/step-25-2048/`。2048-token 补测使用相同的 64 道开发题。Direct 起点、第 10 步和第 25 步达到上限的回答数为 245、241、223，重复信号数为 3、4、20。正答和有效组在较长解码下观察到上升，短解码主面板中正确率仍低于 Direct 起点。需用独立题和种子确认长度相关的结果。

早期评测全部完成时，正式训练已记录至第 35 步，累计 1,146,717 个监督回答 token，训练循环 962.3 秒（2.138 PPU 卡时），第 50、100 步继续在 `post2` 后台运行。

## 扩展到其他七个模型

2026-12-11 起在三个节点同时部署。各模型复用相同的 DeepMath 数据划分及开发集前 64 题，每题四条，种子 42，1024-token 上限。每个模型先跑两步 QAD 和 checkpoint 读回，再做配对 BF16/Direct QDQ 基线，随后跑 Top-100 QAD 100 步，保存并复评 10、25、50、100 步。100 步按原计划连续执行。全局 QAD batch 是 32 题次/更新。0.6B-Base 每卡 microbatch 4、累积 1，1.5B/1.7B 用 2 × 2，4B/7B 用 1 × 4。

| 实例 | 实验队列 |
| --- | --- |
| `test` | Qwen3-1.7B、Qwen3-0.6B-Base、Qwen3-1.7B-Base |
| `post1` | Qwen3-4B-Instruct-2507、Qwen3-4B |
| `post2` | 现有 Qwen3-0.6B 作业结束后，接 Qwen2.5-Math-1.5B、Qwen2.5-Math-7B |

Qwen3-1.7B 和 Qwen3-4B-Instruct-2507 已有本地权重。其余五款从 ModelScope 的 Qwen 账号下载公开权重。每款下载完成后写入 `.qad-download-ready`，队列只运行已就绪的模型。Qwen2.5-Math 的两个目录采用发布时的模型名，代表 Base 权重。下载命令和进度单独保存在共享盘 `runtime/logs/model-downloads/<模型>.qad.log`。

```bash
cd /inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
source runtime/activate-fp4-ppu.sh
cd fp4-post
root=outputs/grpo/ppu-qad-models-2026-12-11
ref=outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11
cp "$root/code/run_ppu_qad_model_queue.sh" /tmp/fp4-qad-model-queue-20261211.sh
queue=/tmp/fp4-qad-model-queue-20261211.sh
# 分别在对应节点启动
bash "$queue" "$root" "$ref" none Qwen3-1.7B Qwen3-0.6B-Base Qwen3-1.7B-Base
bash "$queue" "$root" "$ref" none Qwen3-4B-Instruct-2507 Qwen3-4B
bash "$queue" "$root" "$ref" "$ref/top100/walltime.txt" Qwen2.5-Math-1.5B Qwen2.5-Math-7B
```

TensorBoard 2.20.0 安装在实验隔离路径中，通过真实事件文件写读探测。新作业显式要求 TensorBoard 可用，并在两步烟测结束后对 `time/step_seconds` 做读回验收。训练日志和 TensorBoard 记录每步 loss、学习率、累计监督 token、单步时间、累计时间和预计剩余时间；单步计时包含在线教师过程。原 Qwen3-0.6B 第一轮文本日志在训练结束后补写到 `top100/runs-backfill/`，事件保留来源说明和文本记录的精度。

| 记录 | 路径 |
| --- | --- |
| 每台节点启动和队列阶段 | `outputs/grpo/ppu-qad-models-2026-12-11/launch-<实例>.log`、`queue-<hostname>.log` |
| 两步测时与 TensorBoard | `<模型>/smoke/walltime.txt`、`<模型>/smoke/run.log`、`<模型>/smoke/runs/` |
| 正式训练和快照 | `<模型>/top100/run.log`、`<模型>/top100/runs/`、`<模型>/top100/checkpoint-<步>` |
| 基线及各快照评测 | `<模型>/baseline/`、`<模型>/rollout/` |
| 失败原因与重试依据 | 各阶段的 `run.log`、`walltime.txt`，模型下载日志 |

首批 TensorBoard 实测标量如下。两步都使用 128-token 教师生成上限，每步 4,096 个监督 token。逐步时间用于比较此烟测配置，正式 1024-token 训练开跑后另取稳定步耗时估时。

| 模型 | 实例 | 第 1 步 | 第 2 步 | 烟测训练墙钟 | checkpoint 读回墙钟 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | `test` | 9.3 秒 | 7.3 秒 | 106 秒 | 43 秒 |
| Qwen3-4B-Instruct-2507 | `post1` | 18.3 秒 | 16.2 秒 | 204 秒 | 38 秒 |

截至 13:30，两个模型均已通过 checkpoint 读回和 TensorBoard 标量验收并进入配对基线。两步训练和读回的八卡总用量分别约为 0.331、0.538 PPU 卡时。

## 服务器内 tmux 重跑队列

2026-12-11 14:30，三台实例分别启动了远端 `qad-20261211` 会话。新队列由同机旧队列的结束记录与 `ppu-smi` 空闲状态共同触发，保留正在运行的作业。远端可用 `tmux attach -t qad-20261211` 查看会话，通过共享盘队列日志查看阶段和退出状态。

| 实例 | 14:30 时在跑 | 后续队列与处理 |
| --- | --- | --- |
| `test` | Qwen3-1.7B-Base，已完成烟测和双基线，已写正式训练事件文件 | Qwen3-1.7B 继承烟测读回和两条成功的基线，从 Step 0 重跑 Top-100 |
| `post1` | Qwen3-4B，18/100 | Qwen3-4B-Instruct-2507 继承烟测读回和 BF16 基线，重做中断的 Direct QDQ 基线，从 Step 0 跑 Top-100 |
| `post2` | Qwen2.5-Math-7B，24/100 | Qwen2.5-Math-1.5B 跑烟测、双基线和正式 Top-100。下载验收标记改为 `.qad-download-verified`，由服务器内 tmux 队列接手 |

每条新作业使用 8 张 PPU 和同一份代码、数据及正式训练参数。Top-100 训练 100 步，保存 Step 0、10、25、50、100，并评测 10、25、50、100 步。各阶段 `walltime.txt` 记录墙钟和退出码，单阶段 PPU 卡时按 `8 × wall_seconds / 3600` 计算。正式训练在 `top100/runs/` 写 TensorBoard。下面为服务器内实际调度命令，`queue` 是已校验并复制到容器本地的仓库脚本 `scripts/grpo/run_ppu_qad_tmux_queue.sh`。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
root=outputs/grpo/ppu-qad-models-2026-12-11
ref=outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11
queue=/tmp/fp4-qad-tmux-queue-20261211.sh
retry=retry-20261211-tmux
# test
tmux new-session -d -s qad-20261211 "bash $queue $workspace $root $ref Qwen3-1.7B-Base Qwen3-1.7B $retry"
# post1
tmux new-session -d -s qad-20261211 "bash $queue $workspace $root $ref Qwen3-4B Qwen3-4B-Instruct-2507 $retry"
# post2
tmux new-session -d -s qad-20261211 "bash $queue $workspace $root $ref Qwen2.5-Math-7B Qwen2.5-Math-1.5B $retry"
```

## 查看 QAD 日志和 TensorBoard

从 PPU 仓库根目录查看：

| 记录 | 路径 |
| --- | --- |
| 在跑的三条正式训练 | `outputs/grpo/ppu-qad-models-2026-12-11/{Qwen3-1.7B-Base,Qwen3-4B,Qwen2.5-Math-7B}/top100/run.log` |
| 三条训练的 TensorBoard | 各模型的 `top100/runs/` |
| 服务器内 tmux 队列 | `outputs/grpo/ppu-qad-models-2026-12-11/retry-20261211-tmux/queue-<hostname>.log` |
| 重跑的产物 | 同一重跑目录下的 `<模型>/top100/{run.log,runs/,walltime.txt,command.sh}`，任务启动后生成 |
| 首条已完成的 Qwen3-0.6B | `outputs/grpo/ppu-qad-qwen3-0p6-2026-12-11/top100/run.log` 与 `top100/runs-backfill/` |

## Qwen3-0.6B 短 QAD 配对与原队列迁移

2026-12-11 15:24 核对了三个实例的服务器内 tmux 和共享日志。`test` 的 Qwen3-1.7B-Base、`post1` 的 Qwen3-4B、`post2` 的 Qwen2.5-Math-7B 分别在 65、46、64 步。三个正在运行的任务继续完成各自训练与快照评测。

| 实例 | 当前任务结束后的安排 | 远端 tmux |
| --- | --- | --- |
| `test` | Qwen3-0.6B Direct W4A4G16 | `qad-pair-20261211` |
| `post2` | Qwen3-0.6B Mean W4A4G4，激活和反向输出梯度同时做 Mean | `qad-pair-20261211` |
| `post1` | 跑完原排队的 Qwen3-4B-Instruct-2507 后，串行接 Qwen3-1.7B、Qwen2.5-Math-1.5B | 原 `qad-20261211`，然后 `qad-backlog-20261211` |

`test`、`post2` 上原先还没开跑的重试目录各留了一个迁移标记。原等待脚本等当前作业结束后会在创建该重试目录时退出，尚未启动训练或评测。新等待会话随后归档预留目录，写入 `moved-test` 或 `moved-post2`，并在本机空闲后启动配对。`post1` 读取迁移标记后依次复用原脚本和基线产物。自动审批拒绝了直接关闭旧 tmux 会话的操作，理由是可能中断正在运行的训练。迁移采用目录预留和自然退出完成。

两条均使用 8 卡、同一原始 BF16 教师和学生起点、DeepMath 固定题序、seed 42、每步 32 prompt、Top-100 KL。先跑两步烟测，验证 checkpoint 后连续训练 100 步，使用同一百步学习率日程，在 10、25、50、100 步存快照。两边共享每 rank、每批的教师回答、mask 和 Top-100 logits/索引。每批读回时核对 prompt，比较时以实际累计监督回答 token 为准。Mean W4A4G4 是 PPU 上的 QDQ 配方。Direct W4A4G16 在 W4A4 QDQ 前向之外使用 BF16 的 Wgrad 和 Dgrad。共享缓存的命中率随启动先后而异，因此本轮比较 loss 和监督预算。

下面是等待会话在本机完成迁移后执行的训练命令。调度脚本在旧任务结束、PPU 空闲后创建对应的 `smoke/` 和 `top100/`，每阶段保留实际命令、TensorBoard、loss 日志和退出码。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-pair-0p6-2026-12-11
runner="$root/code/scripts/grpo/run_ppu_qad_pair.sh"
# test
bash "$runner" "$workspace" "$root" Qwen3-1.7B-Base direct_g16
# post2
bash "$runner" "$workspace" "$root" Qwen2.5-Math-7B mean_g4
```

原始队列日志在新实验目录的 `handoff-test.log`、`handoff-post2.log` 和 `backlog-post1.log`。隔离代码目录复用了原队列的 Python 3.10 兼容 `grpo.py`。`cpu-preflight.log` 验证了隔离导入、QAD 参数和 BF16 反向的小张量结果，PPU 实际运行由两步烟测验收。新增对照日志为 `{direct_g16,mean_g4}/{smoke,top100}/{command.sh,run.log,runs/,walltime.txt}`。第一个模型的配对 loss 出来后，再选第二个模型和预算。

15:35 已在两条配对作业和后续 Direct G4 队列的共享盘启动器中开启 `--teacher_cuda_graph true`。仍在执行的训练进程沿用启动时加载的代码。开启后，缓存未命中的批次使用 GRPO 的静态 KV cache 和单 token CUDA Graph，采样仍在普通执行路径。捕获失败时，该 rank 记录错误并恢复采样 RNG 后走普通生成。日志记录教师生成秒数和回放次数，缓存命中的批次直接复用监督张量。后续 Direct G4 的 Graph 版入口为 `outputs/grpo/ppu-qad-models-2026-12-11/code/qat_distill_graph.py`，原启动器保存在同目录的 `run_ppu_qad_budget.pre-teacher-graph.sh`。实测速度要区分教师缓存命中与未命中。
