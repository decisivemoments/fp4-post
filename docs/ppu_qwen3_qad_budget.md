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

16:26，`post2` 上 Mean G4 的首次烟测在导入 TRL 时退出。其子进程加载了系统 `site-packages` 中不兼容的依赖。16:34 在同一实例内的 `qad-mean-retry-20261211` tmux 中重启，启动器及分布式子进程显式使用 `runtime/envs/fp4-ppu/bin/python`。原始失败日志保留在 `mean_g4/smoke/`，重试写入 `mean_g4_retry_env/`，继续使用同一共享教师缓存和 100 步日程。实际启动脚本为实验目录中的 `code/scripts/grpo/run_ppu_qad_pair.retry-env.sh`。

### 首轮百步训练结果

两条正式训练均以退出码 0 完成，并写出第 10、25、50、100 步快照。两组每步监督 token 一致，累计均为 3,276,800。Direct G16 生成并写出 800 份 rank 级教师缓存，Mean G4 正式训练全程读缓存。

| Top-100 训练 KL 均值 | 第 1–10 步 | 第 11–25 步 | 第 26–50 步 | 第 51–75 步 | 第 91–100 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct W4A4G16 | 0.19051 | 0.19427 | 0.18980 | 0.18918 | 0.19082 |
| Mean W4A4G4 | 0.19082 | 0.19355 | 0.18730 | 0.18878 | 0.18417 |

Direct G16 与初始权重的 CPU 抽查覆盖第 0、12、27 层的 `q_proj` 和 `down_proj`，各取 8,192 个值。最终权重在 49,152 个抽查值中有 17,333 个发生变化，最大绝对变化为 `6.1035e-5`。Direct G16 百步训练 loss 近乎持平，Mean G4 的末十步均值相对自身前十步下降约 3.5%。这组配对同时改变激活与反向配方。持出 KL、rollout 和 GRPO 尚未评测。两条训练墙钟分别为 1,997 秒和 162 秒，教师缓存的生产和复用分属两组，此处各自的总墙钟受缓存命中影响。

### 持出评测和数学模型扩展

16:48 前在服务器内远端 tmux 启动两条独立队列。

| 实例 | 会话 | 实验目录 | 内容 |
| --- | --- | --- | --- |
| `test` | `qad-heldout-20261211` | `outputs/grpo/ppu-qad-heldout-0p6-2026-12-11/` | 原始权重和两组各 4 个快照，统一使用 Direct W4A4 QDQ |
| `post2` | `qad-math-pairs-20261211` | `outputs/grpo/ppu-qad-math-pairs-2026-12-11/` | Qwen2.5-Math-1.5B 后接 Qwen2.5-Math-7B，各跑 Direct W4A4G16 与 Mean W4A4G4 |

持出评测使用固定的 512 道未参与训练的题，最多生成 2048 个新 token。16:48:48，8 题烟测通过，九组权重均能读回并计算 KL，随即开始正式全词表 KL。对每题生成一条固定 BF16 教师轨迹，九组评分共享同一 token 和 mask，按有效回答 token 汇总。随后每题生成四条、使用统一判分，报告准确率和组内同时有正确、错误回答的比例。原始持出教师 token 与逐题 KL 保存在 `full_kl/rank-*.jsonl`，对应汇总为 `full_kl/summary.json`。生成记录和汇总位于 `rollout/<快照>/`。所有阶段的启动参数和退出码分别记入 `command.sh` 与 `walltime.txt`。

两个数学模型都使用 8 卡、全局 32 prompt/步和 Top-100 KL。Math-1.5B 每卡 microbatch 2、累积 2，Math-7B 每卡 microbatch 1、累积 4。每组先跑两步烟测，再连续跑 100 步，保留 10、25、50、100 步快照。每个模型由 Direct G16 先生成自己的教师缓存，Mean G4 复用对应模型的缓存。旧 Full 和旧 Direct G4 的 checkpoint、日志作为历史参照，首次配对训练使用新生成的同模型教师轨迹。两模型的 `teacher-smoke/`、`teacher-short/` 分目录保存。16:47:24，Math-1.5B Direct G16 烟测通过并开始正式训练。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
pair=outputs/grpo/ppu-qad-pair-0p6-2026-12-11
heldout=outputs/grpo/ppu-qad-heldout-0p6-2026-12-11
math=outputs/grpo/ppu-qad-math-pairs-2026-12-11
# test
tmux new-session -d -s qad-heldout-20261211 bash "$heldout/code/run_ppu_qad_heldout.sh" "$workspace" "$heldout" "$pair"
# post2
tmux new-session -d -s qad-math-pairs-20261211 bash "$math/code/scripts/grpo/run_ppu_qad_math_pairs.sh" "$workspace" "$math"
```

## 全局 batch 512 重跑

17:10，补齐了 [DeepMath-103K 十个 parquet 分片](https://huggingface.co/datasets/zwhe99/DeepMath-103K/tree/main/data)。保留原有格式和数学回答提示，按规范化题干去重，排除原开发集及持出集的 1,024 道题，再用 seed 123 选择固定的 51,200 道题。独立验证训练入口读取 51,200 条唯一 ID，数据交集为 0。数据、下载日志和校验清单位于 `outputs/assets/deepmath-103K-batch512-2026-12-11/`。这让全局 batch 512 的训练在一轮内恰好完成 100 次更新。

三台节点用各自的服务器内 tmux `qad-batch512-20261211`，源代码和日志写入共享盘 `outputs/grpo/ppu-qad-batch512-2026-12-11/`。旧小 batch Math 队列及 0.6B 旧快照评测已停止并保留日志。`post1` 原 4B Instruct 小 batch 重跑也已退出。旧 Qwen3-4B 的实际启动参数为每卡 microbatch 1、累积 4、全局 batch 32。

| 实例 | 新任务顺序 |
| --- | --- |
| `test` | Qwen3-0.6B，Direct W4A4G16 100 步，Mean W4A4G4 100 步，持出与 G8 起点评测 |
| `post2` | Qwen2.5-Math-1.5B，同样的两组训练和评测 |
| `test`、`post2` 先完成者 | Qwen2.5-Math-7B，同样的两组训练和评测，共享盘锁保证只启动一次 |
| `post1` | Direct W4A4G4，依次 Qwen3-4B-Instruct-2507、Qwen3-1.7B、Qwen2.5-Math-1.5B、Qwen3-4B。每个模型均接持出与 G8 起点评测 |

每个模型先用每卡 microbatch 32、1024-token 上限探测显存，再按 8 卡 × 32 × 2 启动。遇到明确的内存不足时才逐级减半 microbatch、翻倍梯度累积，维持全局 batch 512；配对训练使用同一 layout 和共享教师轨迹。不同 layout 的探测、训练产物与缓存分目录存放，正式检查点为第 10、25、50、100 步。模型的持出题评测包括全词表 KL、Direct W4A4 rollout 正确率和有效组比例。另用与持出集分离的固定 128 道开发题，对原始权重和各配方的候选快照测 G8 初始 rollout 与有效组；这一阶段不更新权重。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-batch512-2026-12-11
runner="$root/code/scripts/grpo/run_ppu_qad_batch512_queue.sh"
# 在对应服务器内，role 分别取 test、post2、post1
tmux new-session -d -s qad-batch512-20261211 bash "$runner" "$workspace" "$root" "$role"
```

队列日志为 `queue-{test,post2,post1}.log`，每个模型的实际 batch、教师缓存、训练参数和退出状态位于 `<实例>/<模型>/micro-<实际每卡批次>/`。各项持出结果和 G8 起点结果位于完成的 layout 下的 `eval/`。

17:20 核验三台远端 tmux 均为 `attached=0`、`destroy-unattached=off`。同一时间，`test` 的 0.6B 两条 32-microbatch 满长探测均通过，Direct G16 正式首步以 32×2 完成，监督 524,138 个回答 token，用时 138.1 秒。`post2` 的 Math-1.5B Direct G16 探测已通过，单个 32-microbatch 用时 46.8 秒，Mean G4 探测接着运行。`post1` 的 Qwen3-4B-Instruct-2507 Direct G4 满长探测通过，单个 32-microbatch 用时 118.7 秒，17:19:50 开始正式 100 步。

### 三组共享教师和实际 GRPO 对照

17:31 调整为每个模型各一份 BF16 教师缓存，Direct G16 是唯一生产者，Direct G4 和 Mean G4 只读。后两组不加载教师模型。单个 rank 的批缓存由生产者完整、原子写入后才可读，消费者若追上生产者便等待，并核对 prompt 和 mask。缓存按排序后的 microbatch 与 rank 存放，因此三组采用同一实际 microbatch 和累积。旧 `test` 的 0.6B Direct G16 与旧 `post2` 的 Math-1.5B Direct G16 保留，新的三组目录软链接其训练产物并直接复用其教师缓存。首轮优先三个模型，`post1` 的 4B-Instruct 已记录退出，旧队列的后续启动器退役。

| 实例 | `qad-three-arm-20261211` 顺序 |
| --- | --- |
| `post1` | Math-1.5B → 0.6B → Math-7B 的 Direct W4A4G4，全部只读对应模型缓存 |
| `test` | 保留进行中的 0.6B Direct W4A4G16 生产者。随后 Math-1.5B → 0.6B → Math-7B 的 Mean W4A4G4。各模型三组齐全后按顺序接持出、G8 起点和实际 GRPO |
| `post2` | 保留进行中的 Math-1.5B Direct W4A4G16 生产者，完成后生产 Math-7B 教师缓存并训练 Direct W4A4G16 |

17:33 核验 `post1` 的 Math-1.5B Direct G4 已以每卡 32、累积 2、全局 512 跑完前 3 步。前 3 步累计监督 token 为 390,089、768,439、1,142,847，与 `post2` 上 Direct G16 的共享批次一致。Math-7B 先尝试同样的 layout，显存不足时才调整实际 microbatch 与累积，三组统一采用生产者最终成功的配置。

三组的 10、25、50、100 步快照和原始权重共 13 个状态在同一 Direct W4A4 推理下评测。根据持出有效组、正确率和快照先后，每组选一个候选，使用固定的开发题验证 G8 起点，再从三个候选和原始权重各跑 20 步同配方 Direct W4A4G4 QDQ GRPO。每次更新计划使用 64 条 completions，seed 与 GRPO 训练题顺序一致。关键终点使用同一 128 道持出题重新测准确率和有效组。GRPO 脚本已通过 PPU 环境的 CPU 参数预检，先用 2 步烟测检查实际训练路径。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-three-arm-2026-12-11
# 在对应服务器内，role 分别取 post1、test、post2
tmux new-session -d -s qad-three-arm-20261211 \
  bash "$root/code/scripts/grpo/run_ppu_qad_three_arm.sh" "$workspace" "$root" "$role"
```

队列日志位于 `$root/queue-<实例>.log`。各模型的 `layout.txt` 记录实际 microbatch、累积和唯一教师缓存路径。三组 QAD 的原始日志与快照位于 `<模型>/<配方>/`，后续评测及实际 GRPO 结果位于 `<模型>/eval/` 与 `<模型>/grpo/`。

### 按模型归并到单台实例

17:40 切换为一台八卡实例负责一个模型，避免跨实例消费者追上 BF16 生产者后占着卡等待。新队列在各服务器内的 `qad-local-model-20261211` tmux 中运行，`destroy-unattached` 为 `off`。新实验目录是 `outputs/grpo/ppu-qad-local-model-2026-12-11/`。每个模型先把 Direct G16 和完整教师缓存跑完，再依次在本机运行只读缓存的 Direct G4、Mean G4。启动两个消费者前校验缓存文件数量，32×2 的布局需有 `100 × 2 × 8 = 1,600` 份 rank 级 microbatch 缓存。

| 实例 | 模型 | 执行与迁移 |
| --- | --- | --- |
| `test` | Qwen3-0.6B | 保留已在本机运行的 Direct G16 及其缓存，完成后跑本机 Direct G4、Mean G4 |
| `post2` | Qwen2.5-Math-1.5B | 保留已在本机运行的 Direct G16。Direct G4 后续从 `post1` 写出的完整 `checkpoint-10` 续训，再跑 Mean G4 |
| `post1` | Qwen2.5-Math-7B | 原跨实例 Math-1.5B Direct G4 在保存第 10 步后于 17:40:53 停止。17:41:00 开始本机 7B Direct G16，初始 microbatch 32、累积 2，后续两个组使用生产者成功的同一布局 |

Math-1.5B Direct G4 的第 10 步已同时保存模型权重与 Accelerate 状态，记录的下一 microbatch 是 20。续训输出单独存放，step 10 链接至原始快照，训练日志的累计 token 分别记录在两段原始日志中。每个模型三个配方齐全后，在同一实例先完成统一 Direct W4A4 的持出全词表 KL、rollout 准确率和有效组，再跑 G8 起点评测和等量 20 步 GRPO。持出汇总和 rollout 分别位于 `<模型>/eval/full_kl/summary.json`、`<模型>/eval/rollout/`，G8 起点位于 `<模型>/eval/grpo-start/`，实际 GRPO 和终点评测位于 `<模型>/grpo/`。

19:09 核对到 7B 的每卡 microbatch 32 和 16 均出现 CUDA OOM。回退到 8、累积 8 后，全局仍为 512；Direct G16 第 1 步 loss 为 0.0227，第 2 步起持续 `NaN`。CPU 抽查 rank 0 的 8 份教师缓存文件，有效回答 Top-100 logits 全部有限。第 10 步权重在两个 safetensors 分片的 6 个 `q_proj` 切片中抽查了 12,288 个值，全部非有限。仅暂停了 7B 异常进程，已写教师缓存、日志及故障 checkpoint 保留在 `Qwen2.5-Math-7B/micro-8/`。该 checkpoint 不进入配对评测。0.6B 和 Math-1.5B 的 G16 训练继续。

### Math-7B 数值诊断与恢复

19:15 在 `post1` 的远端 tmux `qad-7b-recovery-20261211` 启动独立恢复目录 `outputs/grpo/ppu-qad-7b-recovery-2026-12-11/`。逐文件读取并验收旧教师缓存，确认 800 份 logits 有限、形状与 token 索引合法，使用硬链接复用。继续全局 batch 512，每卡 microbatch 8、累积 8，从原始权重开始，先用原 BF16 QDQ、BF16 反向和 Top-100 KL 跑三次更新。记录逐更新全局梯度范数，检查全 rank 的每批 loss 和抽样投影权重。诊断阶段保持百步学习率日程。

原精度、仅 FP32 Top-100 KL、以及同时使用 FP32 KL 与 FP32 前向激活和权重量化/反量化这三个对照，首个更新的前向 loss 都有限，但之后全局梯度范数与抽样权重出现 NaN。这解释了原训练日志从第二步开始显示 NaN。首个更新所用 64 份教师缓存的 Top-100 logits 最大跨度为 51.65625，BF16 softmax 未产生零概率。

19:25 在 `post1` 的远端 tmux `qad-7b-followup-20261211` 接着排了两个对照。第一组仅把 SDPA 换成 eager attention，第二组保留 SDPA，仅把自定义线性层的输入梯度和权重梯度矩阵乘法改为 FP32，操作数仍使用 BF16 精度的值。每种诊断都从原始权重和同一教师前缀开始。通过的第三步保存完整优化器状态，随后接着跑至 100 步，使用通过诊断的配置。缺失教师缓存用原始 BF16 教师补齐，生成后回到 CPU，再执行学生计算。完整 6,400 份缓存检查通过后，才启动两个 G4 组与后续持出评测。失败运行不参与结果比较。

eager attention 与 FP32 反向矩阵乘对照均未通过第一次更新，线性层反向的元素抽样未发现非有限值。19:29 在远端 tmux `qad-7b-zero2-20261211` 开始检查 ZeRO-2 的梯度范数。同一批已归约梯度分别经默认的 FP64 范数路径和 FP32 L2 计算，使用 FP32 结果更新并记录对照值。若 FP32 范数同样非有限，再试 FP32 梯度累积和通信，并关闭通信重叠。诊断代码和 DeepSpeed 配置均位于独立实验目录。

仅换 FP32 范数时，同一批梯度的默认范数为 NaN，FP32 范数为 Inf。进一步启用 FP32 通信、FP32 累积并关闭通信重叠后，原范数实现与 FP32 范数一致，三步均通过全 rank 检查。前向 QDQ、SDPA、Top-100 KL 和 G16 反向矩阵乘保持原精度。三个 ZeRO-2 设置同时修改，实验还未分辨其中哪一个单独足以修复问题。

| 更新步 | 训练 loss | 全局梯度范数 | 累计监督 token |
| --- | ---: | ---: | ---: |
| 1 | 0.0227 | 3.88716 | 333,401 |
| 2 | 0.0232 | 4.76048 | 660,030 |
| 3 | 0.0225 | 2.67606 | 986,792 |

成功诊断的原始日志位于 `Qwen2.5-Math-7B/probe-fp32-zero2-communication/run.log`。19:35:53 队列从完整 `checkpoint-3` 启动 Direct G16 百步续训，恢复优化器和数据游标，跳过前 24 个 microbatch。19:37 确认第 4 步 loss 为 0.0269、梯度范数为 3.27274，8 个 rank 均通过检查。续训位于 `Qwen2.5-Math-7B/direct_g16/top100/`，两者相对恢复实验根目录。相邻的 `command.sh` 记录实际命令。

### Post3 接手 4B Instruct Direct G4

2026-12-11 19:46，`post3` 接手此前为 Math-7B 让出 `post1` 的 Qwen3-4B-Instruct-2507 Direct W4A4G4。旧正式训练未保存 checkpoint。该重跑从原始权重开始，以每卡 microbatch 16、梯度累积 4、全局 512 题、Top-100 和 100 步启动，并复用旧 16×4 布局的 24 份已验收 BF16 教师缓存。缺失条目由 `post3` 生成。ZeRO-2 沿用 Math-7B 恢复时的 FP32 梯度累积、通信和范数计算，关闭通信重叠。训练逐步检查有限值。每次显存回退另存一个布局目录，保持有效全局 batch 512。

第 10、25、50、100 步快照与原始权重统一使用 Direct W4A4 测持出全词表 KL 和 rollout，按有效奖励组与正确率选快照做 G8 GRPO 起点评测。原始训练、评测和队列日志位于 `outputs/grpo/ppu-qad-post3-handoff-2026-12-11/`。会话 `qad-post3-20261211` 在服务器内运行，`destroy-unattached=off`。其他三个模型保持原实例和队列。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-post3-handoff-2026-12-11
tmux new-session -d -s qad-post3-20261211 bash \
  "$root/code/run_ppu_qad_post3_handoff.sh" "$workspace" "$root"
```

### Post2 Math-1.5B 夜间恢复

20:32，旧 Direct G4 在完成第 42 步后的反向计算中申请 18.36 GiB 失败。旧目录最后一个完整快照为第 25 步，包含 8 份 ZeRO-2 优化器分片。Direct G16 已完成 100 步，留有完整 1,600 份教师缓存。

21:28 将恢复队列启动在 `post2` 的远端 tmux `qad-math15-overnight-20261211`，从第 25 步恢复权重、优化器、日程与数据游标，沿用 32×2、全局 batch 512。Top-100 KL 先 gather 再除以温度，避免全词表除法临时张量。21:35 已验证原 batch 通过旧 OOM 位置的第 43 步，loss 为 0.0286、梯度范数 0.151508。发生 OOM 则从最新完整快照继续，依次尝试 16×4、8×8、4×16。缩小批次时直接从旧缓存按原样本次序切片，仍核对 token 和 mask，并按新累积步数重算恢复游标。改变 microbatch 会改变按 microbatch 归一化的 KL 梯度，降批次记录在队列日志。额外恢复点为 35、65、80、90。

Direct G4 完成后接 Mean G4。原始权重与三组 QAD 的 10、25、50、100 步快照统一做持出全词表 KL 和 rollout，再按现有脚本选快照做 G8 GRPO 起点评测。为缩短生成时间，评测先尝试 rollout batch 16，OOM 时回退 8 或 2，保留原题数、采样数和生成上限。已启动队列通过独立评测入口读取实际 batch，并在日志写出对应值。日志和命令位于 `outputs/grpo/ppu-qad-math15-overnight-2026-12-11/`。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-math15-overnight-2026-12-11
tmux new-session -d -s qad-math15-overnight-20261211 bash \
  "$root/code/run_ppu_qad_math15_overnight.sh" "$workspace" "$root"
```

110 的 `~/czdata/qat/qwen2_5_math_1_5b_base/` 中，旧 Direct 的前 100 个记录步号各写两条 loss，事件间隔中位数约 30.4 秒，按相邻步号各自最后一次写入计算，每次优化器更新约 61.0 秒。旧 Full 的事件间隔约 37.1 秒，当期仓库源码按 dataloader microbatch 编号，按配置中累积 2 推算约 74 秒每次更新，实跑提交未存档。两份旧配置均为每卡 microbatch 32、累积 2、最多生成 1024 token，prompt 上限 512。本轮 prompt 上限 1024，数据顺序、软件和 QAD 配方有差异。PPU 上 Math-1.5B 边生成教师边训练约 106 秒每步，200 条教师 decode 记录中位数为 37.7 秒每 microbatch，缓存命中的 Direct G4 约 17–19 秒每步。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-7b-recovery-2026-12-11
tmux new-session -d -s qad-7b-recovery-20261211 bash \
  "$root/code/run_ppu_qad_7b_recovery.sh" "$workspace" "$root"
tmux new-session -d -s qad-7b-followup-20261211 bash \
  "$root/code/run_ppu_qad_7b_recovery_followup.sh" "$workspace" "$root" followup
tmux new-session -d -s qad-7b-zero2-20261211 bash \
  "$root/code/run_ppu_qad_7b_recovery_zero2.sh" "$workspace" "$root" zero2
```

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-local-model-2026-12-11
# 在对应服务器内，role 分别取 test、post2、post1
tmux new-session -d -s qad-local-model-20261211 bash \
  "$root/code/scripts/grpo/run_ppu_qad_local_model.sh" "$workspace" "$root" "$role"
```
## 12 月 12 日夜间队列续跑

四个模型的计划 QAD 训练均已到第 100 步。续跑从已有快照和评测结果接手。修复了 rollout 汇总误拆回答内 Unicode 换行的问题，以及 PPU 版 PyTorch 在 ZeRO 更新回调中要求逐个传入权重 Tensor 的问题。GRPO 重试使用实例本地独立的 Triton 缓存目录，避免共享 home 目录的缓存文件句柄问题。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-resume-2026-12-12
# 在对应实例的 Bash 中令 role 为 test、post1、post2 或 post3
tmux new-session -d -s qad-resume-20261212 \
  bash "$root/code/run_ppu_qad_resume_eval.sh" "$workspace" "$root" "$role"
tmux set-option -t qad-resume-20261212 destroy-unattached off
```

| 实例 | 续跑内容 |
| --- | --- |
| `test` | 复用 0.6B 的持出评测、G8 选点和 QAD 快照。两步 GRPO 烟测通过后跑原始权重与三个选点各 20 步，逐组测固定 128 道持出题。 |
| `post2` | 复用 Math-1.5B 的全词表 KL 和原始权重 2,048 条 rollout。沿用实跑 rollout batch 16 补三个配方的四个快照，选点后做 G8 和等量 GRPO。Mean G4 在 step 25 后从 32×2 调至 16×4，比较时保留这一差异。 |
| `post1` | Math-7B 原队列继续持出 rollout、G8 和 GRPO。续跑会话等原队列退出，按已完成的产物接手。 |
| `post3` | 4B Instruct 原队列继续 step 100 rollout 和 G8。续跑会话等原队列退出，按已完成的产物接手。 |

恢复队列日志为 `$root/<实例>/queue.log`，新评测与 GRPO 输出分别位于对应的 `eval/` 和 `grpo/`。0.6B 原烟测日志和 1.5B 原评测目录保留。7B 和 4B Instruct 在运行队列后续调用的评测脚本原件，以及 7B GRPO 入口原件，保存在 `$root/code/<实例>/original/`。

09:59 检查时，0.6B 原始权重的正式 GRPO 已记录首次更新，梯度范数为 0。Math-1.5B 的首个 QAD 快照 Direct G16 step 10 正在评测。Math-7B 的原始权重持出 rollout 已汇总，正答 285/2,048、有效组 177/512，随后进入 Direct G16 step 10。4B Instruct 正在评 Direct G4 step 100。

### 截至续跑启动的假设核对

0.6B 的 128 题 G8 起点对照中，原始权重正答 36/1,024、有效组 16/128。Direct G16 step 50 达 108/1,024、34/128，Direct G4 step 25 达 88/1,024、36/128，Mean G4 step 50 达 67/1,024、30/128。选点依照 512 题 G4 持出结果，优先有效组，再比较正确率和快照先后。等量 GRPO 用每更新 64 条 completion 的夜间版本。

按题配对重采样 10,000 次，三组相对原始权重的正确率提升及 95% 区间分别为 7.03 [3.61, 10.74]、5.08 [2.73, 7.81]、3.03 [0.59, 5.47] 个百分点，有效组比例提升分别为 14.06 [6.25, 21.88]、15.62 [7.81, 23.44]、10.94 [3.12, 18.75] 个百分点。区间按题衡量固定种子的评测抽样波动。09:56:30，0.6B 两步 GRPO 烟测退出码为 0，已写出 `checkpoint-2`，原始权重的正式 20 步对照随后启动。

0.6B 在同一 2,620.5 万监督 token 的 step 50，持出 rollout 的正答数和有效组分别为 Direct G16 192/2,048 与 93/512、Direct G4 202/2,048 与 89/512、Mean G4 143/2,048 与 79/512。共享缓存下两条 G4 的百步墙钟为 1,298 和 1,392 秒。Direct G16 的 14,366 秒包含教师生成，计时范围有差异。Mean 有起点收益，但这轮 0.6B 数据未观察到它更早达到相同 rollout 质量。实际训练 20 步后的比较等待续跑结果。

## 4B 配对补齐和 W-SVD Full 复核

12 月 12 日重新读取 110 的 `~/czdata/qat/<模型>/{direct_fp4,full}/qat_script_arguments.json` 与各自的 TensorBoard `train/loss`。Full 的 W-SVD rank 为 64，激活和输出梯度的 moving-mean 均开启，W、A、G 使用 4 bit 路径。Direct 三项均关闭。0.5B 和 Math-1.5B 的旧 Full 还开启了 QDQ 编译，旧 Direct 关闭。Math-7B Full 的已存配置未记录该字段。旧日志重复步号取各事件文件内该步最后一条记录，历史日志步的更新口径和训练预算存在差异。

| 110 归档模型 | 日志步 0–9，Direct / Full | 日志步 60–99，Direct / Full | Full 末 100 个日志步 |
| --- | --- | --- | --- |
| Qwen2.5-0.5B | 0.28857 / 0.73574 | 0.28086 / 0.35305 | 0.25224 |
| Qwen2.5-Math-1.5B | 0.06987 / 0.08726 | 0.06074 / 0.04448 | 0.02989 |
| Qwen2.5-Math-7B | 见按优化器更新对齐的复核 | 见按优化器更新对齐的复核 | 0.01809 |

Math-7B 的 Full 每个 microbatch 写一个横轴点，早期 Direct 则把一个更新的多个 microbatch 写在同一步号。按优化器更新对齐后，Full 在第 26–50 步的平均 loss 为 0.02256，六条完整覆盖该窗口的起始 Direct 为 0.03271–0.03849。后期 Direct 文件的重叠步号和重新 warmup 另行记录。当前 PPU 的 Mean G4 一直关闭 W-SVD，新增 Full 保持 PPU 的 QDQ 执行口径并显式设 W-SVD rank 64，两项 Mean 同时开启。与新增 Full 和 Mean G4 的比较用于观察在 Mean 组合中开启 W-SVD 的增量。 [Math-7B 事件文件逐段复核](results/math7b_h100_qat_tensorboard_audit.md)

| 实例 / 模型 | BF16 教师缓存 | 新增 QAD |
| --- | ---: | --- |
| `test` / Qwen3-0.6B | 1,600 个 rank microbatch，32×2 | W-SVD＋Mean G4 |
| `post2` / Qwen2.5-Math-1.5B | 1,600 个，32×2 | W-SVD＋Mean G4 |
| `post1` / Qwen2.5-Math-7B | 6,400 个，8×8 | W-SVD＋Mean G4 |
| `post3` / Qwen3-4B-Instruct-2507 | 3,200 个，16×4 | Direct G16、Mean G4、W-SVD＋Mean G4，复用 Direct G4 |

先让同机原队列完成。新增各组以原模型开始，校验教师缓存覆盖全部 100 步，只读复用原题序、token、mask 和教师 Top-100 logits。默认沿用对应缓存布局，显存不足时拆分原 microbatch 并记录实际布局。先按正式百步日程跑两次有限值更新，保存完整状态，继续至 100 步，保存 10、25、50、100 步。7B 和 4B 沿用 FP32 ZeRO-2 通信、累积和范数检查，关闭通信重叠。SVD 快照先合并回普通权重，再用同样的 Direct W4A4 测持出 KL、rollout 和 G8，避免推理配方改变起点比较。按原规则选点后，4B 补原始权重及每个配方的 20 步 GRPO，另外三个模型只追加新增 Full 的 GRPO。原 QAD、评测和 GRPO 产物继续复用。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-svd-extension-2026-12-12
# 在对应实例的 Bash 中令 role 为 test、post1、post2 或 post3
tmux new-session -d -s qad-svd-extension-20261212 \
  bash "$root/code/run_ppu_qad_svd_extension.sh" "$workspace" "$root" "$role"
tmux set-option -t qad-svd-extension-20261212 destroy-unattached off
```

队列日志为 `$root/<模型>/queue.log`，实际命令和候选布局在 `attempts/`，持出评测和 GRPO 产物分别在 `eval/`、`grpo/`。10:42 已核对四台机器的服务器内续跑会话。post3 的小矩阵 FP32 SVD 探测返回有限值，完整模型的初始化与训练耗时由两步验收记录。

### Math-1.5B 原四组 GRPO 补启动

12 月 12 日 13:03，Math-1.5B 的 13 组持出 rollout 和四组 G8 起点评测已完成。续跑父脚本随后读取共享盘时遇到 `Stale file handle`，因此漏掉了原四组 GRPO。新增 Full 对照独立完成了 QAD、评测和 GRPO。16:27 在 `post2` 的远端 tmux `qad-math15-grpo-20261212` 补启动原四组，复用既有选点、快照和训练设置。

启动时把 `outputs/grpo/ppu-qad-resume-2026-12-12/code/run_ppu_qad_grpo_comparison.sh` 复制到实例本地临时目录，再从实例内 tmux 执行。启动参数为共享工作区路径、`outputs/grpo/ppu-qad-math15-overnight-2026-12-11` 和 `Qwen2.5-Math-1.5B`。环境变量 `QAD_GRPO_CODE_DIR`、`QAD_GRPO_EVAL_DIR` 和 `QAD_GRPO_OUTPUT_DIR` 指向续跑根目录下的 `code/post2`、`post2/eval` 和 `post2/grpo`。训练与终点评测命令、日志和结果在 `post2/grpo/`。

### 新增 Full 的训练 loss 初步复核

12 月 12 日，从已完成分支的 `top100/run.log` 汇总更新 91–100，0.6B、Math-1.5B 和 4B Instruct 的 Full 平均 Top-100 KL 分别为 0.14311、0.02645、0.05914，Direct G4 分别为 0.19248、0.02818、0.07970。三者均复现了 Full 训练 loss 较低的方向。Math-1.5B 的 Full 因 OOM 改用 16×4，Direct G4 使用 32×2。Math-7B 的 Full 后续排队。0.6B 和 Math-1.5B 的 Full 快照合并后转入统一 Direct W4A4 推理，已有 rollout 和 G8 起点评测未显示同样的优势。两类结果对应各自的训练和推理口径。

## 匹配训练前向的 rollout 对照

12 月 12 日为 Qwen3-0.6B 和 Qwen2.5-Math-1.5B 在 `test` 的 PPU 0–7 上安排冻结权重评测。每个模型取 Mean G4 和 Full 的 step 10、100。Mean G4 直接读训练快照，比较 Direct W4A4 和 W4 + 激活 Mean A4。Full 比较既有合并权重的 Direct W4A4，以及原始未合并的 rank-64 W-SVD 快照配激活 Mean A4。原始权重也按三种前向模式评测。

每种新路径先用 8 题、每题 2 条、最多 64 token 验证 checkpoint 读回。正式评测固定开发集前 128 题、G8、seed 42、每 rank batch 8、最多生成 2,048 token。每个独立生成批次重置 Mean 缓存。按题保存正答、有效奖励组、达到长度上限而无答案标记、重复和耗时。每个 Full 快照与合并 Direct 基线按题做 10,000 次 bootstrap。若正答率差的 95% 区间下界大于零，才加测同一快照的「合并权重 + 激活 Mean」，并记录两组桥接差值。正式队列含 22 个固定评测，桥接最多追加 4 个。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-matched-rollout-2026-12-12
launcher=$(mktemp /tmp/qad-matched-rollout.XXXXXXXX)
cp "$root/code/run_ppu_qad_matched_rollout.sh" "$launcher"
tmux new-session -d -s qad-matched-rollout-20261212 \
  bash "$launcher" "$workspace" "$root"
tmux set-option -t qad-matched-rollout-20261212 destroy-unattached off
```

共享盘保留 `$root/queue.log`、每组 `command.sh`、逐 rank 原始生成、`summary.json` 及 `*-paired.json`。训练权重读取 `outputs/grpo/ppu-qad-svd-extension-2026-12-12/` 内已完成分支。

首轮烟测补齐了评测入口的仓库依赖路径。Full 生成里，SVD 的稠密 U 投影显式转为 BF16，匹配训练中的 BF16 autocast 矩阵乘。两次原始烟测失败日志保存在 `$root/first-smoke/`。

## 固定 BF16 教师轨迹的整段与逐 token 对照

12 月 12 日在 `post2` 的 PPU 0–7 上启动。四个学生状态为 Qwen3-0.6B 的 Direct G4 和未合并 Full 各自的 step 10、100。只读复用原本 512 题持出 KL 的 BF16 教师缓存，取同一划分前 64 题、每 rank batch 2，每道最多 1,024 个教师回答 token。烟测取前 16 题，每道最多 64 token。

在两个学生路径中都使用完全相同的教师 token、有效位、位置编号和 BF16 教师参考 logits。整段路径一次前向处理题目和完整回答。逐 token 路径先处理题目，再用 KV cache 逐步喂教师 token，沿用同一个前向配方及其 decode Mean 更新。每批开始前清空 Mean cache。汇总 Top-100 KL、全词表 KL 和学生在教师 Top-100 上分配的概率质量，以有效回答 token 加权。逐题记录保留在各阶段的 `rank-*.jsonl`。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-teacher-replay-2026-12-12
launcher=$(mktemp /tmp/qad-teacher-replay.XXXXXXXX)
cp "$root/code/run_ppu_qad_teacher_replay.sh" "$launcher"
tmux new-session -d -s qad-teacher-replay-20261212 \
  bash "$launcher" "$workspace" "$root"
tmux set-option -t qad-teacher-replay-20261212 destroy-unattached off
```

队列日志在 `$root/queue.log`，各阶段的实际命令、生成位置进度和各自汇总分别为 `command.sh`、`run.log` 和 `summary.json`。总汇总在 `$root/summary.json`。

12 月 12 日 21:16:57，四组均正常退出。每组读回相同 64 道题、65,536 个有效教师回答 token。

| 0.6B 快照 | Top-100 KL 整段 → 逐 token | 全词表 KL 整段 → 逐 token |
| --- | ---: | ---: |
| Direct G4 step 10 | 0.18266 → 0.18162 | 0.18362 → 0.18252 |
| Full step 10 | 0.18470 → 0.19993 | 0.18572 → 0.20090 |
| Direct G4 step 100 | 0.51078 → 0.51101 | 0.51886 → 0.51914 |
| Full step 100 | 0.33061 → 0.33530 | 0.33963 → 0.34442 |

按题配对重采样 10,000 次。Full 改成逐 token 前向，全词表 KL 在 step 10 增加 0.01518（95% 区间 [0.01094, 0.01969]），在 step 100 增加 0.00479（[0.00084, 0.00864]）。Direct 两个快照的变化均接近零，区间跨零。step 100 的 Full 即使逐 token 打分，全词表 KL 仍比同一步 Direct 低 0.17472（Full 减 Direct 的 95% 区间 [-0.18865, -0.16064]），且 64 题均更低。两者在教师 Top-100 上分配的概率质量分别为 98.95% 和 99.08%。

整段与逐 token 的差异在 Full 上可测。对 step 100 而言，同一教师前缀上的 Full 优势在逐 token 和全词表口径都保留。此诊断固定教师前缀，覆盖回答前 1,024 个 token。后续诊断可比较教师前缀和两种学生自由生成前缀上，BF16 教师与两个学生的分歧，并记录无答案截断出现的位置。

## 全词表 KL 的两组 G16 自蒸馏

12 月 12 日安排四个模型的 Direct W4A4G16 与 rank-64 W-SVD W4A4G16，共八条训练。同一模型内只改变 W 的低秩分解，两组前向均用 A4 QDQ、关闭激活 Mean，反向均采用 BF16 矩阵乘并关闭梯度 Mean。原四模型的 Top-100 实验保留，W4A4G4、Mean G4 和 Full 的全词表版本暂缓。

两组从原始权重训练 100 步，全局 batch 512，沿用原题序和教师回答。原缓存只读提供完整序列和 mask，逐 microbatch 重新用冻结 BF16 教师计算全词表 logits，避免重做生成与持久化大体积 logits。全词表 KL 的 softmax 和归一化采用 FP32，分块重算概率来计算精确梯度。每个模型先用 W-SVD 路径做两步有限值探测，两组采用相同的成功布局，发生显存不足时调整两组的公共布局。初始每卡 microbatch 分别为 0.6B 的 16、Math-1.5B 与 4B 的 8、Math-7B 的 4。旧 Top-100 实验的布局有差异，报告时按实测监督 token 比较。

只用原固定 512 道持出题做同口径的全词表 KL 和每题四条 Direct W4A4 rollout，报告正答率和有效奖励组比例。测 step 10 和 100，复用原始权重基线与持出教师轨迹。W-SVD 快照合并后使用同一 Direct 推理格式。训练照常保存 10、25、50、100 步，便于后续选点。

| 实例 | 队列 |
| --- | --- |
| `test` | 先 Qwen3-0.6B，再 Qwen3-4B-Instruct-2507 |
| `post2` | 先 Qwen2.5-Math-1.5B，再 Qwen2.5-Math-7B |
| `post1`、`post3` | 继续各自已启动的原队列 |

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-qad-full-vocab-2026-12-12
launcher=$(mktemp /tmp/qad-full-vocab.XXXXXXXX)
cp "$root/code/run_ppu_qad_full_vocab.sh" "$launcher"
# 在对应实例令 role 为 test 或 post2
tmux new-session -d -s qad-full-vocab-20261212 \
  bash "$launcher" "$workspace" "$root" "$role"
tmux set-option -t qad-full-vocab-20261212 destroy-unattached off
```

队列日志为 `$root/queue-{test,post2}.log`。原始训练在 `$root/<模型>/micro-<每卡批次>/`，持出汇总和生成日志在 `eval/`。本机 tmux 的 `ppu-connections` 会话有四个连接窗口，远端训练会话可独立于本机连接运行。

两台队列均于 21:40 开始。分块全词表 KL 在 CPU 上对照 PyTorch 密集实现，前向与反向均通过数值校验。0.6B 及 Math-1.5B 的 W-SVD G16 两步探测分别于 21:42、21:44 通过，首次两个更新各用时 13.6、13.3 秒及 17.4、16.6 秒，均未标记非有限 rank。两台随后进入 Direct G16 正式训练。
