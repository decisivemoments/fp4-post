# 创智 PPU 实例与共享盘

这份文档用于新对话中识别用户提到的创智服务器、tmux 编号和实验目录。记录基于 2026-12-11 的实际连接和训练。

## 实例与连接

| 本机 tmux 会话 | Inspire 实例名 | 已验证设备 |
| --- | --- | --- |
| `0` | `test` | 8 张 PPU-ZW810，每张 96 GiB |
| `1` | `post1` | 8 张 PPU-ZW810，每张 96 GiB |
| `2` | `post2` | 8 张 PPU-ZW810，每张 96 GiB |
| `3` | `post3` | 8 张 PPU-ZW810 |

这些实例属于「创智自主智算-PPU」空间，容器镜像各自独立，实验文件系统共享。`tmux 0` 至 `tmux 3` 是本机已建立的终端连接。它们有效时优先复用，避免每次重新创建 Inspire 终端。先用 `tmux list-panes` 确认 pane ID，再用 `tmux capture-pane` 确认远端 Bash 提示符空闲。pane ID 可能随本机 tmux 重建而变化。Codex 访问本机 tmux socket 可能需要权限审核。

需要重新连接时，可执行 `inspire-desktop --instance test --workspace "创智自主智算-PPU"`，把 `test` 换成所需实例。安装、SSH 配置和传文件方式见 [Inspire Terminal 操作指南](inspire_terminal.md)。

## 共享盘路径

当前共享工作目录为 `/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace`。2026-12-11 从同级的 `/inspire/wulan-hdda1/project/ultra-low-precision/caohengjie-253108120086` 迁入，76,168 个常规文件通过了 SHA-256 校验。旧目录的顶层条目保留指向新目录的兼容链接，用于已有脚本及记录原始前缀的 Conda 环境。三个实例均已在新路径验证模型、数据和 BF16 运算。

下表中的路径相对于共享工作目录。

| 内容 | 路径 |
| --- | --- |
| 项目仓库 | `fp4-post/` |
| 本地模型 | `Qwen3-0.6B/`、`Qwen3-1.7B/`、`Qwen3-4B-Instruct-2507/` |
| Miniconda 与环境 | `runtime/miniconda3/`、`runtime/envs/fp4-ppu/` |
| PPU 版 PyTorch 与 DeepSpeed | `runtime/vendor/python310/` |
| DeepMath 原始 Parquet | `fp4-post/outputs/assets/deepmath-103K/data/` |
| GRPO 预处理数据 | `fp4-post/outputs/assets/deepmath-103K-grpo/` |
| 模型下载日志 | `runtime/logs/model-downloads/` |
| 实验原始日志 | `fp4-post/outputs/grpo/` |

## 训练环境

当前持久化环境使用 Python 3.10、PPU 适配版 PyTorch 2.4.0、Transformers 4.57.3、TRL 0.26.2 和 DeepSpeed 0.14.4。通用依赖使用阿里云 PyPI 镜像。三个实例的镜像提供 PPU 驱动和 SDK，Python 环境、模型和实验产物放在共享盘，以便换镜像后复用。

```bash
cd /inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
source runtime/activate-fp4-ppu.sh
cd fp4-post
```

`ppu-smi` 可以核对实际分配的设备和占用。PPU 版 PyTorch 通过 `torch.cuda` 暴露这些设备，三个实例都验证过 BF16 和 GRPO rollout 的 CUDA Graph 回放。`test`、`post1`、`post2` 可各跑一组独立八卡实验，日志目录名应区分运行。

### 长时间实验在服务器内部启动

训练、评测队列和大文件下载一律从 **PPU 实例内部的 tmux** 启动。本机网络可能中断，本机的 `tmux 0/1/2` 用于连接和查看。Inspire 前端断开后可能清理对应的 Jupyter 终端。2026-12-11 两条分布式作业曾在约一秒内收到 `SIGHUP` 并退出，即便启动时用了 `nohup`。

连接目标实例后，在**远端 Bash** 中执行：

```bash
hostname
command -v tmux
tmux new-session -s fp4-experiment
```

在这个远端 tmux 会话里激活环境，运行仓库启动脚本，把输出写入 `outputs/grpo/<实验名>/` 下的日志。用 `Ctrl-b d` 分离会话。重连同一实例后，用 `tmux ls` 查找会话，再用 `tmux attach -t fp4-experiment` 回到运行现场。开始长跑前先用短任务验证一次分离、重连和日志继续增长。

2026-12-11 14:30，`test`、`post1` 和 `post2` 已分别验证远端 tmux 3.2a，三个实例都创建了 `qad-20261211` 会话。补装记录位于共享工作区的 `runtime/logs/tmux-setup/<hostname>.log`。容器重建后重新检查 `tmux -V`。

2026-12-11 19:45，`post3` 验证远端 tmux 3.2a、共享盘、八卡可见性和 BF16 矩阵乘；其 QAD 会话为 `qad-post3-20261211`。

### test 八卡 BF16 负载验证

2026-12-12 21:14 在 `test` 的 PPU 0–7 启动独立负载，每卡一个进程，循环执行 BF16 16,384×16,384 矩阵乘，计划运行 600 秒。启动前核对八卡空闲，21:14:39 的 `ppu-smi` 快照上八卡利用率均为 100%，每卡占用 1,765 MiB。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-test-load-2026-12-12
launcher=$(mktemp /tmp/ppu-test-load.XXXXXXXX)
cp "$root/code/run_ppu_test_load.sh" "$launcher"
output="$root/run-$(date +%H%M%S)"
tmux new-session -d -s ppu-test-load-20261212 \
  bash "$launcher" "$workspace" "$output" 600 16384
tmux set-option -t ppu-test-load-20261212 destroy-unattached off
```

本次输出位于 `outputs/grpo/ppu-test-load-2026-12-12/run-211423/`。其中 `run.log` 记录各 rank 的进度，`ppu-smi.log` 每五秒记录一次利用率、功耗和显存。仓库入口为 [run_ppu_test_load.sh](../scripts/grpo/run_ppu_test_load.sh)。

### 12 月 12 日夜间空闲守护

四台实例各自运行服务器内 tmux 会话 `ppu-idle-guard-20261212`。监控每 30 秒读一次 `ppu-smi`，需八卡都低于 20%、没有其他 PPU 进程且当前 QAD 队列已经结束，并持续满一小时，随后每卡启动一个 BF16 16,384×16,384 矩阵乘进程。负载期间每五秒检查是否有其他工作，检测到新作业就撤掉本守护进程的负载。结束时间为北京时间 12 月 13 日 12:00。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root=outputs/grpo/ppu-idle-guard-2026-12-12
launcher=$(mktemp -d /tmp/ppu-idle-guard.XXXXXXXX)
cp "$root/code/run_ppu_idle_guard.sh" "$root/code/ppu_idle_guard.py" "$launcher/"
# 在对应实例令 role 为 test、post1、post2 或 post3
tmux new-session -d -s ppu-idle-guard-20261212 \
  bash "$launcher/run_ppu_idle_guard.sh" "$workspace" "$root/$role" '2026-12-13T12:00:00+08:00'
tmux set-option -t ppu-idle-guard-20261212 destroy-unattached off
```

各实例的监控与负载记录在 `$root/<实例>/guard.log` 和 `load.log`。仓库入口为 [run_ppu_idle_guard.sh](../scripts/grpo/run_ppu_idle_guard.sh)。

### 12 月 13 日夜间空闲守护

`test`、`post1`、`post2`、`post3` 使用同一份守护源码快照，服务器内 tmux 会话为 `ppu-idle-guard-20261213`。本轮使用 40% 阈值。每 30 秒采样，八张卡都低于阈值、无其他 PPU 进程且无受保护队列时开始计时，持续一小时才启动 BF16 负载。一旦检测到实验进程或受保护队列，守护进程撤掉自己的负载。停止时间沿用夜间窗口，设为北京时间 12 月 14 日 12:00。

本轮根目录为 `outputs/grpo/ppu-idle-guard-2026-12-13/`。每台的完整参数、监控日志和负载日志分别保存在 `<实例>/command.sh`、`guard.log` 和 `load.log`。新增队列通过启动参数 `--queue-session <会话名>` 登记。在两台评测机上保护八卡评测和小模型 GRPO 队列，另外两台使用既有 SVD 队列保护规则。

## 数据与实验约定

- 已就绪的模型权重存放在共享盘。模型下载和补传写独立日志，校验缺失文件、权重和 tokenizer 后再标记就绪。
- 2026-12-11 补齐 `Qwen3-1.7B-Base/vocab.json` 和 `Qwen2.5-Math-1.5B/tokenizer.json`。两份模型均通过本地 tokenizer 加载、编码及 safetensors 张量头校验，已写入 `.qad-download-ready`。校验记录见共享盘 `runtime/logs/model-downloads/<模型>.repair.log`。
- DeepMath-103K 指 `zwhe99/DeepMath-103K` 的 `train` split，共 103,022 题。已缓存的是 `train-00001-of-00010.parquet`，共 10,303 题。预处理后保存为 `prompt` 和 `solution` 字段。按数万道题规划训练时，需补齐其余分片或明确允许重复采样。
- `G8` 指同一道题采样 8 条 completion。最近的三模型短测用 BF16、G8、DeepSpeed ZeRO-2 和 rollout CUDA Graph，生成上限 1024 token。后续长跑预算见 [各跑 600 步的计划估时](ppu_bf16_deepmath_qwen_g8.md#各跑-600-步的计划估时)，配置为两款小模型每卡 batch 64、4B 每卡 batch 32。迁移前未启动这批长跑。
- 训练入口为 `fp4-post/src/grpo/grpo.py`。共享盘里的短测脚本、原始日志、已验证 batch、显存、耗时和判分检查见 [三模型 G8 实验记录](ppu_bf16_deepmath_qwen_g8.md)。早期 0.6B G4 基准见 [0.6B 实验记录](ppu_bf16_deepmath.md)。
