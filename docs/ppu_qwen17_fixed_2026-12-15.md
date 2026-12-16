# 创智 post2 上 Qwen3-1.7B 非思考模式 GRPO

2026-12-15 23:05:30（上海时间）在服务器内 tmux 会话 `q17-nothink` 排队。输入为非 Base 的 Qwen3-1.7B 原始权重。目标 1000 次优化器更新。23:05:40 CPU 预检通过，确认 256 条训练题的非思考模板，等待 0.6B 第 100 步诊断。23:07:40 在等待期间切换到 cc438da，修正 tmux 窗格寻址，23:07:50 再次通过 CPU 检查。初始版本见 initial-source.txt，当前版本见 source-commit.txt。断点检查器已在 0.6B 同平台第 100 步存档核对 19 个文件。此时间点还没有 1.7B 训练结果。旧 Math-7B 只查档。

## 参数与位置

工作区 w 为 `/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace`。在创智共享盘仓库下，b 为 `outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13`，r 为 `$b/q17-nothink-fixed-post2-1215`，d 为 `outputs/grpo/q06-pro-import-1215`。训练从 r/code 的快照执行，提交 cc438dac27260bbe67d41d68099b0703c483ae66。导出 src、configs/grpo/multi_gpu_ds.yaml 和 scripts/grpo/fixed_svd。ZeRO-2 配置复制自同级 fixed-all-svd-test-20261215/code/zero2-fp32-communication.json。启动记录为 `$r/start.sh`，原命令为 `tmux new-session -d -s q17-nothink "bash $r/start.sh"`，其中 r、w 使用绝对路径。队列、校准、单卡验证与训练日志分别为 queue.log、calibrate-{0..7}.log、smoke.log 和 batch-*/train.log。

- 使用 b/train-data 的 100818 道训练题，固定 seed 42 抽取 256 题，记录 manifest.json。用原始 BF16、enable_thinking=False，每题采一条，八卡每卡 32 题，seed 为 142 加卡号，上限 1024。保留 token 和掩码。按有效 token 统计 112 组输入的全通道均值、原始峰值与中心化残差峰值，生成 1.7B 专属 kall.pt。校准和训练的有效位置从 0 计数。训练固定使用均值与残差峰值，1×16 块尺度动态。
- PPU QDQ W-SVD rank 64，G4 反向，八卡每步 64 题 × 8 条，1024 token，初始 microbatch 16 累积 4。首次存档前若显存不足，依次尝试 8×8、4×16，全局批量不变。常数学习率 1e-6，beta 0，seed 和 data seed 均为 42。计算预算和思考模板与其他实验分列。
- 单卡检查量化、图回放和梯度，再以正式训练参数进行前三步。检查非思考提示尾缀、每卡回答数、有限 loss、grad norm、reward、长度和截断率。第 3 步额外保存完整断点并检查，计入 1000 步。之后每 100 步保留断点。未另设 reward 门槛。

## 切换与恢复

先确认 200、100 两档共 16 份 jsonl 均为 1024 行，退出等待 300 的旧轮询。Pro 的后续传输独立运行。当 300、400、450 三档 sha256 清单齐备时，在下一个百步保存并正常退出训练。写入 pause.path 后调用配对诊断，结束后从同一 checkpoint 继续至 1000，诊断失败也优先恢复训练。到 1000 步还没切换则先结束训练，再等其余诊断。

每个 batch-*/train/checkpoint-N 应含 model.safetensors、global_stepN/ 下的模型状态与八个 ZeRO 优化器分片、latest、scheduler.pt、trainer_state.json、八份 RNG、kall.pt、manifest.json、inputs.sha256、source-commit.txt、launch.sh 和 resume-ready.json。保留整个 r 与同级 train-data 和初始模型。切勿只用模型文件重启。自动恢复用同一个根目录、校准、microbatch、学习率计划及数据顺序，续训日志为 batch-*/resume-checkpoint-*.log。文件存在和大小检查不能证明续训逐位一致。

人工恢复前确认旧队列已退出、八卡可用，选择具备 resume-ready.json 的最近完整目录 ck。在 post2 服务器内执行下式，变量均为绝对路径。手工恢复不会主动中断第二次。

```bash
tmux new-session -d -s q17-recover "bash $r/code/scripts/grpo/fixed_svd/run_q17.sh $w $r $ck >>$r/queue.log 2>&1"
```

## 12 月 16 日更新

post2 于 08:06:31 完成第 200 步并正常暂停，queue.log 记录 train exit=0 和 checkpoint-200 路径，08:06:34 起 d/control/paired.log 记录 start 300。截至 08:25 尚未验证恢复。batch-16/train.log 前 200 步学习率均为 1e-6。
