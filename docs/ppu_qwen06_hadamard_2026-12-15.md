# Qwen3-0.6B Hadamard FP4 GRPO

2026-12-15 14:20:32（北京时间）在 post1 内部 tmux 启动，作为 BF16、Direct FP4、Hadamard FP4、W-SVD＋Moving Mean 下游主表的 Hadamard 对照。此运行独立于 QAD，使用原始 Qwen3-0.6B 权重。与 post3 的 Direct QDQ 使用相同训练数据和更新预算，后续按双方均已保存的步数选取 checkpoint。

## 实验设置

- 沿用 `direct-qdq-g4-post3-20261214.B9XMOl` 的源码快照（d264436153db02aa1e1058f9b7375b5d48b934a4）及设备补丁。单独复制源码和加速配置。数据为同级 train-data 的 100,818 题。
- 八卡 ZeRO-2，G8，每卡 batch 64，累积 1，每次更新 64 道题、512 条回答，上限 1,024 token。完整批次共 1,575 步，种子和数据种子 42，固定学习率 1e-6，beta 0。每 100 步保存完整 checkpoint。
- PPU 模拟 W4A4G4 QDQ，使用 BF16 矩阵乘，开启量化权重缓存与 rollout CUDA Graph。沿用仓库 hadamard_fp4 的 NV recipe，tile 16，torch_gemm，工作区 128 MiB，关闭 SVD 和原生 FP4。快照中的 bitlinear.py 在权重缓存填充及反向权重梯度操作数的量化路径均有 Hadamard 变换。比较时按完整配方解释。
- 首步 124.45 秒，loss 0.0036，梯度范数 0.14248。首步后八卡均有负载，训练尚未结束。

## 启动与输出

共享盘仓库根目录下的启动命令如下。复跑需要新目录和独立会话，保留原始记录。

```bash
workspace=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
cd "$workspace/fp4-post"
root="$PWD/outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13/hadamard-qdq-g4-post1-20261215"
tmux new-session -d -s hadamard-qwen06-20261215 bash "$root/launch.sh" "$workspace" "$root" hadamard_qdq_g4 post1 high_batch
tmux set-option -t hadamard-qwen06-20261215 destroy-unattached off
```

运行目录包含 command.sh、launch.sh、code/、grpo-device.patch、source-commit.txt、provenance.sha256 和 queue.log。batch-64/ 下有实际训练命令 command.sh、run.log、启动阶段的 observed-ppu-memory-mib.log，模型和训练状态写入 train/checkpoint-*。启动器仅在未保存 checkpoint 且显存不足时尝试 32 或 16 的微批次，按比例增加累积次数以保持全局 batch。
