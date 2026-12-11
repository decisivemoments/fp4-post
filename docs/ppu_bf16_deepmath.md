# 创智 PPU 上的 Qwen3-0.6B BF16 GRPO 短测

## 数据与模型

仓库的 `configs/grpo/experiment_env.sh` 使用 `DATA_ROOT/deepmath-103K`。论文引用对应 `zwhe99/DeepMath-103K` 的 `train` split，共 103,022 题。`test` 实例无法访问旧脚本里的绝对路径，短测使用公开数据版本 `d5c865c` 的 `train-00001-of-00010.parquet`，共 10,303 题。下载文件的 SHA-256 与发布页一致。预处理将 `question` 转成带最终答案格式要求的聊天 `prompt`，将 `final_answer` 写入仓库判分器使用的 `solution` 字段。 [数据集](https://huggingface.co/datasets/zwhe99/DeepMath-103K) · [分片及校验值](https://huggingface.co/datasets/zwhe99/DeepMath-103K/blob/main/data/train-00001-of-00010.parquet)

实验基于 `codex/fp4-thesis-diagnostics` 的 `d6ee8d9`，使用该实例已上传的 `Qwen3-0.6B` 权重。训练入口为 `src/grpo/grpo.py`，使用仓库的数学准确率 reward、BF16、SDPA、梯度检查点及生成 KV cache。短测默认每题生成四条 completion，生成长度上限为 1024 token，梯度累积为 1。多卡采用 PyTorch DDP。

## 持久化环境

实验根目录为 `/inspire/wulan-hdda1/project/ultra-low-precision/caohengjie-253108120086`。Miniconda 安装包、安装日志、`fp4-ppu` 环境、PPU 版 PyTorch 2.4.0 和包缓存保存在 `runtime/`。激活脚本为 `runtime/activate-fp4-ppu.sh`，通用 Python 包使用阿里云 PyPI 镜像。环境使用 Python 3.10 以匹配 PPU 版 PyTorch。镜像需提供兼容的 PPU 驱动和 SDK 库。 [Miniconda 官方安装包索引](https://repo.anaconda.com/miniconda/)

```bash
cd /inspire/wulan-hdda1/project/ultra-low-precision/caohengjie-253108120086
source runtime/activate-fp4-ppu.sh
cd fp4-post
```

原始 Parquet 在 `outputs/assets/deepmath-103K/data/`，预处理结果在 `outputs/assets/deepmath-103K-grpo/`。短测入口、训练日志、每卡每步耗时和显存峰值保存在 `outputs/grpo/ppu-bf16-deepmath/`。训练使用同目录下的 `run.sh`，依次接收单卡 batch、步数、生成上限、设备数和运行目录名。每步处理的题目数为 `设备数 × 单卡 batch / 4`。

## 单卡 batch 测试

实例分配了 8 张 PPU-ZW810，每张 96 GiB。单卡和双卡均先用 batch 4、生成上限 64 token 通过两步验证。下表使用正式的 1024-token 生成上限，每档执行一个优化器步。batch 按每卡 completion 条数计，显存以 PyTorch 分配器报告的峰值为准。

| 单卡 batch | 秒/步 | 峰值已分配 GiB | 峰值预留 GiB |
| ---: | ---: | ---: | ---: |
| 8 | 27.5 | 15.6 | 24.1 |
| 16 | 31.7 | 30.2 | 48.8 |
| 32 | 45.5 | 59.3 | 80.8 |
| 36 | 48.4 | 66.6 | 92.2 |
| 40 | 51.5 | 73.8 | 85.9 |
| 48 | 60.0 | 88.4 | 90.0 |
| 64、96、128 | 显存不足 | | |

原始数据在 `probe-b<batch>/train.log` 和 `probe-b<batch>/steps-rank-0.jsonl`。本轮最高成功的单卡 batch 为 48。

## 8 卡复测

每卡 batch 40 的第一步耗时 51.6 秒，第二步在反向传播中显存不足。日志位于 `confirm-d8-b40/train.log`。该次短测完成了 80 道题的首步训练，320 条 completion 中有 99.7% 达到 1024-token 上限。

每卡 batch 32 完成三个优化器步。每步生成 256 条 completion，处理 64 道题。以下耗时取各步最慢 rank，显存取各 rank 的峰值。

| 步 | 秒 | 峰值已分配 GiB | 峰值预留 GiB |
| ---: | ---: | ---: | ---: |
| 1 | 45.51 | 60.40 | 77.80 |
| 2 | 40.89 | 62.53 | 79.49 |
| 3 | 44.33 | 62.76 | 79.51 |

第 2–3 步平均 42.61 秒。覆盖公开 train split 的 103,022 题需约 1,610 步，按实测推算约 19.1 小时，取这两步的速度分别估算约为 18.3–19.8 小时。该估算只计训练步，未计启动、评估和 checkpoint 写入。TRL 0.26.2 的 `RepeatSampler` 会丢弃不满的最后一组。如果要求一轮覆盖每道题，需要处理最后 46 题，例如用 18 条重复样本补满最后一组。短测的 768 条 completion 全部达到 1024-token 上限，改变生成上限后需重新计时。

运行日志在 `confirm-d8-b32/train.log`，每卡计时保存在该目录的 `steps-rank-*.jsonl`。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_DEBUG=WARN \
  bash outputs/grpo/ppu-bf16-deepmath/run.sh 32 3 1024 8 confirm-d8-b32-rerun
```
