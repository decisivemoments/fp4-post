# Pro 6000 和创智 PPU 训练快照的权重缓存核查

12 月 18 日 22:55–22:59 上海时间。针对 [7 月 GRPO 缓存缺陷](math_grpo_cache_1218.md)，只读核对实际训练快照和保存参数，离线小张量验证，零次训练更新。无需为该问题停训或重跑。没有对历史或在线进程逐步追踪。

## 快照与验证结果

下表路径均相对 outputs/grpo。每个 Direct 测一个主权重，每个 W-SVD 测主权重和 64 维 V 两个缓存。表内步号取 Pro 训练预算和 22:59:09 的 PPU 日志。

| 机器与任务 | 快照 | 步 | 路径与通过数 |
|---|---|---:|---|
| Pro A/B/C/D 0.6B | qwen06-fixed-full-factorial-2026-12-15 | 450 | Native 6/6 |
| Pro B、D 0.6B 续训 | qwen06-{B,D}-resume450-1000-2026-12-16 | 450→1000 | Native 3/3 |
| PPU post1、kvcache4 0.6B B | ppu-deepmath-boxed-1216/{post1,kvcache4} | 1329、1325 | QDQ 2/2 |
| PPU test 0.6B D | ppu-deepmath-boxed-1216/test | 1301 | QDQ 2/2 |
| PPU post2 0.6B D | ppu-q06-aligned-post2-1217-1 | 604 | aligned QDQ 2/2 |
| PPU post3 Math-7B D | ppu-math7-base-1218 | 1 | aligned QDQ 2/2 |

Pro 三份 code/src/grpo/grpo.py 的 SHA-256 均以 48f04e78272c66c3 开头，bitlinear.py 均以 61203dde4cfefb0f 开头。实际脚本参数中普通 QDQ 缓存关闭，但 Native 有自己的打包缓存，键含权重版本，均值补偿项随之重算。检查了各组原始与续训参数，包括 use_metis 和 DeepSpeed 配置。Pro 实卡测试复用 run_native_small_fast.sh 的 Python 环境和 run_native_fixed_study.sh 的 TE 打包器。3 号卡，torch 2.11.0+cu128、Transformers 4.57.6。

PPU 五个快照的 grpo.py 与 bitlinear.py 通过 inputs.sha256 核对，均开启量化权重缓存。post3 共享环境 torch 2.4.0、Transformers 4.57.3，测试在 CPU 上执行。自动审批未允许在 7B 占用中的 7 号卡上加跑此探针，未作该项实卡复核。

## 方法与边界

两端 Trainer 在 trainer.py:2740 调用 optimizer.step，2742 调用 callback_handler.on_optimizer_step，trainer_callback.py:560 传递 model。各快照在 use_metis 与 deepspeed 同时成立时注册 _DeepSpeedMetisWeightVersions。回调对可训练参数逐个 increment_version，普通 QDQ、aligned 和 Native 的缓存键都含该版本。生成图在每次 generate 调用中重新构建。

[测试脚本](../tools/check_snapshot_weight_refresh.py) 从每份快照提取回调定义，加载快照内 LinearLowbit。将训练目录作为参数传入，按 batch-*/train 下的参数选择缓存。对小矩阵先填充缓存，然后通过 weight.data.neg_() 模拟未递增版本的底层写入。未触发回调时命中旧值，使用 Transformers CallbackHandler 分派回调后版本从 1 到 2，结果与清空缓存后重新计算逐元素相等。Native 和 aligned 额外检查非零均值的补偿项。该探针手动触发事件，未复跑分布式优化器或完整训练。

7B 正式 batch-64/run.log 已记录第 1 步，梯度 0.76877，奖励 18.36%，截断 32.42%，耗时 313.12 秒。首步只说明训练已启动，不能单独证明缓存跨步刷新。
