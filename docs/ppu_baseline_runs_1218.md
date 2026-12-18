# 创智 PPU 四组 boxed DeepMath GRPO 基线

2026-12-18 上海时间。共享盘根目录 `outputs/grpo/ppu-baselines-1218`，下表路径均相对此目录。源码为 `17800b1d8c5e2c311aa04d57611c080ff737c8f5` 的独立快照，见各目录的 commit 和 code。量化实现及对齐检查见[协议](ppu_fixed_baselines_1218.md)。

|实例与目录|模型和配方|卡数 × 每卡 microbatch × 累积|启动时间|远端 tmux|
|---|---|---|---|---|
|post1|Qwen3-0.6B Hadamard + Fixed Amax|8 × 32 × 2|23:09:27|baselines-post1|
|test|Qwen2.5-Math-1.5B Base Hadamard + Fixed Amax|8 × 16 × 4|23:10:11|baselines-test|
|kvcache4|Qwen2.5-Math-1.5B Base Direct + Fixed Amax|8 × 16 × 4|23:10:31|baselines-kvcache4|
|kvcache3/retry1|Qwen3-0.6B BF16|4 × 32 × 4|23:11:08|bf16-retry1|

每个优化器步采样 64 题 × 8 条，generation_batch_size=512，steps_per_generation 等于累积次数。DeepSpeed 日志明确采用其配置的累积次数，覆盖插件默认值 1。1569 步，最大生成 1024，linear LR 1e-6，seed 42，ZeRO-2，SDPA，position IDs 对齐。Qwen3 非思考双 EOS 151645、151643，Math 使用原生 EOS。核验 boxed-v1 100435 题、校准清单、判分正负例。三组 FP4 使用未中心化的固定 amax。post1 复用 ppu-deepmath-boxed-1216/cal-0.6/kall.pt，Math 两组共用 test/cal/kall.pt，256 题、217540 有效 token、112 组，SHA256 为 `d29759b343df1632758a1e31a340e2daf6db8bae7eefe413158f6f755f8ab469`。

## 操作和证据

- 各实例在对应实验目录保留 [FP4 切换脚本](../scripts/grpo/boxed/switch_fixed_1218.sh) 为 switch-run.sh，或 [BF16 脚本](../scripts/grpo/boxed/bf16_four_1218.sh) 为 bf16.sh。服务器内 tmux 运行，首个参数为共享盘 zjy_workspace 绝对路径。FP4 脚本仅用于从指定旧任务切换，依赖本次 config.json 和旧 launcher。复查实际训练命令用 batch-64/command.sh。
- 各 switch.log 记录旧任务终止和完整断点。旧根目录 outputs/grpo/ppu-deepmath-boxed-1216 下，post1、test、kvcache4 各自 batch-64/train 依次保留 checkpoint-1330、1300、1320。已核对八个 rank 的文件完整性，未做恢复测试。
- kvcache3 避开异常的卡 1，卡 4–7 BF16 矩阵乘法通过，见 kvcache3/cards.log。首次尝试因默认 SVD 参数触发 CUDA Graph 检查，零更新退出。retry1 显式关闭所有 SVD 开关和 Metis，独立保留两次记录。
- 各目录 queue.log 记录启动，batch-64/run.log 记录逐步指标，batch-64/train 下保存 script_arguments.json、training_arguments.json、TensorBoard 和 checkpoint，guard.log 记录断点检查。

历史 Math-1.5B Full 保留为 QAD 后的历史参考。缺少双固定训练证据，且存在[旧缓存风险](math_grpo_cache_1218.md)，不能用来归因本轮双固定方案的收益。见[配方核查](math_full_audit_1218.md)。

## 23:14:20 首步检查

按上表顺序，已更新 2、1、1、1 步。四组首步梯度范数分别为 0.19261、0.08246、0.06627、0.19947，奖励 0.08789、0.08789、0.04492、0.12500，截断率 47.07%、34.77%、36.91%、42.38%。三组 FP4 各 8 个 rank 打印 FIXED_AMAX_QDQ，BF16 的 use_metis=false，四个 rank 均打印双 EOS 和位置对齐标记。BF16 有 NCCL 拓扑告警，物理卡 4–7 间 topo 显示 ICN1，首步用时 159.66 秒。首步仅验证启动。

## 23:56 调整任务

Math Direct、Hadamard 各保留第 20 步，两组暂停。[test 换组记录](ppu_math15_base_1218.md)包括 Hadamard 恢复失败的诊断。kvcache4 用独立目录 kvcache4-q06-direct，不复用旧 Math 输出。17800b1 源码快照，Qwen3-0.6B FP4 Direct + Fixed Amax，原始峰值，关闭 W-SVD 和 Hadamard。配置与 post1 相同，仅旋转开关和运行目录不同。8 × 32 × 累积 2，每步 512 条、1569 步，非思考双 EOS，position IDs 对齐。复用上文 0.6B 的校准，SHA256 为 `e7f9c62aa6bc606d858766fd9fefbe42da2d07c5379bb0847843cfbbb8232f1f`。23:56:03 预检完成，23:56:33 开始训练。d 为该实验目录绝对路径，b 为 outputs/grpo/ppu-deepmath-boxed-1216 绝对路径。

```bash
tmux new -ds q06-prepare "bash $d/code/scripts/grpo/boxed/fixed_baseline.sh $w direct Qwen3-0.6B $b/cal-0.6 32 prepare >$d/prepare.log 2>&1"
tmux new -ds q06-direct "bash $d/code/scripts/grpo/boxed/fixed_baseline.sh $w direct Qwen3-0.6B $b/cal-0.6 32 run >$d/queue.log 2>&1"
```

2026-12-19 00:00 上海时间，kvcache4 的 batch-64/run.log 八个 rank 均有 FIXED_AMAX_QDQ Direct、双 EOS、NONTHINK_PROMPT_OK 和 POSITION_ALIGNED。第 1 步梯度 0.15791，奖励 6.64%，截断 63.48%，用时 107.64 秒。post1 已完成 23 步。
