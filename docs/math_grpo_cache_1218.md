# Math-1.5B、7B 历史 GRPO 量化权重缓存核查

12 月 18 日 22:49–22:53 上海时间。110 的 ~/czdata 归档与本地 Git 交叉核对，CPU 小矩阵测试，零次训练更新。结论为三个方法的历史实现都能复现缓存失效缺陷，六个目录都存在高风险。没有逐步版本计数、缓存命中记录及每次启动的源码哈希，无法判定每次运行的具体影响区间或扣除某个固定分差。

## 代码时间线

- b58567b（7 月 3 日 12:49 上海时间）引入以 weight._version 为核心的缓存。5f0d846（同日 16:06）中 src/grpo/grpo.py:617 传递开关，src/Metis/Metis/bitlinear.py:409–435 按版本等条件复用。1.5B Full 长事件 1783067672 文件时间为当天 16:34，晚于缓存引入。更早的短试验不能一概而论。
- b483af1 增加 rollout 合并。两个 Full 的归档配置均关闭该开关，仍会走单独的两条缓存。5f0d846 的 bitlinear.py:610、662、671、719 显示残差 W 和 V 是 LinearLowbit，U 是 nn.Linear，奇异值 s 是独立参数。U、s 和未缓存层仍可改变输出。
- 053f31b、0aced10 的 Hadamard 与 Direct 共用缓存。0aced10 的 bitlinear.py:566–592 在旋转和权重量化之前就可命中缓存。缓存键含 NV recipe 开关，不能感知版本号不变的参数写回。Direct 和 Hadamard 没开 W-SVD，合并开关不会让它们进入 SVD 合并分支。
- 所查 7 月 GRPO 入口未发现优化器更新后刷新。Git 中 e1002c4（12 月 5 日）已引入 GRPO 版本回调，9f65d19 调整为逐参数刷新，9eabdce（12 月 13 日）提取共用函数并接入 QAD。当前新训练不能直接套用旧问题的判定。

## 归档证据

在 qwen2_5_math_{1_5b,7b}_base/{direct_fp4,hadamard_fp4,full-merged} 六个目录中，script_arguments.json 都有 use_metis=true、metis_cache_quantized_weight=true。training_arguments.json 都指向 ZeRO-2 配置。Full 两组启用前向 SVD，只有 1.5B Full 开启 compile_qdq。编译位于缓存判断之后。

用 SHA-256 对照 fp4_post/grpo 下各组事件与上述目录递归搜到的文件。对 train/reward 至少 100 个点的事件逐个读取 args/text_summary。以下各组主档长事件都在对应目录找到相同文件，且 DeepSpeed 字段指向 ZeRO-2。TensorBoard 训练参数未记录 Metis 开关。目录级配置可能被续跑覆盖，例如 1.5B Hadamard 前三段和末段使用的 ZeRO-2 配置文件名不同。

| 模型 | Direct | 7 月 31 日起 Hadamard | Full |
|---|---|---|---|
|1.5B|2 段，首段 1783494922|4 段，首段 1785478733|1 段，1783067672|
|7B|5 段，首段 1783653941|4 段，首段 1785478928|8 段，首段 1783227292|

额外发现 7B direct_fp4/tmp1 的 1786958611 未进先前主档分窗，1–466 步，ZeRO-2，351–400 奖励 27.98%、触顶 28.13%。旧 hadamard_fp4_old 没有相同的逐目录绑定，7B 1784362505 还指向 ZeRO-3，不纳入以上断言。未扫描两个大模型 tgz 的全部压缩内容。恢复段跳变与缓存重建相容，不能单凭曲线归因。

## 机制复现

[脚本](../tools/replay_july_zero_cache.py) 从 Git 取出当时的 quant.py 和 bitlinear.py。110 上 PyTorch 2.9.1+cu128、DeepSpeed 0.18.6，CPU 单进程。使用当前安装的 DeepSpeedZeroOptimizer._update_model_bit16_weights 重绑定展平的 BF16 参数，模拟分区写回，未跑分布式优化器。测试固定输入，手动构造 rank 64 拆分后的模块，逐个翻转权重符号，隔离权重缓存。未复刻历史训练环境、编译、Dao CUDA 内核、激活均值或完整模型。

| 提交 | Direct | Full 残差 W | Full V | Hadamard |
|---|---|---|---|---|
|5f0d846、b483af1|复现|复现|复现|未测|
|053f31b、0aced10|复现|复现|复现|复现|

14 项均满足参数改变、版本不变、输出与写回前逐元素相同。关闭缓存后输出改变，重新启用缓存并 increment_version 后输出与无缓存逐元素一致。Full 的 U 和 s 单独修改都改变输出。该探针能确认触发条件，不能反推出历史哪一步开始读旧值。

```bash
python3 tools/replay_july_zero_cache.py --emit | ssh 110 'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 ~/miniconda3/envs/sf/bin/python -u -'
```

论文中将三组历史曲线一并降为历史观察。历史 checkpoint 独立评测仍可描述对应权重表现，不能据此估计修复后配方的优劣。后续用同协议的修复版比较，避免用旧 Full 对旧 Direct 的差值估算 W-SVD 的贡献。
