# 论文实验状态与排程

**[12 月 19 日晚交接与 20 日决策顺序](handoff_2026-12-19.md)**。23:54 上海时间，Pro 6000 [Qwen3-1.7B 非思考 B/D](q17_pro_bd_1219.md) Native 双固定 150/133 步，前 133 步题单一致，共同末 20 步梯度中位数 0.374 / 0.862，先看约 500 步同窗趋势。23:53 PPU post3 Math-7B D 246、post2 Mean-only 26、test Math-1.5B D 476，post2 原 0.6B D 已完成 1000。明早结合[方向回放](gradient_direction_1219.md)再决定是否做反向精度训练对照。Pro 0.6B [全文正确且正常停止的双模板结果](q06_p0_1218.md)已从 69,732 条原始回答重算。

12 月 19 日 23:32 上海时间，kvcache3 卡 0/2/3 完成[三模型 W-SVD 双固定梯度方向回放](gradient_direction_1219.md)。7B 100/170/200 步、1.5B 100/200/400 步、0.6B 100/200/400/1000 步，共 1680 次反传，另补 7B 第 100 步前向 STE 对照 126 次。第 100 步 FP4 相对取消反向量化的全参数余弦 P10 按上述模型顺序为 0.775、0.949、0.884。仅 G 保留 BF16 后 7B 升至 0.941，复用前向值的 STE 为 0.933。固定轨迹尚不能验证在线因果。

12 月 19 日 21:59 上海时间，kvcache3 卡 0/2/3 完成 [Qwen3-0.6B 与两组 Math 隐藏状态梯度对照](q06_hidden_1219.md)。post2 W-SVD 双固定 100/200/400/1000 步，42 题 × 四断点 × FP4/BF16，HIDDEN_OK 336。FP4 末八层增益 200/100 在 0.6B、1.5B、7B 分别为 1.029、1.034、2.529，0.6B 到 1000/100 为 1.166，末层两条路径仍为 0/42 题增益大于 1。

12 月 19 日 21:41 上海时间，kvcache3 卡 0/2/3 完成 [Math-1.5B 隐藏状态梯度回放](math15_hidden_1219.md)，test W-SVD 双固定 100/200/400 步，42 题 × 三断点 × FP4/BF16，HIDDEN_OK 252。FP4 末层增益 200/100 为 1.008，7B 为 1.717。post2 在 [0.6B](q06_aligned_1217.md) 第 1000 步校验通过后于 21:35:58 切至 [Math-7B Base Mean-only](math7_mean_1219.md)，八卡固定均值和中心化 amax，位置检查通过，首步梯度 0.499，熵 0.425。

12 月 19 日 21:24 上海时间，[Math-7B 固定输出梯度逐层回放](math7_hidden_1219.md) 在 kvcache3 卡 0/2/3 完成 42 题 × 100/170/200 步 × FP4/BF16，HIDDEN_OK 252。第 27 层两种精度 200/100 均约 1.72 倍，170 步 BF16 第 0、2 层局部放大后回落。post3 W-SVD 双固定到 221 步，已通过原 OOM 步，guard 确认 220。test Math-1.5B 双固定到 429 步，最近 50 步梯度中位数 0.217，平均熵 0.207。

12 月 19 日 20:48:04 上海时间，[Pro 6000 Qwen3-1.7B 非思考 B/D](q17_pro_bd_1219.md) 各四卡，Native FP4 双固定，Direct 和 W-SVD rank 64 均选每卡 8 × 累积 8，恒定 1e-6。steps.jsonl 到 B 7、D 6，目标各 1000，前 6 步同题。guard.log 确认第 3 步，前三步位置检查和 41,004 个 token 配对重算通过。

12 月 19 日 20:22 上海时间，[post2 Math-7B Mean-only](math7_mean_1219.md) 已通过 112 组校准比对及 kvcache3 单卡实测。queue.log 确认等待 post2 0.6B 双固定从 978 步到 1000 步完整保存后自动切换，八卡直接量化权重，固定激活均值及中心化 amax，保留 100/170/200 步。post3 W-SVD 续训已到 211 步，待核验 219 步。

12 月 19 日 20:00 上海时间，[post3 Math-7B W-SVD 双固定](math7_base_1218.md) 完成 218 步后，219 步 rollout 激活量化 OOM。19:57:45 从 210 启动恢复队列，保持 8 卡 × 8 × 累积 8。resume210/queue.log 分块量化两项 EQUAL，八进程初始化中，待 verify.log 核实 219。kvcache3 三卡 100/170/200 回放 19:57:05 完成，kc3/queue.log 记录 SUMMARY_OK 42。

12 月 19 日 18:58 上海时间，[post2 0.6B 双固定](q06_aligned_1217.md) 第 953 步 OOM 后从 950 恢复，八卡 32 × 累积 2，保持每步 64 题，resume950/run.log 已通过 953/1569，梯度 0.458。[post3 Math-7B 双固定](math7_base_1218.md)继续，已见 208 步梯度 1.803。kvcache3 卡 0、2、3 在 math7-grad-1219/kc3 回放 100/170/200，首批 24 题已生成，112 条记录，等待汇总。

12 月 19 日 15:53 上海时间，[三组 W-SVD 双固定权重变化](weight_change_1219.md)。post3 CPU 全量检查 post2 0.6B 和 test Math-1.5B 的 100→200、post3 Math-7B 的 100→170。两支相对放大均在 9.47–13.36 倍，稳定组也存在。7B 第 176 步，最近 20 步梯度中位数 1.013，训练继续，梯度回放未启动。

12 月 19 日 15:22 上海时间，[post3 Math-7B 双固定](math7_base_1218.md#12-月-19-日第-170-步断点与回放准备)已到 171/1569 步。保留第 170 步硬链接，verified.log 通过 25 项。math7-grad-1219/check.log 已通过 100、170 步 CPU 预检。200 步再决策，原训练继续，回放未启动。

12 月 19 日 00:05 上海时间，[Pro 6000 双模板 P0](q06_p0_1218.md#八卡评测结果)完成。Qwen3-0.6B 原始模型、A/B/C/D 450、B/D 1000，零更新。52 个任务、69,732 条回答。Native 非思考 MATH-500 最终答对且停止 B1000 32.0%、D1000 39.2%，DeepMath 32.81%、32.96%。默认思考 D1000 未生成非空闭合后答案。

12 月 19 日 00:00 上海时间，[test Math-1.5B Base 双固定](ppu_math15_base_1218.md)与 [kvcache4 Qwen3-0.6B Direct + Fixed Amax](ppu_baseline_runs_1218.md)各完成 1/1569 步，每组 8 个 rank 均有 POSITION_ALIGNED。旧 Math Direct、Hadamard 各停在 20 步，后者迁移加载受限。post1 0.6B Hadamard 23 步，[post3 Math-7B Base 双固定](math7_base_1218.md)12 步，断点 10。

12 月 18 日 23:14 上海时间，[PPU 四组基线](ppu_baseline_runs_1218.md)已完成首次更新。FP4 固定 amax 三组为 post1 0.6B Hadamard 2 步、test Math-1.5B Hadamard 1 步、kvcache4 Math-1.5B Direct 1 步。kvcache3 0.6B BF16 非思考双 EOS 四卡 × 32 × 累积 4，已完成 1 步。均为 boxed-v1、每步 64 题、目标 1569 步。历史 Math Full 单列。

12 月 18 日 22:59 上海时间，[权重缓存核查](cache_refresh_1218.md)。Pro 6000 的 0.6B A/B/C/D 450 和 B/D 续至 1000 通过 Native 实卡 9 项。PPU 固定均值 B/D 的 test、post1、kvcache4、post2 及 post3 Math-7B 实际快照通过 CPU 8 项，均有更新回调，未发现 7 月缺失刷新问题。核查零次训练更新。7B 正式日志已完成 1/1569。

12 月 18 日 22:53 上海时间，[110 旧 Math GRPO 缓存核查](math_grpo_cache_1218.md)。1.5B 与 7B Direct、Hadamard、Full 六个归档配置均开量化权重缓存并指向 ZeRO-2。四个历史提交的 CPU 模块探针 14 项复现旧值命中，含 Full 残差 W 和 V。零次训练更新。缺逐步命中证据，三组并列作历史观察。

12 月 18 日 22:44 上海时间，[post3 固定 amax 基线](ppu_fixed_baselines_1218.md)。Direct、Hadamard 原始激活峰值和位置对齐，7a69401 的 CPU 与 PPU 小模型测试通过，17800b1 的 0.6B 两组 prepare.log 通过，1.5B 仅核验模板。基线 0 步。建议两规模做同协议比较，7B 限于规模验证。[7B 双固定 D](math7_base_1218.md) 试跑每卡 8 × 累积 8，已分配峰值 51.57 GiB，312.74 秒。queue.log 确认 22:35:51 正式启动，初始化中，0/1569 步。

12 月 18 日 22:29 上海时间，[110 历史 Math 基线](math_baselines_1218.md)。1.5B、7B Base 的 Direct 与 Hadamard FP4，G8、1024，零次新更新。TensorBoard 351–400 步两法奖励相近，续跑同号分歧，7 月合并评测早于新版训练。建议主表加同协议 BF16、Direct、Hadamard，B/D 单列。创智 post3 7B 双固定 probe-8/run.log 仍在初始化，正式 0/1569 步。

12 月 18 日 22:14 上海时间，[创智 post3 Math-7B Base 双固定](math7_base_1218.md)。旧 0.6B D 默认组停在 1277，保留断点 1270。新版 post2 末窗梯度 0.456、截断 3.26%（588 步）。7B 原始 Base 无 QAD，W-SVD rank 64、固定全通道 mean 和中心化 amax，模拟 QDQ，线性 1e-6。queue.log 确认 112 组校准完成，c8bf0dc 的 probe-8/run.log 显示八卡正在初始化，正式 0/1569 步，固定每步 64 题 × 8 条，最长 1024。与历史 Full 分开报告。

12 月 18 日 21:41–21:44 上海时间，[110 归档复核](math_full_audit_1218.md)。Qwen2.5-Math Base 历史 Full 配置指向 Top-100 KL 自蒸馏后权重，W-SVD rank 64 加均值处理。1.5B 单事件 1–1529 首步奖励 7.81%，7B 四条从头长事件首步 18.36%–19.14%。证据为模型配置、原始 TensorBoard 和[逐事件分窗](results/math_full_windows_1218.csv)。旧 Full 未确认双固定，零次新更新。

12 月 18 日 21:19:36 上海时间，[Pro 6000 双模板 P0](q06_p0_1218.md)。Qwen3-0.6B B/D 450、500、600、700、1000 长回答回放 q06-long-1218/queue.log 于 21:19:14 退出 0，[700 行汇总](results/q06_long_1218.csv)已核验。q06-p0-eight-1218/queue.log 确认八卡运行原始基座和 A/B/C/D 450、B/D 1000 持出及下游评测，双 EOS，零更新。

12 月 18 日 20:43:54 上海时间，[Pro 6000 双模板与均值回放](q06_evening_1218.md)核验完成。Qwen3-0.6B A/B/C/D 450、B/D 1000，双 EOS 三种精度共 36 组。两份 summary.csv 与 replay.csv 完整，零更新。默认思考 Native 闭合后重判正确且命中 EOS 的 B450、B1000、D1000 分别 362、270、0 / 1024。B/D 五档六种 mean × amax，前一步尺度未稳定降低误差。

12 月 18 日 18:16:16 上海时间，[Pro 6000 B/D 均值回放](q06_mean_1218.md)，0.6B 固定均值 Direct/W-SVD 1–1000 步，零更新。q06-mean-1218/cpu.log 退出 0，retention.csv 中 Fixed→Previous 为 92.73%→99.39%、89.35%→99.30%。通道 277 同时出现均值偏移和尾部超限。replay.log 显示四卡冻结回放等待既有评测。

12 月 18 日 17:57:30 上海时间，[Pro 6000 默认思考双 EOS 复评](q06_pro_recheck_1218.md#默认思考主对照)已排在非思考之后，卡 1–4，0.6B A/B/C/D 450、B/D 1000，BF16、Native 和新版模拟 QDQ，零更新。q06-pro-thinking-1218/queue.log 显示等待中。

12 月 18 日 17:53:14 上海时间，[Pro 6000 六档统一复评](q06_pro_recheck_1218.md)已在卡 1–4 排队。0.6B Direct / W-SVD 有无固定均值，450 四组及 1000 B/D，非思考双 EOS，BF16、Native 与新版模拟 QDQ，零更新。q06-pro-recheck-1218/450-*-bf16.log 各到 16/128 题，最终结果待核验。

12 月 18 日 09:28:42 上海时间，[五组 PPU 交接](handoff_2026-12-18.md)。Qwen3-0.6B 固定全通道均值和中心化 amax，线性 1e-6。各组 batch-64/run.log 与 guard.log 确认新版 post2 W-SVD 非思考双 EOS 到 355，断点 350，末 20 步梯度中位数 0.416，奖励 33.70%，截断 16.94%。旧 W-SVD 的 test、post3 到 1008、1000，post3 末窗梯度 142.754，截断 84.22%。旧 Direct 的 post1、kvcache4 到 1027、1024。旧四组均已存 1000。未改排程。

12 月 17 日 15:59:06 上海时间，[post2 换组与预检](q06_aligned_1217.md#post2-接替-17b)。1.7B 旧组已停在 555，保留 retained-550/checkpoint-550。新版 0.6B W-SVD rank 64 固定均值和中心化 amax，非思考双 EOS，04845dc，沿用 test 的 1569 步计划。ppu-q06-aligned-post2-1217-1/smoke.log 通过，batch-64/run.log 确认 2 步，梯度 0.332、0.431。继续运行，尚无长期结论。

12 月 17 日 15:35 上海时间，[kvcache5 联合对齐](q06_aligned_1217.md)。0.6B W-SVD rank 64 固定均值与 amax，非思考双 EOS，沿用 test 的 1569 步计划。292d5d3 单卡 smoke.log 通过。编号 2 的 batch-64/run.log 显示 rank 1 设备不可用，0 步退出。独立检查只有 1 号卡报错，容器没有重置权限。其余五组进度与时间估算见记录。

12 月 17 日 15:09:25 上海时间，[PPU boxed 五组续查](ppu_deepmath_boxed_2026-12-16.md#12-月-17-日下午续查)。旧快照固定均值和中心化 amax，线性 1e-6。run.log 均推进，guard.log 已核对。0.6B Direct 的 post1、kvcache4 到 601、599，W-SVD 的 test、post3 到 593、585，1.7B W-SVD 的 post2 到 541，末 20 步梯度中位数 47.941。kvcache5 查时无进程，未改排程。

12 月 17 日 15:05 上海时间，[0.6B 前向与反向整合核对](q06_integration_1217.md)。Pro 6000 与 kvcache5 的 D450 W-SVD 固定均值和 amax 对照均为零更新。核对 d4a8faa，训练已有可选反向，sa 前向仍在诊断脚本，两者尚未联合训练。

12 月 17 日 14:48:21 上海时间，[PPU BF16 GEMM 归约对照](q06_mm_1217.md)。Pro 6000 卡 1 与 kvcache5 卡 6，0.6B D450 W-SVD 固定均值和 amax，零更新。两端 q06-grad-1217-8、9 的 run.log 均退出 0。PPU 默认四组真实主乘积与 Pro Native 全部一致，合成长归约差 22/3145728，关闭低精度归约对 PPU 所测输出无影响。保留 PPU 默认配置。

12 月 17 日 14:39:52 上海时间，[同种子反向残差追踪](q06_grad_1217.md)。Pro 6000 卡 1，0.6B D450 W-SVD 固定均值和 amax，零更新。q06-grad-1217-6、7 的 run.log 均退出 0。四批首次 dX 差异均在默认 GEMM 的第 27 层 up_proj 主分支，RNG 对齐。仅注入该分支差异，余弦 0.9393。模拟关闭 BF16 低精度归约后全程余弦 0.9496。

12 月 17 日 14:26:11 上海时间，[反向行列量化、舍入和梯度方向](q06_grad_1217.md)。0.6B D450 W-SVD 固定均值与 amax，零更新。Pro 6000 卡 1 的 q06-grad-1217-3/run.log 退出 0，四批各八种子全模型余弦旧版 0.8272、新版 0.8426、原生换种子 0.8420。kvcache5 卡 6 的 q06-grad-1217-2/run.log 退出 0，两处投影共享采样时最大相对 L2 为 4.27e-6 以内。训练默认关闭，未验证长期趋势。

12 月 17 日 14:12:23 上海时间，[反向 SR 对齐](q06_sr_1217.md)。Pro 6000 卡 1 和 kvcache5 卡 6 的 q06-sr-1217-1/run.log 均退出 0。0.6B D450 BF16 W-SVD 前缀反向，固定均值和 amax，零更新。每元素 4096 次，PPU 输出梯度采样均值相对理论期望误差从 2.379% 降至 0.219%。新版通过独立开关启用，行列方向及在线训练未改。

12 月 17 日 13:56:47 上海时间，[D450 双端 BF16、Attention 与 RMSNorm](q06_norm_1217.md)。Pro 6000 卡 1 和 kvcache5 卡 6，0.6B W-SVD D450 固定均值与 amax，零更新。两端 q06-norm-1217/run.log 均退出 0。1013 个有效位置默认 BF16 首选词一致率 99.21%，FP4 为 92.69%。固定 Pro 默认前向，只改 PPU 显式 FP32 Attention 为 94.27%，仅借用 Pro 补偿为 94.47%。均为短前缀诊断。

12 月 17 日 12:22 上海时间，[D450 自由生成和前向舍入排查](q06_rounding_1217.md)。Pro 6000 与 kvcache5 的 Qwen3-0.6B D450 固定均值、固定 amax、W-SVD rank 64，非思考双 EOS。q06-free-1217、q06-code-1217 的 queue.log 均以 0 退出，七组各 1024 条。PPU 原版、只改选码、组合版触顶 95、43、35 条，Pro Native 32 条。q06-order-1217 的纯模拟在 Pro D450、B1000 短前缀复现所有 logits，D1000 有一处首选词不同。PPU 仍有跨设备残差。零更新，尚无梯度趋势因果结论。

12 月 17 日 11:46 上海时间，[0.6B 前向对齐计划与实测](q06_forward_1217.md)。固定全通道均值、固定中心化 amax、D 为 W-SVD rank 64，零更新。Pro 6000 D1000 依据舍入后尺度选码，prefill 投影相对误差中位数 9.49% → 1.04%。D450、D1000、B1000 短前缀 KL 均下降。kvcache5 复核 D450 同权重同前缀的所选词平均绝对 log-prob 差 0.162 → 0.117。两端 q06-free-1217/queue.log 已启动 D450 非思考双 EOS 五组自由生成，首批各 128 条验证通过，kvcache5 first.log 记录原 QDQ 和 rounded 触顶 20、5 条，全量待汇总。

12 月 17 日 10:56:19 上海时间，[梯度方向和配对生成](q06_cos_pair_1217.md)。Pro 6000 的 0.6B B、D 固定全通道均值、恒定 1e-6，guard.log 均已确认 1000。Pro 同权重 Native/QDQ 各 1024 条，D1000 各 2 条命中 im_end，B1000 为 781/563 条。D1000 Native 有 983 条含 endoftext，按首段重判 449 条得分、零条结束思考。kvcache5 上 post3 D100/400 固定轨迹的 PPU 与模拟 Pro 反向余弦中位数 0.828/0.797，均为零更新诊断。

12 月 17 日 10:31:18（上海时间），[kvcache5 反向方向回放](ppu_q06_direction_2026-12-17.md)完成。post3 Qwen3-0.6B 默认模板 D、固定全通道均值和中心化 amax、W-SVD rank 64，100/200/300/400 步，零次更新。queue.log 退出码 0。固定 23 道有效题，原 PPU 与模拟 Pro 的逐题梯度 RMS 分别从 7.04、7.13 升至 23.35、24.03。单次反向切换未消除增长，尚未检验长期训练因果。

12 月 16 日 20:41–20:43（上海时间），[晚间交接与窗口统计](handoff_2026-12-16.md)。Pro 6000 B、D 恒定 1e-6 至 671、668 步，train-resume-to-1000.log 同题 649–668 步 D 截断 95.63%，至少 86.78% 的获奖回答被截断。PPU boxed 线性 1e-6 的 post1、kvcache4 0.6B B 至 151、150 步，test、post3 0.6B D 至 145、145 步，post2 1.7B D 至 130 步，batch-16/run.log 末 20 步梯度中位数 3.417，reward 40.71%。后续优先核对正常结束和梯度趋势，未改训练。

12 月 16 日 15:27:54（上海时间），[PPU boxed v1 五组重启](ppu_deepmath_boxed_2026-12-16.md#五组从基础权重重启)。kvcache3 已按新题单分别校准两种模型。0.6B 的 post1 B 关闭思考、kvcache4 B 默认各 4 步，test D 关闭思考、post3 D 默认各 3 步。post2 1.7B D 关闭思考 1 步。均从 1e-6 线性衰减至第 1569 步。ppu-deepmath-boxed-1216 各 batch-*/run.log 已记录判分和位置校验。新旧曲线分开报告，之前的恒定学习率 1.7B 与新组存在多项差异。

12 月 16 日 15:05:10（上海时间），[kvcache3 新 PPU 训练数据](ppu_deepmath_boxed_2026-12-16.md)完成 CPU 校验，未启动训练。Pro 原始分片与 PPU 一致。保留 PPU 提示词，solution 采用 Pro boxed 格式。隔离 383 条后保留 100435 题，每步 64 题共 1569 完整步。ppu-deepmath-boxed-1216 下 build.log、check.log 和 validated.sha256 验证成功。新校准题单就绪，mean 和 amax 未重算。

12 月 16 日 14:49:27（上海时间），[kvcache3 CPU 判分自检](ppu_reward_replay_2026-12-16.md)完成。reward-check-v2-1216/coverage.json 覆盖 100816 条非空参考，另有 2 条空字符串。固定 boxed 正例，裸 / TRL / Pro 格式在项目函数下给分 42412 / 82363 / 100694 条。TRL 格式配官方函数给分 82363 条，判断题 18328 条无评分。只测格式兼容性，无训练步骤。

12 月 16 日 14:36:37（上海时间），[kvcache3 参考答案回放](ppu_reward_replay_2026-12-16.md)在 post2 1.7B D 和 test 0.6B D 非思考第 100 步的同题 G8 样本中发现裸答案带来漏奖和误奖。裸 / TRL / Pro 有效组分别 13 / 20 / 24 和 21 / 20 / 24，共 64 题。证据见 reward-ppu-1216 和 reward-match-1216 的梯度汇总与判分日志。[kvcache3 5e-7 分支](ppu_q17_half_lr_2026-12-16.md)八卡 301 步已验证，按用户要求 14:23:43 停止，保留 post2 原 300 步断点。其他训练保留，未切换判分。

12 月 16 日 13:51:35（上海时间），[Pro 6000 B、D 续训](qwen06_fixed_full_factorial_2026-12-15.md)的两个 guard.log 均确认 490，已清理 460、470、480，保留 450 链接和后续整百档。两组 Native FP4 固定均值恒定 1e-6，目标 1000。实际训练目录 7 个 Parquet 分片共 72,115 题，按每步 32 题计一轮 2,253 个完整更新。

12 月 16 日 13:28（上海时间），[kvcache3 三项补充诊断](ppu_q17_extra_2026-12-16.md)完成 post2 1.7B D 非思考恒定 1e-6 的 100、200 步对照。固定输出梯度后 G4 范数 RMS 41.55 → 53.57，200 步恢复 BF16 权重使梯度误差下降 53%。change-200.csv 显示量化前后合成权重跨断点相对变化 0.0558%、0.4690%。post2 至 281，300 补测已排 CPU，原逐层回放与恒定 5e-7 续训排程不变。

12 月 16 日 13:05:29（上海时间），[kvcache3 恒定 5e-7 分叉](ppu_q17_half_lr_2026-12-16.md)已排队。post2 1.7B D 非思考恒定 1e-6 已到 270/1000。kvcache3 独立试跑从 200 恢复，trial/verified-201.json 确认第 201 步八卡两组 AdamW 实际均为 5e-7，试跑退出。queue.log 等待 300 步逐层回放完成再从原 checkpoint-300 续跑至 1000，正式第 301 步复核见 batch-16/verified-301.json，当前尚未产生。

12 月 16 日 12:47（上海时间），[kvcache3 逐层梯度诊断](ppu_q17_layer_probe_2026-12-16.md)完成 post2 1.7B D 非思考的 100、200 步冻结回放，queue.log 等待 300 步完整断点。step-200/g4.csv 显示 13 道有效题的梯度范数 RMS 41.55 → 79.34，28 层均升，第 2 层 MLP 的 down_proj、gate_proj 占全模型梯度平方增量的 22.66%、9.82%。BF16 前反向也增长。单批结果用于定位，不能断言根因。

12 月 16 日 12:31:13（上海时间），[Pro 6000 B、D 续训](qwen06_fixed_full_factorial_2026-12-15.md)已从各自 450 步断点恢复，目标 1000 步，每 10 步保存。GPU 1、2 的 B 固定均值 Direct 到 451，GPU 6、7 的 D 固定均值 W-SVD 到 452。两组延续 Native FP4 恒定 1e-6。train-resume-to-1000.log 及 activation_stats/steps.jsonl 验证第 451 步题单一致。原四组比较截至 450，后续只比较 B、D。[创智 post2](ppu_plan2_2026-12-16.md) 1.7B D 非思考恒定学习率维持运行，12:26:51 已至 252/1000，梯度增长需与奖励及截断联看。

2026-12-16 12:00（上海时间），[kvcache3 梯度 MAE 诊断](ppu_g4_mae_2026-12-16.md)完成。0.6B D 关闭思考，首批 512 条、零次更新，queue.log 退出码 0，八份 rank 记录共 336 个分支张量。相对局部 BF16 参考，复用前向 Xq、Wq 时，全行 mean G4 比直接 G4 的 dX、dW MAE 分别增加 2.167%、1.234%。保留原五组配置。

2026-12-16 10:44:08（上海时间），[创智方案二与五台日志核验](ppu_plan2_2026-12-16.md)取代早先排程。post2 1.7B D 非思考恒定 1e-6 从 200 恢复至 203/1000。0.6B 统一固定均值、中心化 amax、对齐位置，从 1e-6 线性衰减，目标 1575 步。post1 B 非思考 4 步，test D 非思考 3 步，post3 D 默认 3 步，kvcache4 B 默认 1 步。证据见各组 run.log、post2 恢复日志及 kvcache4 guard.log。仅 kvcache4 每十步保存并滚动保留最新、整百及终点。

2026-12-16 07:47（上海时间）核对 Pro、创智、110 和本机，其他进度按各条时间记录。本文用于判断哪些实验已做、哪些仍在运行。执行新任务前再看对应服务器的队列与产物。日期较早的启动命令仅供复现。

**Qwen3-0.6B 的 W-SVD＋Moving Mean64 已有两条历史轨迹。当前不新开、不恢复这条组合，也不补单独的 Moving Mean64。** 最新研究问题是从原始权重出发，在固定 amax 校准规则下，分别测全通道固定均值、W-SVD 和二者交互的影响。

12 月 16 日 08:29:26，post2 完成 [Pro 四组第 300 步配对诊断](qwen06_fixed_full_factorial_2026-12-15.md#12-月-16-日-0830-补查-pro-与-post2)，开始 400 步。paired.log 和 8 份逐条结果显示，PPU QDQ 下 B 与 D 得分接近，重复为 344 与 30 条，各 1024 条。仍待后两档核验。

## 12 月 16 日 10:08 上海时间

post2 于 09:15:08 完成 450 步诊断，8 个正式文件各 1024 行。09:18:49 非思考 1.7B 固定全通道 W-SVD 从 checkpoint-200 恢复失败，见 batch-16/resume-checkpoint-200-1797383722.log 的 torch.load 版本检查。09:42:32 启动两小时临时负载，见 outputs/grpo/ppu-post2-hold-20261216-0942/run/run.log。10:05 独立[固定尺度数值测试](fixed_scale_2026-12-16.md)通过，未启用到训练。post3 的切换进程已在 08:37:43 暂停，见 handoff.log。09:39 实查 Direct 已过 800，仍在运行，未启动对齐组。

## 12 月 16 日 08:25 上海时间

post3 Direct 793/1575，08:08 已在服务器内排队，等待 800 步完整保存后结束 Direct，启动[对齐位置的 0.6B 固定全通道 W-SVD](ppu_qwen06_fixed_all_svd_2026-12-15.md#12-月-16-日-post3-位置对齐对照)，目标 1575，保留 test 原 D（423 步）对照。post1 Hadamard 411 步。证据为各自 run.log 和新组 handoff.log。[post2 1.7B](ppu_qwen17_fixed_2026-12-15.md)在第 200 步正常暂停，08:06:34 开始 300 步配对诊断，见 queue.log 和 paired.log。手机热点转发保持停止。

## 12 月 16 日早间交接

**先读[本轮完整交接](handoff_2026-12-16.md)。手机热点期间本机 BF16 转发已停，未经用户明确指示不得恢复。** 110 与本机各保留 395 分片，完整模型 0/16。Math-7B 压缩包检索完毕，未匹配到 checkpoint-1000。

Pro 四组均已完成 450 步。末 20 步 A/B/C/D 训练奖励 27.79/29.43/30.90/30.49%，截断 82.50/18.48/60.90/41.33%。创智收到全部五档，完成 100 和 200 的配对诊断。post2 在 07:46 已到 1.7B 第 192/1000 步，已有 3、100 步完整断点标志。下次核对第 200 步暂停、后三档评测及恢复。不要重复开队列。

## 12 月 15 日晚间交接（历史）

- post2 的 Qwen3-0.6B BF16 已完成 1575 步，walltime.txt 记录 215300 秒、退出码 0。22:34 补齐[固定输入均值回放](bf16_mean_2026-12-15.md)末三档。第 1575 步固定保留 96.85%，重估保留 99.90%。
- 22:35 post2 八卡开始[四组配对生成诊断](qwen06_fixed_full_factorial_2026-12-15.md#创智配对生成诊断)，22:58:48 完成第 200 步诊断并开始第 100 步。300、400、450 全部传齐后，在 1.7B 完整百步断点处集中评测并恢复。暂不增加 batch size 对照或安排正式下游。
- 7B 历史 Full 的连续性限制见[原始事件复核](results/math_full_110_2026-12-14.md)。尚未确认可续训的第 1000 步权重。23:05:30 post2 已排队[1.7B 非思考固定全通道 W-SVD](ppu_qwen17_fixed_2026-12-15.md)，目标 1000 步，CPU 模板检查通过，等待第 100 步诊断结束。

## 当前主实验

Pro 6000 八卡四组已独立跑完 450 步，每组两卡。A Direct，B Direct＋固定均值，C W-SVD，D W-SVD＋固定均值。均值取全通道，amax 和均值在训练前校准一次，沿用对齐的 position IDs。W-SVD 中的 64 是秩，与旧均值选取的 64 个通道不同。脚本里的 moving_mean_64_w_svd 名称用于启用分解，实际安装器关闭了移动均值。

- 12 月 15 日 14:28 历史进度 A/B/C/D 分别为 55/54/52/50。已核验前 50 步，每组每步生成 256 条。未得到 450 步终点评测，不能用训练奖励认定最终方案。[启动、审计及曲线](qwen06_fixed_full_factorial_2026-12-15.md)
- 四组现场保留在 Pro。后续实验均在创智 PPU 开展。PPU 的 FP4 QDQ 与 Pro 的 Native NVFP4 分列，比较前核对实现和预算。当前不因平台转移重复开训。
- 已完成实验优先复用，确认缺失项后再排程。相同更新步数不等于相同采样预算。旧结果不能代填本次四组终点。

## 创智同平台、同在线预算对照

12 月 15 日 14:46，test 在单卡预检通过后启动[固定全通道均值＋固定残差 amax＋rank-64 W-SVD](ppu_qwen06_fixed_all_svd_2026-12-15.md)。八卡加载的 112 组统计覆盖 196 个投影，校准文件与 Pro D 组一致。使用创智 QDQ 路径，沿用另外三条 PPU 基线的训练位置处理。14:55 已完成 4 步。14:48 共享盘日志中，post2 BF16、post3 Direct 和 post1 Hadamard 分别到第 1,385、390、11 步。四条均从原始 0.6B 出发，每步 64 题和 512 条生成，目标 1,575 步。对照完整配方，独立于 Pro 的四组消融。

## 容易混淆的记录

| 轨迹或任务 | 实际状态及使用范围 |
|---|---|
| Pro 6000，0.6B Moving Mean64＋W-SVD | 已停止，最后存档 480。可取 201–450 的训练日志，无独立 450 权重。与下行共用第 200 步起点。[三条轨迹](results/pro6000-qwen06-resume-2026-12-15/README.md) |
| Pro 6000，旧 amax / mean64 | 两组均保留 W-SVD，从 200 恢复到 450。mean64 为固定 K=64。与旧 Moving 组还存在位置、尺度等差异。[配置](pro6000_qwen06_fixed_svd_200_450_2026-12-14.md) |
| 创智 post3，0.6B Moving Mean64＋W-SVD | 历史 batch-72 每步 576 条，目标 1400，收到 SIGTERM 后退出。保留 100–700 七个整百存档。只复用已有结果。[目录与退出记录](qad_direct_rerun_and_qwen06_grpo_2026-12-13.md) |
| 创智 0.6B 基线 | BF16、Direct 及 [Hadamard](ppu_qwen06_hadamard_2026-12-15.md) 另有独立记录。不要混入 Pro 四组。 |
| 1024 下游评测 | [46 项已完成](qwen06_downstream1024_2026-12-15.md)，包含原始权重、旧 200 权重与两条旧 450 续训。和此前 2048 上限分列。 |
| 均值漂移 | [纯 BF16 轨迹](bf16_mean_2026-12-15.md)与[量化训练轨迹](qwen06_calibration_drift_2026-12-15.md)分开。前者支持短期固定中心的动机，不能据能量指标推断下游优势。 |
| 1.5B Math Base | [BF16 曲线](results/math15-bf16-20261215/README.md)完整 1529 步，未找到对应权重。画曲线无需重训。[旧 Full 分段记录](results/math_full_110_2026-12-14.md)单列。 |
| QAD | [三模型 512 题复验](results/ppu_qad_512_2026-12-15.md)已收齐，评测上限 2048。另存[五模型修正重跑](results/ppu_qad_rerun_2026-12-13.md)、[探索性记录](results/ppu_qad_exploratory_2026-12-15.md)与[精度探针](results/ppu_grpo_precision_probe_2026-12-13.md)。由原任务单独维护。 |

## 存储与交接

长期档案优先 110，其次创智共享盘，Pro 6000 保留当前计算现场。[历史目录与链接清单](results/pro6000-storage-20261215/README.md)中的批次是建议。实际首批为 [43.43 GB 直传](results/pro6000-storage-20261215/handover-110.md)，排除原始 DeepMath 分片及活动实验。14:29 已校验 13295 个文件，整批验收以 COMPLETE 和 LINKS_OK 为准。Git 在本地、Pro 和创智同步文档、代码和精简证据，原始输出不随 Git 复制。

[论文计划](masters_thesis_plan.md) · [复现与同步](repository_layout.md) · [创智实例](inspire_ppu_workspace.md)
