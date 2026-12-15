# 论文实验状态与排程

2026-12-15 14:30（上海时间）核对。本文用于判断哪些实验已做、哪些仍在运行。执行新任务前再看对应服务器的队列与产物。日期较早的启动命令仅供复现。

**Qwen3-0.6B 的 W-SVD＋Moving Mean64 已有两条历史轨迹。当前不新开、不恢复这条组合，也不补单独的 Moving Mean64。** 最新研究问题是从原始权重出发，在固定 amax 校准规则下，分别测全通道固定均值、W-SVD 和二者交互的影响。

## 当前主实验

Pro 6000 八卡四组独立跑到 450 步，每组两卡。A Direct，B Direct＋固定均值，C W-SVD，D W-SVD＋固定均值。均值取全通道，amax 和均值在训练前校准一次，沿用对齐的 position IDs。W-SVD 中的 64 是秩，与旧均值选取的 64 个通道不同。脚本里的 moving_mean_64_w_svd 名称用于启用分解，实际安装器关闭了移动均值。

- 14:28 进度 A/B/C/D 分别为 55/54/52/50。已核验前 50 步，每组每步生成 256 条。未得到 450 步终点评测，不能用训练奖励认定最终方案。[启动、审计及曲线](qwen06_fixed_full_factorial_2026-12-15.md)
- 当前四组留在 Pro 跑完。后续实验优先转创智 PPU。PPU 的 FP4 QDQ 与 Pro 的 Native NVFP4 分列，比较前核对实现和预算。当前不因平台转移重复开训。
- 已完成实验优先复用，确认缺失项后再排程。相同更新步数不等于相同采样预算。旧结果不能代填本次四组终点。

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
