# Math Base 历史基线与主表选择

12 月 18 日 22:26–22:29 上海时间，从 110 的 ~/czdata 只读复核。零次更新。[新版 Hadamard 对比](results/math_baselines_1218.png)和[旧版对比](results/math_baselines_old_1218.png)用相同 Direct、BF16 参照。图中每点为事件内不重叠 25 步均值，末尾不足 25 步的窗口只进[数据表](results/math_baselines_1218.csv)。虚线单列恢复事件，重叠步号都保留。1.5B BF16 取完整 bf16_old，7B 取 bf16。

## 可比窗口

按 7 月 31 日开始的 hadamard_fp4 和从头长跑的 direct_fp4 对比。以下为 351–400 步的训练奖励 / 触顶率（%），同一行两项都用这 50 步。7B Direct 两条事件按顺序列出。所有组的事件不等于独立随机种子。

|规模|BF16|Direct FP4|Hadamard FP4|
|---|---|---|---|
|1.5B|34.69 / 13.72|12.66 / 34.81|13.01 / 34.16|
|7B|45.26 / 10.80|25.30 / 28.90、25.61 / 28.38|25.69 / 28.22|

- 1.5B Direct 首段 1–705，续段 601–1093，另有 601–605 短段。Hadamard 为 1–533、401–940、801–1489、1401–1529。401–425 同步号的原段和恢复段 Hadamard 奖励分别 13.33% 与 28.40%。Direct 在 601–625 也有 16.16% 与 32.61% 的分歧。
- 7B Direct 从头两条 1–471、1–455，长续段 401–868、801–1287、1201–1529。Hadamard 为 1–412、401–817、801–1236、1201–1529。1451–1500 的续段奖励 BF16 50.64%、Direct 33.14%、Hadamard 43.82%。三条对应触顶 4.47%、14.04%、8.30%。恢复前后的模型、优化器和量化状态缺逐一绑定，不作连续轨迹或因果比较。
- 两个规模的 hadamard_fp4_old 与带 merged 的旧目录分别有 9、18 个含奖励的事件，文件 SHA-256 前 16 位逐一匹配，只绘一次。旧 7B 中多条 1–159 重试，旧版另图保留。新版两规模各 4 个事件，无上述重复。
- 两模型目录的 model_arguments 指向原始 Base，训练配置为 DeepMath、生成批 512、G8、1024、温度 1、线性 1e-6、seed 42。script_arguments 三个 SVD 开关均关。Hadamard 的 metis_enable_nv_recipe 为真、tile 16、dao_cuda。7B Direct 为假，1.5B Direct 缺此字段，后者还与 Hadamard 存在累积和合并开关差异。将其标为历史配方，不外推成标准库实现。旧版缺单独配置绑定。
- EvalScope 的 grpo-qwen2_5_math_1_5b_base-hadamard_fp4-merged/20260728_044109 和 grpo-qwen2_5_math_7b_base-hadamard_fp4-merged/20260729_021631 下 reports/untitled/math_500.json 得分 359/500、390/500，configs/task_config.yaml 显示上限 2048。日期早于新版首个奖励的 UTC 时间 7 月 31 日 06:20、06:25。不能把成绩挂到新版曲线，也未确认旧版本对应权重。未找到同口径 Direct 报告。[历史 Full](math_full_audit_1218.md)另含 QAD 初始化。

## 主表与补测

主表用原始 Base 零步、BF16 GRPO、朴素 Direct FP4、Hadamard FP4 和 D。另列 B 与 D 隔离 W-SVD；固定 amax 下 A/B/C/D 做内部消融。旧 Direct 和旧 Hadamard 均不能代替新协议下的 B。对齐 Base、题单及顺序、判分、position IDs、EOS、采样、步数和评测精度。优先在 Math-1.5B 共跑 0、100、400 步，固定 1569 步线性调度截取，保留所有恢复记录。7B 只补一组外部量化对照时优先 Hadamard；若核心问题是 W-SVD 的边际收益则优先 B。持出和 MATH-500 同模板同预算，训练奖励、触顶和梯度分列。没有同协议 7B 对照时只报告可训练性。

复算时在仓库根运行以下命令。逐事件按原始步号读取，保留空事件索引，不合并同号恢复段。

```bash
ssh 110 'cd ~/czdata && ~/miniconda3/envs/tools/bin/python -' < tools/math_baselines_110.py > docs/results/math_baselines_1218.csv
python3 tools/plot_math_baselines.py
```
