# 真武 PPU BF16 GEMM 与 Wgrad 精度探针

2026-12-13 在创智 `post1` 的 PPU-ZW810 上执行。PyTorch 2.4.0，Asight Systems 1.6.1。1.7B G16 正常完成后，用 PPU 0 运行 BF16 探针。0.6B 持出评测随后启动，Wgrad 补测结束后释放其评测调度进程。

- **BF16 GEMM。** 用 BF16 输入构造精确和为 1 的正负抵消矩阵。K 为 256、1024、2048、4096、8192，所有结果都保留了 1。另取三组随机矩阵的固定 32×128 输出切片，与 FP64 点积再转 BF16 的参考比较，分别有 2、5、5 个元素不同，合计 12/12,288。显式开关 `allow_bf16_reduced_precision_reduction` 时，这些统计相同。Asight trace 的 GEMM kernel 名包含 `dtypeBF16xBF16xFP32xBF16xBF16`。结果覆盖本次测试的算子和矩阵形状。
- **Wgrad。** 用三个随机种子各生成 2,048×1,024 的合成激活残差和上游梯度，复用运行快照里的 Metis QDQ。两路共用同一份 QDQ 后的上游梯度，用同一尺寸的 BF16 GEMM。额外把前向 QDQ 后的激活转置并按 Wgrad 布局再量化一次，输出梯度相对 L2 差为 13.05%、12.99%、13.00%。这组数字衡量合成输入上单独改变激活操作数的影响。

远端产物保存在 `outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13/qad-1p7-and-heldout/precision-probe-post1-2026-12-13/`。远端 tmux 分别执行 `bash launch.sh` 和 `bash retry-wgrad.sh`。前者调用 `asys profile -t acblas -s none` 跟踪 `probe.py`，后者在同一运行环境用 `PROBE_PHASE=wgrad PROBE_INTERPOSED=1` 执行该脚本。保留 `probe.py`、`bf16-trace.log`、`bf16-trace.asysrep`、导出的 `bf16-trace.sqlite` 和 `wgrad-retry.log`。首次 Wgrad 的日志包装器引入了与环境不兼容的 C++ 运行库，补测直接使用 Python 和 BF16 GEMM 完成。

## Pro 6000 与真武的同轨迹回放

两端校验原始 Qwen3-0.6B 权重、Pro 6000 W-SVD 第 90 步权重和输入轨迹文件的 SHA-256 一致。BF16 与 Direct 使用原始权重，W-SVD＋Moving Mean64 使用同一份第 90 步快照。固定 Pro 6000 GRPO 日志中两个 prompt 的四条生成轨迹，每条取前 32 个实际采样 token。逐个比较这些 token 的整段前向和逐 token KV 解码 log-prob。逐 token 回放设置 Moving Mean prefill/decode 阶段，使用 eager KV 调用。另用固定合成激活和上游梯度比较第 0 层 `q_proj` 与第 12 层 `down_proj`，确认两端输入及残差权重哈希一致。每路梯度抽取 384 个固定位置，对三个随机种子的样本先取均值，再算相对 L2。

| 对照 | 整段 log-prob 平均绝对差 | 解码 log-prob 平均绝对差 | 两层 Dgrad 相对 L2 差 | 两层权重 Wgrad 相对 L2 差 |
| --- | ---: | ---: | ---: | ---: |
| Pro BF16 SDPA 对 PPU BF16 SDPA | 0.010 | 0.009 | 0% | 0% |
| Pro 原生 Direct FP4 对 PPU Direct QDQ | 0.218 | 0.157 | 16–18% | 36–38% |
| Pro 原生 W-SVD＋Mean64 对 PPU QDQ 同配方 | 0.280 | 0.140 | 15–19% | 34–37% |
| Pro 同机原生 Direct FP4 对 Direct QDQ | 0.180 | 0.151 | 16–18% | 36–37% |
| Pro 同机原生 W-SVD＋Mean64 对 QDQ 同配方 | 0.266 | 0.165 | 16–19% | 34–37% |
| Pro Direct QDQ 对 PPU Direct QDQ | 0.151 | 0.172 | 0–5% | 0–10% |
| Pro W-SVD＋Mean64 QDQ 对 PPU QDQ 同配方 | 0.168 | 0.116 | 1–4% | 0–10% |

W-SVD 的 Wgrad 列统计主路残差权重。两端 BF16 采用 eager attention 时，逐 token 跨平台平均绝对差为 0.014。两端都打开 QDQ 后，端到端解码差仍能观察到。Direct QDQ 的两层独立前向抽样值一致。原生 FP4 与 QDQ 的 Wgrad 同时包含不同的随机舍入实现，跨种子波动也明显。结果能定位到前向和反向均有数值差异，尚未测定这些差异对长程训练 reward 的贡献。

Pro 6000 实验目录为 `outputs/grpo/cross-platform-precision-2026-12-13/`，使用 GPU 1、2、6、7。PPU 实验目录为 `qad-1p7-and-heldout/precision-cross-platform-2026-12-13/`，使用 `post1` 的 PPU 4–7。两端目录保留启动脚本、源码快照指向、运行日志、权重和题单哈希及逐值 JSON。PPU W-SVD 兼容加载先补齐子层 device 和 BF16 dtype 后完成。后续可直接运行 [同轨迹回放脚本](../../tools/probe_grpo_platform_precision.py)。0.6B 持出接续写入 `qad-1p7-and-heldout/eval/Qwen3-0.6B-four-card/`，复用已完成的持出 KL、原始权重基线和首个八卡快照。剩余快照在 PPU 0–3 分两批执行，每批保留原来的逻辑 rank、题序和种子。

## Direct FP4 的 scale 顺序和误差增长

18:13–18:18 另做只读对照。用原始 Qwen3-0.6B 在 Pro 6000 的 BF16 前向上捕获第 0 层 `q_proj`、第 12 层 `down_proj` 的真实激活。每层取两个 prompt 的 prefill 和首个 decode 输入，合计八个投影。固定激活文件 SHA-256 为 `e8517b9d3f2ef68d3586794bf2e0b6b0a831b5e48f58a1f0de753f75cdf60a99`。真武复用该文件和相同的原始权重。测试的权重和激活上，现有 QDQ、FP32 scale QDQ、先舍入 scale 的 QDQ 分别在两端逐元素一致。

当前 QDQ 用未舍入的块尺度 `amax/6` 选择 E2M1 码，反量化再乘 E4M3 舍入后的实际尺度。对原生 TE 的幅值码，用未舍入尺度重建时有 3.7–5.1% 的码不同，先舍入尺度再编码后为 0–0.39%。单层比较固定输入、权重和 GEMM 输出尺寸。

| 相对原生 FP4 输出 | 八个固定投影的相对 L2 差 |
| --- | ---: |
| 当前 QDQ | 4.12–10.64% |
| 现有 QDQ 的中间计算全改 FP32 | 3.87–10.46% |
| 先舍入 scale 的 QDQ | 0.35–0.84% |
| 直接用 TE 解码值做 BF16 GEMM | 0.30–0.40% |

整模型固定四条回答轨迹，比较每条前 32 个 token。仍以 Pro 原生 Direct FP4 为参照。隐藏状态是在相同前缀上按位置对齐，用各层输出的联合相对 L2 衡量。第 1、28 层分别是第一和最后一个 transformer block。

| Pro 上的对照路径 | 解码 log-prob 平均绝对差 | 固定前缀 top-1 一致 | Prefill 第 1 / 28 层 | 解码第 1 / 28 层 |
| --- | ---: | ---: | ---: | ---: |
| 当前 QDQ | 0.151 | 121/128 | 14.0% / 58.3% | 18.9% / 45.6% |
| 先舍入 scale 的 QDQ | 0.135 | 123/128 | 7.9% / 53.2% | 10.7% / 37.1% |
| TE 逐层编码，FP32 GEMM 模拟原生输出舍入顺序 | 0.154 | 122/128 | 0.0% / 48.9% | 0.05% / 36.6% |

真武改 scale 顺序后，相对 Pro 原生路径的解码 log-prob 平均绝对差为 0.157 → 0.146。Pro 与真武两端都使用相同 QDQ 时，改 scale 前后的跨平台解码平均绝对差为 0.172 → 0.165，整段前向为 0.151 → 0.133。这两类差值采用不同参照。单层修正收益在整模型上缩小。逐层 TE 编码的最后一组使用两支各自运行过程中产生的激活。它在单次投影上控制量化规则，传播后各层输入仍可随前一层的数值扰动变化。所有 top-1 计数来自固定前缀上的条件分布。自由采样的答案、训练反向和在线 reward 需另测。

Pro 的 GPU 1、2、6、7 从原 `code-panel` 启动 `outputs/grpo/direct-fp4-scale-audit-2026-12-13/` 下的 `launch.sh`、`launch-controls.sh`、`launch-depth.sh`。真武用 `post1` 的 PPU 4–7 和 `qad-1p7-and-heldout` 冻结代码，入口在 `qad-1p7-and-heldout/direct-fp4-scale-audit-2026-12-13/launch.sh`。两边记录固定输入、环境入口、日志和逐层 JSON，Pro 另存 `depth-summary.json`。 [探针脚本](../../tools/probe_direct_fp4_scales.py) · [源码快照索引](../repository_layout.md#从-github-取回历史源码)
