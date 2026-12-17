# PPU DeepMath 参考答案修正与数据隔离

2026-12-16 上海时间，kvcache3 CPU。新根目录为共享仓库下 outputs/grpo/ppu-deepmath-boxed-1216，供新训练读取 train-data/。15:05 数据检查阶段未切换训练，后续五组重启见文末。旧数据保留在同级 ppu-32way-direct-and-grpo-2026-12-13/train-data。详见[判分自检](ppu_reward_replay_2026-12-16.md)。

## 来源与变更

- Pro 6000 outputs/assets/deepmath-103K/data 与 PPU 旧根 raw-data 均有 10 个分片。按文件名排序，对各文件 SHA-256 小写十六进制逐行带换行再求 SHA-256，均为 40e44bc36b229758d664b5ec8b18b971c148a8a3113f5f0e28351d4d6d6ad0d7。
- 在 Pro 对每个原始分片逐行比对 outputs/assets/deepmath-grpo 中的 solution，103022 行全部等于原 final_answer 经过美元符号和 boxed 包装。依次对每条 [user content, solution] 的 Python 默认 json.dumps UTF-8 字节串累积 SHA-256，Pro 成品和 PPU 按 Pro 规则重建结果均为 77ca9c4e2217aa6393fa4f8bae331a39d122b27a63ffe240518f7447522906ed。未传输分片。新数据采用该答案规则，保留 PPU 的 prompt、ID 与相对顺序。Pro 实验只用其中七个分片；本次仍使用十片来源。
- 旧 PPU 的规范化题目集合与十片去重后去除 512 开发和 512 持出所得集合完全相同。由 100818 行隔离 383 行。包含 Pro 第 3 分片题单全部 256 道（含正式 128 道），2 条空答案，122 条 Pro 包装正例无法稳定得分的记录，以及 3 组规范化问题对应多个答案字符串的记录（含大小写、LaTeX 写法差异，不断定数学冲突）。未猜测或改写标签。quarantine.json 逐条列出旧索引、题 ID、原因和候选答案，old-to-new.json 记录保留行映射。
- 新集共 100435 题，未与上述两侧保留集交叉。每步 64 题时 1569 个完整更新，末尾不足一批的 19 个槽位按 drop_last 处理。去除记录会改变采样序列；要精确隔离判分影响应使用冻结回答回放。
- 旧版自检所有非空参考的特设负例均为 0，另对 2√2 答 2、12π 答 12 及判断词等做定向拒绝测试。按 15886 个唯一非空参考重跑 boxed 正例，再依旧行频数还原，仍有 122 行不通过，全部隔离。该检查不能保证数学标注本身正确，不能穷举解析器的所有误判。训练入口所用 datasets.load_dataset 按块逐行核对列、题序、提示词、答案后发布。
- 15:02:14 发布，train-data/train.parquet 的 SHA-256 为 b335ed131d84906786b75e4cec83b00c3b436221841616845921cef50936082e。train-data/manifest.json、build.log 和 validated.sha256 留在新根，15:05:10 复核通过。

## 校准与快照

旧 Pro 0.6B 校准 256 题与 PPU 开发、持出分别交叉 9、17，和 Pro 题单交叉 0。旧 post2 1.7B 校准与 PPU 保留集交叉 0，与 Pro 题单交叉 1（旧行 49615）。这是校准输入交叉，不代表用持出答案做了参数更新。calibration-map.json 是旧 1.7B 索引到新集的映射，删除项为 null。

从新训练集按 seed 42 抽 256 个索引及题 ID，保留在 preflight/calibration.json。check.log 确认两种模型各自的默认、非思考模板均通过，最大提示长度分别 406、410。15:05 尚未生成新的 kall.pt。若新实验要求校准与评测也独立，应分别用各模型的 BF16 权重重算固定 mean 与中心化峰值。禁止将新的行号直接当作旧题单索引。

preflight/run_ppu_qwen06_grpo.sh 和 preflight/q17_calibrate.py 为新快照准备，分别基于 009861d 和 cc438da，替换旧行数断言并校验新文件摘要。前者仍是方案二配方变换之前的模板。将来在新根下新建每个实验的独立子目录，从原提交导出后，将模板复制到对应快照同名位置，再进行配方及位置对齐处理，重新生成输入校验清单。仅验证数据、模板语法和 tokenizer，未运行训练或变更历史快照。

## 复现

在 kvcache3 的共享仓库根目录，新建空目录，沿用[方案二](ppu_plan2_2026-12-16.md)的 tmux 路径和环境。构建脚本使用同级的原始题库、判分自检、Pro 题单与开发持出集。已完成的目录勿重复执行。

```bash
w=/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace
b=$PWD/outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13
box=$PWD/outputs/grpo/ppu-deepmath-boxed-1216
mkdir "$box"
git archive 44ee783 tools/prepare_ppu_boxed.py tools/prepare_qad_batch512.py | tar xf - -C "$box"
cp "$b/reward-check-v2-1216/code/src/grpo/grpo.py" "$box/"
git rev-parse 44ee783 > "$box/source.txt"
(cd "$box"; sha256sum tools/*.py grpo.py > inputs.sha256)
tmux new-session -d -s boxed-data "cd $w && source runtime/activate-fp4-ppu.sh && cd $box && sha256sum -c inputs.sha256 && export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$box/cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && nice -n 15 $w/runtime/envs/fp4-ppu/bin/python -u tools/prepare_ppu_boxed.py >build.log 2>&1"
# 验证 build.log 发布成功后执行
git archive 59034a5 tools/check_ppu_boxed.py | tar xf - -C "$box"
git rev-parse 59034a5 009861d cc438da >> "$box/source.txt"
mkdir "$box/templates"
git archive 009861d scripts/grpo/run_ppu_qwen06_grpo.sh | tar xf - -C "$box/templates"
git archive cc438da scripts/grpo/fixed_svd/q17_calibrate.py | tar xf - -C "$box/templates"
tmux new-session -d -s boxed-check "cd $w && source runtime/activate-fp4-ppu.sh && cd $box && export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 && nice -n 15 $w/runtime/envs/fp4-ppu/bin/python -u tools/check_ppu_boxed.py $w >check.log 2>&1 && sha256sum train-data/* preflight/* tools/*.py quarantine.json old-to-new.json calibration-map.json >validated.sha256"
```

## 五组从基础权重重启

2026-12-16 上海时间。kvcache3 在 15:14:31 至 15:16:57 以相同的 256 道新训练题，分别用两种 BF16 基座关闭思考生成校准数据。默认思考和关闭思考共用对应尺寸的校准，每组均覆盖 196 个投影、112 组，固定全通道 mean，中心化 amax。cal.log 记录 220475 和 254872 个有效 token。cal-0.6 和 cal-1.7 下 kall.pt 的 SHA-256 依次为 e7f9c62aa6bc606d858766fd9fefbe42da2d07c5379bb0847843cfbbb8232f1f 和 6e14b4cc17c2b723c685f3ef755a31a6af40b9788793f43913760079a35e903b。

| 实例 | 模型与配方 | 旧完整断点 | 新启动时间 | 15:27:54 已更新步数 |
|---|---|---:|---|---:|
| post1 | 0.6B B 关闭思考 | 100 | 15:20:00 | 4 |
| kvcache4 | 0.6B B 默认 | 120 | 15:19:55 | 4 |
| test | 0.6B D 关闭思考 | 100 | 15:20:29 | 3 |
| post3 | 0.6B D 默认 | 100 | 15:20:28 | 3 |
| post2 | 1.7B D 关闭思考 | 300 | 15:22:22 | 1 |

B 为 Direct QDQ，D 为 W-SVD rank 64 QDQ。八卡，每步 64 题，每题 8 条，最大生成长度 1024，0.6B 单卡 64 累积 1，1.7B 单卡 16 累积 4。均为 1e-6 线性衰减，1569 步。post2 原为恒定 1e-6，故新旧比较不能单独归因于判分。首步 Q17_VALID 的 grad norm 为 0.309901，reward 为 0.095703。五份日志均有 8 次 BOXED_REWARD_OK 和 8 次 POSITION_ALIGNED。首步验证仅证明训练已启动。kvcache3 的 5e-7 续训保持停止，Pro 训练未切换。

每个角色在新根目录中独立存档。source-commit.txt、inputs.sha256 和 config.json 对应快照，smoke.log 为单卡预检，handoff.log 记录切换前完整断点，queue.log、guard.log、batch-*/command.sh、batch-*/run.log 和 batch-*/train/ 分别记录启动、轮换、参数、训练日志和断点。每 10 步保存，守护进程两次确认新档完整后回收旧十步档，保留整百和最终步。post2 另有第 3 步验证档。kvcache4 原目录的旧守护已退出。

[归档与恢复](../data/deepmath-boxed-v1/README.md)采用独立数据提交 2151894。Pro 6000 在 outputs/grpo/boxed-archive-1216/rebuilt2 按 eb59de0 复建，七个文件与 PPU 的 Git 树完全一致。使用 e04ae3e 的 restore.sh 还原到同级 restored 并通过 diff -qr。PPU 保留 deepmath-boxed-v1.bundle。

### 本次快照命令

以下基于上文已有的 preflight 和旧实验快照，使用 8681744 的 scripts/grpo/boxed。仅在全新目录执行。校准在 kvcache3 内部 tmux 中执行，按尺寸顺序运行，先激活共享环境，令 w 和 box 与上文一致。

```bash
set -eo pipefail
cd "$w/fp4-post"
q=$PWD/outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13/q17-nothink-fixed-post2-1215
(cd "$box" && sha256sum -c validated.sha256)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=$w/runtime/envs/fp4-ppu/bin/python
for size in 0.6 1.7; do
  (mkdir "$box/cal-$size" && cd "$box/cal-$size"
   cp ../preflight/q17_calibrate.py "$q/code/src/grpo/rollout_cuda_graph.py" ../source.txt .
   sha256sum *.py > cal.sha256
   date
   jobs=()
   for i in {0..7}; do
     CUDA_VISIBLE_DEVICES=$i "$py" -u q17_calibrate.py "$PWD" "$w/Qwen3-${size}B" "$i" >rank-$i.log 2>&1 &
     jobs+=("$!")
   done
   for pid in "${jobs[@]}"; do wait "$pid"; done
   "$py" -u q17_calibrate.py "$PWD" "$w/Qwen3-${size}B" merge
   sha256sum kall.pt > kall.sha256
   date)
done >"$box/cal.log" 2>&1
i=0
for role in post2 test post1 post3 kvcache4; do
  dest=$box/$role
  python3 scripts/grpo/boxed/prepare.py "$box" "$role" "$(git rev-parse 8681744)"
  tmux new-session -d -s "smoke-$role" -c "$PWD" "bash $dest/launch.sh $w $i smoke >$dest/smoke-run.log 2>&1"
  i=$((i+1))
done
```

在对应目标实例核实 smoke.ok 后，原任务仍运行时使用 switch。该模式核对旧任务及其断点后停止旧进程。空闲实例使用 idle。

```bash
role=$(hostname | cut -d- -f1)
dest=$box/$role
tmux new-session -d -s "boxed-$role" -c "$PWD" "bash $dest/launch.sh $w 0 switch >$dest/queue.log 2>&1"
```

## 12 月 17 日下午续查

由运行中的 kvcache5 读取共享盘 outputs/grpo/ppu-deepmath-boxed-1216。核对各角色 batch-*/command.sh、code/src/grpo/grpo.py、run.log 及 guard.log。五组均为 12 月 16 日快照，沿用 boxed 数据、全通道固定均值与中心化 amax、初始 1e-6 线性衰减、每步 64 题、G8、1024 token 上限，计划 1569 步。B 为 Direct，D 为 rank 64 W-SVD。未使用 12 月 17 日的新版反向和双 EOS 入口，亦未使用 sa 前向。未重新连接可能关机的实例。按日志连续增长判断运行状态。

共同窗口按每步一行含 grad_norm 的 loss 字典计数，行数与进度条步数核对。梯度取中位数，reward、entropy 和 completions/clipped_ratio 取算术平均。三列窗口依次为 81–100、281–300、521–540，15:08:03 上海时间读取。

| 实例 | grad_norm | reward | entropy | 521–540 截断率 |
|---|---|---|---|---:|
| post1 | 0.293 → 0.243 → 0.275 | 25.88% → 27.83% → 33.40% | 0.693 → 0.607 → 0.579 | 9.05% |
| test | 0.497 → 0.632 → 2.431 | 28.17% → 31.34% → 33.82% | 0.501 → 0.328 → 0.175 | 3.17% |
| post3 | 0.496 → 0.731 → 3.438 | 27.94% → 30.52% → 32.69% | 0.445 → 0.313 → 0.194 | 14.19% |
| kvcache4 | 0.261 → 0.262 → 0.266 | 25.39% → 28.02% → 33.20% | 0.628 → 0.600 → 0.594 | 27.17% |
| post2 | 2.941 → 8.625 → 48.455 | 40.05% → 38.51% → 34.41% | 0.078 → 0.076 → 0.093 | 8.58% |

0.6B 的 D 在两种模板下均表现出更高的梯度和更低的熵。不同窗口的题目也在变化，训练 reward 不能代替固定题单评测。1.7B 的梯度增长明显，三个所测窗口的 reward 递减，未据此停训。

15:06:46 至 15:09:25 两次采样，各组均推进至少一步。下表断点以 guard.log confirmed 为准。指标取第二次采样各自末 20 步，梯度为中位数，其他为平均值。五份训练日志未检出 Traceback 或显式 nan、inf 指标。15:09:02 kvcache5 的 ppu-smi 无运行进程。

| 实例 | 模型、组别与模板 | 步数变化 | 已确认断点 | 梯度 | reward | 截断率 | 熵 |
|---|---|---|---:|---:|---:|---:|---:|
| post1 | 0.6B B 非思考 | 600 → 601 | 600 | 0.279 | 30.96% | 6.36% | 0.592 |
| kvcache4 | 0.6B B 默认 | 598 → 599 | 590 | 0.261 | 31.88% | 28.33% | 0.593 |
| test | 0.6B D 非思考 | 592 → 593 | 590 | 2.501 | 33.18% | 5.44% | 0.165 |
| post3 | 0.6B D 默认 | 584 → 585 | 580 | 4.362 | 31.79% | 14.57% | 0.192 |
| post2 | 1.7B D 非思考 | 540 → 541 | 540 | 47.941 | 34.12% | 8.49% | 0.094 |

### post2 交接

12 月 17 日 15:49 上海时间，按用户指令停止旧 1.7B D 非思考组，最后完成 555 步。550 步已独立保留在 post2/retained-550/checkpoint-550，详见[保留文件与新组验证](q06_aligned_1217.md#post2-接替-17b)。其余四组保持不变。post2 此后的 0.6B 对齐训练是新目录下的独立实验。
