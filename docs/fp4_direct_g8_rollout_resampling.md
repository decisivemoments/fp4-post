# Native NVFP4 Direct G8 的退化标签与同题补采

## 当前方案：检查坏答卷，再让 FP4 重做

2026-12-08 · 实验设计

同一道题让 Native NVFP4 Direct 做 8 次。检测器逐份检查答卷，圈出明显重复、写到一半就断掉、空白或乱码的回答。再让同一个 FP4 模型重做，看能否换回一份正常答卷。**全错、半错、全对的题组都检查，也都参与补采实验。** 数学判分和答卷退化标注分别保存。一份认真作答但算错的回答可以是正常答卷。一份答案判对但过程反复循环的答卷也可能退化。

### 实验一：检测器挑得准不准

用 Qwen2.5-Math-1.5B 和 Qwen2.5-0.5B-Instruct。沿用下方的 256 道新 DeepMath 题、种子 42、43、44、每题 8 条，以及正式数学判分、生成上限 1024 和 CUDA Graph。先烟测每个模型 8 道题，再生成全量。固定按题 ID 划分 128 道开发题和 128 道复核题，同一道题的所有模型、种子和回答都放在同一侧。先在 Math-1.5B 的开发题定规则，再用两个模型的复核题验证。

1. **人工做一份检查表。** 开发题先抽样定规则，独立复核首轮拟另抽 48 个题组。从三个题组类型分别抽题，覆盖至少一版工具挑中的题组和两版都没挑中的题组，每组看完 8 份。给答卷标「正常」「明显退化」或「拿不准」，并记录原因和原文片段。标注时隐藏工具判断和自动判分，保留题目与原文。同一份答卷可有多种问题。遇到短而完整的解答、正常中英混用、合理重复公式，按实际内容判断。若某类题组太少，先检查已有全部样本，再从新题中补足。优先复核有争议的标注。
2. **比较两版工具。** 第一版只看单份答卷，用连续重复、长段落循环、异常字符、空输出、达到长度上限等信号告警。第二版增加同题参照，例如另外几份答卷有无完整结尾、当前这份是否独有异常尾巴、是否多份同时循环。达到上限只是一条线索，允许完整答案刚好到上限，也允许正常解法被截断。多份收敛到同一错答单独记录，供补采实验分析。
3. **报告挑中多少、看漏多少。** 按三类题组和模型分别给出抽查数、误报数和漏报数，列出典型误报。抽样时记录各层的总数和抽查数。汇总总体误报和漏报时按抽样权重计算，分层结果同时展示原始计数。拿不准的答卷单列。复核前锁定规则和阈值。

### 实验二：同题 FP4 重做，能不能换回一份正常答卷

用同权重、同精度和同解码设置，给**每个首轮题组**预先生成 4 条新回答。补采用独立种子 1042、1043、1044，分别对应首轮 42、43、44。先记录原组和补采池，再从同一池回放不同处理方式。工具挑原答卷时只看首轮 8 条。补采池不够的情况记为未完成修复，可以再追加一轮，追加结果单列。先看实际救回多少，额外条数、token 和耗时一起记。

| 做法 | 怎么比较 |
| --- | --- |
| 原样保留 | 记录组内正常正答、正常错答和坏答卷数，作为修复前基线。 |
| 随机挑答卷替换 | 在工具命中的同一题组里，随机挑相同数量的原答卷，使用同一批补采回答。看收益来自工具挑得准，还是单纯多做了几遍。 |
| 工具挑答卷替换 | 用单份规则与加入同题参照的规则分别挑。保持 8 个比较槽位，按生成顺序尝试放入通过同一质量检查的新答卷。缺少合格替代时保留原答卷。已有的唯一正常正答只有在新答卷也判对时才允许替换。原始文本和所有补采回答全量保存。 |

随机和工具策略使用相同的入选规则和正答保护。工具没挑中任何答卷的题组也有补采池，可看直接再采能获得什么。额外检查一批修复前后样本，隐藏采用的策略，由人工确认坏答卷是否真被换成正常答卷。这样可以避免让检测器单独给自己的修复结果打分。

| 首轮题组 | 要看什么 |
| --- | --- |
| 全错 | 换回了多少正常答卷，多少题补出了第一条正答。 |
| 半错 | 换掉了多少坏答卷，是否保住已有正答，是否多出正常正答或正常错答。 |
| 全对 | 自动判对的回答里有没有经人工确认的退化，补采能否换回正常正答。分别报告出现质量改善和损失正答的情况。 |

主要结果是每类题组中**至少换回一份正常答卷的题组数及比例**，同时报告净减少的坏答卷数、复核后的误替换、正确性变化和补采成本。先报告各类题组的分母，再给整体结果。同一道题跨种子或模型重复出现时，以题 ID 为单位计算区间。离线回放后，用一批新题按检测结果实际触发补采，核对单独重做时的修复效果和端到端耗时。

### 实施和产物

- 复用 [现有评测脚本](../tools/eval_native_fixed_grpo.py)，先让它可选保存回答 token ID，以及根据实际 EOS 和上限判定的结束原因。旧分析脚本的 G4 聚合改成按组大小计算。首轮和补采分开写，保留题 ID、模型、种子、生成序号、判分、文本与长度。
- 新运行放在 `outputs/grpo/native-direct-g8-response-repair/<run>/`。保存题单、拆分、规则配置、首轮与补采 JSONL、人工标注、修复前后记录、实际启动命令和批次日志。启动脚本在实施时从下方的原有 G8 方案抽取，按实际批次记录累计耗时与可估算的剩余时间。精简结果放在 `docs/results/`。
- 答辩用两张汇总表和一组实例。第一张表是三类题组里挑中和漏掉了什么，第二张是各类题组实际救回多少。实例保留成功修复、误报和没救回的例子。在线 GRPO 可以沿用通过复核的策略另测训练收益。

### 当前运行

- [采样启动脚本](../scripts/grpo/run_native_response_repair.sh) 从仓库根目录执行 `bash scripts/grpo/run_native_response_repair.sh outputs/grpo/native-direct-g8-response-repair.C6hNV7 2 3 4 7`。这个运行沿用 256 题、两模型、三个种子。首轮、补采和烟测分别放在该目录的 `initial/`、`retry/`、`smoke/`。每次调用实际命令也可查 `command.txt` 和进程日志。`run.exit` 记录单面板状态，`sampling.exit` 记录整轮状态。
- [回放与盲审评分脚本](../tools/analyze_native_response_repair.py) 产出 `summary.csv`、`heldout-paired.csv`、`group-replay.jsonl` 和盲审文件。`proxy_repair` 是脚本规则判出的替换，正式核验以独立标注的 `verified_repaired_groups` 为准。盲审表隐藏奖励、检测结果和回答来源，标签可填 `normal`、`degraded`、`uncertain`。保存为单独的 JSONL 后，通过 `--audit-labels` 计算人工确认的命中、误报、漏报和修复数。
- 两款模型已各通过 8 道题的真实烟测。0.5B 另在相同 8 道题上用独立种子 1041 补采 4 条。`pilot/analysis-v1/` 保存锁定后的回放和答卷片段 AI 初审。小样本中，AI 初审在 4 个复核全错组中确认加入同题参照的方案修复 2 组，其随机替换对照修复 1 组。该批没有补出第一条正式正答。样本少，初审基于答卷片段，需以独立完整原文复核为准。
- `first-24/` 复用正式作业已经写出的种子 42 前 24 题，分别生成两个模型的独立补采，便于先查真实结果。`easy-panel/` 为额外八道简单算术题，每个模型种子 42 首采、1042 补采，和 DeepMath 分开。每个补采面板的 `command.txt` 都保存实际评测命令。
- 首批 24 题用于完善规则与补采策略，整批通过 `inspected-prompts.json` 计入开发区。原题单和初始拆分文件保留，合并后开发区为 139 题，独立复核区为 117 题。加入替换方式 `context_reward`，先给四条补采答卷判分，再优先取通过质量检查的正答。对照使用同一批补采并采用相同的正答优先，四条的生成成本全部计入。原先按生成顺序替换的结果也保留。
- Math-1.5B 的首轮种子 44 另外派到 GPU 5 提前采样。用 `bash scripts/grpo/run_native_response_repair.sh outputs/grpo/native-direct-g8-response-repair.C6hNV7/parallel-gpu5 --panel initial 0 44 5` 启动。题单和主运行一致，校验通过后链接到主目录，主队列跳过已完成的组。
- 长面板中出现了答卷正文内的 Unicode 行分隔符，旧的 `splitlines()` 核验会把合法的一条 JSON 拆开。已改用 [逐行面板核验](../tools/verify_native_response_panel.py)，重新核对完整题单、token 和批次总数。恢复时保留 `original-validation.exit` 和 `recovery-gpu-*.commands`。正式分析以全部 12 个面板核验成功及 `final-analysis.exit` 为准。
- 12 个正式面板均已完成，见 [完整结果](results/fp4_native_response_repair.md) 和 [短跑结果](results/fp4_native_response_repair_pilot.md)。

## 原有交接记录：全错组补采

2026-12-08 · 初始方案，保留原启动命令和历史比较口径

目标是检验一个可作为硕士论文第二个小创新点的命题：**Native NVFP4 Direct 每题采 8 条且全部判错后，生成中的退化信号能否指导同题补采，在同样的生成预算下恢复更多有效奖励组？** 首轮冻结初始权重，只跑 `direct`，使用正式数学判分和 CUDA Graph。有效组指同一题有答对与答错的回答。

### 已有证据和样本

上一轮 G4 重放筛了 12 类信号，覆盖 5 个模型、19 个完整配置、5,813 个全错题组记录。截断标签在独立复核时变号。尾部短语循环的复核差值为 +1.87 个百分点，95% 区间 [−1.88, +6.35]，112 个标记组中补采成功 6 个。常见的单词元循环接近零。G8 这一轮把循环、截断等视为候选，允许出现值得优先补采或应少花预算的标签。 [G4 审计与全量结果](fp4_bypass_ranking_step0.md#退化标签能否指导同题补采)

现有六模型 Native Direct 训练设置为 G8，但 TIM 逐题最多记录 2 条，`direct-g8/heldout` 的完整文本是 G4。旧校准有每模型 48 题 × 8 条的 BF16 轨迹，适合检查样本格式。Direct G8 审计需要新生成并保存完整题组。 [Direct G8 训练](fp4_peak_bypass_dynamic_mean_runs.md#同口径-g8-direct) · [BF16 校准轨迹说明](fp4_advantage_bypass_step0.md#脚本与产物)

### 生成与验证

先用 Qwen2.5-Math-1.5B 和 Qwen2.5-0.5B-Instruct。Math-1.5B 用作主筛选模型，0.5B 用作跨模型验证。先验证一小批完整样本，再扩到 256 道新的 DeepMath shard 3 题，所有模型与种子共用题单。每题 8 条，每批 8 题，生成上限 1024，采样种子为 42、43、44。沿用各模型模板和现有评测入口实际生效的生成参数，保留运行日志。

从仓库根目录运行下列命令。先用 `nvidia-smi` 选择空闲 GPU，把示例中的 `CUDA_VISIBLE_DEVICES=6` 换成实际设备。优先将这段命令保存为启动脚本，并记录实际运行命令。

```bash
set -euo pipefail
cd /home/zhangjunyi/pro/fp4-post
export PATH="$PWD/.conda-fp4/bin:$PATH"
export CUDNN_HOME=/usr/local/lib/python3.12/dist-packages/nvidia/cudnn
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src:$PWD/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages:${PYTHONPATH:-}"
export METIS_NATIVE_FP4_QUANTIZER=te HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4

run_root=$(mktemp -d outputs/grpo/native-direct-g8-resampling.XXXXXX)
shard=outputs/assets/deepmath-grpo/train-00003-of-00010.parquet
export TRITON_CACHE_DIR="$PWD/$run_root/triton"
printf 'run_root=%s\n' "$run_root"

python - "$run_root" "$shard" <<'PY'
import json
import random
import sys
from pathlib import Path
import pyarrow.parquet as pq

out, shard = map(Path, sys.argv[1:])
old = Path("outputs/grpo/native-bypass-ranking-2026-12-08.OSmoZS/prompts.json")
cal = Path("outputs/grpo/native-advantage-bypass-2026-12-07.NXGVVk/calibration")
heldout = pq.read_table(shard, columns=["prompt"])["prompt"].to_pylist()
calibration = pq.read_table(shard.with_name("train-00000-of-00010.parquet"),
                            columns=["prompt"])["prompt"].to_pylist()

def question(prompt):
    return " ".join(" ".join(m["content"] for m in prompt if m["role"] == "user").split())

blocked = set(json.loads(old.read_text()))
blocked.update(random.Random(123).sample(range(len(heldout)), 256))
blocked.update(random.Random(123).sample(range(len(heldout)), 32))
seen = {question(heldout[i]) for i in blocked}
for meta in sorted(cal.glob("qwen*/calibration.json")):
    seen.update(question(calibration[i]) for i in json.loads(meta.read_text())["calibration_prompt_ids"])
eligible = []
for i, prompt in enumerate(heldout):
    text = question(prompt)
    if text and text not in seen:
        eligible.append(i)
        seen.add(text)
ids = random.Random(20261209).sample(eligible, 256)
(out / "prompts.json").write_text(json.dumps(ids, indent=2) + "\n")
(out / "smoke-prompts.json").write_text(json.dumps(ids[:8]) + "\n")
PY

models=${MODEL_ROOT:-/cfs/users/zhangjunyi/fp4-post-models}
run_seed() {
    local tag=$1 model=$2 seed=$3 manifest=$4 count=$5 target=$6 status=0
    mkdir -p "${target%/*}"
    mkdir "$target"
    printf '%s model=%s seed=%s prompts=%s GPU=%s\n' \
        "$(TZ=Asia/Shanghai date -Iseconds)" "$tag" "$seed" "$count" "$CUDA_VISIBLE_DEVICES"
    python -u tools/eval_native_fixed_grpo.py --model "$model" --mode direct \
        --shard "$shard" --prompt-manifest "$manifest" --output "$target/step-0.jsonl" \
        --count "$count" --batch 8 --generations 8 --max-new-tokens 1024 \
        --seed "$seed" --cuda-graph --capture-timing 2>&1 | tee "$target/run.log" || status=$?
    printf '%s\n' "$status" > "$target/run.exit"
    return "$status"
}

export CUDA_VISIBLE_DEVICES=6
run_seed qwen2.5-math-1p5 "$models/Qwen2.5-Math-1.5B" 42 \
    "$run_root/smoke-prompts.json" 8 "$run_root/smoke/qwen2.5-math-1p5"
python - "$run_root" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
ids = json.loads((root / "smoke-prompts.json").read_text())
with (root / "smoke/qwen2.5-math-1p5/step-0.jsonl").open() as handle:
    keys = [(row["prompt_id"], row["generation"]) for row in map(json.loads, handle)]
assert keys == [(i, generation) for i in ids for generation in range(8)], keys
print("Smoke verified: 8 prompts, 8 completions per prompt")
PY
for seed in 42 43 44; do
    run_seed qwen2.5-math-1p5 "$models/Qwen2.5-Math-1.5B" "$seed" \
        "$run_root/prompts.json" 256 "$run_root/rollout/qwen2.5-math-1p5/seed-$seed/direct"
    run_seed qwen2.5-0p5 outputs/assets/Qwen2.5-0.5B-Instruct "$seed" \
        "$run_root/prompts.json" 256 "$run_root/rollout/qwen2.5-0p5/seed-$seed/direct"
done
```

烟测确认 8 题 × 8 条。正式运行逐组确认 `run.exit=0`、题目 ID 和顺序一致、每题恰有生成编号 0–7、回答 token 数与批次计时一致。每个种子保存 `step-0.jsonl`、`step-0.batches.jsonl`、日志和退出码。长任务沿用评测入口的批次进度，在启动脚本或监控中增加累计时间和剩余时间估算。精简汇总和论文图表放到 `docs/results/`。

### 标签筛选与预算对照

1. **只用首轮 8 条构造特征。** 在八条全错的题组内，按 42→43、43→44、44→42 配对，以另一个种子的第 0 条回答模拟一次补采。保持相同初始 checkpoint。固定按题拆分筛选与复核，所有模型和种子共用同一拆分。只在筛选区确定标签、阈值和要增配或减配的方向，再到独立题和第二个模型复核。区间以题目为单位重采样。
2. **同时考察多类信号。** 复用 G4 的连续重复、尾部短语循环、截断、过短、乱码、中英混用、emoji 和答案标记。G8 聚合先报告 8 条里命中的比例，并预先定义至少一条、严格多数（至少 5 条）和全部命中等阈值。可补充按题的失败构成，例如八条是否收敛到同一个可解析错答、是否存在多种候选答案。把可正常解析的短答案和有数学内容的多语言答案用作误报检查。旧加载器把题组长度写死为 4，运行 G8 统计前要把组大小设为参数，并核对多数阈值也一起调整。 [旧标签筛选器](../tools/screen_bypass_resampling_labels.py) · [旧样本加载器](../tools/analyze_bypass_resampling.py)
3. **用等预算的规则比较决策。** 对全错题组先比随机同题补采和按候选标签排序补采，各给选中的题一次机会。把模型、首次采样种子和补采顺序固定，排序决策只看首轮信息。横轴用实际计入的补采 token，报告相同预算下能救回多少题，另报每千额外 token 的恢复组数、补采正确率、截断率与耗时。如扩展到比较全部题组的调度，再加入按奖励筛选的补采对照。预生成数据可估计固定权重下的分配价值，端到端耗时用实际执行测量。

### 论文主张的验收

标签在独立题和第二个模型上有方向一致的等预算收益，才进入在线 GRPO 验证。将判断标准落到每千 token 恢复的有效组数和持出准确率。若完整文本标签的分配收益很弱，但循环经常在生成前缀出现，再单测提前停止，报告实际可省 token、误停正答以及启用停止后的端到端耗时。当前 JSONL 存储解码后的文本和总长度，精确复现触发 token 位置需要额外记录生成 token 或在线触发位置。

第一轮 Direct G8 检验在 FP4 场景内有没有效。若要把收益归因于量化，再对同权重、同题、相同解码设置和预算跑 BF16 参照，分别比较退化发生率与策略收益。已有工作提供了整组换题、同题按正误补采、在线剪枝和 FP4 异常序列屏蔽的参照。这一章的增量取决于退化信号相对这些简单决策是否有可复现的额外价值。 [DAPO](https://arxiv.org/html/2503.14476v2#S3.SS2) · [AR3PO](https://arxiv.org/html/2509.25808#S3) · [ARRoL](https://arxiv.org/html/2603.24840#S4.SS2) · [FourSight](https://arxiv.org/pdf/2611.04887#page=5)
