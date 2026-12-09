# Native NVFP4 Direct G8 的答卷退化检测与同题补采

2026-12-08 · 已完成正式采样和回放，人工盲审待完成

这项实验问两个问题。**实验一**看检测器能否在同题的 8 条回答中挑出生成退化的回答。**实验二**看用同一个 FP4 模型重新做这道题后，按检测结果替换旧回答能带来多少改善。**检测的是回答，重做的是题，替换的是原来 8 条回答中的位置。** [正式结果与 CSV 字典](results/fp4_native_response_repair.md)

## 数据、模型与评测口径

| 项目 | 实际设置 |
| --- | --- |
| 数据 | DeepMath 的 `outputs/assets/deepmath-grpo/train-00003-of-00010.parquet`，共选 256 道题。`prompt` 是给模型的对话，`solution` 是供判分器使用的参考解答。`prompt_id` 是该 Parquet 分片内从 0 开始的行号。 |
| 选题 | 排除前一次旁路排序实验使用的题 ID、原 benchmark 用 seed 123 抽出的 256 个行号，以及 shard 0 校准题中出现的同文题。比对时只取用户消息、合并空白，并去除重复或空题。再用 seed 20261209 从剩余题中抽 256 道。 |
| 划分 | seed 310 先抽出 128 道开发题。用于探索和抽查的前 24 道题整批并入开发区，其中 13 道已在原开发区，最终为 **139 道开发题、117 道独立复核题**。同一题的两款模型、三个种子与所有答卷都使用同一划分。 |
| 模型 | **Qwen2.5-0.5B-Instruct**（`qwen2.5-0p5`）和 **Qwen2.5-Math-1.5B**（`qwen2.5-math-1p5`）。使用各自原始权重和对话模板，两轮都走 Native NVFP4 Direct，权重冻结。 |
| 解码 | 每批最多 8 道题，启用 CUDA Graph。采样温度 1.0，`top_p=1.0`，`top_k=0`，每条最多生成 1024 token。首轮每题 8 条，种子为 42、43、44。补采每题 4 条，对应种子为 1042、1043、1044。 |
| 样本单位 | 一个题组是「一道题 × 一款模型 × 一个首轮种子」的 8 条首轮回答。正式实验有 **1,536 个题组**，包括 12,288 条首采和 6,144 条补采回答。独立复核区有 **702 个题组记录**，来自 117 道不同题。 |

题单、拆分和解码参数已随 Git 保存。这里的「独立」指这些题未用于本次规则开发。0.5B 权重由 `outputs/assets/Qwen2.5-0.5B-Instruct` 读取。Math-1.5B 从 `MODEL_ROOT` 下的 `Qwen2.5-Math-1.5B` 读取，正式运行使用默认共享模型目录。 [正式实验清单](results/fp4_native_response_repair_manifest.json) · [实际选题与采样脚本](../scripts/grpo/run_native_response_repair.sh)

**数学判分与退化判定各有一个输出。** 数学判分由 `custom_accuracy_reward` 完成。它从模型回答中抽取答案，与 DeepMath 的参考解比较，得分为 0 或 1。抽取格式也会影响得分，比如判分器可能没有认出未使用指定格式的正确数值。下文的「全错」指首轮 0 条判对，「半错」指首轮 1–7 条判对，「全对」指首轮 8 条判对。分组始终按首轮判分确定。退化检测看文本和结束状态，所以一条正常展开但算错的回答可以通过质量筛查，答案判对的回答也可能因生成过程退化被标记。 [判分入口](../src/grpo/grpo.py#L274) · [生成入口](../tools/eval_native_fixed_grpo.py)

## 实验一：检测器怎么定规则，怎么查它挑得准不准

### 规则的来源

上一轮 G4 审计考察过重复、截断等候选信号，单独用这些信号预测补采正答的证据较弱。本轮把它们用于**定位哪条答卷出现了明显的生成问题**。首版先写好启发式规则，再查看 G8 短跑里的典型答卷。看到 0.5B 有前半段解题、后半段混入多个文字系统或大段大写词的回答后，补了两类尾部规则。重复次数、多文字系统阈值和同题参照条件均为手工设置，没有用标注数据做阈值优化。 [G4 审计](fp4_bypass_ranking_step0.md#退化标签能否指导同题补采) · [G8 短跑与实例](results/fp4_native_response_repair_pilot.md)

- **8 道烟测题是首批 24 题的子集。** 两款模型 seed 41 各生成 64 条首轮回答，0.5B 另用 seed 1041 生成 32 条补采回答。两款烟测加这轮补采共 160 条。用于观察尾部退化的 0.5B 短跑池有 96 条，其中留有 4 个题组、48 条回答的 AI 片段初审记录。片段初审和规则开发期间读到的个别示例有重叠，不能据此给出完整的逐条阅卷数。
- **前 24 道开发题做了双模型回放。** 每个模型用 seed 42 首采 192 条、seed 1042 补采 96 条，合计 576 条。该批用来跑回放、抽查典型原文和检查补采排序，整批计入开发区。139 道是最终开发区的去重题数。规则开发没有对这 139 道题的全部回答逐条人工标注。

### 实际判定规则

单份规则 `single` 逐条检查去掉首尾空白后的文本。命中下表任意一项就标记，所有命中原因一并保存。重复检查用轻量文本分词，和模型生成成本所用的 tokenizer token 是两个单位。 [检测代码](../src/grpo/rollout_repair_rules.py#L49) · [轻量分词](../src/grpo/rollout_quality.py#L66)

| 原因代码 | 触发条件 |
| --- | --- |
| `empty` | 去掉首尾空白后，内容为空。 |
| `token_loop` | 同一个轻量词元连续出现至少 12 次。 |
| `tail_loop` | 在最后 160 个轻量词元中，最后一段长度为 2–32 个词元的片段连续重复至少 4 次，且重复一直延伸到回答末尾。 |
| `repeated_line` | 去掉空行和行首尾空白后，同一条至少 16 字符的行连续出现至少 4 次。 |
| `garbled` | 出现至少 3 个 Unicode 替换字符 `�` 或其他不可打印、且属于非空白的字符。 |
| `mixed_script_tail` | 文本至少 400 字符。取开头 350 字符的主要文字系统，在后半段每隔 180 字符检查一个至多 380 字符的窗口。若某窗口中至少有两个其他文字系统各出现至少 5 个字母，且这些字母合计至少 18 个，就标记。中文和日文相关字符合并计数，希腊字母等数学字符不参与计数。 |
| `shouty_capped_tail` | 回答因达到长度上限结束，且末尾 450 字符内至少有 8 个由不少于 5 个 ASCII 大写字母组成的词。 |
| `unfinished_at_limit` | 达到长度上限、没有答案标记，并有未完成的结尾。比如公式开了括号还没合上，结尾是运算符、`because` 等连接语，或 LaTeX 展示公式开闭标记数不平衡。 |

同题参照版 `context` 保留所有单份命中，再加一条规则。如果一条回答达到长度上限、没有答案标记，且同题至少有 **2 条其他回答带答案标记并且未到上限**，就加标 `capped_without_answer_while_peers_finish`。该规则补充标记单份规则没挑中的回答。所谓「带答案标记」由正则识别，例如含有内容的 `\boxed{…}`、`Final answer:`、`the answer is`、「答案是」或「答案为」。它提示文本里有类似最终答案的位置，数学正确性仍由正式判分器判断。长度达到上限本身、短答、普通中英混用和同题多人答成同一个错答都没有被直接设为退化条件。语义跑偏或未触发这些形式特征的乱码可能漏检。 [同题参照规则](../src/grpo/rollout_repair_rules.py#L70)

### 核验做到哪里

在独立题上按模型、首轮正误类型及是否被同题规则标记分层，导出 **48 组**盲审样本。每组的 8 条首轮回答与 4 条补采回答混排，共 **576 条**。盲审表显示题目和回答原文，遮住数学得分、算法判断及首轮或补采身份。标注用 `normal`（正常）、`degraded`（明显退化）、`uncertain`（拿不准），另可记录原因。评分脚本用初始回答计算命中、误报和漏报，并检查回放中「退化换成正常」和「正常被换成退化」的情况。

**目前已完成自动标记、盲审抽样和小样本 AI 片段初查，正式人工盲审尚未完成。** 正式论文表格中的规则计数不能当成人工检测准确率。DeepMath 主面板没有出现首轮 8 条均判对的组，故 48 组盲审只有全错和半错类型。全对类型另用简单算术面板检查，实际观察到 4 个正式全对组，32 条正常短答均未触发标记。真实全对组里坏答卷被修复的有效性仍缺证据。 [盲审抽样与评分](../tools/analyze_native_response_repair.py#L133) · [全对组专项检查](results/fp4_native_response_repair_pilot.md#全对组专项检查)

## 实验二：怎样补采，怎样清理和替换

### 从一条坏答卷到一个补采题组

1. **首轮标记。** 检查某题的 8 条回答，记下需要考虑替换的位置，编号为 0–7。先排单份规则已标记的位置，再排仅由同题规则标记的位置。每类内部按原回答编号排序。选题只依赖首轮的检测结果，已有几条正答不影响是否触发。至少圈中一条就把原题放入按需补采题单。
2. **同题重做。** 对入选的题，向同一款、同权重的 FP4 模型重新提交原始题目，用独立随机种子一次生成 4 条新回答。这 4 条是整个题组共享的候选池。圈中 1 条或 3 条，起始补采量均为 4 条。模型只收到原题和原模板，没有收到旧答卷、错误原因或参考解答。
3. **筛掉坏候选。** 新生成的每条回答照常做数学判分，再用单份规则筛查。被单份规则圈中的候选跳过。单份规则通过的正答和错答均可成为替换候选。主结果使用 `context_reward`，把这 4 条里的正答排在错答前，同分时按原生成顺序。另一版按生成顺序直接尝试，保留作对照。
4. **填回旧位置。** 按候选顺序遍历，每条新回答只用一次。它填进第一个仍待换且符合保护条件的位置。若当前组只剩一条**通过单份规则的正答**，该条只允许换成正答。被单份规则标记的正答可以被一个通过筛查的错答换掉，因此仍可能出现正答数下降。没有合格替代的位置保留旧回答，最后仍是 8 条。首轮和补采的原始文件都保留，被替换位置只记录在回放里。 [替换代码](../src/grpo/rollout_repair_rules.py#L87) · [实际按需选题入口](../tools/plan_native_response_repair.py)

例如 0.5B 在开发题 3267 首轮有 2 条正答，工具圈出编号 6、7。模型对同一道题另做 4 条后，先用判对且通过筛查的补采第 3 条换首轮第 6 条，再用判错但通过筛查的补采第 0 条换首轮第 7 条。回放记录为 `[[6, 3], [7, 0]]`，每对编号依次指原位置和补采编号。最后仍是 8 条，其中正答变成 3 条。 [真实案例记录](results/fp4_native_response_repair_pilot.md#首批开发样本)

### 正式回放与实际触发

| 数据 | 实际怎么做 | 用途 |
| --- | --- | --- |
| 256 道主样本 | **先为每个题组生成 4 条**，包括检测器没有标记的组。把首轮和补采文件按模型、对应种子和题 ID 对齐，再离线模拟原样保留、单份挑选、同题挑选以及各自的随机对照。随机对照在相同题组中挑相同数量的旧位置，共用候选池、候选顺序和正答保护。 | 用同一批新回答衡量「挑哪些旧位置来换」产生的差异。受正答保护影响，实际替换条数可以不同。 |
| 8 道新题 | 首轮 seed 45，每模型按检测结果选中 7 道，仅对入选题用 seed 1045 补 4 条。 | 检查检测器能否实际生成重做题单并执行补采。 |
| 8 道开发题 | 选第一轮仍有位置未换完的题，用 seed 2042 再补 4 条，与原有 4 条合并成 8 条候选。 | 查看给难修题多几次机会后能多救回多少。 |

正式比较按首轮题组类型分别报告。全错组关注是否第一次拿到正答，半错组关注正答净增以及有多少组反而损失正答，质量改善另用规则计数与盲审结果衡量。两种策略共享补采池是为了控制本次比较中的采样差异，额外补采实验同时报告额外生成成本。 [结果和术语](results/fp4_native_response_repair.md) · [按需与追加补采结果](results/fp4_native_response_repair_pilot.md)

## 当前运行

正式运行目录为 `outputs/grpo/native-direct-g8-response-repair.C6hNV7/`。原启动命令是 `bash scripts/grpo/run_native_response_repair.sh outputs/grpo/native-direct-g8-response-repair.C6hNV7 2 3 4 7`，并已保存到 `initial-command.txt`。正式的 12 个面板均通过题单顺序、回答数及 token 总量核验，`final-analysis.exit` 为 0。个别面板曾因 Unicode 分隔符使旧版校验失败，重新逐行核验后保留原生成文件，恢复记录见 `original-validation.exit` 及 `recovery-gpu-*.commands`。Math-1.5B 的种子 44 首轮与 1044 补采由 GPU 5 单独跑完后链接回主目录。 [启动脚本](../scripts/grpo/run_native_response_repair.sh) · [校验工具](../tools/verify_native_response_panel.py)

从仓库根目录使用现有原始文件重算结果，可写入一个新的分析子目录。原始回答、候选和批次计时在 `initial/`、`retry/` 下各面板的 `step-0.jsonl` 与 `step-0.batches.jsonl`。分析器会读取原始拆分和 `inspected-prompts.json` 的并集，得到最终开发区。

```bash
run=outputs/grpo/native-direct-g8-response-repair.C6hNV7
PYTHONPATH="$PWD/src/grpo${PYTHONPATH:+:$PYTHONPATH}" .conda-fp4/bin/python \
  tools/analyze_native_response_repair.py "$run" "$run/analysis-rerun"
```

另起采样时使用新运行目录和空闲 GPU，并参考 Git 中的正式清单，保留其中 `inspected_prompt_ids` 为新运行目录的 `inspected-prompts.json`。该文件决定重算时是否沿用 **139 / 117** 的最终划分。阶段结果、正答变化与成本见 [正式结果](results/fp4_native_response_repair.md)。

## 后续实验：逐 token 概率与在线 GRPO

2026-12-08 晚启动。离线复跑和在线训练均复用前面的文本检测规则。

### 逐 token 概率和规则标记的关系

- 复跑原 256 道题，沿用开发区 139 题和独立复核区 117 题、两款原模型、首轮三个种子和三组补采种子。采样仍是首轮 G8、补采 G4，两轮合计 18,432 条。运行目录为 `outputs/grpo/native-direct-g8-probability.yQoiJ7/`。
- 对每条回答保存模型选中 token 的 `sampled_token_logprobs`，以及采样前整个词表分布的 `token_entropy_nats`。前者回答「模型给它实际选中的这个 token 多大概率」，后者回答「这个位置的候选分布有多分散」。直接从生成使用的分数计算，数组和生成 token 位置逐一对齐，连同 EOS 保存。规律分析将最后的 EOS 排除在统计之外，只有 EOS 的极短回答保留原位置以便统计。
- 重新按生成文本打标，同时对照上一轮保存的 token 序列，报告有多少条完全复现。首轮用同题规则，补采用单份规则。把生成长度达到上限的回答单独比较，避免把「被截断」和「被规则挑中」的关系全部解释成模型不确定性。
- 分析脚本可比较全段均值、末尾 64 token 均值及单 token 意外程度的 95% 分位数，并按同题、同模型、同种子比较同时有标记与无标记的回答。区间按题重采样。特征方向用开发题确定，独立题报告 AUC。运行时会生成逐回答特征、对照统计、复现计数、位置曲线 CSV 及三张 PNG。AUC 衡量对当前规则的区分力，独立人工退化标签另测。今晚的队列以采集和校验为完成条件，统计与绘图另行执行。 [概率记录](../src/grpo/rollout_token_stats.py) · [统计与绘图](../tools/analyze_native_rollout_probabilities.py)
- 启动脚本为 `scripts/grpo/run_native_rollout_probabilities.sh`，实际调用写入 `probability-command.txt`。tmux 会话 `fp4-probability-yQoiJ7` 等在线基线队列释放 GPU 0、1、2、3。三组历史训练结果核验通过后，停止了重复基线，释放四卡给本次采集。留有 GPU 烟测，开关记录的 64 条回答逐 token 相同，采样统计数组通过核验。 [启动脚本](../scripts/grpo/run_native_rollout_probabilities.sh)

### 在线 GRPO 的纯规则式替换

- 模型为 Qwen2.5-0.5B-Instruct、Qwen2.5-Math-1.5B 和 Qwen3-1.7B-Base。两种策略使用 DeepMath 训练数据 `outputs/grpo/native-fixed-mean16-2026-12-06/initial/train`、seed 42、每优化步 256 条有效训练槽位、每题 8 条、每条最多 1024 token、学习率 1e-6、Native Direct 前后向、CUDA Graph 和 ZeRO-2。三组历史 Direct 与本轮修复版均从原始权重训练 20 步，每 5 步保存。
- 本轮修复版用 GPU 4–7。每组圈中多少个位置，就按原题补多少条候选，最多 8 条，没有待换位时直接跳过补采。只补一轮。随后复用单份质量筛查、正答优先和最后一条正常正答保护。没填上的位置保留原答，交给 GRPO 的每组始终为 8 条。替换发生在 TRL 正式判分和优势计算之前。每 rank 分别保存组内修复前后判分、替换数和额外 token。
- 基线直接复用 `outputs/grpo/native-fp4-bypass-dynamic-2026-12-07.ozP7Tb/direct-g8/`。已核对三模型的 `checkpoint-20`、训练配置、完整 20 步日志和每模型 1,024 条 G4 持出回答。历史训练与本轮修复训练使用同类硬件、不同的 GPU 编号。`baseline/historical-source.json` 逐个记录来源。今晚的重复启动及部分结果保留在 `baseline/redundant-live-baseline.*/`，不进入正式对照。
- 两路的训练槽位和优化步数相同。修复路的额外生成 token 与用时另外记录。训练结束后统一将各 checkpoint-20 送进**不启用补采**的 DeepMath 持出评测，256 题、G4、seed 42。用相同的评测方式看学习后的模型表现。
- 在 GPU 4–7 的一优化步烟测中，32 个题组共标记 79 个旧位置，实际换入 59 条新回答，3 个全错组补出第一条正答。这是管线验收数据。正式修复与基线队列的对照会由 `tools/summarize_native_repair_grpo.py` 在结束后汇总，输出 `online-repair-summary.csv`。

运行根目录为 `outputs/grpo/native-direct-g8-online-repair.X9DWOq/`。修复训练和结果汇总的 tmux 会话分别为 `fp4-repair-X9DWOq-repair` 和 `fp4-repair-X9DWOq-summary`。实际启动命令及状态见 `repair/command.txt`、`repair/queue-state.log` 和各模型的 `train.log`。 [在线启动脚本](../scripts/grpo/run_native_repair_grpo.sh) · [训练接入](../src/grpo/rollout_repair_trainer.py) · [结果汇总](../tools/summarize_native_repair_grpo.py)

## 原有交接记录：全错组补采

<details>
<summary>展开初始设想和旧命令。以下为历史记录，实际实验以正文为准。</summary>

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

</details>
