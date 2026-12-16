# 创智 PPU DeepMath 参考答案格式回放

12 月 16 日，上海时间，kvcache3。只读模型和轨迹，无优化器更新。post2、test、post1、post3、kvcache4 及半学习率分支的 script_arguments.json 均指向同一个 train-data 和 accuracy_reward。只改传入判分器的 solution，保留模型原始回答。训练数据未改写。

## 已存回答

- 1.7B 采用 [post2 D 非思考第 100 步的独立采样](ppu_q17_layer_probe_2026-12-16.md)，64 题、512 条。原始参考是裸答案。
- 0.6B 采用 [post2 上的 PPU QDQ 回放](qwen06_fixed_full_factorial_2026-12-15.md)，q06-pro-import-1215/paired/450-D-qdq.jsonl。Pro D 第 450 步、默认模板、128 题、1024 条。参考答案原为 boxed，去除外包装得到裸答案。这组与当前 test 配方、题单不同。两组都是已保存的模型生成，未保存逐条回答的线上更新不能直接追溯。
- 14:12:22–14:12:49 复算，score.log 原口径分别 0/512 和 0/1024 不同。按题 8 条中命中数在 1–7 计为有效。TRL 仅对非 Yes/No/True/False 的原文加美元符号，见 [TRL 转换](https://github.com/huggingface/trl/blob/main/examples/datasets/deepmath_103k.py)。Pro 对全部答案加美元符号并套 boxed。只借用包装方式，不切换题库或模板。

|回放|格式|获奖数|有效题|相对裸答案新增 / 丢失有效题|新增 / 丢失奖励|优势正负翻转条数|
|---|---|---:|---:|---:|---:|---:|
|1.7B|裸|109|13|—|—|—|
|1.7B|TRL|148|20|8 / 1|41 / 2|0|
|1.7B|Pro|184|24|12 / 1|77 / 2|0|
|0.6B 旧 D|裸|192|26|—|—|—|
|0.6B 旧 D|TRL|217|28|8 / 6|41 / 16|3|
|0.6B 旧 D|Pro|429|35|15 / 6|253 / 16|3|

14:21:25 check.log 查验。1.7B 的 12 道判断题共 96 条，三种格式命中 0、0、36，Pro 有 4 个有效组。旧 D 的 32 道判断题共 256 条，命中 0、0、212，Pro 有 7 个有效组。两组非判断题中 TRL 与 Pro 的获奖数和有效组数相同。裸判断题走最后一个词匹配时，末尾的 LaTeX 包装不会被去除。四个判断词的正确 boxed 回答仅 Pro 计分，反义回答均不计分。数字 3 和分数 1/2 的正反例三组均通过。少量正反例无法证明新增奖励全部正确。

## 梯度口径

以保存的每题 G8 回答为一组，保留到 EOS，右侧填充不计入损失。每组按样本标准差加 1e-4 标准化，组内全对或全错贡献零。分母为整组面板全部有效回答 token 数，包括零优势题。按 ratio=1、beta=0 的 DAPO 目标构造输出梯度，按题反向、组间 FP32 累加参数梯度，再对全参数向量计算裁剪前 L2 及余弦。对同题不同奖励向量固定随机种子，完全相同的奖励向量复用梯度。保留相对位置、固定均值、中心化峰值、W-SVD rank 64、W4A4G4 QDQ。分组形状、随机舍入及生成样本与训练不完全相同，不能等同训练日志或跨模型直接比较范数。

## 运行记录

从 kvcache3 共享仓库根目录，沿用 [q17_probe 的 tmux 环境和源码快照](ppu_q17_layer_probe_2026-12-16.md)。原始产物均在 outputs/grpo/ppu-32way-direct-and-grpo-2026-12-13。各目录 source.txt、inputs.sha256、audit.sha256 记录来源及校验。脚本见 [rescore](../scripts/grpo/fixed_svd/rescore)。在独立目录从原回放复制 code、scripts、inputs.sha256 和题单，以 git archive 覆盖 rescore 子目录。启动前校验输入，保留进度和退出码。

- reward-audit-1216 的 8fbacc4 用 run.sh "$w" "$z" score 产生 0.6.json、1.7.json。cbe3cb0 的梯度 CPU 测试使用 grad 1.7 0 64 9 5 和 grad 0.6 0 128 9 5。0.6B 进程段错误，reward-spawn-1216 在 6a23a58 以 spawn 重试仍在 CPU RoPE 前向段错误。该目录 run.sh "$w" "$y" check 为独立判分核验。
- [5e-7 分支](ppu_q17_half_lr_2026-12-16.md)沿用裸答案。14:15:41 原逐层诊断完成，14:15:49 自动恢复，14:21:37 verified-301.json 确认八卡各两组均 5e-7。按用户要求仅停止该分支，14:23:43 queue.log 退出码 1，最后更新 301。未产生修正判分后的续训数据。原 checkpoint-300 保留。
- 14:26:37，reward-audit-1216/norm-1.7-0-64.json 为 CPU 复核，197242 个回答 token。三档范数 1.87218、2.11004、2.22890，后两档与原梯度余弦分别 0.81604、0.78235。
- 14:28:15，reward-ppu-1216 取 320bb36，在 audit-ppu 中依次执行下列两个梯度回放。14:28:51，reward-match-1216 取 ab9ba50，在 audit-matched 等待前一会话结束，使用 test D 非思考第 100 步独立补采。严格匹配 1.7B 的题号和提示 token。每次仅启动诊断，不训练。v、u 分别对应上述两目录。

```bash
ap=scripts/grpo/fixed_svd/rescore
PPU_REPLAY=1 PYTHONFAULTHANDLER=1 bash "$v/$ap/run.sh" "$w" "$v" grad 0.6 0 128 8 4 >"$v/grad-0.6.log" 2>&1
PPU_REPLAY=1 PYTHONFAULTHANDLER=1 bash "$v/$ap/run.sh" "$w" "$v" grad 1.7 0 64 8 4 >"$v/grad-1.7.log" 2>&1
bash "$u/$ap/matched.sh" "$w" "$u" >"$u/queue.log" 2>&1
```

## 独立复核存量回答的判断词

14:29:10 从解码后回答抽取最后一个可匹配的 boxed 判断词，支持 text、mathrm 和 mathbf，忽略大小写。1.7B 与标准答案相符 36、相反 34、未识别 26，Pro 分别计分 36、0、0。0.6B 旧 D 相符 214、相反 33、未识别 9，Pro 分别计分 212、0、0。裸格式和 TRL 在这些题全部零分。该检查不覆盖任意 TeX 或自然语言答案。

```python
import re,json,sys
from pathlib import Path
from transformers import AutoTokenizer
w=Path(sys.argv[1])
for size,path in [(s,Path(sys.argv[2])) for s in ("0.6","1.7")]:
 tok=AutoTokenizer.from_pretrained(w/("Qwen3-"+size+"B"),local_files_only=True)
 rows=[r for g in json.loads((path/(size+".json")).read_text()) for r in g if r["gold"] in ["Yes","No","True","False"]]
 out=tok.batch_decode([r["tokens"] for r in rows],skip_special_tokens=True)
 count={}
 for r,s in zip(rows,out):
  m=re.findall(r"\\boxed\s*\{\s*(?:\\(?:text|mathrm|mathbf)\s*\{\s*)?(yes|no|true|false)\s*\}",s,re.I)
  k=("match" if m[-1].lower()==r["gold"].lower() else "opposite") if m else "unclear"
  count.setdefault(k,[0,0])
  count[k][int(r["scores"][2])]+=1
 print(size,count)
```

## 非判断题差异

两批存量非判断题的 TRL、Pro 判分逐条相同。抽查裸答案判 1、两种包装判 0 的实际回答末尾，1.7B 的 train-data 行 29662，参考 [0, 1]、输出 1。0.6B 旧 D 分片 3 的行 1472 参考 12π、输出 12，行 1371 参考 √2 − 1、输出 1。裸参考存在误奖风险。1.7B 另有三道从全错到全对，参考分别为 π、n−1、∞，改善均值但组内优势仍为零。两模型 training_arguments.json 均为 group、dapo、beta=0、mask_truncated_completions=false。

## 八卡冻结回放

[各组精简结果](results/ppu_reward_replay_2026-12-16.csv)包含按题有效率、按回答奖励、梯度范数和相对原始裸格式的梯度余弦。每个模型内比较，三列顺序均为裸、TRL、Pro。

- 14:30:06，reward-ppu-1216/norm-0.6-0-128.json，旧 D 共 772849 个回答 token。范数 0.26981、0.27823、0.32010，后两档与裸格式梯度余弦 0.66924、0.59168，二者互比 0.88844。
- 14:32:27，reward-ppu-1216/norm-1.7-0-64.json。范数 1.83143、2.08550、2.24826，余弦 0.81993、0.77393，二者互比 0.93992。PPU 与 CPU 的 QDQ 舍入和计算后端有差异，以 PPU 为主。三档都超过 post2 梯度裁剪阈值 1。全局标量裁剪保留方向，不能按原始范数比例推算 AdamW 参数位移。

## 当前 test 0.6B D 非思考同题补测

14:32:30 用第 100 步断点在 kvcache3 生成，14:34:39 完成重判。reward-match-1216/generate-0.log 至 generate-7.log 均有 PANEL_OK。对应 panel-?.json、0.6.json、queue.log。固定与 post2 1.7B 第 100 步完全相同的 64 道题和提示 token，使用各自模型生成的回答。原分数逐条复现，未复用模型间的回答。

|格式|获奖 / 512|有效 / 64|新增 / 丢失有效组|新增 / 丢失奖励|
|---|---:|---:|---:|---:|
|裸|85|21|—|—|
|TRL|82|20|2 / 3|13 / 16|
|Pro|90|24|6 / 3|21 / 16|

两种改法均未出现非零优势从正到负或从负到正，Pro 使 48 条从零变为非零、24 条从非零变为零。判断题 12 组中裸和 TRL 全零。Pro 命中 8 条，4 组有效。独立匹配判断词发现 9 条一致、16 条相反、71 条未识别，8 个奖励均在一致子集内。52 道其他题中 TRL 和 Pro 判分逐条一致。原始判分会漏奖也会误奖，均分接近不能推出训练梯度接近。

14:35:27 抽查当前 0.6B 的 16 条撤奖回答涉及的全部四道题。下表的“解析”由快照同环境 math_verify.parse 对原始 solution 直接计算，预测取该题被撤奖回答中的首条。裸格式会只抽取表达式中的数字片段。

|train-data 行号|参考|裸解析|预测|撤奖条数|
|---|---|---|---|---:|
|29662|[0, 1]|1|1|1|
|41267|3 ln 2 − 1|2 − 1|1|8|
|3944|2√2|2|2|4|
|17521|2ⁿ − n − 1|1|1|3|

41267 从全对变为全错，两个结果均无梯度。另三道的原始局部正奖励会改变组内优势。这说明需要对照逐题奖励审查，单独比较均值不足以判断规则。

14:36:37，reward-match-1216/norm-0.6-0-64.json，207101 个回答 token。八卡程序退出码 0。三档梯度范数 0.58232、0.55782、0.59601。后两档与裸格式的余弦分别 0.88749、0.81419，互比 0.92194。以上均为单批反事实诊断，不能用来预测新策略的长期稳定性。

## 官方函数和项目函数的区别

2026-12-16 14:43，kvcache3，TRL 0.26.2、math-verify 0.9.0。前文的 TRL 指 solution 格式，三列均走项目的 custom_accuracy_reward。另用 [TRL 官方函数](https://github.com/huggingface/trl/blob/v0.26.2/trl/rewards/accuracy_rewards.py)替换判分器，保留 TRL 格式和同题面板，各 512 条中均有 96 条判断题返回 None，其余 416 条逐项与自写函数相同。1.7B 获奖 148 条，0.6B 获奖 82 条，均有 20 个有效组。None 表示此函数没有给出评分。直接测试官方函数，把裸 2√2 的预测写成 boxed 2 会给 1，给参考加上美元符号后给 0，预测正确给 1。

[2026-03-10 提交](https://github.com/decisivemoments/fp4-post/commit/cd8066022792a421a9f18fdd777c09a77f240f4b)将 accuracy_reward 注册到自写函数，注释说明非数学判断词补判、空输出保护及异常保护。注释称无法匹配时返回 None，函数的实际失败分支返回 0。匹配最后一个单词不能去除 boxed 包装。历史配置路径不足以还原每次运行的完整训练源码与数据版本。

复核时在激活的训练环境使用下列代码，两个参数分别为共享工作区和 reward-match-1216 绝对路径，关闭 CUDA。

```python
from trl.rewards import accuracy_reward
from transformers import AutoTokenizer
from pathlib import Path
import json,sys
for size in ("1.7","0.6"):
 tok=AutoTokenizer.from_pretrained(Path(sys.argv[1])/("Qwen3-"+size+"B"),local_files_only=True)
 groups=json.loads((Path(sys.argv[2])/(size+".json")).read_text())
 rows=sum(groups,[])
 out=tok.batch_decode([r["tokens"] for r in rows],skip_special_tokens=True)
 b=[r["gold"] in ("Yes","No","True","False") for r in rows]
 gold=[r["gold"] if flag else "$"+r["gold"]+"$" for r,flag in zip(rows,b)]
 y=accuracy_reward(completions=[[dict(role="assistant",content=t)] for t in out],solution=gold)
 print(size,"hits none boolNone otherNone mismatches_valid mixed",sum(t or 0 for t in y),y.count(None),sum(t is None and f for f,t in zip(b,y)),sum(t is None and not f for f,t in zip(b,y)),sum(t!=r["scores"][1] for r,t in zip(rows,y) if t!=None),sum(len(set(y[i:i+8])-{None})==2 for i in range(0,len(y),8)))
```

## 训练集标准答案自检

kvcache3 内部 tmux reward-full，CPU only，使用 [selfcheck.py](../scripts/grpo/fixed_svd/rescore/selfcheck.py)。首轮 4acc7a4 于 14:45:38 在非空检查退出。确认 train.parquet 共 100818 行，其中两个空字符串（零基行号 22027 和 64356）。14:46:55 以 4e636b8 在同级 reward-check-v2-1216 快照重跑，基于原 post2 源码和对应依赖，命令为 bash "$fdir/$ap/run.sh" "$w" "$fdir" selfcheck，fdir 是该目录绝对路径。输出 queue.log、per_solution.jsonl 和 coverage.json。

剔除空字符串后 100816 行共 15886 个不同答案字符串。每个字符串测试一次，按出现次数还原行数。正例为把标准答案原文放入美元符号和 boxed 中。负例为相反判断词或特设大整数，用于冒烟测试，不能代表真实错误回答的分布。该自检只测判分器与标签格式的兼容性，未核实数学题本身的标注是否正确。耗时长的比较可能超时。

14:49:27 退出码 0。coverage.json 按原行数计，非判断 82488、判断 18328。判分完全在服务器 CPU 由本地 Python 计算，未使用模型 API。

|参考格式与判分器|正例给分|正例零分|正例无评分|负例误奖|
|---|---:|---:|---:|---:|
|裸，项目|42412|58404|0|0|
|TRL，项目|82363|18453|0|0|
|Pro，项目|100694|122|0|0|
|TRL，官方 0.26.2|82363|125|18328|0|

官方无评分均为判断题，其对应负例也无评分。queue.log 共 257 条含 Timeout 的记录，未对齐到每个正负例。负例结果不涵盖局部数字碰巧与错误解析相同的情况。此处使用 PPU 题库和 TRL 的参考格式，未重新下载或验证历史 TRL 数据集版本。
