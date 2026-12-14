# Qwen3-0.6B 原始权重生成对照

2026-12-15 07:57:27 上海时间在 Pro 6000 启动。以原始非 Base 权重加载 BF16、Direct NVFP4 和 rank 64 W-SVD。后两者各取 K=0、16、32、64、全部，共 11 组。无训练 checkpoint。复用[昨晚两条队列](qwen06_svd200_width_2026-12-14.md)共同的五份 BF16 校准统计、题单、代码依赖与判分器。各宽度按自身残差峰值固定张量级 amax。

- DeepMath shard 3 的 256 题，关闭 thinking 为主要比较，默认 thinking 与 step 200 配对。各 G8，最多 1024 token，temperature 1，top-p 1，top-k 0。每片 64 题，批 16，seed 42 加题目偏移。保留触顶判分，按题比较正确率、Pass@8、有效组、未结束率和长度。
- EvalScope 1.15.1 默认模板，MATH-500 和 AMC 134 题，贪心一次，2048 token，batch 64，失败重试用 32。共 88 个采样分片和 22 个下游任务。按昨晚成功任务均耗时估计约 14–16 GPU 小时，受批内最长回答、重试和卡间负载影响。

在仓库根目录复现时选择空目录。首次准备在父目录因安装器版本检查停止，实际启动使用 run1。可将 WIDTH_GPUS 换成其他空闲卡列表。

```bash
d=outputs/grpo/qwen06-step0-width-2026-12-15/run1
mkdir -p "$d"
git archive c29601c scripts/grpo/fixed_svd/width scripts/grpo/fixed_svd/fixed_svd.py | tar -xf - -C "$d"
git rev-parse c29601c > "$d/commit"
bash "$d/scripts/grpo/fixed_svd/width/step0.sh" "$d"
bash "$d/run.sh" "$d" check >"$d/check.log" 2>&1
tmux new-session -d -s qwen06-step0-width "WIDTH_GPUS=1,2,3,4,6,7 bash $d/run.sh $d >$d/queue.log 2>&1"
```

运行目录下 inputs.sha256 保存输入校验值，queue.log 和 finished.json 记录进度和失败项。各任务 done 指向成功尝试，内含 run.log、answers.jsonl 或 accuracy.csv。plain 为关闭 thinking，deep 为默认模板。
