# Pro 6000 六档统一生成复评

2026-12-18 上海时间。仅评测 Pro Qwen3-0.6B 权重，零更新。[四组及续训](qwen06_fixed_full_factorial_2026-12-15.md) A/B/C/D 450 与 B/D 1000。A/B 是 Direct，C/D 为 rank-64 W-SVD，B/D 用固定全通道均值和中心化 amax。每档测 BF16、Native NVFP4 和 rounded（新版模拟 QDQ）。沿用 [D450 面板](q06_rounding_1217.md) 的历史 128 题，G8，批 16 题，seed 42 加题偏移，非思考，双 EOS，1024 token，温度与 top-p 为 1，top-k 为 0。仅用作诊断。

根目录 r 为 outputs/grpo/q06-pro-recheck-1218。取 qwen06-fixed-full-factorial-2026-12-15 的 A、C 和 k0.pt、kall.pt，q06-free-1217 的 B、D、data、manifest.json 和 .conda-fp4。两处 kall.pt 经 cmp 一致。17:51:41 从 795830a 快照启动 pro-recheck-1218，17:52:13 按要求停止 6、7 卡两路，未生成记录。其余四路卡 1–4 各负责一档 450，17:53:14 各自日志完成 16/128 题，paired/ 下各 128 条。原 queue.log 因主动取消两路预计 exit 1。

17:53:14 挂上 pro-four-1218，等待首个 tmux 会话退出后执行 follow/ 下的 32f89c9 脚本快照，复用相同 src、输入及 paired/。跳过已生成的完整文件，仅用 1–4 卡补齐 450 并运行 1000，进度与最终退出状态查 follow/queue.log 和 follow/*.log。验证全部 18 个 JSONL 的题序、结束符和组内命中后生成 summary.csv（指向 follow/summary.csv）。尚无最终结果。

完整重跑用新目录放入 32f89c9 的 src 和 scripts/grpo/fixed_svd，准备上述输入链接，在 Pro 仓库根目录执行，r 指向新目录。
```bash
tmux new-session -d -s pro-four-rerun -c "$r" 'bash scripts/grpo/fixed_svd/pro_recheck.sh . >queue.log 2>&1'
```

## 默认思考主对照

12 月 18 日 17:57:30 上海时间，Pro 6000 的 pro-thinking-1218 已挂起等待上面两个 tmux 会话退出。独立目录 outputs/grpo/q06-pro-thinking-1218，queue.log 已记录 waiting，尚未生成。六档 training_args.bin 的 chat_template_kwargs 均为 None，模板仅在显式关闭思考时插入空思考段。17:57 用实际 tokenizer 验证 128/128 题默认末尾均为 151644、77091、198。双 EOS 是评测统一约定。模板之外沿用上一轮设置，仅用卡 1–4，零更新。

从 bdbafad 导出 src 与 scripts/grpo/fixed_svd，链接上一轮 A/B/C/D、data、manifest.json、k0.pt、kall.pt、.conda-fp4。等待结束后在此目录执行 `bash scripts/grpo/fixed_svd/pro_recheck.sh . default >>queue.log 2>&1`。逐条文件为 paired/*.jsonl，全量校验后写入本目录 summary.csv。上一轮非思考保留作跨模板诊断。
