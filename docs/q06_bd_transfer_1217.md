# Pro 6000 的 B、D 续训断点转存创智

2026-12-17 上海时间。对应[原四组与 B、D 续训](qwen06_fixed_full_factorial_2026-12-15.md)。B 是 Direct 加全通道固定均值，D 是 W-SVD 加全通道固定均值，均为 Qwen3-0.6B，使用中心化 amax。与创智原生训练目录分开。

- 源端为 Pro 仓库的 `outputs/grpo/qwen06-{B,D}-resume450-1000-2026-12-16/`，目标 d 为创智共享仓库的 `outputs/grpo/q06-pro-import-1215/`。相对路径保留为 `{B,D}/batch-16-rollout-128/train/checkpoint-<step>/`，两卡激活统计在同级 activation_stats 下。原 100 至 450 步各档不动。
- 1000 和 500 步各传 B、D 两个完整目录，含两卡 ZeRO 优化器分片、模型状态、调度器、随机状态、配置与 tokenizer 等。600、700、800、900 步沿用评测格式，只传 model.safetensors、config.json、generation_config.json 和 trainer_state.json，另有各步两卡激活统计。没有将 ZeRO 转成其他并行度。
- 总计 140 个文件 53454990241 字节。模型权重合计 18524636400 字节，8 个优化器分片合计 29579837224 字节。1000、500 两档含激活统计分别为 20434448446、20433451818 字节。
- [传输脚本](../tools/q06_bd_transfer.py) SHA-256 为 a07c5a6d3861dd7b23af7be725b31c1077b956527b86e3b920c26ad1d2d81213。Pro 端使用有时限的 SSH 只读导出命令，仅按固定清单提供文件。post2 服务器 tmux 会话 q06-bd-transfer 在 d 下执行 `nice -n 10 python3 -u control/bd-1217/transfer.py "$key_dir" "$source" "$port"`，首批 16:14:11 开始。参数为临时身份目录、源端 SSH 目标及端口。原始清单、脚本和日志在 control/bd-1217/ 下。
- 先 B1000、D1000 的评测文件和激活统计，再传该档其余文件，随后 500、600、700、800、900。源端流式计算 SHA-256，接收端逐文件重读 .part，校验通过才改为正式名称。再核对 safetensors 数据边界、Trainer 步号和完整档续训文件，发布 control/步号.sha256。最后从磁盘对六份清单再执行 sha256sum -c。此流程不进行训练恢复或参数更新。

16:28:21，control/bd-1217/pull.log 记录 OK 1000 46 20434448446，包含四个优化器分片。16:28:58 已进入 500 步。按用户要求让任务在服务器后台继续，不等待全部结束。核查时看 pull.log 的 RECHECK、DONE 和 control/bd-1217/COMPLETE，应为 53454990241。未见这些标记前不能认为全量验收完成。脚本成功后删除接收端临时私钥，源端限时公钥在 12 月 18 日 02:00 上海时间失效。
