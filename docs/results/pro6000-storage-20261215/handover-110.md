# Pro 6000 到 110 首批直传交接

2026-12-15 14:18:18（上海时间）已在 110 启动后台拉取，写文档时尚未验收。用户已确认归档授权。110 从 Pro 公网 SSH 直接读取，不经本机或 PPU 中转。仅传核心，未触及在跑的四组实验。未删除源文件。

## 实际范围与速度

- [盘点](README.md)的 [files.csv](files.csv) 取 A+B，排除 outputs/assets/deepmath-103K 下 10 个原始 Parquet，节省 2136106260 字节。原始分片的文件名、大小、时间仍在索引，未核对线上数据版本。保留 deepmath-grpo、校准样本、评测输入和历史轨迹。另取 [models.csv](models.csv) 的 fp4-post-models/Qwen3-0.6B 非 Base 初始目录。共 13311 个常规文件，43431923411 字节。旧 list.gz 为废弃清单，实际使用 core.gz。
- 110 目标为 ~/czdata/pro6000-archive/2026-12-15/。其 control/core.gz 是按传输顺序排列的 JSON 三元组（相对路径、字节、Unix 修改时间），SHA-256 为 `e8abcc39fcb421998a5119a1024c0dc8240692ec1a969644ac176d1358f4577f`。Pro 端控制目录为 ~/.fp4-core-1215/。源端先对原始首批清单作大小、时间和路径检查，实际发送再按精简清单逐文件检查。
- 实测首个 bf16-activations.pt 共 106226041 字节，含连接时间平均 23.48 MB/s，已校验。14:19:19 累计 1.18 GB，均速 19.19 MB/s。速率含 CFS 读取和大量小文件开销，大权重阶段可能变化。传输后还需全盘复核。

## 在 110 上查看

```bash
cd ~/czdata/pro6000-archive/2026-12-15/control
tail -10 transfer.log
wc -l SHA256SUMS
cat finish.log
ls -l COMPLETE
```

pull.py 首次 PID 102330，finish.py 首次 PID 103434，均由 110 的 nohup 启动。每约 20 秒打印累计字节、平均 MB/s 和 ETA 秒数。接收端将文件写成 .partial，与源端流式 SHA-256 一致后原子改名，记入 SHA256SUMS。网络中断自动重试，最多 10 次尝试，保留当前文件偏移。末尾重读全部文件比对。COMPLETE 内容应为 43431923411。若要人工复核，在目标根目录运行 `sha256sum --quiet -c control/SHA256SUMS`。

finish.py 等待 COMPLETE，随后按 core-links.json 重建 91 个批内相对链接并检查解析，检查 ck200、ck450-amax、ck450-mean64 的权重大小和 trainer_state 步数，以及 200 的两份优化器分片。finish.log 应有 LINKS_OK 91。未做模型前向或实际续训。未还原环境、循环输出链接、90/100 的大训练状态和未选入本批的历史权重。目录链接可解析不代表该目录内每个历史 checkpoint 都已归档。

## 异常与权限收尾

确认进程退出且未完成后，在上述 control 目录运行以下对应命令。已运行时不要重启。先排查错误日志，源文件变化时重新核验清单。

```bash
nohup python3 -u pull.py >>transfer.log 2>&1 </dev/null &
nohup python3 -u finish.py >>finish.log 2>&1 </dev/null &
```

110 上的专用临时密钥仅可调用 Pro 的受限清单导出脚本，禁用 Shell 和端口转发。接收端写入 COMPLETE 后自动删除专用私钥。Pro 端的 fp4-core-1215 授权及脚本均限制新连接至 2026-12-16 12:00 上海时间。到期后如需重连须重新授权。验收后可只移除该条临时公钥，保留其他授权。禁止把密钥、原始实验数据或服务器登录信息提交至 Git。

## 同时在跑的四组

14:18:23 读取 Pro 上 [四组训练](../../qwen06_fixed_full_factorial_2026-12-15.md) 的 train.log 与 activation_stats。按同一窗口第 36–45 步逐步等权平均，属于训练信号，非持出评测。每个已完成步均见两份 rank 统计，日志未命中 OOM、Traceback 或 NaN。

| 配方 | 已完成步数 | 平均 reward | 截断率 | 零奖励方差组占比 |
|---|---:|---:|---:|---:|
| A Direct | 50 | 0.02031 | 99.65% | 92.19% |
| B Direct + Mean | 49 | 0.03164 | 98.20% | 88.44% |
| C W-SVD | 47 | 0.07812 | 91.25% | 77.81% |
| D W-SVD + Mean | 45 | 0.13086 | 80.63% | 68.44% |

四组固定 amax，Mean 指全通道固定均值。仍在写入的 LIVE 未纳入本次传输。
