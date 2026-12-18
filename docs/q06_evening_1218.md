# Pro 6000 双模板评测与冻结回放

12 月 18 日 20:43:54 上海时间复查。Qwen3-0.6B，零更新。[评测命令与快照](q06_pro_recheck_1218.md)及[均值统计和回放](q06_mean_1218.md)。Pro 仓库 outputs/grpo 下 q06-pro-recheck-1218/follow/queue.log 18:53:21、q06-pro-thinking-1218/queue.log 19:54:42、q06-mean-1218/replay.log 19:55:54 均退出 0。首次非思考 queue.log 的 exit 1 来自主动释放 6、7 卡，后续四卡补齐。非思考和默认思考各 18 份 JSONL，逐条核对 36,864 条题序、长度、双停止符与汇总得分和截断数。

## 模板与判分

历史诊断 128 题，每题 8 次，1024 token。A/B 为 Direct，C/D 为 W-SVD，B/D 加固定全通道均值和中心化峰值。默认思考按训练模板生成，非思考预填空思考。双 EOS 均接受 im_end 与 endoftext。以下为 Native NVFP4 条数，每行每模板分母 1024。最终段在首个闭合标记后单独调用原判分函数，缺失或空白按零计。末列之前的严格指标要求最终段得分和命中任一 EOS，未额外要求生成开标签。是事后诊断，不能视为独立测试。

|权重|思考全文得分|思考截断|闭合|非空最终段|最终段得分|最终段得分且停止|非思考全文得分|非思考截断|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|A450|404|857|168|167|96|95|362|329|
|B450|433|102|1002|880|374|362|372|9|
|C450|417|471|620|620|290|282|379|166|
|D450|398|138|747|2|1|1|388|32|
|B1000|461|243|993|718|312|270|421|50|
|D1000|449|41|0|0|0|0|421|24|

D1000 默认思考 Native 983 条以 endoftext 停止。BF16 与新版模拟 QDQ 闭合数也只有 9、0。非思考 D1000 与 B1000 得分差按题配对自助法 95% 区间为 [−3.42, 3.32] 个百分点，截断差 −2.54 [−4.20, −0.98]。B450 对 A450 默认思考全文得分差 +2.83 [−0.39, 6.15]，截断差 −73.73 [−77.64, −69.53]。配对区间只反映抽题波动。intervals.csv 的 ended_final_box_hit 是全文判对、停止且最终段含完整 boxed，区别于 final.csv 的单独重判。非思考 hit_no_close 不适用，填零。

[默认思考](results/q06-evening-1218/thinking.csv) · [非思考](results/q06-evening-1218/nonthinking.csv) · [结构](results/q06-evening-1218/structure.csv) · [配对区间](results/q06-evening-1218/intervals.csv) · [最终段重判](results/q06-evening-1218/final.csv)

## Mean × amax

[六十组回放](results/q06-evening-1218/replay.csv)按 450/500/600/700/1000 各档等权得[五档均值](results/q06-evening-1218/means.csv)。每档四批，16 道 D450 Native 冻结回答，每题首条前 256 token。首字母 F/P/E 为固定、前一步、EMA 0.9，第二字母 F/P 为固定或用前一步极值按候选中心重算 amax。共同 BF16 输入上的局部激活与投影误差、全模型 KL 和输入嵌入梯度余弦分别解读。

B 的 PF 相比 FF 在五档都略降投影相对 L2，均值 8.605% → 8.594%，D 则五档都升高，8.614% → 8.654%。PP 对 FF 在全部十档都增加裁剪 ppm 和激活相对 L2，D 的 KL 均值 0.28579 → 0.27946，嵌入梯度余弦 0.21589 → 0.24457。梯度基于前缀交叉熵，每批单个随机种子。冻结前缀不同于原训练批次，不能据此判定在线收益，也没有复现第 628 步的失配强度。

建议优先用独立题单验证 B450/B1000/D1000 的最终段得分、截断和两类停止符。用匹配的整段回答对比短前缀，检查换题和长度对校准误差的影响。未新增训练。

## CPU 复核

在 Pro 仓库根目录使用本次脚本快照，out 指新建的分析目录。结构脚本的 stderr 专用于输出配对区间。重判使用原训练环境及评测快照。
```bash
s=$PWD/scripts/grpo/fixed_svd
out=$PWD/outputs/grpo/q06-evening-1218
mkdir "$out"
cd outputs/grpo
r=$PWD/q06-pro-thinking-1218
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
PYTHONPATH="$r/scripts/grpo/fixed_svd" "$r/.conda-fp4/bin/python" "$s/check_evening.py" >"$out/structure.csv" 2>"$out/intervals.csv"
cd "$r"
PYTHONPATH="$r/src:$r/src/grpo:/tmp/fp4-te-runtime:/tmp/fp4-ds-runtime:/usr/local/lib/python3.12/dist-packages" .conda-fp4/bin/python "$s/rescore_final.py" >"$out/final.csv"
```
