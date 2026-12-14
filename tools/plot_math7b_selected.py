"""Plot three selected events at their logged steps, without cross-event smoothing."""
from pathlib import Path
from statistics import mean
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter

root = Path("docs/results")
out = root / "math7b_full_selected"
with (root / "math_full_110_events_2026-12-14.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["model"] == "7B" and r["mode"] == "full"]
parts = [("1783309660", 1, 600, "#205fa0"), ("1783564600", 601, 1000, "#008271"),
         ("1783743713", 1001, 1464, "#824790")]
font = FontProperties(fname="/System/Library/Fonts/STHeiti Medium.ttc")
fig, ax = plt.subplots(figsize=(12, 5.8))
fig.subplots_adjust(left=.078, right=.97, top=.745, bottom=.217)
ink = "#192f45"
def label(x, y, text, size, color=ink):
    fig.text(x, y, text, fontproperties=font, fontsize=size, color=color)

label(.045, .912, "Qwen2.5-Math-7B   /   Full   ·   三段精选训练记录", 21)
label(.045, .848, "浅色为逐步 reward，实线为段内最近 30 步均值。虚线标记事件切换，未确认父 checkpoint。", 12)
ax.set(xlim=(0, 1464), ylim=(0, .65), xticks=[0,200,400,600,800,1000,1200,1464])
ax.spines[:].set_visible(False)
ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
ax.tick_params(length=0, pad=7, colors=ink, labelsize=10)
ax.grid(axis="y", color="#dfe7ef", lw=.8)
for boundary in [600.5, 1000.5]:
    ax.axvline(boundary, ls=(0, (4, 4)), color="#67778c", lw=1)
with out.with_suffix(".csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0])+["reward_trailing30"], lineterminator="\n")
    writer.writeheader()
    for j,(event,start,end,color) in enumerate(parts):
        subset = [r for r in rows if r["event"]==event and start<=int(r["step"])<=end]
        x = [int(r["step"]) for r in subset]
        assert x == list(range(start,end+1))
        y = [float(r["reward"]) for r in subset]
        avg = [mean(y[max(0,i-29):i+1]) for i in range(len(y))]
        for r,val in zip(subset,avg):
            writer.writerow(dict(r,reward_trailing30=val))
        ax.plot(x,y,color=color,alpha=.17,lw=.8)
        ax.plot(x,avg,color=color,lw=2.1)
        ax.text((start+end)/2,.645,f"{start}–{end}    /    {mean(y):.2%}",ha="center",
                color=color,weight="bold",fontsize=11)
        label(.078+.298*j,.097,f"{start}–{end} 步   ·   事件 {event}",11,color)
label(.078,.034,"按表现选段，横轴保留原始步数。各段开头不足 30 步时使用已有步数。上方百分比为段内平均奖励。",10,"#455f73")
fig.savefig(out.with_suffix(".png"),dpi=175)
fig.savefig(out.with_suffix(".pdf"))
