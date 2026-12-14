from pathlib import Path
import csv,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.font_manager import FontProperties
from collections import defaultdict

root=Path('docs/results')
base=root/'math_full_110_2026-12-14'
runs=defaultdict(list)
with (root/'math_full_110_events_2026-12-14.csv').open() as f:
    for r in csv.DictReader(f):
        if r['mode']=='full':
            runs[r['event']].append(r)
font=FontProperties(fname='/System/Library/Fonts/STHeiti Medium.ttc')
fig,axes=plt.subplots(2,2,figsize=(13,8))
fig.subplots_adjust(left=.075,right=.975,bottom=.115,top=.81,hspace=.57,wspace=.19)
ink='#182d43'
def title(x,y,s,size,color=ink):
    fig.text(x,y,s,fontproperties=font,fontsize=size,color=color)
title(.045,.932,'Qwen2.5-Math   /   Full 训练的原始分段',22)
title(.045,.876,'横轴为日志中的训练步数，实线为各事件内最近 30 步均值。每条曲线独立计算，重叠步数保留。',12,'#425c70')
a,b,c,d=axes.flat
for ax,s,xs,y in zip(axes.flat,['1.5B   完整训练  ·  Reward','7B   前期与中段  ·  Reward','7B   后期续训  ·  Reward','7B   后期续训  ·  生成长度触顶率'],[(0,1540),(0,1110),(1000,1535),(1000,1535)],[.5,.56,.54,1.03]):
    ax.set_title(s,loc='left',fontproperties=font,fontsize=14,pad=12,color=ink)
    ax.spines[:].set_visible(False)
    ax.set_xlim(*xs)
    ax.set_ylim(0,y)
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_yticks([i/10 for i in range(0,11 if y>1 else 6,2 if y>1 else 1)])
    ax.grid(axis='y',color='#dce4eb',lw=.8)
    ax.tick_params(length=0,pad=6,labelsize=9,colors='#425c70')
    if ax==a:ax.set_xticks([0,300,600,900,1200,1529])
    if ax==b:ax.set_xticks([0,200,400,600,800,1000,1100])
    if ax in (c,d):ax.set_xticks([1000,1100,1200,1300,1400,1529])
def draw(ax,event,col,key='reward',raw=False):
    rows=runs['178'+event]
    x=[int(r['step']) for r in rows]
    v=[float(r[key]) for r in rows]
    assert all(j==i+1 for i,j in zip(x,x[1:]))
    if raw:ax.plot(x,v,c=col,lw=.6,alpha=.18)
    ax.plot(x[29:],[st.mean(v[i-29:i+1]) for i in range(29,len(v))],color=col,lw=2,label=event)
draw(a,'3067672','#186995',raw=True)
for ev,col in zip(['3227292','3389633','3482005','3309660','3564600'],['#a1abb9','#76879b','#285682','#875ac4','#078476']):draw(b,ev,col)
for ev,col in zip(['3652925','3743713','3820269'],['#c24836','#047f70','#7357be']):
    draw(c,ev,col,raw=True)
    draw(d,ev,col,'cap')
for ax in axes.flat:
    ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,-.11),ncol=5,fontsize=8.4,columnspacing=1,handlelength=1.4,handletextpad=.4)
title(.045,.015,'来源  110  ·  czdata/fp4_post/grpo  ·  图例为事件时间戳去掉共同前缀 178。省略不足 100 步的启动记录。',10,'#506478')
fig.savefig(str(base)+'.png',dpi=170)
fig.savefig(str(base)+'.pdf')
