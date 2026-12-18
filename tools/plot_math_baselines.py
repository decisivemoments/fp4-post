"""Plot disjoint event windows. Never stitch overlapping steps."""
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

base = Path(__file__).resolve().parents[1] / 'docs/results'
events = defaultdict(list)
with (base / 'math_baselines_1218.csv').open() as f:
    for row in csv.DictReader(f):
        if row['n'] == '25':
            events[row['model'], row['method'], row['event']].append(row)
colors = {'BF16':'#244363','Direct FP4':'#cb5221','Hadamard FP4':'#008678'}
for old in [False,True]:
    fig, axes = plt.subplots(2,2,figsize=(12,6.7),sharex=True,sharey='row')
    fig.subplots_adjust(left=.077,right=.975,bottom=.14,top=.78,hspace=.17,wspace=.09)
    for col,m in enumerate(['1_5b','7b']):
        axes[0,col].set_title('Qwen2.5-Math-'+['1.5B','7B'][col],loc='left',fontweight='bold',fontsize=13)
        for (model,method,event),rows in sorted(events.items()):
            label = {('bf16_old' if col==0 else 'bf16'):'BF16','direct_fp4':'Direct FP4',
                     ('hadamard_fp4_old' if old else 'hadamard_fp4'):'Hadamard FP4'}.get(method)
            if model!=m or not label:
                continue
            resume = int(rows[0]['first'])>1
            for ax,key in zip(axes[:,col],['reward','cap']):
                ax.plot([(int(r['first'])+int(r['last']))/2 for r in rows],
                        [100*float(r[key]) for r in rows],color=colors[label],lw=1.65,
                        ls='--' if resume else '-',marker='o',ms=2.6,alpha=.84)
        for ax in axes[:,col]:
            ax.grid(axis='y',color='#dee5ed')
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5,labelcolor='#435369')
            ax.set_xlim(0,1530)
            ax.set_xticks([0,200,400,600,800,1000,1200,1500])
            ax.set_ylim(0,55 if ax==axes[0,col] else 42)
        axes[1,col].set_xlabel('Optimizer step')
    axes[0,0].set_ylabel('Training reward (%)')
    axes[1,0].set_ylabel('Length cap reached (%)')
    fig.text(.077,.93,'Historical GRPO   /   '+('Earlier Hadamard archive' if old else 'July 31 Hadamard series'),fontsize=17,weight='bold')
    handles=[Line2D([],[],color=c,lw=2.5,label=k) for k,c in colors.items()]
    handles.append(Line2D([],[],color='#666',ls='--',label='Separate resumed event'))
    fig.legend(handles=handles,frameon=False,ncol=4,loc='upper left',bbox_to_anchor=(.067,.91))
    fig.text(.077,.027,'Each point averages 25 consecutive steps within one event. Overlaps are retained. Partial windows are omitted.',fontsize=10,color='#435369')
    fig.savefig(base/('math_baselines_old_1218.png' if old else 'math_baselines_1218.png'),dpi=145)
    plt.close(fig)
