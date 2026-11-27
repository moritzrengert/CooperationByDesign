"""Redraw final selected thesis figures using released compact summaries."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import build_results_style as style
import build_editorial_review as editorial
from plot_style import ROOT, MECHANISMS as COL, save as style_save

style.fischer_panels()
style.recovery_horizon()
d=pd.read_csv(ROOT/'images/results/data/e035/fixed_free_riders.csv')
fig,ax=plt.subplots(figsize=(5.7,2.65))
for m in COL:
    g=d[d.mechanism.eq(m)].sort_values('fixed_count')
    ax.plot(g.fixed_count,g['mean'],'o-',color=COL[m],ms=4,label=m.upper())
    ax.fill_between(g.fixed_count,g.ci_low,g.ci_high,color=COL[m],alpha=.14,lw=0)
ax.set(xticks=[0,1,2,3],ylim=(0,103),xlabel='Number of fixed free riders',ylabel='Remaining-agent contribution (%)')
ax.grid(axis='y');ax.set_axisbelow(True);ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.2));fig.tight_layout()
export=fig.savefig
def stable_export(path,*args,**kwargs):
    if Path(path).suffix=='.pdf':kwargs['metadata']={'CreationDate':None,'ModDate':None}
    return export(path,*args,**kwargs)
fig.savefig=stable_export
style_save(fig,'fixed_defector_response_intervals')
editorial.bars()
editorial.lines()
editorial.distributions()
editorial.supplementary_figures()
print('PASS: selected final figure pairs')
