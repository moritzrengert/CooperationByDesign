"""Redraw the historical recovery welfare figure using its original style."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'images/results'
COL={'vcm':'#0072B2','sccm':'#D55E00','ccm':'#009E73'}
MECH=list(COL)
plt.rcdefaults()
plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm','axes.formatter.use_mathtext':True,'font.size':11,'axes.labelsize':11,'axes.titlesize':12,'legend.fontsize':10,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#60646C','text.color':'#1C2024','axes.labelcolor':'#1C2024','axes.unicode_minus':False,'savefig.dpi':220})
def save(fig,name):
 fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');fig.savefig(FIG/(name+'.png'),bbox_inches='tight');plt.close(fig)
def main():
 c=pd.read_csv(ROOT/'images/results/data/recovery_v2/cell_statistics.csv')
 arms=['baseline','calculator','one_period','remaining_game'];labels=['Baseline','Calculator','One period','Remaining game']
 fig,axs=plt.subplots(2,1,figsize=(5.8,5.7),sharex=True)
 for ax,condition,title,maximum in zip(axs,['base','fixed2_always_free_ride'],['Five adaptive agents','Three agents and two fixed free riders'],[100,60]):
  for i,m in enumerate(MECH):
   x=c[c.mechanism.eq(m)&c.condition.eq(condition)].set_index('arm').loc[arms];v=x.mean_welfare_pct.to_numpy();y=np.arange(4)+(i-1)*.17
   ax.errorbar(y,v,yerr=[v-x.ci_low,x.ci_high-v],fmt=['o','s','^'][i],color=COL[m],capsize=2,ms=4,label=m.upper())
  ax.set(title=title,ylabel='Whole-group welfare (%)',ylim=(-3,maximum+3));ax.grid(axis='y',alpha=.15)
 axs[0].legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.33));axs[1].set_xticks(range(4),labels);fig.tight_layout();save(fig,'qwen_recovery_welfare')

if __name__=='__main__':main()
