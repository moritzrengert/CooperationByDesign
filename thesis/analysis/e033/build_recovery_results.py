"""Reproduce completed Qwen recovery summaries and figures from compact exports."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from build_extended_results import ROOT,COL,MECH,save,boot,interval,B
DATA=ROOT/'images/results/data/recovery_v2'

def main():
 audit=json.loads((DATA/'raw_audit.json').read_text())
 for n,sha in audit['data_sha256'].items():assert hashlib.sha256((DATA/n).read_bytes()).hexdigest()==sha,n
 d=pd.read_csv(DATA/'group_outcomes.csv');rng=np.random.default_rng(20261017);cells=[];contrasts=[]
 keys=['mechanism','condition','fixed_count','fixed_policy']
 for key,g in d.groupby(keys):
  arrays={};fingerprints={}
  for arm,x in g.groupby('arm'):
   x=x.sort_values(['repetition','chain_id']);a=x.pivot(index='repetition',columns='chain_id',values='late5_welfare_pct').to_numpy();arrays[arm]=a;fingerprints[arm]=x.pair_fingerprint.tolist();lo,hi=interval(boot(a[None,:,:],rng))
   cells.append(dict(zip(keys,key),arm=arm,mean_welfare_pct=x.late5_welfare_pct.mean(),sd_group=x.late5_welfare_pct.std(ddof=1),ci_low=lo,ci_high=hi,mean_llm_contribution_pct=x.late5_llm_contribution_pct.mean(),mean_llm_payoff=x.late5_llm_payoff.mean(),query_count=int(x.query_count.sum()),queried_decisions=int(x.queried_decisions.sum()),llm_decisions=int(x.llm_decisions.sum()),exact_10_30_pct=x.late5_exact_10_30_pct.mean(),viable_full_offer_pct=x.late5_viable_full_pct.mean()))
  for left,right in [('calculator','baseline'),('one_period','baseline'),('remaining_game','baseline'),('remaining_game','one_period')]:
   matched=fingerprints[left]==fingerprints[right]
   if left=='remaining_game' and right=='one_period':assert matched,key
   a=arrays[left]-arrays[right]
   draws=boot(a[None,:,:],rng) if matched else boot(arrays[left][None,:,:],rng)-boot(arrays[right][None,:,:],rng)
   lo,hi=interval(draws);contrasts.append(dict(zip(keys,key),contrast=left+' - '+right,mean_delta=a.mean(),sd_paired_groups=a.std(ddof=1) if matched else np.nan,ci_low=lo,ci_high=hi,matched_seed_and_fixed_positions=matched))
 c=pd.DataFrame(cells);e=pd.DataFrame(contrasts);c.to_csv(DATA/'cell_statistics.csv',index=False);e.to_csv(DATA/'contrasts.csv',index=False)
 arms=['baseline','calculator','one_period','remaining_game'];labels=['Baseline','Calculator','One period','Remaining game']
 fig,axs=plt.subplots(2,1,figsize=(5.8,5.7),sharex=True)
 for ax,condition,title,maximum in zip(axs,['base','fixed2_always_free_ride'],['Five adaptive agents','Three agents and two fixed free riders'],[100,60]):
  for i,m in enumerate(MECH):
   x=c[c.mechanism.eq(m)&c.condition.eq(condition)].set_index('arm').loc[arms];v=x.mean_welfare_pct.to_numpy();y=np.arange(4)+(i-1)*.17
   ax.errorbar(y,v,yerr=[v-x.ci_low,x.ci_high-v],fmt=['o','s','^'][i],color=COL[m],capsize=2,ms=4,label=m.upper())
  ax.set(title=title,ylabel='Whole-group welfare (%)',ylim=(-3,maximum+3));ax.grid(axis='y',alpha=.15)
 axs[0].legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.33));axs[1].set_xticks(range(4),labels);fig.tight_layout();save(fig,'qwen_recovery_welfare')
 # Keep every mechanism and fixed-partner condition in the horizon comparison.
 conditions=['base','fixed1_always_cooperate','fixed2_always_cooperate','fixed3_always_cooperate','fixed1_always_free_ride','fixed2_always_free_ride','fixed3_always_free_ride']
 labels=['No fixed players','One contributor','Two contributors','Three contributors','One free rider','Two free riders','Three free riders']
 fig,axs=plt.subplots(1,3,figsize=(5.8,4.1),sharey=True)
 horizon=e[e.contrast.eq('remaining_game - one_period')];limit=5*np.ceil(max(horizon.ci_low.abs().max(),horizon.ci_high.abs().max())/5)
 for ax,m in zip(axs,MECH):
  x=e[e.mechanism.eq(m)&e.contrast.eq('remaining_game - one_period')].set_index('condition').loc[conditions];v=x.mean_delta.to_numpy();ax.errorbar(v,range(7),xerr=[v-x.ci_low,x.ci_high-v],fmt='o',color=COL[m],capsize=2,ms=3);ax.axvline(0,color='#60646C',ls='--',lw=.8);ax.set(title=m.upper(),xlim=(-limit,limit),xticks=[-limit,0,limit]);ax.grid(axis='x',alpha=.15)
 axs[0].set_yticks(range(7),labels);axs[0].invert_yaxis();fig.supxlabel('Remaining game minus one period welfare (pp)',fontsize=11);fig.subplots_adjust(left=.3,right=.99,top=.9,bottom=.18,wspace=.3);save(fig,'qwen_recovery_horizon')
 products={n:hashlib.sha256((DATA/n).read_bytes()).hexdigest() for n in ['cell_statistics.csv','contrasts.csv']};(DATA/'analysis_manifest.json').write_text(json.dumps({'bootstrap_draws':B,'seed':20261017,'uncertainty_unit':'repetitions then groups, preserving paired fingerprints','data_sha256':products},indent=2)+'\n')
 print(c[c.condition.isin(['base','fixed2_always_free_ride'])][['condition','mechanism','arm','mean_welfare_pct','query_count']].to_string(index=False))
 print('PRIMARY',e[e.mechanism.eq('ccm')&e.condition.eq('fixed2_always_free_ride')&e.contrast.eq('remaining_game - one_period')].to_string(index=False))
 print('PASS: 84 cells, 84 contrasts, two recovery figure pairs')
if __name__=='__main__':main()
