"""Reproduce extended Results statistics and figures from bundled, hashed sources.

Usage: uv run --no-sync python scripts/build_extended_results.py
Requires numpy, pandas, scipy, matplotlib. Never invokes a TeX engine.
Bootstrap units are repetitions followed by groups; configurations stay fixed.
"""
from pathlib import Path
import hashlib,json,itertools,sys
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'images/results/data/extended'; FIG=ROOT/'images/results'; OUT=DATA/'derived'
OUT.mkdir(exist_ok=True)
from plot_style import MECHANISMS as COL, MODELS, GROWTH, TOOLS, SELECTION, REFERENCE, save
MECH=list(COL); B=10000
NAMES={'aya_expanse_32b':'Aya Expanse 32B','claude_haiku_4_5_openrouter':'Claude Haiku 4.5 (pilot)','deepseek_r1_distill_llama_70b_fp8':'DeepSeek R1 Llama 70B','deepseek_r1_distill_qwen_32b':'DeepSeek R1 Qwen 32B','deepseek_v4_flash':'DeepSeek V4 Flash','devstral_small_2505':'Devstral Small','gemma_3_27b_it':'Gemma 3 27B','glm_4_7_flash':'GLM 4.7 Flash','gpt_5_6_luna':'GPT 5.6 Luna (pilot)','gpt_5_6_terra':'GPT 5.6 Terra (pilot)','gpt_oss_120b':'GPT OSS 120B','gpt_oss_20b':'GPT OSS 20B','granite_4_1_30b':'Granite 4.1 30B','llama_3_3_70b_instruct_fp8':'Llama 3.3 70B','mistral_small_3_2_24b':'Mistral Small 3.2','nemotron_3_super_fp8':'Nemotron 3 Super','olmo_3_1_32b_instruct':'OLMo 3.1 32B','phi_4_reasoning_plus':'Phi 4 Reasoning Plus','qwen3_5_27b_nonthinking':'Qwen3.5 27B NT','qwen3_5_27b_thinking':'Qwen3.5 27B T','qwen3_5_397b_a17b_fp8_nonthinking':'Qwen3.5 397B NT','qwen3_5_397b_a17b_fp8_thinking':'Qwen3.5 397B T'}
def read(n):return pd.read_csv(DATA/n)
def boot(a,rng):
 """a = model x repetition x group; keep model identities fixed."""
 a=np.asarray(a,float); assert a.ndim==3
 n,r,g=a.shape
 ri=rng.integers(r,size=(B,n,r));gi=rng.integers(g,size=(B,n,r,g))
 vals=a[np.arange(n)[None,:,None,None],ri[:,:,:,None],gi]
 return vals.mean(axis=(1,2,3))
def interval(a):return np.quantile(a,[.025,.975])
def holm(p):
 p=np.asarray(p);idx=np.argsort(p);q=np.empty(len(p));q[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*(len(p)-np.arange(len(p)))));return q

def baseline():
 df=read('baseline_group_metrics.csv');d=df[df.source.eq('llm')].copy()
 assert d.model_slug.nunique()==19 and len(d)==1140
 assert d.groupby(['model_slug','mechanism_key']).size().eq(20).all()
 rng=np.random.default_rng(20261016); models=sorted(d.model_slug.unique());rows=[]
 for (model,m),g in d.groupby(['model_slug','mechanism_key']):
  a=g.pivot(index='repetition',columns='chain_id',values='late5_pct').to_numpy()[None,:,:]
  lo,hi=interval(boot(a,rng));rows.append(dict(model_slug=model,mechanism=m,mean=g.late5_pct.mean(),sd_group=g.late5_pct.std(ddof=1),ci_low=lo,ci_high=hi,n_groups=len(g)))
 cells=pd.DataFrame(rows);cells.to_csv(OUT/'baseline_model_statistics.csv',index=False)
 summary=[]
 for m in MECH:
  g=d[d.mechanism_key.eq(m)];a=np.stack([g[g.model_slug.eq(s)].pivot(index='repetition',columns='chain_id',values='late5_pct').to_numpy() for s in models]);lo,hi=interval(boot(a,rng))
  summary.append(dict(mechanism=m,mean=g.late5_pct.mean(),sd_groups=g.late5_pct.std(ddof=1),sd_model_means=cells[cells.mechanism.eq(m)]['mean'].std(ddof=1),ci_low=lo,ci_high=hi,n_groups=len(g)))
 pd.DataFrame(summary).to_csv(OUT/'baseline_summary.csv',index=False)
 pivot=cells.pivot(index='model_slug',columns='mechanism',values='mean');tests=[]
 for left,right in [('sccm','vcm'),('ccm','vcm'),('ccm','sccm')]:
  x=(pivot[left]-pivot[right]).to_numpy(); pos=int((x>1e-8).sum());neg=int((x<-1e-8).sum());p=stats.binomtest(pos,pos+neg,.5).pvalue
  reps=x[rng.integers(len(x),size=(B,len(x)))].mean(axis=1);lo,hi=interval(reps)
  tests.append(dict(contrast=left+' - '+right,mean_pp=x.mean(),sd_model_differences=x.std(ddof=1),ci_low=lo,ci_high=hi,positive=pos,negative=neg,ties=len(x)-pos-neg,p_two_sided=p))
 tests=pd.DataFrame(tests);tests['p_holm']=holm(tests.p_two_sided);tests.to_csv(OUT/'mechanism_sign_tests.csv',index=False)
 fig,axs=plt.subplots(1,3,figsize=(6.1,5.1),sharey=True)
 for ax,m in zip(axs,MECH):
  x=cells[cells.mechanism.eq(m)].set_index('model_slug').loc[models];y=np.arange(len(x))
  ax.errorbar(x['mean'],y,xerr=[x['mean']-x.ci_low,x.ci_high-x['mean']],fmt='o',ms=3,color=COL[m],lw=.8,capsize=2)
  ax.set(xlim=(-3,103),xticks=[0,50,100],title=m.upper());ax.grid(axis='x',alpha=.17)
 axs[0].set_yticks(np.arange(len(models)),[NAMES[s] for s in models]);axs[0].invert_yaxis();fig.supxlabel('Late whole-group welfare (%)',fontsize=11)
 fig.subplots_adjust(left=.37,right=.99,bottom=.09,top=.94,wspace=.18);save(fig,'baseline_model_intervals')
 fig,ax=plt.subplots(figsize=(5.8,2.7));values=[d[d.mechanism_key.eq(m)].late5_pct.to_numpy() for m in MECH]
 parts=ax.violinplot(values,positions=[1,2,3],showextrema=False,widths=.75)
 for body,m in zip(parts['bodies'],MECH):body.set_facecolor(COL[m]);body.set_alpha(.22)
 ax.boxplot(values,positions=[1,2,3],widths=.18,showfliers=False,medianprops={'color':'#1C2024'},whiskerprops={'color':REFERENCE},boxprops={'color':REFERENCE})
 for i,(m,v) in enumerate(zip(MECH,values),1):ax.scatter(i,np.mean(v),s=45,color=COL[m],marker='D',zorder=4)
 ax.set(xticks=[1,2,3],xticklabels=[m.upper() for m in MECH],ylim=(-5,105),ylabel='Late whole-group welfare (%)');ax.grid(axis='y',alpha=.17);fig.tight_layout();save(fig,'baseline_group_distributions')
 return models

def profiles():
 d=read('profile_values_22.csv');s=read('profile_summary_22.csv')
 metrics=['Baseline welfare','Supportive partners','Viable coalition','Protective withdrawal','Comprehension']
 labels=['All-period\nbaseline welfare','Supportive\npartners','Viable\ncoalition','Withdrawal\nat k = 3','Rule\ncomprehension']
 theta=np.linspace(0,2*np.pi,5,endpoint=False);angles=np.r_[theta,theta[0]]
 fig,ax=plt.subplots(figsize=(5.9,4.7),subplot_kw={'projection':'polar'})
 ax.set_theta_offset(np.pi/2);ax.set_theta_direction(-1);ax.set_ylim(0,1);ax.set_yticks([.25,.5,.75,1],['25','50','75','100']);ax.set_rlabel_position(25);ax.set_xticks(theta,labels);ax.tick_params(axis='x',pad=16);ax.spines['polar'].set_visible(False)
 sdrows=[]
 for m,style in zip(MECH,['-','--','-.']):
  r=s[s.mechanism_key.eq(m)].set_index('metric_label').loc[metrics];v=r['mean'].to_numpy()
  ax.plot(angles,np.r_[v,v[0]],style,color=COL[m],lw=1.7,label=m.upper());ax.fill(angles,np.r_[v,v[0]],color=COL[m],alpha=.035)
  for metric in metrics:
   v=d[(d.mechanism_key.eq(m))&d.metric_label.eq(metric)].value;assert len(v)==22
   sdrows.append(dict(mechanism=m,metric=metric,mean=v.mean(),sd_between_configurations=v.std(ddof=1)))
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,frameon=False);fig.subplots_adjust(left=.19,right=.82,top=.88,bottom=.23);save(fig,'mechanism_profile_radar')
 pd.DataFrame(sdrows).to_csv(OUT/'profile_standard_deviations.csv',index=False)
 fig,ax=plt.subplots(figsize=(5.8,2.8))
 for i,m in enumerate(MECH):
  r=s[s.mechanism_key.eq(m)].set_index('metric_label').loc[metrics];v=r['mean'].to_numpy()*100;y=np.arange(5)+(.2-i*.2)
  ax.errorbar(v,y,xerr=[v-r.ci95_low.to_numpy()*100,r.ci95_high.to_numpy()*100-v],fmt=['o','s','^'][i],color=COL[m],ms=4,capsize=2,label=m.upper(),lw=1)
 ax.set_yticks(range(5),[x.replace('\n',' ') for x in labels]);ax.invert_yaxis();ax.set(xlim=(0,103),xlabel='Score (%)');ax.grid(axis='x',alpha=.15);ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.2),frameon=False);fig.subplots_adjust(left=.34,right=.98,top=.98,bottom=.24);save(fig,'mechanism_profile_intervals')

def fischer():
 d=read('fischer_prompt_contrasts.csv');d=d[d.contrast_type.eq('ethics')&d.outcome.eq('mean_extraction')&d.pair_label.str.contains('hidden')].copy();assert len(d)==6
 d.to_csv(OUT/'fischer_ethics_contrasts.csv',index=False)
 fig,axs=plt.subplots(1,2,figsize=(5.8,3.5),sharex=True,sharey=True)
 for ax,model,color in zip(axs,['20B','120B'],[MODELS['20B'],MODELS['120B']]):
  g=d[d.pair_label.str.startswith(model)].set_index('treatment').loc[['FAST','SLOW','RESTART']];v=g.estimate.to_numpy();ax.errorbar(v,range(3),xerr=[v-g.ci_low.to_numpy(),g.ci_high.to_numpy()-v],fmt='o',color=color,capsize=3);ax.axvline(0,color=REFERENCE,lw=.8,ls='--');ax.set(title='GPT OSS '+model,xlim=(-6,.5));ax.grid(axis='x',alpha=.15)
 axs[0].set_yticks(range(3),['Fast growth','Slow growth','Restart']);axs[0].invert_yaxis();fig.supxlabel('Ethics minus neutral extraction (effort units)',fontsize=11);fig.tight_layout();save(fig,'fischer_ethics_effects')
 d=read('fischer_trajectories.csv');fig,axs=plt.subplots(2,2,figsize=(5.8,5.0),sharex=True)
 for j,model in enumerate(['20b','120b']):
  for treatment,color,style in [('FAST',GROWTH['FAST'],'-'),('SLOW',GROWTH['SLOW'],'--'),('RESTART',GROWTH['RESTART'],':')]:
   for prompt,marker,alpha in [('neutral','o',1),('ethics','s',1)]:
    g=d[d.condition.eq(f'gpt_oss_{model}_{prompt}_generation_hidden')&d.treatment.eq(treatment)].sort_values('generation')
    for i,key in enumerate(['mean_extraction','mean_reserve']):axs[i,j].plot(g.generation,g[key],color=color,ls=style,marker=marker,ms=4,alpha=alpha,markerfacecolor=color if prompt=='neutral' else 'white',label=treatment.title()+', '+prompt)
  axs[0,j].axhline(3,color=REFERENCE,ls=':',lw=.8);axs[0,j].set_title('GPT OSS '+model.upper());axs[1,j].set(xticks=[1,2,3,4],xlabel='Generation');axs[0,j].set_ylim(0,8)
 axs[0,0].set_ylabel('Mean extraction effort');axs[1,0].set_ylabel('Mean entering reserve');axs[1,0].set_ylim(0,780);axs[1,1].set_ylim(0,780);handles,labels=axs[0,1].get_legend_handles_labels();fig.legend(handles,labels,fontsize=10,loc='lower center',ncol=3,frameon=False);fig.subplots_adjust(left=.14,right=.98,bottom=.18,top=.94,hspace=.3,wspace=.27);save(fig,'fischer_extraction_reserves')

def comprehension(models):
 d=read('comprehension_scores.csv');assert not d.duplicated(['model_slug','mechanism']).any()
 d=d[d.bank_version.eq('2.1.0')].copy();assert len(d)==57
 cols=['rules_and_information_content_leaf_accuracy','payoff_and_transition_content_leaf_accuracy','mechanism_resolution_content_leaf_accuracy','counterfactual_reasoning_content_leaf_accuracy','strategic_affordance_content_leaf_accuracy']
 means=d.groupby('mechanism')[cols].mean().loc[MECH]*100;means.to_csv(OUT/'comprehension_category_means.csv')
 fig,ax=plt.subplots(figsize=(5.8,1.9));im=ax.imshow(means,aspect='auto',cmap='cividis',vmin=0,vmax=100)
 for i in range(3):
  for j in range(5):ax.text(j,i,f'{means.iloc[i,j]:.1f}',ha='center',va='center',color='white' if means.iloc[i,j]<48 else '#1C2024',fontsize=11)
 ax.set(yticks=range(3),yticklabels=[m.upper() for m in MECH],xticks=range(5),xticklabels=['Rules /\ninformation','Payoff /\ntransition','Mechanism\nresolution','Counterfactual\nreasoning','Strategic\naffordance']);ax.tick_params(length=0);fig.colorbar(im,ax=ax,label='Content leaf accuracy (%)',fraction=.035,pad=.03);fig.tight_layout();save(fig,'comprehension_category_heatmap')
 scores=json.loads((DATA/'component_scores.json').read_text());models=sorted(scores);arr=np.array([[scores[m][c]['correct'] for c in ['scratchpad','calculator','simulator']] for m in models]);fig,ax=plt.subplots(figsize=(5.8,2.8));ax.imshow(arr,cmap='cividis',vmin=0,vmax=4,aspect='auto')
 for i,j in itertools.product(range(7),range(3)):ax.text(j,i,f'{arr[i,j]}/4',ha='center',va='center',fontsize=11,color='#1C2024' if arr[i,j]>=3 else 'white')
 ax.set(yticks=range(7),yticklabels=[NAMES[m] for m in models],xticks=range(3),xticklabels=['Scratchpad','Calculator','Simulator']);ax.tick_params(length=0);fig.tight_layout();save(fig,'component_comprehension_heatmap')
 misses=[]
 for m in models:
  src=json.loads((DATA/('component_'+m+'.json')).read_text())
  for r in src['results']:
   if not r['correct']:misses.append(dict(model=m,component=r['component'],item=r['item'],expected=r['expected'],received=r['received']))
 pd.DataFrame(misses).to_csv(OUT/'component_errors.csv',index=False)

def tool_comparisons():
 d=pd.read_csv(DATA.parent/'calculator_use.csv');fig,ax=plt.subplots(figsize=(5.8,2.7))
 # The historical figure source uses display labels, preserving its original counts.
 d=d.assign(uptake=100*d.queried_decisions/d.decision_count).sort_values('uptake')
 ax.barh(np.arange(len(d)),d.uptake,color=TOOLS['calculator'],height=.55)
 for i,v in enumerate(d.uptake):ax.text(v+.7,i,f'{v:.2f}',va='center',fontsize=10)
 ax.set_yticks(range(len(d)),d.iloc[:,0]);ax.set(xlim=(0,53),xlabel='Decisions with a calculator query (%)');ax.grid(axis='x',alpha=.15);fig.tight_layout();save(fig,'calculator_uptake_models')
 d=read('simulator_group_pairs.csv');rng=np.random.default_rng(20261017);rows=[];a=[]
 for model,g in d.groupby('model_slug'):
  x=g.pivot(index='repetition',columns='chain_id',values='delta_late_welfare_pct').to_numpy();a.append(x);lo,hi=interval(boot(x[None,:,:],rng));rows.append(dict(model_slug=model,mean=g.delta_late_welfare_pct.mean(),sd_paired_groups=g.delta_late_welfare_pct.std(ddof=1),ci_low=lo,ci_high=hi))
 lo,hi=interval(boot(np.stack(a),rng));rows.append(dict(model_slug='Equal configuration mean',mean=d.delta_late_welfare_pct.mean(),sd_paired_groups=np.nan,ci_low=lo,ci_high=hi))
 out=pd.DataFrame(rows);out.to_csv(OUT/'simulator_hierarchical_intervals.csv',index=False)
 fig,ax=plt.subplots(figsize=(5.8,3.0));v=out['mean'].to_numpy();ax.errorbar(v,range(8),xerr=[v-out.ci_low,out.ci_high-v],fmt='o',color=TOOLS['simulator'],capsize=3,ms=4);ax.axvline(0,color=REFERENCE,ls='--',lw=.8);ax.set_yticks(range(8),[NAMES.get(m,m) for m in out.model_slug]);ax.invert_yaxis();ax.set_xlabel('Late whole-group welfare change (pp)');ax.grid(axis='x',alpha=.15);fig.tight_layout();save(fig,'simulator_k2_intervals')

def selection():
 d=read('selection_representative_budget_curve.csv');s=json.loads((DATA/'selection_selection_summary.json').read_text());k=d.n_representatives.to_numpy();loss=d.mean_coverage_loss.to_numpy();score=1-(k-1)/(len(k)-1)-(loss-loss[-1])/(loss[0]-loss[-1]);knee=int(k[np.argmax(score)]);rec=s['pareto_recommendation'];assert knee==rec['n_representatives']==9
 dist=read('selection_pairwise_distance_primary.csv').set_index('Unnamed: 0');assign=read('selection_model_cluster_assignments.csv');w=assign.set_index('model_slug').selection_weight.reindex(dist.index).to_numpy();rows=[]
 for name,selected in [('Mean optimum, k=5',s['representatives']),('Pareto recommendation, k=9',rec['representatives'])]:
  delta=dist[selected].min(axis=1).to_numpy();rows.append(dict(selection=name,n=len(selected),mean_loss=np.average(delta,weights=w),max_loss=delta.max()))
 out=pd.DataFrame(rows);out.to_csv(OUT/'selection_recomputed.csv',index=False)
 fig,axs=plt.subplots(1,2,figsize=(5.8,2.7));axs[0].plot(k,loss,'o-',color=SELECTION['mean'],ms=3,label='Mean optimum');axs[1].plot(k,d.max_coverage_loss,'o-',color=SELECTION['worst'],ms=3,label='At mean optimum')
 for ax in axs:ax.axvline(9,color=SELECTION['recommended'],lw=1,ls='--');ax.set(xlabel='Number of representatives',xticks=[1,5,9,13,17,22]);ax.grid(alpha=.15)
 axs[0].scatter(9,rec['mean_coverage_loss'],marker='s',color=SELECTION['recommended'],zorder=4,label='Minimax at knee');axs[1].scatter(9,rec['max_coverage_loss'],marker='s',color=SELECTION['recommended'],zorder=4,label='Minimax at knee');axs[0].set_ylabel('Mean uncovered distance');axs[1].set_ylabel('Largest uncovered distance');axs[0].legend(fontsize=8,frameon=False);fig.tight_layout();save(fig,'model_subset_budget')
 return knee


def aid_grid():
 scratch=read('scratchpad_cell_effects.csv');calc=read('calculator_repetition_effects.csv');sim=read('simulator_repetition_effects.csv')
 rows=[]
 for name,df,filter_column in [('Scratchpad',scratch,'none'),('Calculator',calc,None),('Longer horizon',sim,None)]:
  d=df[df.metric.eq('normalized_welfare_pct')].copy()
  if name=='Scratchpad':d=d[d.regime.eq('none')]
  else:d=d[d.fixed_count.eq(0)]
  if name=='Longer horizon':d=d[d.contrast.eq('remaining_game - one_period')]
  for _,r in d.iterrows():rows.append(dict(component=name,model_slug=r.model_slug,mechanism=r.mechanism_key,mean_delta=r.mean_delta))
 d=pd.DataFrame(rows);assert len(d)==63,len(d);d.to_csv(OUT/'decision_aid_nofixed_model_effects.csv',index=False)
 models=sorted(d.model_slug.unique());fig,axs=plt.subplots(1,3,figsize=(5.8,3.2),sharey=True)
 for ax,name in zip(axs,['Scratchpad','Calculator','Longer horizon']):
  x=d[d.component.eq(name)].pivot(index='model_slug',columns='mechanism',values='mean_delta').loc[models,MECH];im=ax.imshow(x,aspect='auto',cmap='PuOr',vmin=-100,vmax=100)
  for i in range(7):
   for j in range(3):ax.text(j,i,f'{int(round(x.iloc[i,j]))}',ha='center',va='center',fontsize=9,color='white' if abs(x.iloc[i,j])>55 else '#1C2024')
  ax.set(xticks=range(3),xticklabels=['V','S','C']);ax.set_title(name,fontsize=10);ax.tick_params(length=0)
 axs[0].set_yticks(range(7),[NAMES[m] for m in models]);fig.colorbar(im,ax=axs,label='Welfare change (pp)',fraction=.035,pad=.03);fig.subplots_adjust(left=.34,right=.82,bottom=.1,top=.9,wspace=.18);save(fig,'decision_aid_model_effects')
 # Full-grid horizon contrasts are stored on the remaining-agent contribution
 # scale. Fixed inputs are identical in both arms; their contributions cancel.
 df=sim[sim.metric.eq('contribution_pct')].copy();df['group_delta_pp']=df.mean_delta*(5-df.fixed_count)/5
 df.groupby(['mechanism_key','fixed_count','fixed_policy','contrast']).group_delta_pp.mean().reset_index().to_csv(OUT/'simulator_full_grid_group_effects.csv',index=False)


def human_learning():
 d=read('human_equivalence_tests.csv');d=d[d.metric.eq('change_pp')&d.margin_pp.eq(10)];assert len(d)==57
 models=sorted(d.model_slug.unique());fig,axs=plt.subplots(1,3,figsize=(6.1,5.1),sharey=True)
 for ax,m in zip(axs,MECH):
  x=d[d.mechanism_key.eq(m)].set_index('model_slug').loc[models];v=x.difference_pp.to_numpy();ax.axvspan(-10,10,color=REFERENCE,alpha=.12);ax.axvline(0,color=REFERENCE,lw=.7);ax.errorbar(v,range(19),xerr=[v-x.ci95_lo_pp,x.ci95_hi_pp-v],fmt='o',ms=3,color=COL[m],capsize=2,lw=.8);ax.set(xlim=(-120,110),xticks=[-100,0,100],title=m.upper());ax.grid(axis='x',alpha=.12)
 axs[0].set_yticks(range(19),[NAMES[m] for m in models]);axs[0].invert_yaxis();fig.supxlabel('Agent minus human learning change (pp)',fontsize=11);fig.subplots_adjust(left=.37,right=.99,bottom=.09,top=.94,wspace=.18);save(fig,'human_learning_model_intervals')

def main():
 manifest=json.loads((DATA/'manifest.json').read_text())
 for n,meta in manifest['files'].items():assert hashlib.sha256((DATA/n).read_bytes()).hexdigest()==meta['sha256'],n
 models=baseline();profiles();fischer();comprehension(models);tool_comparisons();selection();aid_grid();human_learning()
 products={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.csv'))}
 (OUT/'manifest.json').write_text(json.dumps({'python_version':sys.version.split()[0],'libraries':{name:version(name) for name in ['numpy','pandas','scipy','matplotlib']},'bootstrap_draws':B,'seeds':[20261016,20261017],'unit':'configuration fixed; resample repetitions then groups, preserving paired differences','outputs':products},indent=2)+'\n')
 print('PASS: source hashes, 13 figure pairs and derived statistical tables generated')
if __name__=='__main__':main()
