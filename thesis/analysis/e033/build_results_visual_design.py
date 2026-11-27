"""Choose chart forms by analytical task; do not recompute or modify statistics.

Run after the existing results builders. Reads frozen means/CI endpoints and
writes only vector PDF and PNG figures. No TeX engine or inference is invoked.
"""
import hashlib,json,re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from plot_style import ROOT, MECHANISMS as COL, save
MECH = list(COL)
NAMES = {'aya_expanse_32b': 'Aya Expanse 32B', 'claude_haiku_4_5_openrouter': 'Claude Haiku 4.5 (pilot)', 'deepseek_r1_distill_llama_70b_fp8': 'DeepSeek R1 Llama 70B', 'deepseek_r1_distill_qwen_32b': 'DeepSeek R1 Qwen 32B', 'deepseek_v4_flash': 'DeepSeek V4 Flash', 'devstral_small_2505': 'Devstral Small', 'gemma_3_27b_it': 'Gemma 3 27B', 'glm_4_7_flash': 'GLM 4.7 Flash', 'gpt_5_6_luna': 'GPT 5.6 Luna (pilot)', 'gpt_5_6_terra': 'GPT 5.6 Terra (pilot)', 'gpt_oss_120b': 'GPT OSS 120B', 'gpt_oss_20b': 'GPT OSS 20B', 'granite_4_1_30b': 'Granite 4.1 30B', 'llama_3_3_70b_instruct_fp8': 'Llama 3.3 70B', 'mistral_small_3_2_24b': 'Mistral Small 3.2', 'nemotron_3_super_fp8': 'Nemotron 3 Super', 'olmo_3_1_32b_instruct': 'OLMo 3.1 32B', 'phi_4_reasoning_plus': 'Phi 4 Reasoning Plus', 'qwen3_5_27b_nonthinking': 'Qwen3.5 27B NT', 'qwen3_5_27b_thinking': 'Qwen3.5 27B T', 'qwen3_5_397b_a17b_fp8_nonthinking': 'Qwen3.5 397B NT', 'qwen3_5_397b_a17b_fp8_thinking': 'Qwen3.5 397B T'}
from plot_style import MODELS, TOOLS, REFERENCE, COORDINATION
DATA=ROOT/'images/results/data'

def read(name):return pd.read_csv(DATA/name)
def zero_grid(ax,axis='y'):
    ax.grid(axis=axis,alpha=.15);ax.set_axisbelow(True)

def baseline_heatmap():
    d=read('extended/derived/baseline_model_statistics.csv')
    a=d.pivot(index='model_slug',columns='mechanism',values='mean').sort_index()[MECH]
    fig,ax=plt.subplots(figsize=(5.8,5.0));im=ax.imshow(a,aspect='auto',cmap='cividis',vmin=0,vmax=100)
    for i in range(len(a)):
        for j in range(3):
            v=a.iloc[i,j];ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=10,color='white' if v<49 else '#1C2024')
    ax.set(xticks=range(3),xticklabels=[m.upper() for m in MECH],yticks=range(len(a)),yticklabels=[NAMES[m] for m in a.index]);ax.tick_params(length=0)
    for tick,m in zip(ax.get_xticklabels(),MECH):tick.set_color(COL[m])
    fig.colorbar(im,ax=ax,label='Late whole-group welfare (%)',fraction=.035,pad=.04)
    fig.tight_layout();save(fig,'baseline_model_heatmap')

def human_bars():
    d=read('human_agent_windows.csv').set_index('mechanism');fig,axs=plt.subplots(1,3,figsize=(5.8,2.8),sharey=True)
    for ax,m in zip(axs,MECH):
        r=d.loc[m]
        for j,window in enumerate(['early','late']):
            v=[r['human_'+window],r['agent_'+window]]
            bars=ax.bar(np.arange(2)+(j-.5)*.34,v,width=.31,color=[REFERENCE,COL[m]],hatch='///' if j==0 else '',alpha=.5 if j==0 else .95,edgecolor=[REFERENCE,COL[m]],label='First five' if j==0 else 'Final five')
            for b,x in zip(bars,v):ax.annotate(f'{x:.1f}',(b.get_x()+b.get_width()/2,x),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
        ax.set(title=m.upper(),xticks=[0,1],xticklabels=['Humans','Agents'],ylim=(0,108));zero_grid(ax)
    axs[0].set_ylabel('Contribution (%)');handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False);fig.subplots_adjust(left=.12,right=.99,top=.8,bottom=.16,wspace=.15);save(fig,'human_windows_bars')

def neutral_resource_bars():
    d=read('resource_neutral.csv');fig,ax=plt.subplots(figsize=(5.8,2.8));positions=np.arange(3);width=.24
    for j,(key,label,color) in enumerate([('human','Humans',REFERENCE),('neutral_20b','GPT OSS 20B',MODELS['20B']),('neutral_120b','GPT OSS 120B',MODELS['120B'])]):
        v=d[key].to_numpy();errors=None if key=='human' else np.array([v-d['low_'+key.split('_')[1]],d['high_'+key.split('_')[1]]-v])
        ax.bar(positions+(j-1)*width,v,width=.21,color=color,label=label,yerr=errors,capsize=3,error_kw={'elinewidth':1})
    for value,text in [(3,'Symmetric optimum'),(6,'Monetary Nash')]:
        ax.axhline(value,color=REFERENCE,ls='--' if value==3 else ':',lw=.9,label=f'{text} ({value})')
    ax.set(xticks=positions,xticklabels=d.treatment,ylabel='Mean extraction effort',ylim=(0,8));zero_grid(ax)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.32),ncol=3,frameon=False,fontsize=9);fig.tight_layout();save(fig,'resource_neutral_bars')

def ethics_bars():
    d=read('extended/derived/fischer_ethics_contrasts.csv');fig,ax=plt.subplots(figsize=(5.8,2.8));treatments=['FAST','SLOW','RESTART']
    for j,(model,color) in enumerate([('20B',MODELS['20B']),('120B',MODELS['120B'])]):
        x=d[d.pair_label.str.startswith(model)].set_index('treatment').loc[treatments];v=x.estimate.to_numpy()
        ax.bar(np.arange(3)+(j-.5)*.32,v,width=.29,color=color,yerr=[v-x.ci_low,x.ci_high-v],capsize=3,error_kw={'elinewidth':1},label='GPT OSS '+model)
    ax.axhline(0,color=REFERENCE,lw=.8);ax.set(xticks=range(3),xticklabels=['Fast growth','Slow growth','Restart'],ylim=(-6.2,.2),ylabel='Ethics minus neutral effort');zero_grid(ax);ax.legend(loc='lower center',ncol=2,frameon=False);fig.tight_layout();save(fig,'fischer_ethics_bars')

def scratchpad_bars():
    d=read('scratchpad_effects.csv');fig,ax=plt.subplots(figsize=(5.8,2.8));positions=np.arange(3)
    for i,m in enumerate(MECH):ax.bar(positions+(i-1)*.24,d[m],width=.21,color=COL[m],label=m.upper())
    ax.axhline(0,color=REFERENCE,lw=.8);ax.set(xticks=positions,xticklabels=['No fixed\nplayers','Fixed\ncontributors','Fixed\nfree riders'],ylabel='Scratchpad welfare change (pp)',ylim=(-8,15));zero_grid(ax);ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.2));fig.tight_layout();save(fig,'scratchpad_regime_bars')

def example_bars():
    d=read('example_removal_7.csv');fig,ax=plt.subplots(figsize=(5.8,3.8));y=np.arange(7)
    for i,m in enumerate(['sccm','ccm']):
        v=d[m+'_delta'].to_numpy();ax.barh(y+(i-.5)*.32,v,height=.28,color=COL[m],label=m.upper(),xerr=[v-d[m+'_low'],d[m+'_high']-v],capsize=2,error_kw={'elinewidth':.9,'ecolor':'#1C2024'})
    ax.axvline(0,color=REFERENCE,lw=.8);ax.set_yticks(y,d.configuration.str.replace(' nonthinking',' NT').str.replace(' thinking',' T'));ax.invert_yaxis();ax.set(xlim=(-60,85),xlabel='Removing examples: welfare change (pp)');zero_grid(ax,'x');ax.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.12));fig.tight_layout();save(fig,'worked_example_bars')

def factorial_lines():
    d=read('example_calculator_factorial.csv');fig,ax=plt.subplots(figsize=(3.15,2.6))
    for key,color,style,marker,offset,label in [('no_calculator',TOOLS['control'],'--','s',8,'No calculator'),('calculator',TOOLS['calculator'],'-','o',-11,'Calculator')]:
        v=d[key].to_numpy();ax.plot(range(2),v,color=color,ls=style,marker=marker,lw=1.7,ms=6,label=label)
        for i,value in enumerate(v):ax.annotate(f'{value:.2f}',(i,value),xytext=(0,offset),textcoords='offset points',ha='center',fontsize=10,color='#1C2024')
    ax.axhline(60,color=REFERENCE,lw=.8,ls=':');ax.text(.5,60.5,'Attainable maximum',ha='center',va='bottom',fontsize=9,color=REFERENCE);ax.set(xticks=[0,1],xticklabels=['Canonical\nexamples','Coalition\nexamples'],ylabel='Late whole-group welfare (%)',ylim=(0,66),xlim=(-.18,1.18));zero_grid(ax);ax.legend(loc='upper left',bbox_to_anchor=(0,.89),frameon=False,fontsize=8);fig.tight_layout();save(fig,'factorial_interaction')

def comprehension_scatter():
    d=read('extended/comprehension_scores.csv');cor=read('comprehension_correlations.csv').set_index('mechanism');fig,axs=plt.subplots(1,3,figsize=(5.8,3.0),sharex=True,sharey=True)
    pilot={'gpt_5_6_luna','gpt_5_6_terra','claude_haiku_4_5_openrouter'}
    for ax,m in zip(axs,MECH):
        g=d[d.mechanism.eq(m)];rho=spearmanr(g.balanced_content_score,g.late_normalized_welfare).statistic;assert abs(rho-cor.loc[m,'spearman'])<=.005
        for is_pilot,marker in [(False,'o'),(True,'D')]:
            x=g[g.model_slug.isin(pilot).eq(is_pilot)];ax.scatter(x.balanced_content_score*100,x.late_normalized_welfare*100,s=26,marker=marker,facecolors='none' if is_pilot else COL[m],edgecolors=COL[m],linewidths=1,alpha=.8,label='Proprietary pilots' if is_pilot else 'Local configurations')
        r=cor.loc[m];ax.set_title(m.upper());ax.text(.5,-.21,rf'$\rho={r.spearman:+.2f}$'+'\n'+f'95% CI [{r.spearman_low:.2f}, {r.spearman_high:.2f}]',transform=ax.transAxes,fontsize=8,ha='center',va='top',clip_on=False);ax.set(xlim=(-4,104),ylim=(-4,104),xticks=[0,50,100],yticks=[0,50,100]);ax.grid(alpha=.12);ax.set_axisbelow(True)
    axs[0].set_ylabel('Late whole-group welfare (%)');fig.supxlabel('Balanced comprehension (%)',fontsize=11);handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='upper center',frameon=False);fig.subplots_adjust(left=.12,right=.99,top=.8,bottom=.35,wspace=.14);save(fig,'comprehension_scatter')

def recovery_bars():
    c=read('recovery_v2/cell_statistics.csv');arms=['baseline','calculator','one_period','remaining_game'];fig,axs=plt.subplots(2,1,figsize=(5.8,4.2),sharex=True)
    for ax,condition,title,maximum in zip(axs,['base','fixed2_always_free_ride'],['Five adaptive agents','Three agents and two fixed free riders'],[100,60]):
        for i,m in enumerate(MECH):
            x=c[c.mechanism.eq(m)&c.condition.eq(condition)].set_index('arm').loc[arms];v=x.mean_welfare_pct.to_numpy();ax.bar(np.arange(4)+(i-1)*.24,v,width=.21,color=COL[m],label=m.upper(),yerr=[v-x.ci_low,x.ci_high-v],capsize=2,error_kw={'elinewidth':1,'ecolor':'#1C2024'})
        ax.set(title=title,ylabel='Whole-group welfare (%)',ylim=(0,maximum+5));zero_grid(ax)
    axs[0].legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.33));axs[1].set_xticks(range(4),['Baseline','Calculator','One period','Remaining\ngame']);fig.tight_layout();save(fig,'qwen_recovery_bars')


def coordination_stack():
    frame=read('coordination_paths.csv')
    labels=frame['label'].tolist()
    counts=frame[['never_proposed','never_coordinated','later_lost','persisted']].to_numpy()
    assert counts.shape==(4,4) and (counts.sum(axis=1)==140).all()
    fractions=counts/140*100;fig,ax=plt.subplots(figsize=(5.8,2.7));left=np.zeros(4)
    for j,(label,color) in enumerate(list(COORDINATION.items())):
        ax.barh(range(4),fractions[:,j],left=left,color=color,height=.58,label=label)
        for i,v in enumerate(fractions[:,j]):
            if v>=7:ax.text(left[i]+v/2,i,f'{v:.0f}%',ha='center',va='center',fontsize=10,color='white' if j in [1,3] else '#1C2024')
        left+=fractions[:,j]
    ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set(xlim=(0,100),xlabel='Share of complete groups (%)');ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,fontsize=9);fig.subplots_adjust(left=.29,right=.99,top=.97,bottom=.3);save(fig,'coordination_paths_stacked')

def main():
    # Display-only regeneration must leave every source and derived table byte-identical.
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.rglob('*') if p.is_file()}
    for f in [baseline_heatmap,human_bars,neutral_resource_bars,ethics_bars,scratchpad_bars,example_bars,factorial_lines,comprehension_scatter,recovery_bars,coordination_stack]:f()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in before.items())
    print('PASS: ten redesigned figure pairs; every source and statistical export unchanged')
if __name__=='__main__':main()
