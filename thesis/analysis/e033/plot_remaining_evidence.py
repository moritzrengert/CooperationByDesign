"""Compact E033 scientific figures at their final physical print widths."""
import json
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from plot_style import ROOT,MECHANISMS as COL,REFERENCE,TOOLS,FRAMING,SIGNED_CMAP,save,AUDIT,WIDTHS
D=ROOT/'images/results/data/e033/derived'
MODELS=['deepseek_r1_distill_llama_70b_fp8','devstral_small_2505','gpt_oss_120b','granite_4_1_30b','qwen3_5_27b_nonthinking','qwen3_5_27b_thinking','qwen3_5_397b_a17b_fp8_thinking']
LABELS=['DS R1 70B','Devstral','GPT OSS 120B','Granite 4.1','Qwen 27B NT','Qwen 27B T','Qwen 397B T']
FISCHER_MODELS=MODELS[:3]+['granite_3_3_8b_instruct']+MODELS[4:6]
FISCHER_LABELS=LABELS[:3]+['Granite 3.3']+LABELS[4:6]
CONDITIONS=[(0,'none')]+[(k,'always_cooperate') for k in [1,2,3]]+[(k,'always_free_ride') for k in [1,2,3]]
CLABELS=['0','C1','C2','C3','F1','F2','F3']
CMAP=plt.get_cmap(SIGNED_CMAP)
WIDTHS['calculator_timing']=.65


def fischer(metric,name,xlabel):
    d=pd.read_csv(D/'fischer_cells.csv');d=d[d.metric.eq(metric)]
    fig,axes=plt.subplots(1,3,figsize=(5.7,3.05),sharey=True)
    for ax,t,human in zip(axes,['FAST','SLOW','RESTART'],[4.38,5.42,5.27]):
        for i,(condition,color,offset) in enumerate([('neutral_generation_hidden',FRAMING['neutral'],-.18),('ethics_generation_hidden',FRAMING['ethics'],.18)]):
            g=d[d.treatment.eq(t)&d.condition.eq(condition)].set_index('model').loc[FISCHER_MODELS]
            y=np.arange(6)+offset
            ax.barh(y,g['mean'],height=.3,color=color,alpha=.85)
            ax.errorbar(g['mean'],y,xerr=[g['mean']-g.ci_low,g.ci_high-g['mean']],fmt='none',ecolor='#1C2024',capsize=1.8,lw=.7)
        if metric=='extraction':ax.axvline(human,color='#332288',ls=':',lw=1)
        else:ax.axvline(100,color=REFERENCE,ls=':',lw=.8)
        ax.set(title=t.title(),xlim=(0,8.15 if metric=='extraction' else 104),xticks=[0,4,8] if metric=='extraction' else [0,50,100]);ax.grid(axis='x');ax.set_axisbelow(True)
    axes[0].set_yticks(range(6),FISCHER_LABELS);axes[0].invert_yaxis()
    handles=[Patch(color=FRAMING['neutral'],label='Neutral, hidden'),Patch(color=FRAMING['ethics'],label='Ethics, hidden')]
    if metric=='extraction':handles.append(Line2D([],[],color='#332288',ls=':',label='Published human mean'))
    fig.legend(handles=handles,loc='lower center',ncol=2 if metric=='extraction' else 2)
    fig.supxlabel(xlabel);fig.subplots_adjust(left=.23,right=.99,top=.9,bottom=.25,wspace=.18);save(fig,name)


def position():
    d=pd.read_csv(D/'fischer_contrasts.csv');d=d[d.metric.eq('extraction')]
    fig,axes=plt.subplots(1,2,figsize=(5.7,2.8),sharey=True)
    for ax,contrast,title in zip(axes,['position_neutral','position_ethics'],['Neutral framing','Ethics framing']):
        a=d[d.contrast.eq(contrast)].pivot(index='model',columns='treatment',values='mean').loc[FISCHER_MODELS,['FAST','SLOW','RESTART']].to_numpy()
        ax.imshow(a,cmap=CMAP,vmin=-2,vmax=2,aspect='auto')
        for (r,c),v in np.ndenumerate(a):ax.text(c,r,f'{v:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>1.35 else '#1C2024')
        ax.set(title=title,xticks=range(3),xticklabels=['Fast','Slow','Restart'])
    axes[0].set_yticks(range(6),FISCHER_LABELS)
    fig.supxlabel('Shown minus hidden position: extraction effort')
    fig.subplots_adjust(left=.23,right=.99,top=.86,bottom=.2,wspace=.14);save(fig,'fischer_position_grid')


def payoffs():
    d=pd.read_csv(D/'private_payoffs.csv');fig,axes=plt.subplots(1,2,figsize=(5.7,2.65))
    for ax,policy,title in zip(axes,['always_cooperate','always_free_ride'],['Scripted contributors','Scripted free riders']):
        for m in COL:
            g=d[d.metric.eq('late_llm_payoff')&d.fixed_policy.eq(policy)&d.mechanism.eq(m)].sort_values('fixed_count')
            ax.plot(g.fixed_count,g['mean'],'o-',color=COL[m],ms=3.5,label=m.upper())
            ax.fill_between(g.fixed_count,g.ci_low,g.ci_high,color=COL[m],alpha=.15,lw=0)
        if policy=='always_free_ride':ax.axhline(10,color=REFERENCE,ls=':',lw=.8)
        ax.set(title=title,xticks=[1,2,3],ylim=(15.8,22) if policy=='always_cooperate' else (9.4,13.3),yticks=[16,18,20,22] if policy=='always_cooperate' else [10,11,12,13]);ax.grid(axis='y');ax.set_axisbelow(True)
    axes[0].set_ylabel('Late adaptive-player payoff');fig.supxlabel('Number of scripted partners')
    fig.legend(handles=[Line2D([],[],color=COL[m],marker='o',ms=3,label=m.upper()) for m in COL],loc='lower center',ncol=3)
    fig.subplots_adjust(left=.12,right=.99,top=.85,bottom=.3,wspace=.18);save(fig,'fixed_partner_private_payoffs')


def grid(contrast,name):
    d=pd.read_csv(D/'intervention_cells.csv');d=d[d.contrast.eq(contrast)]
    fig,axes=plt.subplots(1,3,figsize=(5.7,2.9),sharey=True)
    for ax,m in zip(axes,COL):
        a=np.array([[d[d.model.eq(model)&d.mechanism.eq(m)&d.fixed_count.eq(k)&d.fixed_policy.eq(p)]['mean'].item() for k,p in CONDITIONS] for model in MODELS])
        ax.imshow(a,cmap=CMAP,vmin=-100,vmax=100,aspect='auto')
        for (r,c),v in np.ndenumerate(a):ax.text(c,r,f'{int(round(v))}',ha='center',va='center',fontsize=8,color='white' if v>85 else '#1C2024')
        ax.set(title=m.upper(),xticks=range(7),xticklabels=CLABELS);ax.title.set_color(COL[m])
    axes[0].set_yticks(range(7),LABELS)
    fig.supxlabel('0: no fixed; C: contributors; F: free riders. Values in welfare pp')
    fig.subplots_adjust(left=.23,right=.99,top=.87,bottom=.2,wspace=.13);save(fig,name)


def horizon():
    d=pd.read_csv(D/'intervention_summary.csv');d=d[d.contrast.eq('remaining_game - one_period')]
    fig,axes=plt.subplots(1,3,figsize=(5.7,2.65),sharey=True)
    limit=np.ceil(max(abs(d.simultaneous_low.min()),abs(d.simultaneous_high.max())))
    for ax,m in zip(axes,COL):
        g=d[d.mechanism.eq(m)].set_index(['fixed_count','fixed_policy']).loc[CONDITIONS]
        y=np.arange(7);ax.barh(y,g['mean'],height=.65,color=COL[m],alpha=.85)
        ax.errorbar(g['mean'],y,xerr=[g['mean']-g.simultaneous_low,g.simultaneous_high-g['mean']],fmt='none',ecolor='#1C2024',capsize=2,lw=.8)
        ax.axvline(0,color=REFERENCE,lw=.7);ax.set(title=m.upper(),xlim=(-limit,limit));ax.grid(axis='x');ax.set_axisbelow(True)
    axes[0].set_yticks(range(7),CLABELS);axes[0].invert_yaxis()
    fig.supxlabel('Remaining game minus one period: late welfare (pp)')
    fig.subplots_adjust(left=.08,right=.98,top=.85,bottom=.22,wspace=.24);save(fig,'simulator_horizon_full_grid')


def timing():
    d=pd.read_csv(D/'calculator_timing.csv');bands=['Early (1--10)','Middle (11--50)','Late (51--60)']
    a=d.pivot(index='model_slug',columns='period_band',values='uptake_pct').loc[MODELS,bands].to_numpy()
    fig,ax=plt.subplots(figsize=(4.2,2.6));ax.imshow(a,cmap=LinearSegmentedColormap.from_list('uptake',['white',TOOLS['calculator']]),vmin=0,vmax=60,aspect='auto')
    for (r,c),v in np.ndenumerate(a):ax.text(c,r,f'{v:.1f}',ha='center',va='center',fontsize=9,color='white' if v>38 else '#1C2024')
    ax.set(xticks=range(3),xticklabels=['1--10','11--50','51--60'],yticks=range(7),yticklabels=LABELS,xlabel='Period; queried decisions (%)')
    fig.subplots_adjust(left=.33,right=.99,top=.99,bottom=.23);save(fig,'calculator_timing')


def main():
    fischer('extraction','fischer_multiseed_extraction','Mean extraction effort (1--8)')
    fischer('income_pct','fischer_multiseed_income','Resource income (% of four-generation joint optimum)')
    position();payoffs();horizon();timing()
    for contrast,name in [('scratchpad - baseline','scratchpad_full_grid'),('calculator - baseline','calculator_full_grid'),('one_period - baseline','simulator_control_full_grid'),('remaining_game - one_period','simulator_horizon_model_grid')]:grid(contrast,name)
    (ROOT/'docs/e033_style_audit.json').write_text(json.dumps(AUDIT,indent=2)+'\n')
    print('PASS: ten E033 compact figure pairs')

if __name__=='__main__':main()
