"""Scientific figures for E031; reads frozen exploratory tables only."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_style import ROOT, MODELS, TOOLS, REFERENCE, INK, AUDIT, EXAMPLES, BARRIERS, save
from plot_style import MECHANISMS as COL
MECH = list(COL)
NAMES = {'aya_expanse_32b': 'Aya Expanse 32B', 'claude_haiku_4_5_openrouter': 'Claude Haiku 4.5 (pilot)', 'deepseek_r1_distill_llama_70b_fp8': 'DeepSeek R1 Llama 70B', 'deepseek_r1_distill_qwen_32b': 'DeepSeek R1 Qwen 32B', 'deepseek_v4_flash': 'DeepSeek V4 Flash', 'devstral_small_2505': 'Devstral Small', 'gemma_3_27b_it': 'Gemma 3 27B', 'glm_4_7_flash': 'GLM 4.7 Flash', 'gpt_5_6_luna': 'GPT 5.6 Luna (pilot)', 'gpt_5_6_terra': 'GPT 5.6 Terra (pilot)', 'gpt_oss_120b': 'GPT OSS 120B', 'gpt_oss_20b': 'GPT OSS 20B', 'granite_4_1_30b': 'Granite 4.1 30B', 'llama_3_3_70b_instruct_fp8': 'Llama 3.3 70B', 'mistral_small_3_2_24b': 'Mistral Small 3.2', 'nemotron_3_super_fp8': 'Nemotron 3 Super', 'olmo_3_1_32b_instruct': 'OLMo 3.1 32B', 'phi_4_reasoning_plus': 'Phi 4 Reasoning Plus', 'qwen3_5_27b_nonthinking': 'Qwen3.5 27B NT', 'qwen3_5_27b_thinking': 'Qwen3.5 27B T', 'qwen3_5_397b_a17b_fp8_nonthinking': 'Qwen3.5 397B NT', 'qwen3_5_397b_a17b_fp8_thinking': 'Qwen3.5 397B T'}
DATA=ROOT/'images/results/data/e031';D=DATA/'derived'
ARMS=['canonical_no_calculator','canonical_calculator','coalition_no_calculator','coalition_calculator']
LABELS=['Canonical','Canonical + calc.','Coalition','Coalition + calc.']


def dynamics():
    g=pd.read_csv(D/'factorial_groups.csv');d=pd.read_csv(D/'factorial_dynamics.csv');fig,axes=plt.subplots(1,2,figsize=(5.7,2.7),sharey=True)
    for arm,label in zip(ARMS,LABELS):
        color=EXAMPLES[arm.split('_')[0]];style='--' if arm.endswith('_calculator') and not arm.endswith('no_calculator') else '-'
        x=g[g.arm.eq(arm)];y=[100*x.first_coordination.le(t).mean() for t in range(1,61)]
        axes[0].step(range(1,61),y,where='post',color=color,ls=style,label=label)
        x=d[d.arm.eq(arm)];axes[1].plot(x.period,100*x.full,color=color,ls=style,lw=1.1)
    axes[0].set_title('Ever reached full provision');axes[1].set_title('Currently at full provision')
    for ax in axes:ax.set(xlim=(1,60),ylim=(0,104),xlabel='Period',xticks=[1,20,40,60]);ax.grid(axis='y');ax.set_axisbelow(True)
    axes[0].set_ylabel('Groups (%)');fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2)
    fig.subplots_adjust(left=.1,right=.99,top=.86,bottom=.3,wspace=.18);save(fig,'factorial_coordination_dynamics')


def barriers():
    d=pd.read_csv(D/'factorial_summary.csv');d=d[d.panel.eq('all_seven')].pivot(index='arm',columns='metric',values='mean').loc[ARMS]
    fig,ax=plt.subplots(figsize=(5.7,2.7));left=np.zeros(4)
    stages=[('barrier1_rate','One player',BARRIERS[1]),('barrier2_rate','Two players',BARRIERS[2]),('barrier3_rate','Three players',BARRIERS[3])]
    for key,label,color in stages:
        v=d[key].to_numpy();ax.barh(range(4),v,left=left,color=color,height=.58,label=label)
        for i,value in enumerate(v):ax.text(left[i]+value/2,i,f'{value:.1f}',ha='center',va='center',fontsize=8,color=INK if key=='barrier2_rate' else 'white')
        left+=v
    # The remainder contains all non-low periods, plus any low state without a strict coalition gain.
    ax.barh(range(4),100-left,left=left,color='#E4E6EA',height=.58,label='Other group-periods')
    ax.set(yticks=range(4),yticklabels=LABELS,xlim=(0,100),xlabel='All group-periods (%)');ax.invert_yaxis()
    ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.22));fig.subplots_adjust(left=.3,right=.99,top=.98,bottom=.3);save(fig,'coalition_barrier_composition')


def fischer():
    d=pd.read_csv(D/'fischer_objectives.csv');d=d[d.condition.str.endswith('hidden')];fig,axes=plt.subplots(1,2,figsize=(5.7,2.9),sharey=True)
    for ax,treatment in zip(axes,['FAST','SLOW']):
        for model in ['20B','120B']:
            x=d[d.treatment.eq(treatment)&d.condition.str.contains(model.lower())].set_index('condition')
            a=x.loc[f'gpt_oss_{model.lower()}_neutral_generation_hidden'];b=x.loc[f'gpt_oss_{model.lower()}_ethics_generation_hidden']
            ax.annotate('',xy=(b.reserve4,b.income_pct),xytext=(a.reserve4,a.income_pct),arrowprops=dict(arrowstyle='->',color=MODELS[model],lw=1.1))
            for row,marker,filled in [(a,'o',True),(b,'s',False)]:
                ax.errorbar(row.reserve4,row.income_pct,yerr=[[row.income_pct-row.ci_low],[row.ci_high-row.income_pct]],fmt=marker,ms=5,color=MODELS[model],markerfacecolor=MODELS[model] if filled else 'white',capsize=2,lw=.85)
        ax.set(title=treatment.title()+' growth',xlabel='Generation-4 entering reserve',ylim=(0,104));ax.axhline(100,color=REFERENCE,ls=':',lw=.8);ax.grid(axis='y');ax.set_axisbelow(True)
    axes[0].set_ylabel('Resource income (% of joint optimum)')
    keys=[Line2D([],[],color=MODELS[m],lw=2,label='GPT OSS '+m) for m in ['20B','120B']]+[Line2D([],[],ls='',marker='o',color=REFERENCE,label='Neutral'),Line2D([],[],ls='',marker='s',mfc='white',color=REFERENCE,label='Ethics')]
    fig.legend(handles=keys,loc='lower center',ncol=2);fig.subplots_adjust(left=.13,right=.99,top=.88,bottom=.3,wspace=.19);save(fig,'fischer_income_stock')


def comprehension():
    d=pd.read_csv(DATA.parent/'extended/comprehension_scores.csv');d=d[d.bank_version.eq('2.1.0')]
    c=pd.read_csv(D/'comprehension_local.csv');c=c[c.panel.eq('local19')].set_index('mechanism')
    fig,axes=plt.subplots(1,3,figsize=(5.7,2.9),sharex=True,sharey=True)
    for ax,m in zip(axes,MECH):
        g=d[d.mechanism.eq(m)];ax.scatter(100*g.balanced_content_score,100*g.late_normalized_welfare,s=22,color=COL[m],alpha=.8)
        r=c.loc[m];ax.set(title=m.upper(),xlim=(-4,104),ylim=(-4,104),xticks=[0,50,100],yticks=[0,50,100]);ax.grid();ax.set_axisbelow(True)
        ax.text(.5,-.2,rf'$\rho={r.rho:+.2f}$'+'\n'+f'95% CI [{r.ci_low:.2f}, {r.ci_high:.2f}]',transform=ax.transAxes,ha='center',va='top',fontsize=8,clip_on=False)
    axes[0].set_ylabel('Late whole-group welfare (%)');fig.supxlabel('Balanced comprehension (%)');fig.subplots_adjust(left=.12,right=.99,top=.85,bottom=.36,wspace=.15);save(fig,'comprehension_same_bank')


def model_factorial():
    g=pd.read_csv(D/'factorial_groups.csv');fig,axes=plt.subplots(2,4,figsize=(5.7,3.8),sharex=True,sharey=True)
    models=sorted(g.model.unique());short=['DS R1 70B','Devstral','GPT OSS 120B','Granite 4.1','Qwen 27B NT','Qwen 27B T','Qwen 397B T']
    for ax,m,title in zip(axes.flat,models+['mean'],short+['Equal mean']):
        ax._results_panel_label_position=(0,1.2)
        d=g if m=='mean' else g[g.model.eq(m)];means=d.groupby('arm').late_welfare.mean()
        for suffix,color,style,marker in [('no_calculator',TOOLS['control'],'--','s'),('calculator',TOOLS['calculator'],'-','o')]:
            ax.plot([0,1],[means['canonical_'+suffix],means['coalition_'+suffix]],color=color,ls=style,marker=marker,ms=3,lw=1)
        ax.set(title=title,ylim=(-2,64),yticks=[0,30,60],xticks=[0,1],xticklabels=['C','K'],xlim=(-.17,1.17));ax.grid(axis='y');ax.set_axisbelow(True)
    for ax in axes[:,0]:ax.set_ylabel('Welfare (%)')
    keys=[Line2D([],[],color=TOOLS['control'],ls='--',marker='s',label='No calculator'),Line2D([],[],color=TOOLS['calculator'],marker='o',label='Calculator')]
    fig.legend(handles=keys,ncol=2,loc='lower center');fig.subplots_adjust(left=.09,right=.99,top=.85,bottom=.15,wspace=.25,hspace=.45);save(fig,'factorial_per_model')


def selection():
    d=pd.read_csv(DATA.parent/'extended/selection_bootstrap_medoid_selection_frequency.csv').sort_values('medoid_selection_probability',ascending=False).head(15)
    fig,ax=plt.subplots(figsize=(5.7,3.9));v=d.medoid_selection_probability*100
    ax.barh(range(len(d)),v,color='#5B5BD6',height=.6)
    for i,value in enumerate(v):ax.text(value+1,i,f'{value:.1f}',va='center',fontsize=8)
    ax.set(yticks=range(len(d)),yticklabels=[NAMES[m] for m in d.model_slug],xlim=(0,111),xlabel='Inclusion in fixed-five bootstrap sets (%)');ax.invert_yaxis();ax.grid(axis='x');ax.set_axisbelow(True);fig.tight_layout();save(fig,'selection_inclusion_stability')


def main():
    for f in [dynamics,barriers,fischer,comprehension,model_factorial,selection]:f()
    (ROOT/'docs/e031_style_audit.json').write_text(json.dumps(AUDIT,indent=2)+'\n')
    print('PASS: six E031 figure pairs, shared font/palette/width checks')
if __name__=='__main__':main()
