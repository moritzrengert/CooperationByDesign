"""Final thesis figure rendering routines; numeric inputs are released separately."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from build_extended_results import NAMES
from plot_style import ROOT, MECHANISMS as COL, REFERENCE, TOOLS, MODELS, GROWTH, EXAMPLES, save as style_save
DATA = ROOT / 'images/results/data'
OUT = DATA / 'e035'

def save(fig, name):
    """Keep reviewed PDF hashes reproducible by omitting volatile timestamps."""
    export = fig.savefig
    def stable_export(path, *args, **kwargs):
        if Path(path).suffix == '.pdf': kwargs['metadata'] = {'CreationDate': None, 'ModDate': None}
        return export(path, *args, **kwargs)
    fig.savefig = stable_export
    style_save(fig, name)

def bars():
    d = pd.read_csv(OUT / 'baseline_windows.csv')
    fig, axes = plt.subplots(1, 3, figsize=(5.7, 2.65), sharey=True)
    for ax, m in zip(axes, COL):
        for j, metric in enumerate(['first5_pct', 'late5_pct']):
            g = d[d.mechanism.eq(m) & d.metric.eq(metric)].set_index('source').loc[['human', 'llm']]
            v = g['mean'].to_numpy(); x = np.arange(2)+(j-.5)*.34
            ax.bar(x, v, width=.31, color=[REFERENCE, COL[m]], alpha=.48 if j == 0 else .94,
                   hatch='///' if j == 0 else '', label='First five' if j == 0 else 'Final five')
            ax.errorbar(x, v, yerr=[v-g.ci_low, g.ci_high-v], fmt='none', ecolor='#1C2024', lw=.8, capsize=2)
        ax.set(title=m.upper(), xticks=[0, 1], xticklabels=['Humans', 'Agents'], ylim=(0, 105))
        ax.grid(axis='y'); ax.set_axisbelow(True)
    axes[0].set_ylabel('Contribution (%)'); h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2); fig.subplots_adjust(left=.11, right=.99, bottom=.15, top=.82, wspace=.15)
    save(fig, 'human_windows_bars')
    d = pd.read_csv(OUT / 'scratchpad_regimes.csv'); policies = ['none', 'always_cooperate', 'always_free_ride']
    fig, ax = plt.subplots(figsize=(4.7, 2.65))
    for i, m in enumerate(COL):
        g = d[d.mechanism.eq(m)].set_index('policy').loc[policies]; v = g['mean'].to_numpy()
        ax.bar(np.arange(3)+(i-1)*.24, v, width=.21, color=COL[m], label=m.upper(),
               yerr=[v-g.ci_low, g.ci_high-v], capsize=2, error_kw={'elinewidth': .8, 'ecolor': '#1C2024'})
    ax.axhline(0, color=REFERENCE, lw=.7); ax.set(xticks=range(3), xticklabels=['No fixed\nplayers', 'Fixed\ncontributors', 'Fixed\nfree riders'], ylabel='Scratchpad welfare change (pp)')
    ax.grid(axis='y'); ax.set_axisbelow(True); ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.2)); fig.tight_layout()
    save(fig, 'scratchpad_regime_bars')
    d = pd.read_csv(OUT / 'calculator_uptake.csv'); d = d[d.band.eq('all')].sort_values('mean'); v = d['mean'].to_numpy()
    fig, ax = plt.subplots(figsize=(5.1, 2.65))
    ax.barh(range(7), v, color=TOOLS['calculator'], height=.55, xerr=[v-d.ci_low, d.ci_high-v], capsize=2, error_kw={'elinewidth': .8, 'ecolor': '#1C2024'})
    for i, row in enumerate(d.itertuples()): ax.text(row.ci_high+.8, i, f'{row.mean:.2f}', va='center', fontsize=8)
    ax.set(yticks=range(7), yticklabels=[NAMES[m] for m in d.model], xlabel='Decisions with a calculator query (%)', xlim=(0, 56))
    ax.grid(axis='x'); ax.set_axisbelow(True); fig.tight_layout(); save(fig, 'calculator_uptake_models')

def lines():
    d = pd.read_csv(OUT / 'fixed_free_riders.csv'); fig, ax = plt.subplots(figsize=(5.7, 2.65))
    for m in COL:
        g = d[d.mechanism.eq(m)].sort_values('fixed_count')
        ax.plot(g.fixed_count, g['mean'], 'o-', color=COL[m], ms=4, label=m.upper())
        ax.fill_between(g.fixed_count, g.ci_low, g.ci_high, color=COL[m], alpha=.14, lw=0)
    ax.set(xticks=[0, 1, 2, 3], ylim=(0, 103), xlabel='Number of fixed free riders', ylabel='Remaining-agent contribution (%)')
    ax.grid(axis='y'); ax.set_axisbelow(True); ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.2)); fig.tight_layout(); save(fig, 'fixed_defector_response_intervals')
    d = pd.read_csv(OUT / 'factorial_means.csv'); styles = [('no_calculator', TOOLS['control'], '--', 's', -.03, 'No calculator'), ('calculator', TOOLS['calculator'], '-', 'o', .03, 'Calculator')]
    for per_model in [False, True]:
        if per_model:
            fig, axes = plt.subplots(2, 4, figsize=(5.7, 3.9), sharex=True, sharey=True)
            models = sorted(set(d.model)-{'equal_seven'})+['equal_seven']
            titles = ['DS R1 70B', 'Devstral', 'GPT OSS 120B', 'Granite 4.1', 'Qwen 27B NT', 'Qwen 27B T', 'Qwen 397B T', 'Equal mean']
        else:
            fig, ax = plt.subplots(figsize=(3.0, 2.65)); axes = np.array([ax]); models = ['equal_seven']; titles = ['']
        for ax, model, title in zip(axes.flat, models, titles):
            ax._results_panel_label_position = (0, 1.18)
            for suffix, color, ls, marker, offset, label in styles:
                g = d[d.model.eq(model)].set_index('arm').loc[['canonical_'+suffix, 'coalition_'+suffix]]
                v = g['mean'].to_numpy()
                ax.errorbar(np.arange(2)+offset, v, yerr=[v-g.ci_low, g.ci_high-v], fmt=marker, ls=ls, color=color, capsize=2, ms=3.5, lw=1, label=label)
            ax.set(title=title, xticks=[0, 1], xticklabels=['C', 'K'] if per_model else ['Canonical\nexamples', 'Coalition\nexamples'], ylim=(-2, 64), yticks=[0, 30, 60], xlim=(-.18, 1.18))
            ax.grid(axis='y'); ax.set_axisbelow(True)
        if per_model:
            for ax in axes[:, 0]: ax.set_ylabel('Welfare (%)')
            fig.subplots_adjust(left=.09, right=.99, top=.87, bottom=.15, hspace=.45, wspace=.25)
            fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=2, loc='lower center')
        else:
            axes[0].set_ylabel('Late whole-group welfare (%)'); axes[0].legend(loc='upper left', fontsize=8); fig.tight_layout()
        save(fig, 'factorial_per_model' if per_model else 'factorial_interaction')
    d = pd.read_csv(DATA / 'extended/fischer_trajectories.csv'); fig, axes = plt.subplots(2, 2, figsize=(5.7, 4.4), sharex=True)
    for j, model in enumerate(['20b', '120b']):
        for treatment, ls in [('FAST', '-'), ('SLOW', '--'), ('RESTART', ':')]:
            color = GROWTH[treatment]
            for prompt, marker in [('neutral', 'o'), ('ethics', 's')]:
                g = d[d.condition.eq(f'gpt_oss_{model}_{prompt}_generation_hidden') & d.treatment.eq(treatment)].sort_values('generation')
                for i, metric in enumerate(['mean_extraction', 'mean_reserve']):
                    axes[i, j].plot(g.generation, g[metric], color=color, ls=ls, marker=marker, ms=3.5, markerfacecolor=color if prompt == 'neutral' else 'white', label=treatment.title()+', '+prompt)
                    axes[i, j].fill_between(g.generation, g[metric+'_ci_low'], g[metric+'_ci_high'], color=color, alpha=.10, lw=0)
        axes[0, j].set(title='GPT OSS '+model.upper(), ylim=(0, 8)); axes[0, j].axhline(3, color=REFERENCE, ls=':', lw=.8)
        reserve_max = d[d.condition.str.endswith('generation_hidden')].mean_reserve_ci_high.max()
        axes[1, j].set(xticks=[1, 2, 3, 4], xlabel='Generation', ylim=(0, 1.02*reserve_max))
    for ax in axes.flat: ax.grid(axis='y'); ax.set_axisbelow(True)
    axes[0, 0].set_ylabel('Mean extraction effort'); axes[1, 0].set_ylabel('Mean entering reserve')
    fig.legend(*axes[0, 1].get_legend_handles_labels(), ncol=3, loc='lower center'); fig.subplots_adjust(left=.13, right=.99, top=.92, bottom=.19, wspace=.27, hspace=.28)
    save(fig, 'fischer_extraction_reserves')

def distributions():
    d = pd.read_csv(DATA / 'extended/baseline_group_metrics.csv'); d = d[d.source.eq('llm')]
    s = pd.read_csv(DATA / 'extended/derived/baseline_summary.csv').set_index('mechanism')
    values = [d[d.mechanism_key.eq(m)].late5_pct.to_numpy() for m in COL]
    fig, ax = plt.subplots(figsize=(4.3, 2.65))
    parts = ax.violinplot(values, positions=[1, 2, 3], showextrema=False, widths=.75)
    for body, m, v in zip(parts['bodies'], COL, values):
        body.set_facecolor(COL[m]); body.set_alpha(.22)
        ys = body.get_paths()[0].vertices[:, 1]
        assert ys.min() >= min(v)-1e-8 and ys.max() <= max(v)+1e-8
    ax.boxplot(values, positions=[1, 2, 3], widths=.18, showfliers=False, medianprops={'color': '#1C2024'}, whiskerprops={'color': REFERENCE}, boxprops={'color': REFERENCE})
    for i, m in enumerate(COL, 1):
        r = s.loc[m]; ax.errorbar(i+.19, r['mean'], yerr=[[r['mean']-r.ci_low], [r.ci_high-r['mean']]], fmt='D', ms=4, color=COL[m], capsize=2, lw=1, zorder=5)
    ax.set(xticks=[1, 2, 3], xticklabels=[m.upper() for m in COL], ylim=(-4, 104), ylabel='Late whole-group welfare (%)')
    ax.grid(axis='y'); ax.set_axisbelow(True); fig.tight_layout(); save(fig, 'baseline_group_distributions')

def supplementary_figures():
    d = pd.read_csv(OUT / 'factorial_dynamics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.7), sharey=True)
    for arm in ['canonical_no_calculator', 'canonical_calculator', 'coalition_no_calculator', 'coalition_calculator']:
        color = EXAMPLES[arm.split('_')[0]]
        ls = '-' if arm.endswith('no_calculator') else '--'
        label = arm.replace('_no_calculator', '').replace('_calculator', ' + calc.').title()
        for ax, metric in zip(axes, ['ever', 'full']):
            g = d[d.arm.eq(arm) & d.metric.eq(metric)].sort_values('period')
            ax.plot(g.period, g['mean'], color=color, ls=ls, label=label, lw=1.1)
            ax.fill_between(g.period, g.ci_low, g.ci_high, color=color, alpha=.10, lw=0)
    for ax, title in zip(axes, ['Ever reached full provision', 'Currently at full provision']):
        ax.set(title=title, xlim=(1, 60), ylim=(0, 104), xlabel='Period', xticks=[1, 20, 40, 60]); ax.grid(axis='y'); ax.set_axisbelow(True)
    axes[0].set_ylabel('Groups (%)'); fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2)
    fig.subplots_adjust(left=.1, right=.99, top=.86, bottom=.3, wspace=.18); save(fig, 'factorial_coordination_dynamics')
    d = pd.read_csv(DATA / 'e031/derived/fischer_objectives.csv'); trajectory = pd.read_csv(DATA / 'extended/fischer_trajectories.csv')
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.85), sharey=True)
    for ax, treatment in zip(axes, ['FAST', 'SLOW']):
        for model in ['20B', '120B']:
            g = d[d.treatment.eq(treatment) & d.condition.str.contains(model.lower()) & d.condition.str.endswith('hidden')].set_index('condition')
            a, b = [g.loc[f'gpt_oss_{model.lower()}_{p}_generation_hidden'] for p in ['neutral', 'ethics']]
            ax.annotate('', xy=(b.reserve4, b.income_pct), xytext=(a.reserve4, a.income_pct), arrowprops=dict(arrowstyle='->', color=MODELS[model], lw=1.1))
            for row, marker, filled in [(a, 'o', True), (b, 's', False)]:
                r = trajectory[trajectory.condition.eq(row.name) & trajectory.treatment.eq(treatment) & trajectory.generation.eq(4)].iloc[0]
                ax.errorbar(row.reserve4, row.income_pct, xerr=[[row.reserve4-r.mean_reserve_ci_low], [r.mean_reserve_ci_high-row.reserve4]], yerr=[[row.income_pct-row.ci_low], [row.ci_high-row.income_pct]], fmt=marker, ms=5, color=MODELS[model], mfc=MODELS[model] if filled else 'white', capsize=2, lw=.8)
        ax.set(title=treatment.title()+' growth', xlabel='Generation-4 entering reserve', ylim=(0, 104)); ax.axhline(100, color=REFERENCE, ls=':', lw=.8); ax.grid(axis='y'); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=MODELS[m], label='GPT OSS '+m) for m in ['20B', '120B']]+[Line2D([], [], ls='', marker='o', color=REFERENCE, label='Neutral'), Line2D([], [], ls='', marker='s', mfc='white', color=REFERENCE, label='Ethics')]
    axes[0].set_ylabel('Resource income (% of joint optimum)'); fig.legend(handles=handles, loc='lower center', ncol=2)
    fig.subplots_adjust(left=.13, right=.99, top=.88, bottom=.3, wspace=.19); save(fig, 'fischer_income_stock')
    d = pd.read_csv(DATA / 'extended/profile_summary_22.csv')
    metrics = ['Baseline welfare', 'Supportive partners', 'Viable coalition', 'Protective withdrawal', 'Comprehension']
    labels = ['All-period\nbaseline welfare', 'Supportive\npartners', 'Viable\ncoalition', 'Withdrawal\nat k = 3', 'Rule\ncomprehension']
    theta = np.linspace(0, 2*np.pi, 5, endpoint=False); angles = np.r_[theta, theta[0]]
    fig, ax = plt.subplots(figsize=(5.1, 4.1), subplot_kw={'projection': 'polar'})
    for m, ls in zip(COL, ['-', '--', '-.']):
        g = d[d.mechanism_key.eq(m)].set_index('metric_label').loc[metrics]
        close = lambda x: np.r_[x.to_numpy(), x.iloc[0]]
        ax.plot(angles, close(g['mean']), ls=ls, color=COL[m], lw=1.5, label=m.upper())
        ax.fill_between(angles, close(g.ci95_low), close(g.ci95_high), color=COL[m], alpha=.12, lw=0)
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1); ax.set_ylim(0, 1)
    ax.set_yticks([.25, .5, .75, 1], ['25', '50', '75', '100']); ax.set_rlabel_position(25); ax.set_xticks(theta, labels); ax.tick_params(axis='x', pad=16); ax.spines['polar'].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=3); fig.subplots_adjust(left=.19, right=.82, top=.88, bottom=.23); save(fig, 'mechanism_profile_radar')


def write_tabular(name, columns, header, rows):
    """Import the complete alignment; file hooks must not run between rows."""
    text = (r'\begin{tabular}{@{}'+columns+r'@{}}'+'\n'+r'\toprule'+'\n'+header+
            r' \\'+'\n'+r'\midrule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
    (ROOT / 'chapters/appendices' / name).write_text(text)


def tables():
    d = pd.read_csv(OUT / 'baseline_windows.csv'); rows = []
    for m in COL:
        g = d[d.source.eq('llm') & d.mechanism.eq(m)].set_index('metric')
        vals = [f"\\({g.loc[k, 'mean']:.1f}\\;[{g.loc[k, 'ci_low']:.1f},{g.loc[k, 'ci_high']:.1f}]\\)" for k in ['first5_pct', 'late5_pct', 'change_pp', 'full_final_pct']]
        rows.append('\\gls{'+m.upper()+'} & '+' & '.join(vals)+r' \\')
    write_tabular('e035_baseline_intervals.tex', 'lrrrr',
                  'Mechanism & First five & Final five & Change & Full final five', rows)
    d = pd.read_csv(OUT / 'scratchpad_regimes.csv'); rows = []
    for r in d.itertuples():
        label = {'none': 'No fixed players', 'always_cooperate': 'Fixed contributors', 'always_free_ride': 'Fixed free riders'}[r.policy]
        rows.append(r'\gls{'+r.mechanism.upper()+'} & '+label+r' & \('+f'{r.mean:+.2f}'+r'\;['+f'{r.ci_low:.2f},{r.ci_high:.2f}'+r']\) \\')
    write_tabular('e035_scratchpad_intervals.tex', 'llr',
                  r'Mechanism & Partner regime & Change [\(95\%\) interval], pp', rows)
    d = pd.read_csv(DATA / 'e031/derived/factorial_summary.csv'); rows = []
    for arm, label in [('canonical_no_calculator', 'Canonical'), ('canonical_calculator', 'Canonical + calc.'), ('coalition_no_calculator', 'Coalition'), ('coalition_calculator', 'Coalition + calc.')]:
        g = d[d.panel.eq('all_seven') & d.arm.eq(arm)].set_index('metric')
        vals = [f"\\({g.loc[k, 'mean']:.1f}\\;[{g.loc[k, 'ci_low']:.1f},{g.loc[k, 'ci_high']:.1f}]\\)" for k in ['barrier1_rate', 'barrier2_rate', 'barrier3_rate']]
        rows.append(label+' & '+' & '.join(vals)+r' \\')
    write_tabular('e035_barrier_intervals.tex', 'lrrr',
                  'Example/calculator condition & One player & Two players & Three players', rows)
    d = pd.read_csv(OUT / 'calculator_uptake.csv'); rows = []
    short = {'deepseek_r1_distill_llama_70b_fp8': 'DS R1 70B', 'devstral_small_2505': 'Devstral', 'granite_4_1_30b': 'Granite 4.1', 'qwen3_5_27b_nonthinking': 'Qwen 27B NT', 'qwen3_5_27b_thinking': 'Qwen 27B T', 'qwen3_5_397b_a17b_fp8_thinking': 'Qwen 397B T'}
    for model in sorted(d.model.unique()):
        g = d[d.model.eq(model)].set_index('band')
        vals = [f"\\({g.loc[k, 'mean']:.2f}\\;[{g.loc[k, 'ci_low']:.2f},{g.loc[k, 'ci_high']:.2f}]\\)" for k in ['all', 'early', 'middle', 'late']]
        rows.append(short.get(model, NAMES[model])+' & '+' & '.join(vals)+r' \\')
    write_tabular('e035_uptake_intervals.tex', 'lrrrr',
                  r'Configuration & All periods & \(1\)--\(10\) & \(11\)--\(50\) & \(51\)--\(60\)', rows)
