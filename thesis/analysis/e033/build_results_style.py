"""Final presentation pass: preserve every bundled source/statistical file.

Run after numerical builders. Existing builder routines may calculate summaries
in memory, but attempted table writes are checked against frozen exports and
suppressed. Only figures and the separate presentation audit are written.
"""
import hashlib
import io
from unittest.mock import patch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import build_extended_results as ext
import build_results_visual_design as design
from plot_style import ROOT, MODELS, REFERENCE, save, write_audit
COL=ext.COL; MECH=ext.MECH
DATA=ROOT/'images/results/data'


def fischer_panels():
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.8))
    d = pd.read_csv(DATA/'resource_neutral.csv')
    ax = axes[0]
    for j, (key, label, color) in enumerate([
        ('human', 'Humans', REFERENCE), ('neutral_20b', 'GPT OSS 20B', MODELS['20B']),
        ('neutral_120b', 'GPT OSS 120B', MODELS['120B'])]):
        v = d[key].to_numpy()
        err = None if key == 'human' else [v-d['low_'+key.split('_')[1]], d['high_'+key.split('_')[1]]-v]
        ax.bar(np.arange(3)+(j-1)*.24, v, width=.21, color=color, label=label,
               yerr=err, capsize=2, error_kw={'elinewidth': .9})
    ax.axhline(3, color=REFERENCE, ls='--', lw=.8)
    ax.axhline(6, color=REFERENCE, ls=':', lw=.8)
    ax.set(ylim=(0, 8), ylabel='Mean extraction effort', title='Neutral instructions')
    ax = axes[1]
    d = pd.read_csv(DATA/'extended/derived/fischer_ethics_contrasts.csv')
    for j, model in enumerate(['20B', '120B']):
        x = d[d.pair_label.str.startswith(model)].set_index('treatment').loc[['FAST', 'SLOW', 'RESTART']]
        v = x.estimate.to_numpy()
        ax.bar(np.arange(3)+(j-.5)*.32, v, width=.29, color=MODELS[model],
               yerr=[v-x.ci_low, x.ci_high-v], capsize=2, error_kw={'elinewidth': .9})
    ax.axhline(0, color=REFERENCE, lw=.8)
    ax.set(ylim=(-6.2, .2), ylabel='Ethics minus neutral effort', title='Ethics framing effect')
    for ax in axes:
        ax.set_xticks(range(3), ['Fast', 'Slow', 'Restart'])
        design.zero_grid(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
    fig.subplots_adjust(left=.10, right=.99, bottom=.16, top=.77, wspace=.47)
    save(fig, 'fischer_prompt_panels')


def recovery_horizon():
    e = pd.read_csv(DATA/'recovery_v2/contrasts.csv')
    e = e[e.contrast.eq('remaining_game - one_period')]
    conditions = ['base']+[f'fixed{k}_always_{policy}' for policy in ['cooperate', 'free_ride'] for k in [1, 2, 3]]
    labels = ['No fixed players', 'One contributor', 'Two contributors', 'Three contributors', 'One free rider', 'Two free riders', 'Three free riders']
    limit = 5*np.ceil(max(e.ci_low.abs().max(), e.ci_high.abs().max())/5)
    fig, axes = plt.subplots(1, 3, figsize=(5.8, 3.1), sharey=True)
    for ax, m in zip(axes, MECH):
        x = e[e.mechanism.eq(m)].set_index('condition').loc[conditions]; v = x.mean_delta.to_numpy()
        ax.errorbar(v, range(7), xerr=[v-x.ci_low, x.ci_high-v], fmt='o', color=COL[m], capsize=2, ms=3)
        ax.axvline(0, color=REFERENCE, ls='--', lw=.8)
        ax.set(title=m.upper(), xlim=(-limit, limit), xticks=[-limit, 0, limit]); design.zero_grid(ax, 'x')
    axes[0].set_yticks(range(7), labels); axes[0].invert_yaxis()
    fig.supxlabel('Remaining game minus one period welfare (pp)')
    fig.subplots_adjust(left=.3, right=.99, top=.88, bottom=.18, wspace=.3)
    save(fig, 'qwen_recovery_horizon')


def main():
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.rglob('*') if p.is_file()}
    original_csv = pd.DataFrame.to_csv

    def frozen_csv(frame, path=None, *args, **kwargs):
        # Validate a builder's recomputation without rewriting the frozen table.
        assert path is not None, 'Unexpected in-memory CSV request'
        text = original_csv(frame, None, *args, **kwargs)
        expected = pd.read_csv(path)
        actual = pd.read_csv(io.StringIO(text))
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-10, atol=1e-10)

    with patch.object(pd.DataFrame, 'to_csv', frozen_csv):
        models = ext.baseline()
        ext.profiles(); ext.fischer(); ext.comprehension(models)
        ext.tool_comparisons(); ext.selection(); ext.aid_grid(); ext.human_learning()
    design.main()
    fischer_panels(); recovery_horizon()
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.rglob('*') if p.is_file()}
    write_audit()
    print(f'PASS: {len(before)} frozen files unchanged; shared styles and intended physical widths exported')


if __name__ == '__main__':
    main()
