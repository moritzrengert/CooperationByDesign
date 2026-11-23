"""Render the frozen E040 aggregates using the shared thesis figure style.

Original publication PDFs remain under data/e040/source_figures. This script
changes presentation only, including the original pointwise interval endpoints.
"""
import hashlib
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_style import ROOT, INK, REFERENCE, GRID, TOOLS, COORDINATION, WIDTHS, save
from build_judge_results import NAMES

DATA = ROOT / 'images/results/data/e040'
WIDTHS['e040_human_reliability'] = .95


def stable_save(fig, name):
    export = fig.savefig

    def stable_export(path, *args, **kwargs):
        if str(path).endswith('.pdf'):
            kwargs['metadata'] = {'CreationDate': None, 'ModDate': None}
        return export(path, *args, **kwargs)

    fig.savefig = stable_export
    save(fig, name)


def judge_scores(data):
    fig, axes = plt.subplots(2, 1, figsize=(5.7, 5.7))
    panels = [
        ('Public-good notes', [('note', 'Annotator 1'), ('note', 'Annotator 2')],
         ['Annotator 1', 'Annotator 2']),
        ('Resource explanations', [('fischer_reason', 'Annotator 1'),
                                    ('fischer_reason', 'Annotator 2')],
         ['Annotator 1', 'Annotator 2']),
    ]
    for ax, (title, columns, headers) in zip(axes, panels):
        reports = [data['judge_references'][ref][source] for source, ref in columns]
        values = np.array([[r['macro_f1']] + [np.nan if v['f1'] is None else v['f1']
                                             for v in r['labels']] for r in reports]).T
        palette = plt.get_cmap('cividis').copy()
        palette.set_bad('#F0F0F3')
        im = ax.imshow(values, cmap=palette, vmin=0, vmax=1, aspect='auto', interpolation='nearest')
        for (row, col), value in np.ndenumerate(values):
            label = r'$\mathrm{NA}$' if np.isnan(value) else f'{value:.2f}'
            ax.text(col, row, label, ha='center', va='center', fontsize=9,
                    color='white' if np.isfinite(value) and value < .52 else INK)
        ax.set(title=title, xticks=range(len(headers)), xticklabels=headers)
        ax.set_yticks(range(7), ['Macro-F1'] + [NAMES[v['label']] for v in reports[0]['labels']])
        ax.get_yticklabels()[0].set_weight('bold')
        ax.set_xticks(np.arange(-.5, len(headers), 1), minor=True)
        ax.set_yticks(np.arange(-.5, 7, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1)
        ax.axhline(.5, color='white', lw=4)
        ax.tick_params(which='both', length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=.36, right=.98, top=.95, bottom=.16, hspace=.55)
    bar = fig.colorbar(im, ax=axes, orientation='horizontal', fraction=.035, pad=.12,
                      ticks=[0, .25, .5, .75, 1], aspect=35)
    bar.set_label('F1', labelpad=3)
    stable_save(fig, 'e040_judge_by_human_reference')


def human_agreement(data):
    fig, axes = plt.subplots(2, 1, figsize=(5.7, 4.6))
    segments = [
        ('Both present', COORDINATION['Persisted'], None),
        ('Both absent', COORDINATION['Never proposed'], None),
        ('Both unclear', 'white', '///'),
        ('Disagree', COORDINATION['Later lost'], None),
    ]
    for ax, source, title in zip(axes, ['note', 'fischer_reason'],
                                 ['Short notes', 'Resource explanations']):
        report = data['human_pairs']['Annotator 1|Annotator 2'][source]
        rows = report['labels']
        c = np.array([r['confusion'] for r in rows])
        n = c.sum(axis=(1, 2))
        diagonal = np.trace(c, axis1=1, axis2=2)
        pieces = [c[:, 1, 1], c[:, 0, 0], c[:, 2, 2], n-diagonal]
        left = np.zeros(6)
        for counts, (label, color, hatch) in zip(pieces, segments):
            values = 100 * counts / n
            ax.barh(range(6), values, left=left, height=.64, color=color,
                    hatch=hatch, edgecolor=REFERENCE if hatch else 'white',
                    linewidth=.45, label=label)
            for i, value in enumerate(values):
                if value >= 8:
                    ax.text(left[i]+value/2, i, f'{value:.0f}', ha='center', va='center',
                            fontsize=8, color='white' if label == 'Both present' else INK)
            left += values
        ax.set(title=title, xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
        ax.set_yticks(range(6), [NAMES[r['label']] for r in rows])
        ax.invert_yaxis()
        ax.grid(axis='x')
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
    fig.supxlabel('Shared texts (%)')
    fig.legend(handles=[Patch(facecolor=color, edgecolor=REFERENCE if hatch else color,
                              hatch=hatch, label=label) for label, color, hatch in segments],
               loc='lower center', ncol=2)
    fig.subplots_adjust(left=.35, right=.99, top=.94, bottom=.18, hspace=.55)
    stable_save(fig, 'e040_human_reliability')


def matched_agreement(data):
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.8), sharey=True)
    labels = ['Human 1\nvs human 2', 'Judge\nvs human 1', 'Judge\nvs human 2']
    reports = data['matched_diagnostics']['Annotator 1|Annotator 2']
    for ax, source, title in zip(axes, ['note', 'fischer_reason'],
                                 ['Short notes', 'Resource explanations']):
        rows = [reports[source][key] for key in ['human_pair', 'judge_vs_first', 'judge_vs_second']]
        for j, (metric, label, color) in enumerate([
                ('mean_agreement', 'Mean tag agreement', TOOLS['calculator']),
                ('exact_vector_agreement', 'All six statuses match', REFERENCE)]):
            values = np.array([100*r[metric] for r in rows])
            bounds = np.array([r[metric+'_uncertainty']['interval'] for r in rows])*100
            x = np.arange(3)+(j-.5)*.32
            ax.bar(x, values, width=.29, color=color, label=label,
                   yerr=[values-bounds[:, 0], bounds[:, 1]-values], capsize=2,
                   error_kw={'elinewidth': .8, 'ecolor': INK})
            for pos, value, high in zip(x, values, bounds[:, 1]):
                ax.text(pos, high+2, f'{value:.1f}', ha='center', va='bottom', fontsize=8)
        ax.set(title=title, ylim=(0, 105), yticks=[0, 25, 50, 75, 100],
               xticks=range(3), xticklabels=labels)
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Agreement (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2)
    fig.subplots_adjust(left=.10, right=.99, top=.87, bottom=.27, wspace=.22)
    stable_save(fig, 'e040_matched_human_judge_agreement')


def main():
    paths = list(DATA.rglob('*')) + list((ROOT/'chapters/appendices/tables').glob('*.tex'))
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    data = json.loads((DATA/'plot_data.json').read_text())
    judge_scores(data)
    human_agreement(data)
    matched_agreement(data)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == value for p, value in before.items())
    print('Restyled three figures using plot_style. All source data, original figures, intervals and tables are byte-identical.')


if __name__ == '__main__':
    main()
