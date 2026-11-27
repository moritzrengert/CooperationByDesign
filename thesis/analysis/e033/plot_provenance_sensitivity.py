"""Compact E037 sensitivity display; all original figures remain unchanged."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from plot_style import ROOT, MECHANISMS, REFERENCE, save, AUDIT


def main():
    d = pd.read_csv(ROOT/'images/results/data/e037/outcomes.csv')
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.25), layout='constrained')
    panels = [(['baseline_vcm', 'baseline_sccm', 'baseline_ccm'], ['VCM', 'SCCM', 'CCM'], 'Baseline welfare (%)'),
              ([f'ccm_free_riders_{k}' for k in [1, 2, 3]], ['1 rider', '2 riders', '3 riders'], 'CCM adaptive contribution (%)')]
    for ax, (names, labels, ylabel) in zip(axes, panels):
        for i, name in enumerate(names):
            color = MECHANISMS[name.split('_')[-1]] if name.startswith('baseline') else MECHANISMS['ccm']
            for j, panel in enumerate(['full', 'exclude_qwen27_thinking']):
                r = d[d.comparison.eq(name) & d.panel.eq(panel)].iloc[0]
                x = i + (j-.5)*.32
                ax.bar(x, r['mean'], width=.28, color=color, alpha=1 if j == 0 else .35,
                       edgecolor=color, hatch=None if j == 0 else '///', linewidth=.6)
                ax.errorbar(x, r['mean'], yerr=[[r['mean']-r.ci_low], [r.ci_high-r['mean']]],
                            color=REFERENCE, fmt='none', capsize=2, elinewidth=.7)
        ax.set_xticks(range(3), labels)
        ax.set_ylim(0, 100 if names[0].startswith('baseline') else 55)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=.5)
        ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=REFERENCE, label='All 19 configurations'),
                        Patch(facecolor=REFERENCE, alpha=.35, hatch='///', label='Exclude Qwen 27B T (18)')],
               loc='lower center', bbox_to_anchor=(.5, -.16), ncol=2)
    original = fig.savefig
    def stable(path, *args, **kwargs):
        if Path(path).suffix == '.pdf':
            kwargs['metadata'] = {'CreationDate': None, 'ModDate': None}
        return original(path, *args, **kwargs)
    fig.savefig = stable
    save(fig, 'provenance_sensitivity')
    (ROOT/'docs/e037_style_audit.json').write_text(json.dumps(AUDIT, indent=2)+'\n')


if __name__ == '__main__':
    main()
