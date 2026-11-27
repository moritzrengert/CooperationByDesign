"""Write complete E037 table environments; never import rows inside alignments."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'images/results/data/e037'
OUT = ROOT/'chapters/appendices'


def write(name, columns, header, rows):
    text = '\\begin{tabular}{'+columns+'}\n\\toprule\n'+header+'\\\\\n\\midrule\n'
    text += '\n'.join(row+'\\\\' for row in rows)
    text += '\n\\bottomrule\n\\end{tabular}\n'
    (OUT/name).write_text(text)


def math(value):
    return f'\\({value:.2f}\\)'


def interval(low, high):
    return f'\\([{low:.2f},{high:.2f}]\\)'


def main():
    outcomes = pd.read_csv(DATA/'outcomes.csv')
    names = {'baseline_vcm':'VCM baseline', 'baseline_sccm':'SCCM baseline', 'baseline_ccm':'CCM baseline',
             'ccm_free_riders_1':'CCM, 1 rider', 'ccm_free_riders_2':'CCM, 2 riders', 'ccm_free_riders_3':'CCM, 3 riders',
             'baseline_ccm_minus_vcm':'CCM minus VCM', 'baseline_ccm_minus_sccm':'CCM minus SCCM'}
    rows = []
    for r in outcomes.itertuples():
        label = 'Full' if r.panel == 'full' else 'Exclusion'
        rows.append(' & '.join([label, names[r.comparison], math(r.mean), interval(r.ci_low,r.ci_high), math(r.group_sd), math(r.model_sd)]))
    write('e037_outcomes.tex', '@{}llrrrr@{}', 'Panel & Outcome & Mean & \\(95\\%\\) interval & Group SD & Model SD', rows)
    horizon = pd.read_csv(DATA/'horizon.csv')
    full = horizon[horizon.panel.eq('full')].set_index(['mechanism', 'fixed_count', 'fixed_policy'])
    rows = []
    for r in horizon[horizon.panel.eq('exclude_qwen27_thinking')].itertuples():
        f = full.loc[(r.mechanism, r.fixed_count, r.fixed_policy)]
        partner = 'None' if r.fixed_count == 0 else f'{r.fixed_count} '+('contributors' if r.fixed_policy == 'always_cooperate' else 'riders')
        rows.append(' & '.join([r.mechanism.upper(), partner, math(f['mean']), math(r.mean), interval(r.ci_low,r.ci_high), interval(r.simultaneous_low,r.simultaneous_high)]))
    write('e037_horizon.tex', '@{}llrrrr@{}', 'Game & Partners & Full & Exclusion & Pointwise interval & Simultaneous interval', rows)
    memory = pd.read_csv(DATA/'memory.csv')
    full = memory[memory.panel.eq('full')].set_index(['mechanism','fixed_policy'])
    rows = []
    for r in memory[memory.panel.eq('exclude_qwen27_thinking')].itertuples():
        partner = {'none':'None','always_cooperate':'Contributors','always_free_ride':'Free riders'}[r.fixed_policy]
        rows.append(' & '.join([r.mechanism.upper(), partner, math(full.loc[(r.mechanism,r.fixed_policy),'mean']), math(r.mean), interval(r.ci_low,r.ci_high), f'{r.n_positive_models}/{r.n_negative_models}']))
    write('e037_memory.tex', '@{}llrrrr@{}', 'Game & Partners & Full & Exclusion & \\(95\\%\\) interval & Models \\(+/-\\)', rows)


if __name__ == '__main__':
    main()
