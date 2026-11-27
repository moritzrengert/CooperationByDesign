#!/usr/bin/env python3
"""Rebuild and check de-identified group summaries from official HeiDATA Data.zip."""
import argparse
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE_SHA256 = '851ac8370cf52205fb382d9197e085e138ecfae52a2dafea117e8665eab38682'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True, help='official HeiDATA Data.zip')
    p.add_argument('--dataset', type=Path, required=True, help='released dataset root, for comparison')
    p.add_argument('--output', type=Path, required=True, help='new anonymized CSV outside dataset')
    a = p.parse_args()
    if a.output.resolve().is_relative_to(a.dataset.resolve()):
        p.error('output must be outside the dataset')
    if hashlib.sha256(a.archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        p.error('archive checksum differs from HeiDATA version 1.2; verify source and version')
    with zipfile.ZipFile(a.archive) as archive, archive.open('Data/data.dta') as source:
        raw = pd.read_stata(source, convert_categoricals=False)
    selected = raw.loc[raw['treatment'].isin(['VCM04', 'SCCM', 'CCM04']) &
        (raw['EfficiencyFactor'] - 0.4).abs().lt(1e-6),
        ['treatment', 'sessionstamp', 'groupid', 'Period', 'CurrentContribution', 'Endowment']].copy()
    if 'type' in raw.columns:
        selected = selected.loc[raw.loc[selected.index, 'type'].isna()]
    selected['mechanism_key'] = selected['treatment'].map({'VCM04': 'vcm', 'SCCM': 'sccm', 'CCM04': 'ccm'})
    selected['pct'] = (selected['CurrentContribution'] / selected['Endowment']).clip(0, 1) * 100
    if selected[['sessionstamp', 'groupid', 'Period', 'pct']].isna().any().any():
        raise ValueError('Missing group, period, or contribution values')
    group_period = selected.groupby(['mechanism_key', 'sessionstamp', 'groupid', 'Period'], dropna=False)['pct'].mean().reset_index()
    periods = group_period.pivot(index=['mechanism_key', 'sessionstamp', 'groupid'], columns='Period', values='pct').reindex(columns=range(1, 61))
    if periods.isna().any().any(): raise ValueError('Incomplete 60-period human group')
    out = pd.DataFrame({'first5_pct': periods.loc[:, 1:5].mean(axis=1), 'late5_pct': periods.loc[:, 56:60].mean(axis=1)})
    out['change_pp'] = out['late5_pct'] - out['first5_pct']
    out = out.reset_index()[['mechanism_key', 'first5_pct', 'late5_pct', 'change_pp']]
    reference = pd.read_csv(a.dataset / 'data/thesis/extended/human_group_metrics.csv')
    cols = ['first5_pct', 'late5_pct', 'change_pp']
    for mechanism, count in [('vcm', 7), ('sccm', 8), ('ccm', 8)]:
        actual = out[out.mechanism_key == mechanism].sort_values(cols)[cols].to_numpy()
        expected = reference[reference.mechanism_key == mechanism].sort_values(cols)[cols].to_numpy()
        if actual.shape != (count, 3) or actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0, atol=1e-9):
            raise ValueError(f'{mechanism} does not match the released group summaries')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)
    print('Verified all 23 de-identified group summaries against the release:', a.output)


if __name__ == '__main__': main()
