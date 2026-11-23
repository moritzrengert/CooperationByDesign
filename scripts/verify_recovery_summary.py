#!/usr/bin/env python3
"""Check the paired Qwen recovery summaries against group-level outcomes."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('data_dir', type=Path, help='dataset data/thesis directory')
root = parser.parse_args().data_dir / 'compact/qwen_recovery'
with (root / 'group_outcomes.csv').open(newline='') as f:
    groups = list(csv.DictReader(f))
with (root / 'contrasts.csv').open(newline='') as f:
    contrasts = list(csv.DictReader(f))
cells = defaultdict(dict)
for row in groups:
    key = (row['arm'], row['mechanism'], row['condition'])
    group = (row['repetition'], row['chain_id'])
    if group in cells[key]:
        raise AssertionError(('Duplicate group', key, group))
    cells[key][group] = row
for row in contrasts:
    left, right = row['contrast'].split(' - ')
    a = cells[left, row['mechanism'], row['condition']]
    b = cells[right, row['mechanism'], row['condition']]
    if len(a) != 20 or a.keys() != b.keys():
        raise AssertionError(('Unmatched groups', row))
    if any(a[k]['pair_fingerprint'] != b[k]['pair_fingerprint'] for k in a):
        raise AssertionError(('Unmatched fixed-player placement', row))
    delta = mean(float(a[k]['late5_welfare_pct']) - float(b[k]['late5_welfare_pct']) for k in a)
    if abs(delta - float(row['mean_delta'])) > 1e-8:
        raise AssertionError(('Contrast mismatch', row, delta))
if len(contrasts) != 84:
    raise AssertionError(f'Expected 84 contrasts, found {len(contrasts)}')
print('Verified 84 paired recovery contrast means and group matches.')
