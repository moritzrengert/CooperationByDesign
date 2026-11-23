#!/usr/bin/env python3
"""Compare released public-good decisions with the thesis cell summary."""
import argparse
import csv
import gzip
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('data_dir', type=Path, help='dataset data/thesis directory')
root = parser.parse_args().data_dir
with gzip.open(root / 'configurations.jsonl.gz', 'rt', encoding='utf-8') as f:
    configs = {row['run_id']: row for row in map(json.loads, f)}
with (root / 'reference/public_good_cell_metrics.csv').open(newline='') as f:
    reference = list(csv.DictReader(f))


def normalize(name):
    return re.sub(r'[^a-z0-9]+', '', name.lower())


def slug(row):
    name = row['model']
    model = configs[row['run_id']]['model']
    thinking = model.get('extra_body', {}).get('chat_template_kwargs', {}).get('enable_thinking')
    if name.startswith('qwen3.5') and thinking is not None:
        name += '_thinking' if thinking else '_nonthinking'
    return normalize(name)


panels = {'baseline': 'baseline', 'scratchpad': 'scratchpad', 'calculator': 'calculator',
          'one_period': 'simulator_one_period', 'remaining_game': 'simulator_remaining_game'}
checked = 0
with tempfile.TemporaryDirectory() as tmp:
    for arm, panel in panels.items():
        summary = Path(tmp) / (panel + '.csv')
        subprocess.run([sys.executable, str(Path(__file__).with_name('summarize_thesis_decisions.py')),
                        str(root / 'decisions' / (panel + '.jsonl.gz')), str(summary)], check=True)
        with summary.open(newline='') as f:
            rows = list(csv.DictReader(f))
        observed = {}
        for row in rows:
            if int(row['groups']) != 20:
                continue
            key = (slug(row), row['mechanism'], row['fixed_count'], row['fixed_policy'])
            if key in observed:
                raise ValueError(f'Duplicate cell in {panel}: {key}')
            observed[key] = row
        expected = [r for r in reference if r['arm'] == arm]
        for row in expected:
            key = (normalize(row['model_slug']), row['mechanism_key'], row['fixed_count'], row['fixed_policy'])
            actual = observed[key]
            for observed_field, expected_field in (('early_welfare', 'early'),
                    ('late_welfare', 'late'), ('overall_welfare', 'efficiency')):
                if abs(float(actual[observed_field]) - float(row[expected_field])) > 1e-8:
                    raise AssertionError((arm, key, observed_field, actual[observed_field], row[expected_field]))
        checked += len(expected)
        print(f'{arm}: {len(expected)} cells verified', flush=True)
if checked != 987:
    raise AssertionError(f'Expected 987 thesis cells, checked {checked}')
print(f'Verified early, late and overall welfare in {checked} thesis cells.')
