#!/usr/bin/env python3
"""Validate the released decision files, configurations, and resource payoffs."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('data_dir', type=Path, help='dataset data/thesis directory')
root = parser.parse_args().data_dir
manifest = json.loads((root / 'decisions/manifest.json').read_text())
runs = {row['run_id']: row for row in manifest['runs']}
if len(runs) != 1192 or len(runs) != len(manifest['runs']):
    raise AssertionError('Unexpected or duplicate manifest runs')
with gzip.open(root / 'configurations.jsonl.gz', 'rt', encoding='utf-8') as f:
    configs = [json.loads(line) for line in f]
if len(configs) != len(runs) or {r['run_id'] for r in configs} != set(runs):
    raise AssertionError('Configuration and decision manifests differ')
allowed = set(manifest['fields']) | {'run_id'}
for config in configs:
    if config['panel'] != runs[config['run_id']]['panel']:
        raise AssertionError('Configuration panel mismatch')
    encoded = json.dumps(config)
    if any(s in encoded for s in ('/scratch/', '/home/', '/workspace/', 'api_key', 'base_url', 'session_id')):
        raise AssertionError('Unexpected infrastructure field in configuration')

sampled = 0
for panel in sorted({row['panel'] for row in runs.values()}):
    counts = Counter()
    with gzip.open(root / 'decisions' / (panel + '.jsonl.gz'), 'rt', encoding='utf-8') as f:
        for number, line in enumerate(f):
            row = json.loads(line)
            run_id = row['run_id']
            if run_id not in runs or runs[run_id]['panel'] != panel or not set(row) <= allowed:
                raise AssertionError(('Invalid record', panel, number))
            counts[run_id] += 1
            if number % 997 == 0 and row['game'] == 'ro_public_good':
                expected = 10 - row['implemented_contribution'] + 0.4 * row['total_contribution']
                if not math.isclose(row['payoff'], expected, abs_tol=1e-8):
                    raise AssertionError(('Public-good payoff', panel, number))
                sampled += 1
    expected = {key: value['rows'] for key, value in runs.items() if value['panel'] == panel}
    if counts != expected:
        raise AssertionError(('Run counts differ', panel))
    print(f'{panel}: {len(counts)} runs, {sum(counts.values())} records', flush=True)

count = 0
with gzip.open(root / 'compact/fischer_decisions.csv.gz', 'rt', newline='', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        effort = int(row['implemented_choice'])
        others = int(row['other_actual_sum'])
        total = effort + others
        production = 0.6 * total if total <= 9 else 8.1 - 0.3 * total
        payoff = 0.0 if total == 0 else effort / total * production * float(row['reserve'])
        bonus = max(0, 20 - abs(int(row['prediction']) - others))
        if not math.isclose(payoff, float(row['payoff']), abs_tol=1e-8):
            raise AssertionError(('Resource payoff', count))
        if bonus != int(row['prediction_bonus']) or not math.isclose(payoff + bonus, float(row['total_payoff']), abs_tol=1e-8):
            raise AssertionError(('Resource total payoff', count))
        count += 1
if count != 17280:
    raise AssertionError(f'Unexpected resource decision count: {count}')
print(f'Verified {sampled} sampled public-good payoffs and {count} resource-game payoffs.')
