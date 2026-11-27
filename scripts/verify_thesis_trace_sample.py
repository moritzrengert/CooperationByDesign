#!/usr/bin/env python3
"""Quickly check the first aligned decision/trace records in every panel."""
import argparse
import gzip
from itertools import zip_longest, islice
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('data_dir', type=Path, help='dataset data/thesis directory')
parser.add_argument('--per-panel', type=int, default=1000)
args = parser.parse_args()
if args.per_panel < 1:
    parser.error('--per-panel must be positive')
manifest = json.loads((args.data_dir / 'traces/manifest.json').read_text())
fields = ['run_id'] + manifest['identity_fields']
total = 0
for panel in manifest['panels']:
    decision_path = args.data_dir / 'decisions' / f'{panel}.jsonl.gz'
    trace_path = args.data_dir / 'traces' / f'{panel}.jsonl.gz'
    count = 0
    with gzip.open(decision_path, 'rt', encoding='utf-8') as decisions, gzip.open(trace_path, 'rt', encoding='utf-8') as traces:
        for decision, trace in islice(zip_longest(decisions, traces), args.per_panel):
            if decision is None or trace is None:
                raise ValueError(f'{panel}: mismatched record counts in sample')
            d, t = json.loads(decision), json.loads(trace)
            if any(d.get(field) != t.get(field) for field in fields):
                raise ValueError(f'{panel}: identity mismatch at record {count + 1}')
            count += 1
    if count != min(args.per_panel, manifest['panels'][panel]['records']):
        raise ValueError(f'{panel}: fewer records than expected in sample')
    total += count
    print(f'{panel}: {count} leading records aligned', flush=True)
print(f'Checked {total} records; this sample does not replace the full trace verifier.')
