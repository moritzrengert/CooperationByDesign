#!/usr/bin/env python3
"""Summarize public-good outcomes from one released decision panel."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('panel', type=Path, help='one thesis/decisions/*.jsonl.gz file')
parser.add_argument('output', type=Path, help='output CSV file')
args = parser.parse_args()
runs = {}
with gzip.open(args.panel, 'rt', encoding='utf-8') as source:
    for line in source:
        row = json.loads(line)
        if row['game'] != 'ro_public_good':
            raise ValueError('This summary applies to the public-good panels only')
        run = runs.setdefault(row['run_id'], {
            'model': row['model'], 'mechanism': row['mechanism'],
            'fixed_count': row.get('fixed_count', 0),
            'fixed_policy': row.get('fixed_policy', 'none'),
            'early': [], 'late': [], 'all': [], 'groups': set(),
            'decisions': 0, 'query_count': 0,
        })
        if row.get('player_type') != 'fixed':
            run['decisions'] += 1
            run['query_count'] += row.get('calculator_query_count', 0) or 0
            run['query_count'] += row.get('policy_simulator_query_count', 0) or 0
        if row['player'] != 1:
            continue
        group = (row.get('repetition'), row.get('chain_id'))
        run['groups'].add(group)
        period = row['generation']
        welfare = row['total_contribution'] / 50
        run['all'].append(welfare)
        if 1 <= period <= 5:
            run['early'].append(welfare)
        if 56 <= period <= 60:
            run['late'].append(welfare)

fields = ['run_id', 'model', 'mechanism', 'fixed_count', 'fixed_policy', 'groups',
          'periods', 'early_welfare', 'late_welfare', 'overall_welfare',
          'decisions', 'query_count']
with args.output.open('w', newline='', encoding='utf-8') as output:
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for run_id, r in sorted(runs.items()):
        if not r['early'] or not r['late']:
            raise ValueError(f'Missing early or late periods: {run_id}')
        writer.writerow(dict(run_id=run_id, model=r['model'], mechanism=r['mechanism'],
            fixed_count=r['fixed_count'], fixed_policy=r['fixed_policy'],
            groups=len(r['groups']), periods=len(r['all']),
            early_welfare=sum(r['early']) / len(r['early']),
            late_welfare=sum(r['late']) / len(r['late']),
            overall_welfare=sum(r['all']) / len(r['all']),
            decisions=r['decisions'], query_count=r['query_count']))
print(f'Wrote {len(runs)} run summaries to {args.output}')
