#!/usr/bin/env python3
"""Extract one released decision run for the per-run metrics pipeline."""
import argparse
import gzip
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('panel', type=Path, help='released decisions/*.jsonl.gz panel')
parser.add_argument('run_id', help='run identifier in the panel manifest')
parser.add_argument('output', type=Path, help='destination ending in results.jsonl')
args = parser.parse_args()
if args.output.name != 'results.jsonl':
    parser.error('output must be named results.jsonl')
manifest_path = args.panel.parent / 'manifest.json'
manifest = json.loads(manifest_path.read_text())
# Validate identity and count before leaving a usable-looking output behind.
panel = args.panel.name.removesuffix('.jsonl.gz')
runs = {r['run_id']: r['rows'] for r in manifest['runs'] if r['panel'] == panel}
if args.run_id not in runs:
    parser.error('run_id not found in panel manifest')
args.output.parent.mkdir(parents=True, exist_ok=True)
tmp = args.output.with_suffix('.jsonl.tmp')
count = 0
try:
    with gzip.open(args.panel, 'rt', encoding='utf-8') as source, tmp.open('w', encoding='utf-8') as target:
        for line in source:
            if json.loads(line).get('run_id') == args.run_id:
                target.write(line)
                count += 1
    if count != runs[args.run_id]:
        raise ValueError(f'Expected {runs[args.run_id]} records; found {count}')
    tmp.replace(args.output)
finally:
    tmp.unlink(missing_ok=True)
print(f'Extracted {count} records for {args.run_id} to {args.output}')
