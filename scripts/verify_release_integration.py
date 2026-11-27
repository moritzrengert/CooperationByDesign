#!/usr/bin/env python3
"""Verify released configuration coverage and historical source object integrity."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);a=p.parse_args();root=a.dataset/'data/thesis'
manifest=json.loads((root/'decisions/manifest.json').read_text())
with gzip.open(root/'configurations.jsonl.gz','rt') as f: configs=list(map(json.loads,f))
ids=[r['run_id'] for r in configs]; expected={r['run_id'] for r in manifest['runs']}
if len(ids)!=len(set(ids)) or set(ids)!=expected:raise ValueError('Run configurations and decision manifest differ')
with tarfile.open(root/'historical_sources.tar.gz','r:gz') as tar:
 index=json.load(tar.extractfile('manifest.json'));snaps={s['source_revision']:s for s in index['snapshots']}
 if len(snaps)!=len(index['snapshots']):raise ValueError('Duplicate historical source revision')
 required={r['source_commit'] for r in configs if r.get('source_commit')}
 if set(snaps)!=required:raise ValueError('Historical source revision inventory differs')
 hashes={item['sha256'] for snapshot in snaps.values() for item in snapshot['files']}
 for digest in hashes:
  obj=tar.extractfile('objects/'+digest)
  if obj is None or hashlib.sha256(obj.read()).hexdigest()!=digest:raise ValueError('Historical source object mismatch')
print(f'PASS: {len(ids)} runs, {len(snaps)} recorded revisions, {len(hashes)} source objects; {sum(not r.get("source_commit") for r in configs)} runs lack recorded revision')
print('Panels:', ', '.join(f'{k}={v}' for k,v in sorted(Counter(r['panel'] for r in configs).items())))
