#!/usr/bin/env python3
"""Map released runs to source snapshots and recorded runner fields."""
import argparse,ast,csv,gzip,hashlib,json,tarfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=a.dataset.resolve();bundle=root/'data/thesis/historical_sources.tar.gz';rel='data/thesis/historical_sources.tar.gz'
checks=[line.split('  ',1)[0] for line in (root/'checksums.sha256').read_text().splitlines() if line.endswith('  '+rel)]
if len(checks)!=1 or hashlib.sha256(bundle.read_bytes()).hexdigest()!=checks[0]:p.error('source bundle checksum mismatch')
with gzip.open(root/'data/thesis/configurations.jsonl.gz','rt') as f:configs=list(map(json.loads,f))
with tarfile.open(bundle,'r:gz') as tar:
 index=json.load(tar.extractfile('manifest.json'));params={}
 for entry in index['snapshots']:
  obj=next((x for x in entry['files'] if x['path']=='src/runner.py'),None)
  if not obj:continue
  src=tar.extractfile('objects/'+obj['sha256']).read()
  if hashlib.sha256(src).hexdigest()!=obj['sha256']:raise ValueError('Source object hash mismatch')
  tree=ast.parse(src);klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ExperimentRunner');init=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
  params[entry['source_revision']]={arg.arg for arg in init.args.args+init.args.kwonlyargs}
results=[]
for r in configs:
 rev=r.get('source_commit');chain_keys={'chain_ids','target_chains_per_treatment'}; shard=chain_keys <= set(r['experiment']);missing=set(r['experiment'])-params.get(rev,set())-(chain_keys if shard else set()) if rev in params else set()
 status='missing_source_revision' if not rev else 'source_unavailable' if rev not in params else 'unsupported_recorded_fields' if missing else 'chain_shard_supported' if shard else 'runner_fields_accepted'
 if not r['model'].get('provider'):status+=';missing_provider'
 results.append({'panel':r['panel'],'run_id':r['run_id'],'model':r['model'].get('name',''),'mechanism':r['experiment'].get('mechanism',''),'source_revision':rev or '', 'status':status,'unsupported_fields':','.join(sorted(missing))})
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
print('Wrote',len(results),'run records; runner field acceptance is not an inference or scientific validation.')
