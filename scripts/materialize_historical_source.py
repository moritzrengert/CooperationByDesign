#!/usr/bin/env python3
"""Materialize one source revision from the released content-addressed bundle."""
import argparse,hashlib,json,tarfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--dataset',type=Path,required=True)
p.add_argument('--list',action='store_true')
p.add_argument('--revision')
p.add_argument('--output',type=Path,help='new directory to hold the selected snapshot')
a=p.parse_args();root=a.dataset.resolve(); rel='data/thesis/historical_sources.tar.gz';archive=root/rel
matches=[line.split('  ',1)[0] for line in (root/'checksums.sha256').read_text().splitlines() if line.endswith('  '+rel)]
if len(matches)!=1 or hashlib.sha256(archive.read_bytes()).hexdigest()!=matches[0]:p.error('source bundle checksum mismatch')
with tarfile.open(archive,'r:gz') as tar:
 index=json.load(tar.extractfile('manifest.json'))
 if a.list:
  for item in index['snapshots']:print(item['source_revision'])
 elif not a.revision or not a.output:p.error('provide --revision and --output, or use --list')
 else:
  if len(a.revision)!=40 or any(c not in '0123456789abcdef' for c in a.revision):p.error('revision must be a full 40-character Git hash')
  entries=[x for x in index['snapshots'] if x['source_revision']==a.revision]
  if len(entries)!=1:p.error('revision not found or duplicated')
  output=a.output.resolve()
  if output.is_relative_to(root):p.error('output must be outside dataset')
  if output.exists():p.error('output already exists; select a new directory')
  output.mkdir(parents=True)
  snap=output/a.revision;snap.mkdir()
  for item in entries[0]['files']:
   key=item['sha256'];name=item['path'];dest=(snap/name).resolve()
   if len(key)!=64 or any(c not in '0123456789abcdef' for c in key) or not dest.is_relative_to(snap):raise ValueError('Invalid bundle manifest')
   f=tar.extractfile('objects/'+key)
   if f is None:raise ValueError('Missing source object')
   data=f.read()
   if hashlib.sha256(data).hexdigest()!=key:raise ValueError('Source object checksum mismatch')
   dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
  (output/'manifest.json').write_text(json.dumps({'snapshots':entries,'notice':index['notice']},indent=2)+'\n')
  print('Materialized',a.revision,'with',len(entries[0]['files']),'files; model and serving assets are not included.')
