#!/usr/bin/env python3
"""Scan likely sensitive text and metadata without printing matching content."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sys

PATTERNS = {
 'home_path': (re.compile(rb'(?i)(?<![\w])/(?:home|scratch|workspace|users|mnt|work|projects|storage)/[a-z0-9_.-]{2,}/[a-z0-9_.-]'), (b'/home/',b'/scratch/',b'/workspace/',b'/users/',b'/mnt/',b'/work/',b'/projects/',b'/storage/')),
 'email': (re.compile(rb'(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b'), (b'@',)),
 'internal_host': (re.compile(rb'(?i)\b[a-z0-9-]*(?:gpu|csl)[0-9][a-z0-9.-]*\.[a-z][a-z0-9.-]+\b'), (b'gpu',b'csl')),
 'credential': (re.compile(rb'(?i)\b(?:hf_[a-z0-9]{20,}|sk-(?:proj-|or-v1-)?[a-z0-9_-]{20,}|github_pat_[a-z0-9_]{30,}|ghp_[a-z0-9]{30,}|AKIA[A-Z0-9]{16})\b'), (b'hf_',b'sk-',b'github_pat_',b'ghp_',b'akia')),
 'private_key': (re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'), (b'-----begin ',)),
 'credential_url': (re.compile(rb'https?://[^\s/@:]+:[^\s/@]+@[^\s"\x27<>]+'), (b'http://',b'https://')),
 'internal_address': (re.compile(rb'(?i)https?://(?:10\.[0-9.]+|192\.168\.[0-9.]+)(?::[0-9]+)?'), (b'http://',b'https://')),
}
TEXT={'.py','.md','.txt','.csv','.json','.jsonl','.yaml','.yml','.toml','.tex','.bib','.lock','.sh','.sha256','.mplstyle'}
SKIP={'.git','.venv','__pycache__','dataset','model_snapshots','outputs'}

def scan(item):
 root,path=item; suffixes=path.suffixes; is_gz=bool(suffixes and suffixes[-1]=='.gz');suffix=suffixes[-2] if is_gz and len(suffixes)>1 else path.suffix
 rel=str(path.relative_to(root));counts=Counter()
 def check(line):
  lower=line.lower()
  for name,(pattern,markers) in PATTERNS.items():
   if any(marker in lower for marker in markers): counts[name]+=len(pattern.findall(line))
 if suffix=='.pdf' and not is_gz:
  check(path.read_bytes()) # Decoded streams and image pixels are not inspected.
 elif suffix=='.png' and not is_gz:
  from PIL import Image
  with Image.open(path) as image: check(json.dumps(image.info,default=str).encode())
 elif suffix in TEXT:
  with (gzip.open if is_gz else open)(path,'rb') as stream:
   for line in stream:check(line)
 else:return {'file':rel,'skipped':True}
 return {'file':rel,'counts':{k:v for k,v in counts.items() if v}}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 if a.workers<1:p.error('--workers must be positive')
 root=a.root.resolve();paths=[p for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink() and not any(x in SKIP for x in p.relative_to(root).parts)]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  results=list(pool.map(scan,[(root,path) for path in paths]))
 skipped=[x['file'] for x in results if x.get('skipped')];findings=[x for x in results if x.get('counts')]
 result={'files_scanned':len(results)-len(skipped),'findings':findings,'non_text_files_not_scanned':skipped,'limitation':'Heuristic scan; checks PNG metadata and raw PDF bytes, not image pixels or decoded PDF streams. Archives require separate extraction and scanning.'}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
 print(f"Scanned {result['files_scanned']} files; {len(findings)} files require review; {len(skipped)} files not scanned. Details: {a.output}")
 sys.exit(bool(findings))
if __name__=='__main__':main()
