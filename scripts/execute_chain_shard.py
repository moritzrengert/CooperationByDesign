#!/usr/bin/env python3
"""Run a recorded explicit-chain shard with the selected source checkout."""
import argparse
import json
import sys
from pathlib import Path
import yaml

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--config',type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.source_root.resolve()))
from src.llm import build_llm_client
from src.runner import ExperimentRunner

class ExplicitChainRunner(ExperimentRunner):
    def __init__(self,*args,chain_ids,target_chains,**kwargs):
        normalized=tuple(sorted({int(chain) for chain in chain_ids}))
        if not normalized or any(chain<1 for chain in normalized) or max(normalized)>int(target_chains):
            raise ValueError('Invalid explicit chain IDs')
        self.explicit_chain_ids=normalized;self.target_chains=int(target_chains)
        kwargs['chains_per_treatment']=len(normalized)
        super().__init__(*args,**kwargs)
    def _chain_tasks(self):
        return [(rep,treatment,chain) for rep in range(1,self.repetitions+1) for treatment in self.treatments for chain in self.explicit_chain_ids]
    def _write_run_metadata(self):
        super()._write_run_metadata()
        path=self.run_dir/'run_metadata.json';metadata=json.loads(path.read_text())
        metadata['experiment']['executed_chain_ids']=list(self.explicit_chain_ids)
        metadata['experiment']['target_chains_per_treatment']=self.target_chains
        metadata['experiment']['chain_extension_shard']=True
        path.write_text(json.dumps(metadata,indent=2)+'\n')

config=yaml.safe_load(a.config.read_text()); exp=dict(config['experiment'])
ids=exp.pop('chain_ids');target=exp.pop('target_chains_per_treatment')
if len(set(ids))!=len(ids) or len(ids)!=exp.pop('chains_per_treatment'):
    raise ValueError('Recorded chain count does not match explicit IDs')
llm=build_llm_client(config['model'],preflight=True)
runner=ExplicitChainRunner(llm=llm,chain_ids=ids,target_chains=target,config_path=str(a.config.resolve()),**exp)
runner.run()
rows=[json.loads(line) for line in runner.output_path.read_text().splitlines()]
expected=runner.expected_rows
if len(rows)!=expected or {r['chain_id'] for r in rows}!=set(ids):
    raise RuntimeError('Completed shard coverage differs from recorded chain IDs')
print('Verified',len(rows),'decisions with the requested chain IDs.')
