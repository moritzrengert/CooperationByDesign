#!/usr/bin/env python3
"""Export selected run settings without endpoints, credentials or paths."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import zipfile
import yaml
from export_thesis_data import panel_for

MODEL = ('provider name timeout temperature seed max_tokens json_response_format '
         'response_format_mode response_format_fallback thinking_budget decision_protocol_version').split()
EXPERIMENT = ('game mechanism prompt_style prompt_modifier reason_style show_generation '
              'repetitions treatments chains_per_treatment generations_per_chain '
              'players_per_generation parallel_players player_workers chain_workers '
              'initial_reserve fixed_players agent_components chain_ids target_chains_per_treatment').split()
EXTRA = ('chat_template_kwargs', 'service_tier', 'reasoning_effort', 'max_completion_tokens', 'reasoning')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        names = z.namelist()
        directories = defaultdict(list)
        for name in names:
            if '/' in name:
                directories[name.rsplit('/', 1)[0]].append(name)
        paths = sorted(n for n in names if n.endswith('/results.jsonl'))
        if len(paths) != 1192:
            raise ValueError(f'Expected 1192 selected runs, found {len(paths)}')
        with args.output.open('wb') as raw:
            with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as output:
                for path in paths:
                    siblings = directories[path.rsplit('/', 1)[0]]
                    config_paths = [n for n in siblings if n.endswith(('.yaml', '.yml'))]
                    if len(config_paths) != 1:
                        raise ValueError(f'Expected exactly one config for {path}')
                    config_bytes = z.read(config_paths[0])
                    config = yaml.safe_load(config_bytes)
                    model, experiment = config['model'], config['experiment']
                    safe_model = {k: model[k] for k in MODEL if k in model}
                    if isinstance(model.get('extra_body'), dict):
                        safe_model['extra_body'] = {k: model['extra_body'][k] for k in EXTRA if k in model['extra_body']}
                    safe_exp = {k: experiment[k] for k in EXPERIMENT if k in experiment}
                    metadata_path = path.rsplit('/', 1)[0] + '/run_metadata.json'
                    metadata = json.loads(z.read(metadata_path)) if metadata_path in siblings else {}
                    row = {'run_id': hashlib.sha256(path.encode()).hexdigest()[:20],
                           'panel': panel_for(path), 'config_sha256': hashlib.sha256(config_bytes).hexdigest(),
                           'model': safe_model, 'experiment': safe_exp,
                           'source_commit': metadata.get('environment', {}).get('git_commit'),
                           'python_version': metadata.get('environment', {}).get('python'),
                           'expected_rows': metadata.get('expected_rows')}
                    output.write((json.dumps(row, separators=(',', ':'), ensure_ascii=True) + '\n').encode())
    print(f'Wrote settings for {len(paths)} runs to {args.output}')


if __name__ == '__main__':
    main()
