#!/usr/bin/env python3
"""Inspect and prepare released experiment configurations for a new run."""
import argparse
import ast
import hashlib
import gzip
import inspect
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from src.runner import ExperimentRunner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True, help='dataset repository root')
    p.add_argument('--mock', action='store_true', help='run a deterministic CPU-only mechanism smoke test')
    p.add_argument('--list', action='store_true', help='list panel, run ID, model, mechanism and source revision')
    p.add_argument('--panel', help='limit listing to this panel')
    p.add_argument('--run-id', help='selected released run ID')
    p.add_argument('--config-output', type=Path, help='write a prepared configuration outside the dataset')
    p.add_argument('--output', type=Path, help='output path for new results')
    p.add_argument('--base-url', help='model server endpoint')
    p.add_argument('--provider', choices=('ollama', 'openai_compatible'), help='explicit provider when omitted from the recorded configuration')
    p.add_argument('--api-key-env', help='name of environment variable containing the API key; never write the key into the configuration')
    p.add_argument('--historical-source', type=Path, help='reviewed snapshot directory containing the recorded revision and manifest.json')
    p.add_argument('--execute', action='store_true', help='launch a new experiment using current code')
    p.add_argument('--accept-current-code', action='store_true', help='acknowledge the current code may differ from the recorded source revision')
    a = p.parse_args()
    if a.mock:
        if not a.output: p.error('--mock requires --output as a directory')
        if a.output.resolve().is_relative_to(a.dataset.resolve()): p.error('output must be outside the dataset checkout')
        class Stub:
            model='offline-stub'; temperature=0; seed=42
            def chat(self, *args, **kwargs):
                return json.dumps({'choice':5,'contribution_1':5,'threshold_1':0,'contribution_2':5,'threshold_2':0})
        for mechanism in ('vcm','sccm','ccm'):
            runner=ExperimentRunner(Stub(), treatments=['RESTART'], chains_per_treatment=1, generations_per_chain=2,
                players_per_generation=5, game='ro_public_good', mechanism=mechanism, reason_style='none',
                prompt_style='paper', output_path=str(a.output/mechanism/'results.jsonl'))
            runner.run()
            rows=[json.loads(line) for line in runner.output_path.read_text().splitlines()]
            if len(rows)!=10 or any(row.get('fallback_used') or row['total_contribution'] != 25 for row in rows):
                raise RuntimeError(f'{mechanism} mock smoke failed')
            print(mechanism, '10 decisions verified')
        print('Mock smoke is not historical inference or a scientific experiment.')
        return
    path = a.dataset/'data/thesis/configurations.jsonl.gz'
    with gzip.open(path, 'rt', encoding='utf-8') as stream: rows = [json.loads(line) for line in stream]
    if a.list:
        for r in rows:
            if not a.panel or r['panel'] == a.panel:
                print('\t'.join(str(x or '-') for x in (r['panel'], r['run_id'], r['model'].get('name'), r['experiment'].get('mechanism'), r.get('source_commit'))))
        return
    if not a.run_id or not a.config_output or not a.output:
        p.error('provide --run-id, --config-output and --output; use --list to find run IDs')
    matches = [r for r in rows if r['run_id'] == a.run_id and (not a.panel or a.panel == r['panel'])]
    if len(matches) != 1: p.error('run ID and panel did not identify exactly one configuration')
    r = matches[0]
    source_root = ROOT
    runner_params = set(inspect.signature(ExperimentRunner).parameters)
    if a.historical_source:
        revision = r.get('source_commit')
        if not revision: p.error('record has no historical source revision')
        snapshot = a.historical_source.resolve()
        index = json.loads((snapshot/'manifest.json').read_text())
        entries = [entry for entry in index['snapshots'] if entry['source_revision'] == revision]
        if len(entries) != 1: p.error('recorded revision is absent or duplicated in snapshot manifest')
        source_root = snapshot/revision
        for entry in entries[0]['files']:
            path = (source_root/entry['path']).resolve()
            if not path.is_relative_to(source_root) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                p.error('historical source snapshot does not match its manifest')
        tree = ast.parse((source_root/'src/runner.py').read_text())
        klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ExperimentRunner')
        init = next(node for node in klass.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == '__init__')
        runner_params = {arg.arg for arg in init.args.args + init.args.kwonlyargs}
    chain_keys = {'chain_ids', 'target_chains_per_treatment'}
    has_chain_shard = chain_keys <= set(r['experiment'])
    unsupported = set(r['experiment']) - runner_params - (chain_keys if has_chain_shard else set())
    if unsupported:
        p.error('selected runner cannot faithfully accept recorded settings: ' + ', '.join(sorted(unsupported)))
    if a.config_output.resolve().is_relative_to(a.dataset.resolve()) or a.output.resolve().is_relative_to(a.dataset.resolve()):
        p.error('config and results must be outside the dataset checkout')
    model = dict(r['model']); experiment = dict(r['experiment'])
    if model.get('provider') is None:
        if not a.provider or not a.base_url: p.error('record lacks provider information; specify --provider and --base-url explicitly')
        model['provider'] = a.provider
        print('Provider was not recorded; supplied provider is a new assumption.')
    elif a.provider and a.provider != model['provider']:
        p.error('refusing to override the recorded provider')
    if model.get('provider') not in ('ollama', 'openai_compatible'):
        p.error('unsupported provider; configure serving manually')
    if a.base_url:
        endpoint = urlsplit(a.base_url)
        if endpoint.scheme not in ('http', 'https') or not endpoint.hostname or endpoint.username or endpoint.password:
            p.error('--base-url must be an HTTP(S) endpoint without embedded credentials')
    model['base_url'] = a.base_url or 'http://127.0.0.1:8000/v1'
    if a.api_key_env:
        if a.historical_source and 'api_key_env' not in (source_root/'src/llm.py').read_text():
            p.error('historical client does not declare api_key_env support')
        if not a.api_key_env.isidentifier() or not a.api_key_env.isascii(): p.error('--api-key-env must be an ASCII environment variable name')
        model['api_key_env'] = a.api_key_env
    else:
        model['api_key'] = 'EMPTY'
    experiment['output_path'] = str(a.output.resolve())
    config = {'model': model, 'experiment': experiment}
    a.config_output.parent.mkdir(parents=True, exist_ok=True)
    a.config_output.write_text(yaml.safe_dump(config, sort_keys=False))
    print('Prepared', a.config_output)
    print('Recorded source revision:', r.get('source_commit') or 'unavailable')
    print('Source:', 'historical snapshot checked against supplied manifest' if a.historical_source else 'current code (may differ from recorded revision)')
    print('Model weights, endpoint and provider behavior must be verified independently.')
    if a.execute:
        if not a.base_url or (not a.historical_source and not a.accept_current_code): p.error('--execute requires --base-url and either --historical-source or --accept-current-code')
        if has_chain_shard:
            subprocess.run([sys.executable, str(ROOT/'scripts/execute_chain_shard.py'), '--source-root', str(source_root), '--config', str(a.config_output.resolve())], cwd=source_root, check=True)
        else:
            subprocess.run([sys.executable, '-m', 'src.main', '--config', str(a.config_output.resolve())], cwd=source_root, check=True)

if __name__ == '__main__': main()
