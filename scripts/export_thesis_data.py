#!/usr/bin/env python3
"""Export selected decision records from the October 2026 research archive.

The input archive is not distributed here. Only the fields below are exported;
free text, tool transcripts and infrastructure metadata are excluded.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

PANELS = {
    'outputs/sweeps/ors_2022_open_models_5rep_full_fixed/': 'baseline',
    'outputs/sweeps/ors_scratchpad_representative9_5rep_full_fixed/': 'scratchpad',
    'outputs/sweeps/ors_calculator_representative9_5rep_full_fixed/': 'calculator',
    'outputs/sweeps/ors_policy_simulator_representative9_5rep_one_period_full_fixed/': 'simulator_one_period',
    'outputs/sweeps/ors_policy_simulator_representative9_5rep_remaining_game_full_fixed/': 'simulator_remaining_game',
    'outputs/experiments/ors_prompt_ablation/': 'prompt_ablation',
    'outputs/experiments/ors_ccm_example_calculator_factorial/': 'example_calculator',
    'outputs/experiments/ors_deepseek_2304_nomemory_representative9_5rep/': 'deepseek_sensitivity',
    'outputs/experiments/ors_qwen27_thinking_v2_recovery/': 'qwen_recovery',
    'outputs/experiments/fischer_2004/raw_selected/': 'fischer',
}
FIELDS = (
    'game mechanism prompt_style prompt_modifier reason_style model temperature seed '
    'show_generation treatment chain_id generation player repetition effective_seed '
    'choice player_type fixed_policy fixed_count fixed_placement contribution_1 '
    'threshold_1 contribution_2 threshold_2 implemented_contribution contribution_share '
    'contributes total_contribution total_contributors payoff implemented_choice '
    'reserve prediction prediction_bonus best_reply_to_prediction other_actual_sum total_payoff '
    'scratchpad_enabled scratchpad_max_characters scratchpad_invalid scratchpad_truncated '
    'scratchpad_characters_submitted calculator_enabled calculator_max_queries_per_decision '
    'calculator_query_count calculator_budget_exhausted policy_simulator_enabled '
    'policy_simulator_max_queries_per_decision policy_simulator_horizon '
    'policy_simulator_query_count policy_simulator_budget_exhausted fallback_used retry_count'
).split()


def panel_for(name):
    matches = [value for prefix, value in PANELS.items() if name.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f'Unrecognized or ambiguous source: {name}')
    return matches[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive_hash = hashlib.file_digest(args.archive.open('rb'), 'sha256').hexdigest()
    manifest = []
    with zipfile.ZipFile(args.archive) as archive:
        paths = sorted(n for n in archive.namelist() if n.endswith('/results.jsonl'))
        if len(paths) != 1192:
            raise ValueError(f'Expected 1192 selected source files, found {len(paths)}')
        for panel in PANELS.values():
            selected = [n for n in paths if panel_for(n) == panel]
            with (args.output / f'{panel}.jsonl.gz').open('wb') as raw:
                with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as out:
                    for name in selected:
                        run_id = hashlib.sha256(name.encode()).hexdigest()[:20]
                        count = 0
                        with archive.open(name) as source:
                            for line in source:
                                if not line.strip():
                                    continue
                                row = json.loads(line)
                                clean = {'run_id': run_id}
                                for field in FIELDS:
                                    if field in row:
                                        value = row[field]
                                        if not isinstance(value, (str, int, float, bool, type(None))):
                                            raise ValueError(f'Non-scalar {field} in {name}')
                                        clean[field] = value
                                out.write((json.dumps(clean, ensure_ascii=True, separators=(',', ':'), allow_nan=False) + '\n').encode())
                                count += 1
                        if not count:
                            raise ValueError(f'Empty source: {name}')
                        manifest.append({'panel': panel, 'run_id': run_id, 'rows': count})
            print(f'{panel}: {len(selected)} runs, {sum(r["rows"] for r in manifest if r["panel"] == panel)} records', flush=True)
    (args.output / 'manifest.json').write_text(json.dumps({
        'source_archive_sha256': archive_hash,
        'source_archive_date': '2026-10-16',
        'selection': 'Selected source files in the October archive; see row counts and dataset documentation for scope.',
        'fields': FIELDS, 'runs': manifest,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
