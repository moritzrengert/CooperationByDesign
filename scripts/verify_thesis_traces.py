#!/usr/bin/env python3
"""Check trace/decision alignment, coverage, and common sensitive strings."""
import argparse
from collections import Counter
import gzip
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import random
import re
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('data_dir', type=Path, help='dataset data/thesis directory')
parser.add_argument('--source-archive', type=Path, help='also compare sampled records with the source archive')
parser.add_argument('--panel', help='check only one trace panel')
args = parser.parse_args()
root = args.data_dir
trace_manifest = json.loads((root / 'traces/manifest.json').read_text())
decision_manifest = json.loads((root / 'decisions/manifest.json').read_text())
assert trace_manifest['source_archive_sha256'] == decision_manifest['source_archive_sha256']
fields = trace_manifest['trace_fields']
identity = trace_manifest['identity_fields']
allowed = set(fields + identity + ['run_id', 'redactions'])
panels = trace_manifest['panels']
if args.panel:
    if args.panel not in panels:
        parser.error('unknown panel: ' + args.panel)
    panels = {args.panel: panels[args.panel]}
samples = {}
if args.source_archive:
    archive_path = args.source_archive
    with archive_path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == trace_manifest['source_archive_sha256']
    rng = random.Random(20261123)
    selected = {rng.choice(sorted(panel['run_counts'])): panel for panel in panels.values()}
    with zipfile.ZipFile(archive_path) as archive:
        paths = {hashlib.sha256(name.encode()).hexdigest()[:20]: name for name in archive.namelist()
                 if name.endswith('/results.jsonl')}
        for run_id, panel in selected.items():
            count = panel['run_counts'][run_id]
            targets = {0, count // 2, count - 1}
            first_query = first_pass = False
            with archive.open(paths[run_id]) as source:
                index = 0
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    query = bool(row.get('calculator_queries') or row.get('policy_simulator_queries'))
                    two_pass = bool(row.get('first_pass') or row.get('continuation'))
                    if index in targets or (query and not first_query) or (two_pass and not first_pass):
                        key = (run_id,) + tuple(row.get(k) for k in identity[:-1])
                        samples[key] = {k: row[k] for k in fields if k in row}
                    first_query |= query
                    first_pass |= two_pass
                    index += 1
    print(f'Selected {len(samples)} source records across {len(selected)} panels.', flush=True)
sample_checked = sample_redacted = 0
sample_private_names = {'api_key', 'api_key_env', 'access_token', 'authorization', 'bearer_token',
                        'secret', 'password', 'headers', 'base_url', 'request_id', 'response_id',
                        'session_id', 'trace_id', 'results_path', 'source_path', 'config_path',
                        'output_path', 'run_dir', 'tokenizer_name_or_path'}


def without_private_fields(value):
    if isinstance(value, dict):
        return {key: without_private_fields(item) for key, item in value.items()
                if key.lower() not in sample_private_names}
    if isinstance(value, list):
        return [without_private_fields(item) for item in value]
    return value


private_keys = (b'"api_key":', b'"api_key_env":', b'"access_token":', b'"authorization":',
                b'"bearer_token":', b'"secret":', b'"password":', b'"headers":',
                b'"base_url":', b'"request_id":', b'"response_id":', b'"session_id":',
                b'"trace_id":', b'"results_path":', b'"source_path":', b'"config_path":',
                b'"output_path":', b'"run_dir":', b'"tokenizer_name_or_path":')
patterns = (
    (re.compile(rb'(?i)\b(?:hf_[A-Za-z0-9]{20,}|sk-(?:proj-|or-v1-)?[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16})\b'),
     (b'hf_', b'sk-', b'github_pat_', b'ghp_', b'akia')),
    (re.compile(rb'(?i)\b(?:xox[baprs]-[A-Za-z0-9-]{20,}|glpat-[A-Za-z0-9_-]{20,}|gh[osr]_[A-Za-z0-9]{30,}|AIza[A-Za-z0-9_-]{30,})\b'),
     (b'xox', b'glpat-', b'gho_', b'ghs_', b'ghr_', b'aiza')),
    (re.compile(rb'(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}'), (b'bearer',)),
    (re.compile(rb'(?i)\b(?:api[_-]?key|access[_-]?token|authorization|password)\b[\s"\x27:=]+[A-Za-z0-9._~+/-]{20,}'),
     (b'api_key', b'api-key', b'apikey', b'access_token', b'access-token', b'accesstoken', b'authorization', b'password')),
    (re.compile(rb'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b'), (b'@',)),
    (re.compile(rb'(?i)https?://[^\s/@:]+:[^\s/@]+@[^\s"\x27<>]+'), (b'http://', b'https://')),
    (re.compile(rb'(?i)https?://(?:localhost|127\.0\.0\.1|10\.[0-9.]+|192\.168\.[0-9.]+|[a-z0-9-]*(?:gpu|csl)[0-9][a-z0-9.-]*)(?::[0-9]+)?'),
     (b'http://', b'https://')),
    (re.compile(rb'(?i)(?<![\w:/])/(?:home|scratch|workspace|claude-home|users|root|tmp|mnt|var|opt|work|projects|data|storage|srv|run|media)/[^\s"\x27\\,;<>]+'),
     (b'/home/', b'/scratch/', b'/workspace/', b'/claude-home/', b'/users/', b'/root/', b'/tmp/', b'/mnt/', b'/var/', b'/opt/', b'/work/', b'/projects/', b'/data/', b'/storage/', b'/srv/', b'/run/', b'/media/')),
    (re.compile(rb'(?i)\boutputs/(?:experiments|sweeps)/[^\s"\x27\\,;<>]+'), (b'outputs/experiments/', b'outputs/sweeps/')),
    (re.compile(rb'(?i)\b[a-z]:\\\\(?:users|windows|temp|workspace)\\\\'), (b'c:', b'd:', b'e:')),
    (re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'), (b'-----begin ',)),
)
total = 0
for panel, expected in panels.items():
    counts, present, nonempty, redactions, mismatches = Counter(), Counter(), Counter(), Counter(), Counter()
    decisions_path = root / 'decisions' / (panel + '.jsonl.gz')
    traces_path = root / 'traces' / (panel + '.jsonl.gz')
    with gzip.open(decisions_path, 'rb') as decisions, gzip.open(traces_path, 'rb') as traces:
        for number, (decision_line, trace_line) in enumerate(zip_longest(decisions, traces), 1):
            if decision_line is None or trace_line is None:
                raise AssertionError((panel, 'different record counts', number))
            decision = json.loads(decision_line)
            trace = json.loads(trace_line)
            sample_key = (trace['run_id'],) + tuple(trace.get(k) for k in identity[:-1])
            if sample_key in samples:
                original = samples.pop(sample_key)
                categories = set(trace.get('redactions', {}))
                if categories - {'private_field'}:
                    sample_redacted += 1
                else:
                    actual = {k: trace[k] for k in fields if k in trace}
                    if actual != without_private_fields(original):
                        raise AssertionError((panel, 'source trace mismatch', number))
                    sample_checked += 1
            if not set(trace) <= allowed:
                raise AssertionError((panel, 'unexpected trace field', number))
            for key in ['run_id'] + identity:
                if decision.get(key) != trace.get(key):
                    raise AssertionError((panel, 'identity mismatch', number, key))
            lower = trace_line.lower()
            if any(key in lower for key in private_keys):
                raise AssertionError((panel, 'private metadata field', number))
            for pattern, markers in patterns:
                if any(marker in lower for marker in markers) and pattern.search(trace_line):
                    raise AssertionError((panel, 'potential sensitive string', number))
            for field in fields:
                if field in trace:
                    present[field] += 1
                    if trace[field]:
                        nonempty[field] += 1
            redactions.update(trace.get('redactions', {}))
            for field, count_field in (('calculator_queries', 'calculator_query_count'),
                                       ('policy_simulator_queries', 'policy_simulator_query_count')):
                if isinstance(trace.get(field), list) and isinstance(decision.get(count_field), int):
                    if len(trace[field]) != decision[count_field]:
                        mismatches[field] += 1
            counts[trace['run_id']] += 1
    if dict(counts) != expected['run_counts'] or sum(counts.values()) != expected['records']:
        raise AssertionError((panel, 'run counts differ'))
    if dict(present) != expected['fields_present'] or dict(nonempty) != expected['fields_nonempty']:
        raise AssertionError((panel, 'field coverage differs'))
    if dict(redactions) != expected['redactions'] or dict(mismatches) != expected['query_count_mismatches']:
        raise AssertionError((panel, 'audit counts differ'))
    total += sum(counts.values())
    print(f'{panel}: {sum(counts.values())} aligned records', flush=True)
print(f'Validated {total} aligned trace and decision records.')
if args.source_archive:
    if samples:
        raise AssertionError(f'{len(samples)} sampled source records were not found')
    print(f'Compared {sample_checked} source records; {sample_redacted} redacted samples were excluded.')
