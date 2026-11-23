#!/usr/bin/env python3
"""Export saved model text and tool queries for the released decision runs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import re
import zipfile

from export_thesis_data import PANELS, panel_for

IDENTITY = ('treatment', 'repetition', 'chain_id', 'generation', 'player', 'effective_seed')
TRACE_FIELDS = ('thinking', 'reason', 'reasoning_text', 'reasoning_text_source', 'raw_response',
                'scratchpad_before', 'scratchpad_after', 'calculator_queries',
                'policy_simulator_queries', 'first_pass', 'continuation', 'selected_pass',
                'decision_protocol_version', 'protocol_version', 'fallback_error')
PRIVATE_KEYS = frozenset(('api_key', 'api_key_env', 'access_token', 'authorization',
                          'bearer_token', 'secret', 'password', 'headers', 'base_url',
                          'request_id', 'response_id', 'session_id', 'trace_id',
                          'results_path', 'source_path', 'config_path', 'output_path',
                          'run_dir', 'tokenizer_name_or_path'))
REDACTIONS = (
    ('credential', re.compile(r'(?i)\b(?:hf_[A-Za-z0-9]{20,}|sk-(?:proj-|or-v1-)?[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16})\b')),
    ('credential', re.compile(r'(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}')),
    ('credential', re.compile(r'(?i)\b(?:api[_-]?key|access[_-]?token|authorization|password)\b[\s"\x27:=]+[A-Za-z0-9._~+/-]{20,}')),
    ('email', re.compile(r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b')),
    ('url_credentials', re.compile(r'(?i)https?://[^\s/@:]+:[^\s/@]+@[^\s"\x27<>]+')),
    ('local_endpoint', re.compile(r'(?i)https?://(?:localhost|127\.0\.0\.1|10\.[0-9.]+|192\.168\.[0-9.]+|[a-z0-9-]*(?:gpu|csl)[0-9][a-z0-9.-]*)(?::[0-9]+)?(?:/[^\s"\x27<>]*)?')),
    ('absolute_path', re.compile(r'(?i)(?<![\w:/])/(?:home|scratch|workspace|claude-home|users|root|tmp|mnt|var|opt|work|projects|data|storage|srv|run|media)/[^\s"\x27\\,;<>]+')),
    ('relative_path', re.compile(r'(?i)\boutputs/(?:experiments|sweeps)/[^\s"\x27\\,;<>]+')),
    ('private_key', re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')),
)
MARKERS = {
    'credential': ('hf_', 'sk-', 'github_pat_', 'ghp_', 'akia', 'bearer', 'api_key', 'api-key', 'apikey', 'access_token', 'access-token', 'accesstoken', 'authorization', 'password'),
    'email': ('@',),
    'url_credentials': ('http://', 'https://'),
    'local_endpoint': ('http://', 'https://'),
    'absolute_path': ('/home/', '/scratch/', '/workspace/', '/claude-home/', '/users/', '/root/', '/tmp/', '/mnt/', '/var/', '/opt/', '/work/', '/projects/', '/data/', '/storage/', '/srv/', '/run/', '/media/'),
    'relative_path': ('outputs/experiments/', 'outputs/sweeps/'),
    'private_key': ('-----begin ',),
}


def sanitize(value, counts):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key.lower() in PRIVATE_KEYS:
                counts['private_field'] += 1
            else:
                result[key] = sanitize(item, counts)
        return result
    if isinstance(value, list):
        return [sanitize(item, counts) for item in value]
    if isinstance(value, str):
        lower = value.lower()
        for label, pattern in REDACTIONS:
            if any(marker in lower for marker in MARKERS[label]):
                value, number = pattern.subn('[REDACTED_' + label.upper() + ']', value)
                if number:
                    counts[label] += number
        return value
    return value


def export_panel(archive_path, panel, selected, expected, output_dir):
    counts, present, nonempty, redactions, query_mismatches = (Counter() for _ in range(5))
    per_run = {}
    target = output_dir / (panel + '.jsonl.gz')
    temporary = output_dir / (panel + '.jsonl.gz.tmp')
    with zipfile.ZipFile(archive_path) as archive, temporary.open('wb') as raw:
        with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=4) as output:
            for name in selected:
                run_id = hashlib.sha256(name.encode()).hexdigest()[:20]
                seen = set()
                with archive.open(name) as source:
                    for line in source:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        identity = tuple(row.get(k) for k in IDENTITY[:-1])
                        if any(v is None for v in identity) or identity in seen:
                            raise ValueError(f'Missing or duplicate decision identity in run {run_id}')
                        seen.add(identity)
                        record = {'run_id': run_id}
                        record.update({k: row[k] for k in IDENTITY if k in row})
                        changes = Counter()
                        for field in TRACE_FIELDS:
                            if field in row:
                                present[field] += 1
                                if row[field]:
                                    nonempty[field] += 1
                                record[field] = sanitize(row[field], changes)
                        for field, count_field in (('calculator_queries', 'calculator_query_count'),
                                                   ('policy_simulator_queries', 'policy_simulator_query_count')):
                            if isinstance(row.get(field), list) and isinstance(row.get(count_field), int):
                                if len(row[field]) != row[count_field]:
                                    query_mismatches[field] += 1
                        if changes:
                            record['redactions'] = dict(changes)
                            redactions.update(changes)
                        output.write((json.dumps(record, ensure_ascii=True, separators=(',', ':'), allow_nan=False) + '\n').encode())
                        counts['records'] += 1
                if len(seen) != expected[run_id]['rows']:
                    raise ValueError(f'Row count mismatch in run {run_id}')
                per_run[run_id] = len(seen)
    temporary.replace(target)
    return {'runs': len(selected), 'records': counts['records'], 'fields_present': dict(present),
            'fields_nonempty': dict(nonempty), 'redactions': dict(redactions),
            'query_count_mismatches': dict(query_mismatches), 'run_counts': per_run}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('decisions', type=Path, help='released decisions directory')
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, default=4, help='independent panels processed concurrently')
    args = p.parse_args()
    decision_manifest = json.loads((args.decisions / 'manifest.json').read_text())
    expected = {row['run_id']: row for row in decision_manifest['runs']}
    with args.archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != decision_manifest['source_archive_sha256']:
        raise ValueError('Source archive does not match the released decision manifest')
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        paths = sorted(n for n in archive.namelist() if n.endswith('/results.jsonl'))
        source_ids = {hashlib.sha256(n.encode()).hexdigest()[:20] for n in paths}
        if len(paths) != len(expected) or source_ids != set(expected):
            raise ValueError('Source runs do not match the released decision manifest')
    if args.workers < 1:
        raise ValueError('workers must be positive')
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(export_panel, args.archive, panel, [n for n in paths if panel_for(n) == panel],
                                   expected, args.output): panel for panel in PANELS.values()}
        for future in as_completed(futures):
            panel = futures[future]
            result = future.result()
            results[panel] = result
            print(panel, 'runs', result['runs'], 'records', result['records'], 'redactions', result['redactions'],
                  'query_count_mismatches', result['query_count_mismatches'], flush=True)
    results = {panel: results[panel] for panel in PANELS.values()}
    manifest = {'source_archive_sha256': digest, 'identity_fields': list(IDENTITY), 'trace_fields': list(TRACE_FIELDS),
                'redaction': 'Only credentials, email addresses, infrastructure endpoints and paths, and sensitive metadata fields are redacted; see the export script.',
                'panels': results}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
