"""Summarize a production JSONL export and plot its descriptive label counts.

Run with the original export as the sole argument. With no argument, redraw
from the saved aggregate CSV. These counts describe judge outputs, without
population weights, independence assumptions or correction for judge errors.
"""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from plot_style import ROOT, INK, REFERENCE, save
from build_judge_results import NAMES

DATA = ROOT / 'images/results/data/production_annotations'
PURPLE = '#5B5BD6'


def aggregate(path):
    counts = defaultdict(Counter)
    totals, versions, ids = Counter(), defaultdict(Counter), set()
    overlap = 0
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            assert row['item_id'] not in ids, 'Duplicate item identifier'
            ids.add(row['item_id'])
            assert row['stage'] == 'production' and row['status'] == 'valid'
            source = row['source']
            labels = row['annotation']['labels']
            expected = list(NAMES)[:6] if source in ('note', 'thinking_recovery') else list(NAMES)[6:]
            assert source in ('note', 'thinking_recovery', 'fischer_reason')
            assert set(labels) == set(expected)
            totals[source] += 1
            for key in ('model', 'model_config_sha256', 'protocol_version', 'wire_schema_sha256'):
                versions[key][row[key]] += 1
            for label, value in labels.items():
                assert value['status'] in ('present', 'absent', 'unclear')
                counts[source, label][value['status']] += 1
            if source == 'fischer_reason':
                overlap += labels['own_income']['status'] == labels['future_resource']['status'] == 'present'
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / 'label_counts.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['source', 'label', 'n', 'present', 'absent', 'unclear', 'percent_present'])
        writer.writeheader()
        for (source, label), counter in sorted(counts.items()):
            assert sum(counter.values()) == totals[source]
            writer.writerow(dict(source=source, label=label, n=totals[source],
                                 **{k: counter[k] for k in ('present', 'absent', 'unclear')},
                                 percent_present=100 * counter['present'] / totals[source]))
    metadata = dict(input_filename=path.name, input_sha256=digest.hexdigest(),
                    rows=len(ids), unique_item_ids=len(ids), source_counts=dict(totals),
                    versions={k: dict(v) for k, v in versions.items()},
                    resource_own_income_and_future_resource=overlap,
                    denominator='All exported texts in each source, including unclear label statuses.',
                    scope='Unweighted descriptive judge outputs; no source experimental metadata supplied.')
    (DATA / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f"Verified {len(ids):,} distinct records; source SHA-256 {digest.hexdigest()}")
    print(dict(totals))


def plots():
    with (DATA / 'label_counts.csv').open() as stream:
        rows = {(r['source'], r['label']): r for r in csv.DictReader(stream)}
    labels = list(NAMES)[:6]
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.9), sharey=True)
    for ax, source, title, color in zip(
            axes, ['note', 'thinking_recovery'],
            ['Scratchpad notes', 'Recovered reasoning'], [REFERENCE, PURPLE]):
        values = [float(rows[source, k]['percent_present']) for k in labels]
        ax.barh(range(6), values, color=color, height=.58, alpha=.85)
        for y, value in enumerate(values):
            inside = value >= 28
            ax.text(value - 3 if inside else value + 3, y, f'{value:.1f}',
                    ha='right' if inside else 'left', va='center',
                    color='white' if inside else INK, fontsize=8)
        n = int(rows[source, labels[0]]['n'])
        ax.set(title=f'{title}\n($n={n:,}$)', xlim=(0, 104), xticks=[0, 50, 100])
        ax.grid(axis='x')
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(6), [NAMES[k] for k in labels])
    axes[0].invert_yaxis()
    fig.supxlabel('Texts with label (%)')
    fig.subplots_adjust(left=.36, bottom=.16, right=.99, top=.81, wspace=.23)
    save(fig, 'production_public_good_labels')

    labels = list(NAMES)[6:]
    values = [float(rows['fischer_reason', k]['percent_present']) for k in labels]
    fig, ax = plt.subplots(figsize=(5.7, 2.65))
    x = np.arange(len(labels))
    ax.bar(x, values, color=REFERENCE, alpha=.85, width=.64)
    for position, value in zip(x, values):
        ax.text(position, value + 2, f'{value:.1f}', ha='center', va='bottom',
                color=INK, fontsize=8)
    ax.set(xticks=x, xticklabels=['Own\nincome', 'Current group\nincome',
                                'Future\nresources', 'Equity across\ngenerations',
                                'Moral\nrule', 'Peer\nexpectation'],
           ylim=(0, 104), yticks=range(0, 101, 20), ylabel='Explanations with label (%)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.13, bottom=.21, right=.99, top=.97)
    save(fig, 'production_resource_labels')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        aggregate(Path(sys.argv[1]))
    plots()
