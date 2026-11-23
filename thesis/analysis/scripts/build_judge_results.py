"""Check the pinned E040 aggregate bundle and reproduce thesis result tables.

No individual texts or annotations are required. Original figures and bootstrap
intervals are retained; the checks independently reconstruct point estimates.
"""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'images/results/data/e040'
OUT = ROOT / 'chapters/appendices/tables'
NAMES = {
    'history_evidence': 'History evidence',
    'persistent_partner_belief': 'Persistent partner belief',
    'coalition_reasoning': 'Coalition reasoning',
    'coordination_dependence': 'Coordination dependence',
    'payoff_safeguard': 'Payoff safeguard',
    'example_reference': 'Example reference',
    'own_income': 'Own income',
    'current_group_income': 'Current group income',
    'future_resource': 'Future resource',
    'intergenerational_equity': 'Intergenerational equity',
    'moral_rule': 'Moral rule',
    'peer_expectation': 'Peer expectation',
}
SOURCES = {'note': 'Notes', 'fischer_reason': 'Resource explanations',
           'thinking_recovery': 'Recovery reasoning'}


def near(actual, expected):
    if expected is None:
        assert actual is None
    else:
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), (actual, expected)


def number(value):
    return '--' if value is None else f'{value:.3f}'


def main():
    original = (DATA / 'plot_data.json').read_bytes()
    provenance = json.loads((DATA / 'provenance.json').read_text())
    blob = b'blob ' + str(len(original)).encode() + b'\0' + original
    assert hashlib.sha1(blob).hexdigest() == provenance['git_blob_sha']
    for path, digest in provenance['figures'].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    data = json.loads(original)
    assert data['snapshot_sha256'] == provenance['snapshot_sha256']
    assert data['bootstrap_samples'] == 2000 and data['bootstrap_seed'] == 20261020
    assert set(data['judge_references']) == {'Annotator 1', 'Annotator 2'}
    assert set(data['judge_references']['Annotator 1']) == set(SOURCES)
    assert set(data['judge_references']['Annotator 2']) == {'note', 'fischer_reason'}
    for sources in data['human_pairs'].values():
        for report in sources.values():
            agreements, kappas, alphas = [], [], []
            for row in report['labels']:
                c = row['confusion']
                n = sum(map(sum, c))
                left = [sum(r) for r in c]
                right = [sum(c[i][j] for i in range(3)) for j in range(3)]
                po = sum(c[i][i] for i in range(3)) / n
                pe = sum(a * b for a, b in zip(left, right)) / n ** 2
                kappa = (po - pe) / (1 - pe) if pe < 1 else None
                # With two complete ratings per text, coincidence marginals
                # are the sum of the two coder marginals and total 2*n.
                total = 2 * n
                de = (total ** 2 - sum((a + b) ** 2 for a, b in zip(left, right))) / (total * (total - 1))
                alpha = 1 - (1 - po) / de if de else None
                near(row['agreement'], po)
                near(row['kappa'], kappa)
                near(row['alpha'], alpha)
                assert left == list(row['left_counts'].values())
                assert right == list(row['right_counts'].values())
                agreements.append(po)
                kappas.append(kappa)
                alphas.append(alpha)
            for metric, values in [('mean_agreement', agreements),
                                   ('mean_defined_kappa', kappas),
                                   ('mean_defined_alpha', alphas)]:
                valid = [v for v in values if v is not None]
                near(report['summary'][metric], sum(valid) / len(valid))
    for sources in data['judge_references'].values():
        for report in sources.values():
            assert report['items'] == 100 and report['missing_judge_items'] == 0
            assert not report['headline_claims_eligible']
            scores = []
            for row in report['labels']:
                tp, fp, fn = (row[k] for k in ['true_positive', 'false_positive', 'false_negative'])
                p = tp / (tp + fp) if tp + fp else None
                r = tp / (tp + fn) if tp + fn else None
                f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
                for key, value in [('precision', p), ('recall', r), ('f1', f1)]:
                    near(row[key], value)
                assert row['human_positive'] == tp + fn
                assert row['judge_positive'] == tp + fp
                assert row['operational_gate'] == (p is not None and r is not None and p >= .8 and r >= .8)
                scores.append(f1 or 0)
            near(report['macro_f1'], sum(scores) / 6)
    for source in ['note', 'fischer_reason']:
        first, second = [data['judge_references'][ref][source]['labels'] for ref in ['Annotator 1', 'Annotator 2']]
        assert not any(a['operational_gate'] and b['operational_gate'] for a, b in zip(first, second))

    OUT.mkdir(exist_ok=True)
    rows = []
    for source in SOURCES:
        for ref in ['Annotator 1', 'Annotator 2']:
            report = data['judge_references'].get(ref, {}).get(source)
            if report is None:
                continue
            passes = sum(r['operational_gate'] for r in report['labels'])
            rows.append(f"{SOURCES[source]} & {ref[-1]} & {report['macro_f1']:.3f} & "
                        f"{100 * report['exact_multilabel_agreement']:.0f}\\% & {passes}/6 " + r'\\')
    summary = [r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
               r'Text source & Annotator & Macro-F1 & Exact match & Passing labels \\',
               r'\midrule', *rows, r'\bottomrule', r'\end{tabular}']
    (OUT / 'judge_summary.tex').write_text('\n'.join(summary) + '\n')

    rows = []
    for source, report in data['human_pairs']['Annotator 1|Annotator 2'].items():
        rows.append(r'\multicolumn{6}{@{}l}{\textit{' + SOURCES[source] + r'}}\\*')
        for i, row in enumerate(report['labels']):
            rows.append(f"{NAMES[row['label']]} & {row['left_counts']['present']} & "
                        f"{row['right_counts']['present']} & {100 * row['agreement']:.0f}\\% & "
                        f"{number(row['kappa'])} & {number(row['alpha'])} " + (r'\\*' if i < 5 else r'\\'))
        rows.append(r'\addlinespace[3pt]')
    human = [r'\begin{longtable}{@{}lrrrrr@{}}',
             r'\caption{Human label reproducibility on one hundred shared texts per source. A1+ and A2+ count labels marked present by Annotator 1 and Annotator 2, respectively. Agreement includes absent, present and unclear. Coefficients are label-specific.}\label{tab:app:e040_human_labels}\\',
             r'\toprule', r'Label & A1+ & A2+ & Agreement & $\kappa$ & $\alpha$ \\',
             r'\midrule\endfirsthead', r'\toprule',
             r'Label & A1+ & A2+ & Agreement & $\kappa$ & $\alpha$ \\',
             r'\midrule\endhead', r'\bottomrule\endfoot', *rows, r'\end{longtable}']
    (OUT / 'human_labels.tex').write_text('\n'.join(human) + '\n')

    rows = []
    for source in SOURCES:
        for ref in ['Annotator 1', 'Annotator 2']:
            report = data['judge_references'].get(ref, {}).get(source)
            if report is None:
                continue
            rows.append(r'\multicolumn{7}{@{}l}{\textit{' + SOURCES[source] + ', ' + ref + r'}}\\*')
            for i, row in enumerate(report['labels']):
                rows.append(f"{NAMES[row['label']]} & {row['human_positive']} & {row['judge_positive']} & "
                            f"{number(row['precision'])} & {number(row['recall'])} & {number(row['f1'])} & "
                            + ('Yes' if row['operational_gate'] else 'No') + ' '
                            + (r'\\*' if i < 5 else r'\\'))
            rows.append(r'\addlinespace[3pt]')
    judge = [r'\begin{longtable}{@{}lrrrrrr@{}}',
             r'\caption{Frozen judge performance against each human separately. H+ and J+ are human and judge positives after excluding human-unclear judgments. P, R and F1 denote precision, recall and F1. Passing requires both observed P and R at least $0.80$. A dash is undefined.}\label{tab:app:e040_judge_labels}\\',
             r'\toprule', r'Label & H+ & J+ & P & R & F1 & Pass \\',
             r'\midrule\endfirsthead', r'\toprule',
             r'Label & H+ & J+ & P & R & F1 & Pass \\',
             r'\midrule\endhead', r'\bottomrule\endfoot', *rows, r'\end{longtable}']
    (OUT / 'judge_labels.tex').write_text('\n'.join(judge) + '\n')
    print('Verified source/figure hashes, 12 human coefficient sets, 30 judge precision/recall/F1 sets, all gates and five macro-F1 summaries. Rebuilt three tables.')


if __name__ == '__main__':
    main()
