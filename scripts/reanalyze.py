#!/usr/bin/env python3
"""Recompute released public-good summaries and redraw annotation aggregates."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
PANELS = ('baseline', 'scratchpad', 'calculator', 'simulator_one_period', 'simulator_remaining_game', 'prompt_ablation', 'example_calculator', 'deepseek_sensitivity', 'qwen_recovery')
LIMITATIONS = ['The released figure builders use compact inputs and selected re-estimation; full published Pareto rankings and individual-level human and annotation analyses are not regenerated. Human-equivalence comparisons are recomputed from anonymized group summaries.', 'Human participant data and individual annotations are not released.', 'Annotation plots redraw aggregate inputs; they do not reconstruct individual annotations.', 'Full published Pareto rankings are not regenerated.']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True, help='root of downloaded dataset')
    p.add_argument('--output', type=Path, required=True, help='directory for generated products')
    p.add_argument('--only', choices=('all', 'tables', 'annotations', 'thesis', 'verify'), default='all')
    p.add_argument('--list', action='store_true', help='list supported and unavailable products')
    a = p.parse_args()
    if a.list:
        print('tables: public-good run summaries for nine panels; annotations: five aggregate figure pairs; thesis: visual-design/extended/E031/E033/E037 figure pairs and statistical and appendix tables from compact summaries; verify: frozen 987-cell comparison')
        for item in LIMITATIONS: print('Unavailable:', item)
        return
    data = a.dataset.resolve()
    thesis = data / 'data' / 'thesis'
    checksums = data / 'checksums.sha256'
    if not checksums.is_file() or not thesis.is_dir():
        p.error('dataset must be the dataset repository root containing checksums.sha256 and data/thesis')
    out = a.output.resolve()
    if out == data or out.is_relative_to(data) or out == CODE or out.is_relative_to(CODE):
        p.error('output must be outside the dataset and code checkouts')
    out.mkdir(parents=True, exist_ok=True)
    report = {'dataset_manifest_sha256': hashlib.sha256(checksums.read_bytes()).hexdigest(), 'requested': a.only, 'products': [], 'limitations': LIMITATIONS}
    try:
        subprocess.run(['sha256sum', '-c', str(checksums)], cwd=data, check=True, stdout=subprocess.DEVNULL)
        report['checksum'] = 'pass'
        if a.only in ('all', 'tables'):
            target = out / 'tables'; target.mkdir(exist_ok=True)
            for panel in PANELS:
                dest = target / (panel + '.csv')
                subprocess.run([sys.executable, str(CODE/'scripts/summarize_thesis_decisions.py'), str(thesis/'decisions'/f'{panel}.jsonl.gz'), str(dest)], check=True)
                report['products'].append(str(dest.relative_to(out)))
        if a.only in ('all', 'verify'):
            subprocess.run([sys.executable, str(CODE/'scripts/verify_thesis_tables.py'), str(thesis)], check=True)
            report['reference_cells'] = '987 verified'
        if a.only in ('all', 'annotations'):
            subprocess.run([sys.executable, str(CODE/'thesis/verify_annotation_aggregates.py'), str(thesis)], check=True)
            # Plot scripts resolve their inputs relative to their own checkout. Stage a
            # small copy so the released scripts can run without mutating the checkout.
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/'thesis'
                shutil.copytree(CODE/'thesis/analysis/scripts', root/'analysis/scripts', ignore=shutil.ignore_patterns('__pycache__'))
                for name in ('e040', 'production_annotations'):
                    shutil.copytree(thesis/name, root/'images/results/data'/name)
                for name in ('plot_judge_results.py', 'plot_production_annotations.py'):
                    subprocess.run([sys.executable, str(root/'analysis/scripts'/name)], check=True)
                figs = out/'figures'; figs.mkdir(exist_ok=True)
                for path in sorted((root/'images/results').glob('*')):
                    if path.suffix in ('.pdf', '.png'):
                        shutil.copy2(path, figs/path.name); report['products'].append(str((figs/path.name).relative_to(out)))
        if a.only in ('all', 'thesis'):
            human_out=out/'tables/human_equivalence_tests.csv';human_out.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run([sys.executable,str(CODE/'scripts/recompute_human_equivalence.py'),'--dataset',str(data),'--output',str(human_out)],check=True)
            report['products'].append(str(human_out.relative_to(out)))
            report['human_equivalence_comparison'] = '513 comparisons match released results from group summaries'
            with (thesis/'reference/public_good_cell_metrics.csv').open(newline='') as f:
                reference = {(r['model_slug'], r['mechanism_key']): 100*float(r['late']) for r in csv.DictReader(f) if r['arm']=='baseline' and r['fixed_count']=='0'}
            with (thesis/'visual_design/extended/derived/baseline_model_statistics.csv').open(newline='') as f:
                baseline = list(csv.DictReader(f))
            if len(baseline)!=57 or any((r['model_slug'],r['mechanism']) not in reference or abs(float(r['mean'])-reference[(r['model_slug'],r['mechanism'])])>1e-8 for r in baseline):
                raise ValueError('Baseline figure values do not agree with the released reference cells')
            report['baseline_figure_values'] = '57 cells match released reference'
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/'thesis'
                shutil.copytree(CODE/'thesis/analysis/e033', root/'scripts', ignore=shutil.ignore_patterns('__pycache__'))
                for name in ('e031', 'e033', 'extended'):
                    shutil.copytree(thesis/name, root/'images/results/data'/name)
                (root/'docs').mkdir(parents=True)
                (root/'chapters/appendices/e033_tables').mkdir(parents=True)
                shutil.copytree(thesis/'visual_design', root/'images/results/data', dirs_exist_ok=True)
                (root/'images/results/data/recovery_v2').mkdir(parents=True,exist_ok=True)
                recovery=root/'images/results/data/recovery_v2'
                for name in ('cell_statistics.csv','contrasts.csv','group_outcomes.csv'):
                    shutil.copy2(thesis/'compact/qwen_recovery'/name, recovery/name)
                (recovery/'raw_audit.json').write_text(json.dumps({'data_sha256':{'group_outcomes.csv':hashlib.sha256((recovery/'group_outcomes.csv').read_bytes()).hexdigest()}}))
                (root/'images/results/data/e037').mkdir(parents=True,exist_ok=True)
                for name in ('outcomes.csv', 'horizon.csv', 'memory.csv'):
                    shutil.copy2(thesis/'compact/provenance'/name, root/'images/results/data/e037'/name)
                for name in ('plot_remaining_evidence.py', 'plot_evidence.py', 'build_results_visual_design.py', 'build_extended_results.py', 'build_recovery_results.py', 'render_selected_final_figures.py', 'render_recovery_welfare_legacy.py', 'plot_provenance_sensitivity.py', 'write_remaining_tables.py', 'write_provenance_tables.py', 'write_editorial_tables.py'):
                    subprocess.run([sys.executable, str(root/'scripts'/name)], check=True)
                import pandas as pd
                for name in ('cell_statistics.csv','contrasts.csv'):
                    expected=pd.read_csv(thesis/'compact/qwen_recovery'/name)
                    actual=pd.read_csv(recovery/name)
                    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-10, atol=1e-10)
                    dest=out/'tables/qwen_recovery';dest.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(recovery/name,dest/name);report['products'].append(str((dest/name).relative_to(out)))
                report['recovery_table_comparison'] = 'two tables match released summaries within 1e-10'
                expected_figures=set(json.loads((thesis/'reference/thesis_figure_names.json').read_text()))
                actual_png={path.stem for path in (root/'images/results').glob('*.png')}
                actual_pdf={path.stem for path in (root/'images/results').glob('*.pdf')}
                if actual_png != expected_figures or actual_pdf != expected_figures:
                    raise ValueError('Thesis figure inventory differs; missing: '+', '.join(sorted(expected_figures - actual_png))+'; extra: '+', '.join(sorted(actual_png - expected_figures)))
                report['thesis_figure_inventory'] = f'{len(expected_figures)} figure pairs generated'
                expected_png=json.loads((thesis/'reference/thesis_png_sha256.json').read_text())
                png_paths=list((root/'images/results').glob('*.png'))
                mismatches=sorted(path.name for path in png_paths if expected_png.get(path.name)!=hashlib.sha256(path.read_bytes()).hexdigest())
                if set(expected_png)!={path.name for path in png_paths}:
                    raise ValueError('Thesis PNG reference inventory differs')
                report['thesis_png_comparison']={'matched':len(png_paths)-len(mismatches),'different':mismatches}
                if mismatches:
                    report['limitations'].append('Some PNGs differ from the frozen byte hashes; inspect thesis_png_comparison. Platform or font differences may affect rendering.')
                    print('Warning: generated PNG bytes differ from frozen hashes for',len(mismatches),'figures')
                for path in sorted((root/'images/results').glob('*')):
                    if path.suffix in ('.pdf','.png'):
                        dest=out/'figures';dest.mkdir(exist_ok=True);shutil.copy2(path,dest/path.name);report['products'].append(str((dest/path.name).relative_to(out)))
                extended_paths = sorted((root/'images/results/data/extended/derived').glob('*.csv'))
                expected_extended = json.loads((thesis/'reference/extended_table_sha256.json').read_text())
                if {path.name for path in extended_paths} != set(expected_extended):
                    raise ValueError('Generated extended table names differ from expected')
                for path in extended_paths:
                    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_extended[path.name]:
                        raise ValueError('Generated extended table differs from expected: ' + path.name)
                    dest=out/'tables/extended';dest.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest/path.name);report['products'].append(str((dest/path.name).relative_to(out)))
                report['extended_table_comparison'] = 'eleven tables match recorded hashes'
                table_paths = sorted((root/'chapters/appendices/e033_tables').glob('*.tex'))
                expected_tables = json.loads((thesis/'reference/e033_table_sha256.json').read_text())
                if {path.name for path in table_paths} != set(expected_tables):
                    raise ValueError('Generated E033 table names differ from expected')
                for path in table_paths:
                    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_tables[path.name]:
                        raise ValueError('Generated E033 table differs from expected: ' + path.name)
                    dest=out/'tables/e033';dest.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest/path.name);report['products'].append(str((dest/path.name).relative_to(out)))
                report['e033_table_comparison'] = 'five tables match recorded hashes'
                expected_extra = json.loads((thesis/'reference/additional_table_sha256.json').read_text())
                for name, expected_hash in expected_extra.items():
                    path = root/'chapters/appendices'/name
                    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                        raise ValueError('Generated additional table differs from expected: ' + name)
                    dest=out/'tables/additional';dest.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest/name);report['products'].append(str((dest/name).relative_to(out)))
                report['additional_table_comparison'] = f'{len(expected_extra)} tables match recorded hashes'

    except (subprocess.CalledProcessError, OSError, ValueError, AssertionError) as exc:
        report['status'] = 'failed'; report['error_type'] = type(exc).__name__
        (out/'coverage.json').write_text(json.dumps(report, indent=2)+'\n')
        raise
    report['status'] = 'complete_with_documented_limitations'
    (out/'coverage.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Wrote', out/'coverage.json')

if __name__ == '__main__': main()
