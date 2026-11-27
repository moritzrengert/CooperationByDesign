#!/usr/bin/env python3
"""Recompute released human equivalence tests from group-level summaries."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
ALPHA=0.05
METRICS=('first5_pct','late5_pct','change_pp')
MARGINS=(5.0,10.0,15.0)

def welch_equivalence(llm: np.ndarray, human: np.ndarray, margin_pp: float) -> dict[str, float | bool]:
    """Two-sample Welch TOST; both samples consist of independent group means."""
    if len(llm) < 2 or len(human) < 2 or margin_pp <= 0:
        raise ValueError("Need at least two groups per source and a positive margin.")
    llm = np.asarray(llm, dtype=float)
    human = np.asarray(human, dtype=float)
    if not np.isfinite(llm).all() or not np.isfinite(human).all():
        raise ValueError("Nonfinite group mean.")
    diff = float(llm.mean() - human.mean())
    a = float(llm.var(ddof=1) / len(llm))
    b = float(human.var(ddof=1) / len(human))
    se = float(np.sqrt(a + b))
    if se == 0:
        return {
            "difference_pp": diff, "se_pp": se, "welch_df": np.nan,
            "ci90_lo_pp": np.nan, "ci90_hi_pp": np.nan,
            "ci95_lo_pp": np.nan, "ci95_hi_pp": np.nan,
            "tost_p": np.nan, "equivalent": False, "clear_mismatch": False,
        }
    df = float((a + b) ** 2 / (a * a / (len(llm) - 1) + b * b / (len(human) - 1)))
    t90 = float(stats.t.ppf(1 - ALPHA, df))
    t95 = float(stats.t.ppf(1 - ALPHA / 2, df))
    ci90 = (diff - t90 * se, diff + t90 * se)
    ci95 = (diff - t95 * se, diff + t95 * se)
    p_lower = float(stats.t.sf((diff + margin_pp) / se, df))
    p_upper = float(stats.t.cdf((diff - margin_pp) / se, df))
    p_tost = max(p_lower, p_upper)
    return {
        "difference_pp": diff, "se_pp": se, "welch_df": df,
        "ci90_lo_pp": ci90[0], "ci90_hi_pp": ci90[1],
        "ci95_lo_pp": ci95[0], "ci95_hi_pp": ci95[1],
        "tost_p": p_tost, "equivalent": p_tost < ALPHA,
        "clear_mismatch": ci95[0] > margin_pp or ci95[1] < -margin_pp,
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.dataset/'data/thesis'
    llm=pd.read_csv(root/'extended/baseline_group_metrics.csv')
    human=pd.read_csv(root/'extended/human_group_metrics.csv')
    if llm.groupby(['model_slug','mechanism_key']).size().ne(20).any() or llm['model_slug'].nunique()!=19:
        raise ValueError('Unexpected released LLM group coverage')
    if human.groupby('mechanism_key').size().to_dict() != {'ccm':8,'sccm':8,'vcm':7}:
        raise ValueError('Unexpected human group coverage')
    rows=[]
    for (model,mechanism),g in llm.groupby(['model_slug','mechanism_key'],sort=True):
        h=human[human.mechanism_key.eq(mechanism)]
        for metric in METRICS:
            for margin in MARGINS:
                values=welch_equivalence(g[metric].to_numpy(),h[metric].to_numpy(),margin)
                rows.append({'model_slug':model,'mechanism_key':mechanism,'metric':metric,'margin_pp':margin,
                             'llm_mean_pct':g[metric].mean(),'human_mean_pct':h[metric].mean(),
                             'n_llm_groups':len(g),'n_human_groups':len(h),**values})
    actual=pd.DataFrame(rows);expected=pd.read_csv(root/'compact/human_equivalence_tests.csv')
    keys=['model_slug','mechanism_key','metric','margin_pp']
    actual=actual.sort_values(keys).reset_index(drop=True);expected=expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected,check_exact=False,rtol=1e-10,atol=1e-10,check_dtype=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);actual.to_csv(a.output,index=False)
    print(f'Verified {len(actual)} Welch TOST comparisons against released results.')
if __name__=='__main__':main()
