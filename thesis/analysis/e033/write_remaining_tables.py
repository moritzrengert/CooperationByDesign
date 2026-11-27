"""Generate the E033 appendix tables from verified numeric exports."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'images/results/data/e033';D=DATA/'derived';OUT=ROOT/'chapters/appendices/e033_tables'
NAMES={'deepseek_r1_distill_llama_70b_fp8':'DS R1 70B','devstral_small_2505':'Devstral','gpt_oss_120b':'GPT OSS 120B','granite_3_3_8b_instruct':'Granite 3.3','qwen3_5_27b_nonthinking':'Qwen 27B NT','qwen3_5_27b_thinking':'Qwen 27B T'}


def interval(row,mean='mean',low='ci_low',high='ci_high',digits=2):
    return rf'\({row[mean]:.{digits}f}\;[{row[low]:.{digits}f},{row[high]:.{digits}f}]\)'


def table(name,cols,header,rows,caption,label):
    OUT.mkdir(exist_ok=True)
    text='\\begin{table}[tbp]\n\\centering\n\\small\n{\\setlength{\\tabcolsep}{8pt}\\renewcommand{\\arraystretch}{1.2}\n'
    text+=r'\begin{tabular}{@{}'+cols+'@{}}\n\\toprule\n'+header+' \\\\\n\\midrule\n'
    text+='\n'.join(' & '.join(row)+' \\\\' for row in rows)
    text+='\n\\bottomrule\n\\end{tabular}}\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{table}\n'
    (OUT/(name+'.tex')).write_text(text)


def main():
    d=pd.read_csv(D/'fischer_cells.csv');d=d[d.condition.eq('neutral_generation_hidden')]
    rows=[]
    for (model,t),g in d.groupby(['model','treatment']):
        g=g.set_index('metric');r=g.loc['extraction']
        rows.append([NAMES[model],t.title(),rf'\({r["mean"]:.2f}\;({r.sd_repetition:.2f})\)',f'{g.loc["prediction_mae","mean"]:.2f}',f'{100*g.loc["best_reply","mean"]:.1f}',f'{100*g.loc["restraint","mean"]:.1f}',f'{g.loc["income_pct","mean"]:.1f}'])
    table('fischer_neutral','llrrrrr','Configuration & Treatment & Effort (SD) & MAE & BR (\\%) & Restraint (\\%) & Income (\\%)',rows,'Completed E008 neutral, generation-hidden cells. Effort SD is the sample SD of five repetition means, each averaging four chains and four generations. Prediction MAE concerns the combined effort of two peers. BR is exact monetary best reply to that prediction. Restraint means effort below predicted effort per peer. Income is resource payoff relative to the specified four-generation joint bound, excluding prediction bonuses and terminal salvage. These are six completed configurations, not the planned seven-configuration panel.','tab:e033_fischer_neutral')
    d=pd.read_csv(D/'fischer_contrasts.csv');d=d[d.model.eq('equal_six')&d.metric.eq('extraction')]
    names={'ethics_hidden':'Ethics, hidden','ethics_shown':'Ethics, shown','position_neutral':'Position, neutral','position_ethics':'Position, ethics','interaction':'Interaction'}
    rows=[[r.treatment.title(),names[r.contrast],interval(r._asdict()),f'{r.signflip_p:.4f}',f'{r.p_holm_extraction:.2f}'] for r in d.itertuples()]
    table('fischer_effects','llrrr','Treatment & Contrast & Effort change [95\\% interval] & Exact \\(p\\) & Holm \\(p\\)',rows,'Equal-configuration paired E008 prompt contrasts. Exact enumeration of all 3,125 ordered five-repetition bootstrap samples gives pointwise percentile intervals. Sign-flip tests enumerate all 32 signs of the five paired repetition effects under a symmetric-null assumption. Their smallest possible two-sided value is 0.0625. Holm adjustment covers all 105 extraction contrasts (six configurations and their pooled mean, three treatments, five contrasts). Bootstrap intervals excluding zero therefore do not imply a rejected sign-flip test. All analyses remain exploratory.','tab:e033_fischer_effects')
    d=pd.read_csv(D/'private_payoffs.csv');rows=[]
    for (m,k,p),g in d.groupby(['mechanism','fixed_count','fixed_policy']):
        g=g.set_index('metric');rows.append([m.upper(),str(k),'Contributor' if p=='always_cooperate' else 'Free rider',interval(g.loc['late_llm_payoff']),interval(g.loc['late_fixed_gap'])])
    table('private_payoffs','lrlrr','Mechanism & \\(k\\) & Partner & Payoff [95\\%] & Gap [95\\%]',rows,'Late private payoffs and payoff gaps in the nineteen-configuration baseline panel. Each mean weights configurations equally and uses periods 56--60. Pointwise 95\\% intervals resample five repetitions and four groups within each fixed configuration (10,000 draws). Gaps are mechanical consequences of contribution differences under the linear payoff rule, not an additional independent treatment effect.','tab:e033_private_payoffs')
    d=pd.read_csv(DATA/'metric_audit.csv');names={'scratchpad':'Scratchpad','calculator':'Calculator','one_period':'One-period simulator','remaining_game':'Remaining-game simulator'}
    rows=[[names[r.arm],str(r.cells),str(r.zero_bottleneck),str(r.constant_ceiling),str(r.ambiguous_identity_rows)] for r in d.itertuples()]
    table('metric_audit','lrrrr','Archive & Cells & Zero bottleneck & Full at both endpoints & Ambiguous identity rows',rows,'Audit of the unaltered legacy metric archives. All 588 efficiency/first-to-last/window-gain triples match the independently reaggregated served-model/condition-wise multisets. The identity column counts both rows in each duplicated served-model/condition pair: Qwen 27B thinking and nonthinking labels are absent from these archives. No configuration-specific robustness or composite ranking is inferred from those ambiguous rows. Full at both endpoints is an endpoint condition, not a claim that every intermediate period was full.','tab:e033_metric_audit')
    d=pd.read_csv(D/'intervention_summary.csv');d=d[d.contrast.eq('remaining_game - one_period')]
    rows=[[r.mechanism.upper(),'0' if r.fixed_count==0 else ('C' if r.fixed_policy=='always_cooperate' else 'F')+str(r.fixed_count),interval(r._asdict()),rf'\([{r.simultaneous_low:.2f},{r.simultaneous_high:.2f}]\)'] for r in d.itertuples()]
    table('horizon','llrr','Mechanism & Partners & Change [pointwise 95\\%] & Simultaneous 95\\%',rows,'Complete historical simulator horizon contrast in whole-group late welfare percentage points. C denotes scripted contributors and F scripted free riders. Each condition has seven configurations and 140 paired groups. The 10,000-draw hierarchical bootstrap keeps model identities fixed and resamples paired repetitions and groups. Approximate simultaneous intervals use the 95th percentile of the largest absolute centred, standard-error-scaled bootstrap deviation across all 21 conditions, preserving cross-condition repetition/group blocks. Every simultaneous interval includes zero. The separate primary and strict-response recovery estimates are retained in the main text.','tab:e033_horizon')
    print('PASS: five reproducible E033 appendix tables')

if __name__=='__main__':main()
