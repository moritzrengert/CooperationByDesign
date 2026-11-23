# Cooperation by Design
Experiments on cooperation among language-model agents in public-good and common-pool-resource games. The study compares contribution mechanisms, human benchmarks, fixed partners, prompts, memory, and decision aids.

The [dataset](https://huggingface.co/datasets/moritzrengert1/CooperationByDesign) contains the decision records and analysis inputs.

## Reproduce the thesis tables
Download the dataset and run the check with Python 3.11 or later:
```s
uvx --from huggingface_hub hf download moritzrengert1/CooperationByDesign \
  --repo-type dataset --local-dir dataset
python3 scripts/verify_thesis_tables.py dataset/data/thesis
python3 scripts/verify_thesis_export.py dataset/data/thesis
python3 scripts/verify_recovery_summary.py dataset/data/thesis
python3 scripts/verify_thesis_traces.py dataset/data/thesis
```
The first check compares early, late, and overall welfare in 987 public-good cells against the thesis's saved cell table. The other checks cover run counts, payoffs, paired recovery summaries, and alignment of saved model and tool traces. To summarize a panel separately:
```sh
python3 scripts/summarize_thesis_decisions.py \
  dataset/data/thesis/decisions/baseline.jsonl.gz baseline.csv
```
The dataset card documents panel coverage, selection, and the remaining reproducibility limits. `thesis/README.md` describes the annotation figures.

## Repository
```t
├── configs/                 Experiment configurations
├── data/                    Dataset link
├── scripts/                 Analysis, export, and verification scripts
├── src/                     Game and agent code
│   ├── analysis/            Metrics
│   ├── games/               Game rules
│   └── mechanisms/          Contribution mechanisms
├── thesis/                  Annotation analysis and verification
│   ├── analysis/            Plotting scripts and locked environment
│   ├── README.md            Figure reproduction instructions
│   └── verify_annotation_aggregates.py
├── pyproject.toml           Python dependencies
└── uv.lock                  Locked dependencies
```

## Citation
If you use this repository or the dataset, please cite the workshop paper:
```bibtex
@misc{rengert2026cooperation,
  title        = {Cooperation Is Not Competence - Conditional Commitments in LLM Public-Good Games},
  author       = {Rengert, Moritz and Heitzig, Jobst and Asano, Yuki M.},
  year         = {2026},
  howpublished = {AI4GOOD Workshop at NeurIPS 2026},
  url          = {https://openreview.net/forum?id=kPlDB7wb0V}
}
```
