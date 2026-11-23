# Annotation figures

`analysis/` contains the plotting scripts and locked environment for the
annotation aggregates in the dataset. To redraw the figures, copy the `e040`
and `production_annotations` directories from the dataset's `data/thesis/`
into `thesis/images/results/data/`, then run:

```sh
uv sync --locked --project thesis/analysis
uv run --locked --project thesis/analysis python thesis/analysis/scripts/plot_judge_results.py
uv run --locked --project thesis/analysis python thesis/analysis/scripts/plot_production_annotations.py
```

The scripts redraw saved aggregate values and intervals; they do not recover
individual annotations. `build_judge_results.py` is an import dependency of
the plots. Its standalone checks also require original figures and tables that
are not included here. Check the released aggregates with:

```sh
python3 thesis/verify_annotation_aggregates.py dataset/data/thesis
```
