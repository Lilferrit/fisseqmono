# OvWT: `auroc_median_fold` only, no calibration

**Commit:** OVWT_BATCHWISE writes one distinguishability score, `auroc_median_fold`, plus the
per-fold `auroc_folds` it is the median of. `auroc_pooled`, `auroc_median_barcode`, the
per-fold Platt calibrator (`calibrate` / `params.ovwt_calibrate`) and `cell_scores.parquet` are
gone. `models.pkl` holds one booster per fold instead of `(booster, calibrator)` pairs.

**Why.** On real data `auroc_median_fold` is the only OvWT score that gave reasonable results.
`auroc_pooled` and `auroc_median_barcode` pool scores from different fold models into one ROC
curve; the calibrator was meant to put those scores on a common scale, and the per-cell
out-of-fold scores in `cell_scores.parquet` existed for the same pooling. A per-fold AUROC
ranks one model's scores only, so it needs neither.

## Code changes

1. `fisseq_common.stages.ovwt`: `OvwtParams.calibrate` is removed. Each fold scores its test
   slice with its own booster and records its AUROC; the per-barcode loop and the out-of-fold
   score vector are gone. `ovwt_batchwise` returns `(results, models)`; `run_ovwt` no longer
   writes `cell_scores.parquet`. The inner 80/20 split stays (renamed train/eval): it is
   XGBoost's early-stopping set, cut with the same seed, so the boosters are unchanged.
2. `fisseq_common.global_aggregation.OVWT_SCORES` and `fisseqborn.ovwt.SCORES` are
   `("auroc_median_fold",)`, so COMBAT_OVWT, `fisseqborn-global`, `OvwtScores.correct` /
   `combat` and fisseq-structview default to it. `OvwtScores.per_variant` and
   `Profiles.distinguishability` default to `score="auroc_median_fold"`. Other score columns of
   older runs still load when named.
3. `PipelineLayout.ovwt_cell_scores` is removed; the OVWT_BATCHWISE module no longer passes
   `calibrate=` or emits `cell_scores.parquet`, and `ovwt_calibrate` is gone from both
   pipelines' `params.yaml`. A profile that still sets it is ignored.

## Output change

| File | Change |
|---|---|
| `ovwt_batchwise*/<batch>/cell_scores.parquet` | removed |
| `ovwt_batchwise*/<batch>/results.parquet` | `auroc_pooled`, `auroc_median_barcode` dropped; see below for `data` |
| `combat*/ovwt_scores.parquet` | `auroc_pooled`, `auroc_median_barcode` dropped; `auroc_median_fold` 0.5 instead of NaN |

**`embeddings`, `embeddings_two`:** their fixtures ran with `ovwt_calibrate: false`, and
`auroc_folds` and `auroc_median_fold` are identical.

**`data`:** this fixture ran with the calibrator on. 12 of its 24 fold AUROCs are unchanged
and the other 12 are exactly `1 - old`: on those folds the fitted sigmoid had a negative slope,
so calibration reversed the model's ranking (Platt scaling is monotonic, but not necessarily
increasing). `auroc_median_fold` moves by up to 0.14 as a result. The fixture's variants are
barely separable (AUROCs near 0.5), which is where a calibrator fitted on a small eval slice
can come out reversed; with the calibrator gone, every fold AUROC is that fold model's own
ranking.

**ComBat (`embeddings_two`):** every input `auroc_median_fold` in this tiny fixture is 0.5.
Corrected jointly with two other constant columns, ComBat's empirical Bayes step gave NaN
(report 14). A single column runs without empirical Bayes
(`fisseq_common.combat`), and the constant comes back unchanged.

`feature_select_batchwise/batch1/output.parquet` in `data` recaptured with a 1e-16 difference
in `meta_impact_score` (floating-point summation order, not this change) and was left at its
previous version.

`tests/test_layout_load.py` now also knows the layout's ComBat paths; the `embeddings_two`
reference has published them since report 11.
