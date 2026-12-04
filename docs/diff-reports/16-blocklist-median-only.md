# Blocklists report `median_r` only; FINALIZE keeps every feature

**Commit:** BLOCKLIST writes `feature, median_r` and no longer applies a threshold, so
`feature_ok` is gone from every per-method and combined blocklist. FINALIZE_FEATURE_SELECT no
longer reads the blocklist, so `output.parquet` keeps every aggregate column.
`feature_select_min_correlation` is removed from both pipelines.

**Why.** fisseqborn already makes the reproducibility decision across experiments
(`fisseqborn-global --min-correlation`, `Blocklists.rethreshold`). With a threshold in the
pipeline as well, there were two places to set one, and the per-experiment `output.parquet`
silently dropped features under a cutoff that the cross-experiment step might not share. Now
the pipelines only measure, and fisseqborn decides.

## Code changes

1. `fisseq_common.stages.blocklist`: `compute_blocklist(corr_df)` returns `feature, median_r`;
   `BlocklistParams.minimum_correlation` is removed. COMBINE_BLOCKLISTS is unchanged apart from
   its log line.
2. `fisseq_common.stages.finalize`: `apply_blocklist` and `FinalizeConfig.block_list_file` are
   removed. The FINALIZE_FEATURE_SELECT module no longer takes the combined blocklist, and
   neither workflow joins it into FINALIZE's input. BLOCKLIST and COMBINE_BLOCKLISTS still run
   and publish to the same paths.
3. `feature_select_min_correlation` is removed from both `params.yaml` files and from
   BLOCKLIST_BATCHWISE's `ext.args`. A profile that still sets it runs with a warning (in the
   embeddings pipeline the same goes for `reproducibility_min_correlation`).
4. fisseqborn: `write_global` requires `min_correlation` unless `blocklist=False`, and
   `fisseqborn-global` requires `--min-correlation` unless `--no-blocklist`. Each experiment's
   verdict is `median_r >= min_correlation`, and a null `median_r` is not OK. Before this
   change, leaving the threshold out meant using the pipeline's `feature_ok`. `Blocklists.table`,
   `tile_table` and `consensus` need `rethreshold(min_r)` first.

## Output change

| File | Change |
|---|---|
| `feature_select_batchwise/<batch>/blocklists/<method>.parquet` | `feature_ok` dropped; `feature`, `median_r` identical |
| `feature_select_batchwise/<batch>/blocklist.parquet` | the same |
| `feature_select_batchwise/<batch>/output.parquet` | every aggregate column kept; `meta_impact_score` changes in `data` |

**`data`:** 28 of batch1's 35 features and 29 of batch2's failed the old 0.5 threshold. They are now in `output.parquet` (15 → 43 and 14 → 43 columns). The kept columns'
values are unchanged, because the z-score is per feature. `meta_impact_score` is a cosine
distance over every feature column, so it is now computed over all of them (e.g. batch1
`0.88, 0.41, 0.16, 0.23` → `0.68, 0.35, 0.44, 0.38`).

**`embeddings`, `embeddings_two`:** the same column additions (`embeddings` batch1: the 1860
of 2688 dimensions that failed the threshold, 1220 → 3080 columns). `meta_impact_score` is 0.5 for every variant before and after: the fixture has
too few variants for it to vary.

Nothing else changes: the stage-1 aggregates, OvWT and ComBat outputs are identical.
