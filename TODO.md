# TODO

## Storage: keep cells × features in one table per track

Goal: the only cells × features table on disk is the one the ingest stage writes. Every later
stage writes keys (row identity + `meta_*`), fitted parameters or per-variant tables, and
rebuilds the normalized cells on demand (`fisseq_common.stages.filter.load_cells`).

Already done: NORMALIZE writes only `filtered_keys.parquet` and `normalizer.parquet`
(per-feature mean/std), and the embeddings track's QC_FILTER reads the meta-only
`metadata.parquet`.

Each item changes published outputs: regenerate `tests/reference/` and add a
`docs/diff-reports/` entry showing the aggregates, OvWT `results.parquet` and `output.parquet`
are unchanged.

### 1. Data pipeline: QC_FILTER writes keys only (largest saving)

`qc_filter/<batch>/filtered_cells.parquet` copies INPUT's whole cell table, plus another full
row for every pseudo-variant.

- [ ] INPUT (`fisseq_data_pipeline/input.py`, `select_output_columns`): write the identity
      columns as `meta_barcode`, `meta_aa_changes` (unsplit) and `meta_edit_distance`, not
      `upBarcode`/`aaChanges`/`editDistance`. Otherwise the `"features"` selector picks them up
      as features. Assign `meta_cell_index` (Int64, input row order).
- [ ] QC_FILTER (`fisseq_common/stages/qcfilter.py`, `filter_columns`): keep `meta_*` columns
      only (drop the CellProfiler-column rule). The lazy scan then reads only those columns.
- [ ] Data pipeline `conf/modules.config`: QC_FILTER uses the default column names and
      `assign_cell_index=false`.
- [ ] Join on `[meta_cell_index]`: make it the shared CellsInput / `DATA_JOIN_KEYS` default
      (`fisseq_common.stages.config`). `row_keys` still adds `meta_variant_tag`, so a
      pseudo-variant row joins its source cell's features, as in the embeddings pipeline.
- [ ] `workflows/fisseq.nf`: `norm_ch` carries INPUT's parquet as `cells`. NORMALIZE gets
      `(batch_stem, input_parquet, filtered_cells)`.
- [ ] Docs and tests: the `layout.filtered_cells` docstring, `docs/common/stages.md` (the
      `cells_file` field and the examples), the INPUT docs and
      `test_cells_input_defaults_to_the_data_join_keys`.

### 2. Embeddings CP track: read `cell_table.parquet` directly

`cp_features/<batch>/cp_features.parquet` copies `cell_table.parquet`'s CellProfiler columns.

- [ ] Drop BUILD_CP_FEATURES (`modules/local/build_cp_features`, `cp_features.py`).
      NORMALIZE_CP_FEATURES, OVWT_BATCHWISE_CP_FEATURES and
      AGGREGATE_FEATURE_TYPE_CP_FEATURES take `cell_table.parquet` with
      `feature_selector=features`.
- [ ] `cell_table.parquet` has no `meta_batch`, so set `join_keys` on the CP processes to
      `[meta_well, meta_tile, meta_cell_index]` (one batch per file). Check that the key
      dtypes in `CELL_META_SCHEMA` and `CELL_METADATA_SCHEMA` match.
- [ ] Layout: `EmbeddingsPipelineLayout(track="cp_features").features()` →
      `cell_images/<batch>/cell_table.parquet`. Also update `_MARKERS`,
      `test_publish_layout.py`, `docs/embeddings-pipeline/` and the Docker workflow's `paths`
      filter.

### 3. OvWT `models.pkl`

`cell_scores.parquet` is gone (report 15); `models.pkl` holds variants × folds boosters.

- [ ] Maybe: a `params.ovwt_save_models` gate for `models.pkl`.

### 4. Bootstrap splits: no per-replicate key files

`splits/bootstrap_<N>/half{1,2}.parquet` add up to cells × reps × keys.

- [ ] Compute the half inside AGGREGATE from `filtered_keys` with seed
      `random_seed + bootstrap_idx` (replacing `split_file` with `bootstrap_idx`/`half`).
      Then drop GENERATE_SPLIT and `splits/` from both pipelines and from the layout.
      Alternative: one file per experiment with one Int8 column per replicate.

### Run settings (no code)

- Keep `publish_mode: link`: `copy` doubles every published file against `work/`.
- `nextflow clean -f -k` after a successful run (or `cleanup = true` for runs that won't be
  resumed).
- Maybe: cast CellProfiler features to Float32 in INPUT. This halves the remaining table but
  changes numerics, so it needs its own diff report.

## Test runtime

Measured 2026-12-04 (`--durations`, local macOS run).

### fisseqborn (`packages/fisseqborn/tests`, 141s)

- [ ] `tests/integration/test_calibration_upstream.py` takes ~85s of it: the `brca1` module
      fixture fits the BRCA1 calibration with `N_BOOTSTRAP = 100` (60s), and
      `test_one_class_examples` fits two more at 40 bootstraps (17s + 8s). Mark the file `slow`
      and skip it by default, or lower the bootstraps if the tolerances still hold.
- [ ] Without that file the unit tests take about a minute. The slowest are `test_umap`
      (8s) and `test_calibration_core.py::test_synthetic_recovery[0-2]` (~5s each).

### Pipeline integration suites (data 63s, embeddings 245s) and root `tests/` (97s)

These run Nextflow end to end with `-profile local`, so most of the time is per-task overhead:

- Each task is a new `python -m` process, and importing the stage modules alone takes ~0.85s.
- Feature selection fans out to 7 methods × 3 bootstrap reps × 2 halves = 42 AGGREGATE_HALF
  tasks per experiment, plus the CORRELATE_FEATURES tasks.
- The embeddings suite has ~6 fixtures that each start a fresh `nextflow run`
  (`reproducibility_outputs` runs the pipeline twice from scratch).
- The root tests rerun every reference scenario (`data`, `embeddings`, `embeddings_two`).

Ideas:

- [ ] Fewer `feature_select_types` in the integration fixtures (e.g. `[median, KS]`), and only
      in the tests that need them all.
- [ ] Share one `nextflow run` across more embeddings fixtures, or `-resume` from the main run.
- [ ] Profile the ~0.85s stage import (`python -X importtime`). If xgboost, scikit-learn or
      Hydra dominate, import them only in the stages that use them.
