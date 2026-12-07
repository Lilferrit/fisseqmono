# Architecture

## Overview

Each FISSEQ/VIS-seq experiment produces a population of segmented,
barcoded cells. starcall-workflow writes, per well, a cell table (one row per
cell: genotype, barcode, edit distance and CellProfiler measurements) and a
cell dataset (one fluorescence crop and mask per cell). Instead of analysing
the hand-engineered CellProfiler features (the `fisseq-data-pipeline` path),
this pipeline embeds each cell's crop with a pretrained **Cell-DINO** vision
transformer and runs the same downstream variant-vs-wildtype analysis on the
learned embedding space instead of a curated feature space.

Downstream of the embeddings, the analysis *is* fisseq-data-pipeline's: the same shared
stages (`fisseq_common.stages`), Nextflow modules, process names, parameters and publish
layout (see [Shared stages](../common/stages.md)). What this pipeline adds is everything
upstream of a cell table: reading starcall's per-well outputs and the Cell-DINO
embeddings. It doesn't run starcall-workflow; it reads what a finished starcall run wrote.

High-level shape:

```text
Per experiment (runs independently)
  PLAN_EXPERIMENTS ─┬─► EMBED_CELLS (one task per well, ──► CONCAT_EMBEDDINGS ─────────┐
   (wells: celltable │   from the well's celldataset)       (stacks the wells, joins     │
    + celldataset)   │                                        metadata.parquet)    ▲     │
                     └─► BUILD_CELL_TABLE ──► BUILD_CELL_METADATA ─────────────────┘     │
                          (cell_table.parquet)  (metadata.parquet) ─► QC_FILTER ─────────┤
                                                                                         ▼
                                                                                    NORMALIZE
                                                                     (QC-passed keys + WT-fitted z-score)
                                                                   ┌────────────────────┴─────────┐
                                                                   ▼                              ▼
                                                  Bootstrap feature selection             OVWT_BATCHWISE
                                                  (per-method aggregates z-scored         (distinguishability
                                                  to the synonymous variants; split       scores)
                                                  halves -> correlation -> blocklist
                                                  -> FINALIZE_FEATURE_SELECT)
```

Every output is per experiment except ComBat's (`run_combat`: COMBAT_FEATURES and COMBAT_OVWT
per track, one table each stacked across experiments in `combat/` and `combat_cp_features/`).
The other cross-experiment steps (the blocklist vote, variant-wise
median pooling, PCA, and pooled distinguish-ability scores) are done by `fisseqborn-global`
in the fisseqborn package, from these published outputs; see decision 8.

Each experiment's `wells:` list names, per well, starcall's cell table CSV
(`celltable`) and cell dataset (`celldataset`); see
[Data contracts](#cell-table-and-cell-dataset-starcall-workflow-output).
`BUILD_CELL_TABLE` reads every well's CSV into the experiment's
`cell_table.parquet`, the only table the metadata and CellProfiler stages read.
`EMBED_CELLS` runs once per well, straight from the plan, in parallel with
`BUILD_CELL_TABLE`, so a GPU task killed partway loses one well rather than the
experiment (and `-resume` reruns only that one). It writes only each cell's key
and embedding. `CONCAT_EMBEDDINGS` stacks an experiment's wells into its
`embeddings.parquet` once every one has embedded and inner-joins
`metadata.parquet` on the key, so every `meta_*` value comes from the cell
table (decision 21).

### CellProfiler-feature track (optional second track)

A second, parallel track processes the same experiments' hand-engineered
CellProfiler measurements alongside the cellDINO-embedding track above --
the whole point being the two are directly comparable, run against the
same cells. QC filtering isn't duplicated: this track's own filter stage
joins against `QC_FILTER`'s existing output instead of running QC a
second time. That shared `QC_FILTER` hangs off `BUILD_CELL_METADATA`, not
off either track, so neither track can take the other down -- see
decision 17.

```text
Per experiment, cp_features: true only
  BUILD_CELL_TABLE ──────────────► BUILD_CP_FEATURES ─┐
    (same cell_table.parquet)                         ├─► NORMALIZE_CP_FEATURES
         └─► BUILD_CELL_METADATA ─► QC_FILTER ────────┘          │
              (shared with the embeddings track --   ┌──────────┴──────────────┐
               not rerun)                            ▼                         ▼
                                  AGGREGATE_FEATURE_TYPE_CP_FEATURES   OVWT_BATCHWISE_CP_FEATURES
```

The CellProfiler track runs the same shared modules on the CellProfiler columns
(`feature_selector=features`), without the bootstrap feature selection.

## Terminology map

| Term | This pipeline's stage | Code |
| --- | --- | --- |
| Cell table | starcall's per-well `{well}_grid.cellprofiler_{pipeline}.cells_full.csv` (`celltable`); `BUILD_CELL_TABLE` reads every well's into one `cell_table.parquet` | `build_cell_table.py`, the only stage that reads the CSVs -- see [Data contracts](#cell-table-and-cell-dataset-starcall-workflow-output) |
| Cell dataset | starcall's per-well WebDataset of cell crops, `{well}_cell_crops_{pipeline}_{crop_size}/` (`celldataset`) | `cell_dataset.py`, the one place the sample format is spelled out; read by `EMBED_CELLS` (and `BUILD_CELL_TABLE`, for the well's name) |
| `table_row` | a cell dataset sample's json field: the cell's 0-based row in its well's cell table | becomes `meta_cell_index`, the key the embeddings join the cell table on |
| Cell Metadata | `BUILD_CELL_METADATA` | `cell_metadata.py`: `meta_batch` plus `cell_table.parquet`'s key and QC `meta_*` columns |
| Cell Embeddings | `EMBED_CELLS` (one task per well), then `CONCAT_EMBEDDINGS` | `embed.py`, wrapping Meta's `dinov2` Cell-DINO; `concat_embeddings.py` stacks the wells and joins `metadata.parquet` |
| QC_FILTER | `QC_FILTER` (shared) | `fisseq_common.stages.qcfilter` |
| NORMALIZE | `NORMALIZE` (shared) | `fisseq_common.stages.filter`: QC-passed keys + a normalizer fit on the wildtype cells |
| OVWT_BATCHWISE | `OVWT_BATCHWISE` (shared) | `fisseq_common.stages.ovwt` |
| Bootstrap feature selection | `AGGREGATE_FEATURE_TYPE_BATCHWISE`, `AGGREGATE_FEATURE_TYPE_PASSTHROUGH`, `GENERATE_SPLIT_BATCHWISE`, `AGGREGATE_HALF_BATCHWISE`, `CORRELATE_FEATURES_BATCHWISE`, `BLOCKLIST_BATCHWISE`, `COMBINE_BLOCKLISTS_BATCHWISE`, `FINALIZE_FEATURE_SELECT_BATCHWISE` (shared) | `fisseq_common.stages.{aggregate,generatesplit,correlatefeatures,blocklist,combineblocklists,finalize}` |
| CellProfiler Feature Dataset | `BUILD_CP_FEATURES` | `cp_features.py`: the same six `meta_*` columns plus every non-`meta_` column of `cell_table.parquet` -- the CellProfiler columns, under their own names |
| CellProfiler track | `NORMALIZE_CP_FEATURES`, `AGGREGATE_FEATURE_TYPE_CP_FEATURES`, `OVWT_BATCHWISE_CP_FEATURES` (shared) | the same modules, `feature_selector=features` |

## Architecture decisions

1. **A package of the fisseqmono workspace**, next to `fisseq-data-pipeline`, and a
   consumer of `starcall-workflow`'s outputs, following the same Python (Hydra + polars)
   conventions. Orchestration is Nextflow DSL2.
2. **Every stage downstream of the cell table is fisseq-common's.** This pipeline once
   vendored the pieces of `fisseq-data-pipeline` it needed, then shared them through thin
   wrapper modules with its own process names, parameters and outputs. Now both pipelines
   run the same entry points (`python -m fisseq_common.stages.<stage>`) from the same
   Nextflow modules, under the same process names, with the same parameters and publish
   layout. This package keeps only the cellDINO-specific stages (`PLAN_EXPERIMENTS`,
   `BUILD_CELL_TABLE`, `BUILD_CELL_METADATA`, `EMBED_CELLS`, `CONCAT_EMBEDDINGS`,
   `BUILD_CP_FEATURES`) and its workflow; its `conf/modules.config` sets what differs:
   `join_keys`, `feature_selector` and the publish paths.
3. **Cell-DINO** = Meta's `dinov2` repo, run in **Bag of Channels** mode by
   default (though not every real checkpoint is bag-of-channels -- see
   [below](#embed_cells-cell-dino-inference-internals)).
4. **OvWT distinguish-ability metric**: one binary XGBoost classifier per
   variant vs. wildtype, run on embedding columns instead of CellProfiler
   feature columns -- *k*-fold cross-validated, giving each variant one test
   AUROC per fold and their median (`auroc_median_fold`) -- the shared
   [OvWT stage](../common/stages.md#ovwt).
5. **Cells are z-scored against wildtype, aggregates against the synonymous variants**, as
   in fisseq-data-pipeline. `NORMALIZE` fits a per-dimension `Normalizer` on the wildtype
   cells; the per-method aggregates are then z-scored against the experiment's synonymous
   variants (`normalize_to_synonymous`), which needs at least two synonymous variants per
   experiment. (This pipeline used to fit the cell-level z-score on untagged synonymous
   variants instead.)
6. **No PCA or UMAP in the pipeline.** Cross-experiment PCA is `fisseqborn-global`'s.
7. **The normalizer is fit once per experiment** (`NORMALIZE`) and applied by each
   consumer when it rebuilds the normalized cells, rather than refit inside each stage.
8. **No cross-experiment stages but ComBat.** The pipeline's former global stages
   (GLOBAL_BLOCKLIST, GLOBAL_VARIANT_EMBEDDINGS, GLOBAL_VARIANT_DISTINGUISHABILITY and the
   two CellProfiler-track ones) moved to fisseqborn (`fisseqborn-global`,
   `fisseq_common.global_aggregation`), which pools either pipeline's runs with the same
   methods.
9. **Cross-experiment distinguish-ability pooling is two steps, not one**
   (now in fisseqborn): each experiment's
   `auroc_median_fold` is first z-scored against that same experiment's
   own synonymous variants, *then* the z-scored values are medianed across
   experiments -- rather than medianing raw AUROC directly.
10. **No pipeline stage copies another stage's data wholesale -- outputs
    reference each other by join key instead**, the same pattern
    `QC_FILTER` already uses. `NORMALIZE` publishes only the
    QC-passed keys and the fitted `Normalizer` stats; every
    downstream consumer joins back to `CONCAT_EMBEDDINGS`' single
    `embeddings.parquet` and applies the normalizer itself.
11. **One `random_seed` field, defined once on the shared `AppConfig`
    base, reused by every stage that needs randomness** -- not a separate
    `random_state`/seed field owned by each stage's own config. A single
    pipeline-level `--random_seed` override therefore reproduces an
    entire run's stochastic stages (`OVWT_BATCHWISE`'s CV/XGBoost/
    train-eval split, `GENERATE_SPLIT_BATCHWISE`'s halves, the wildtype and pseudo-variant
    downsampling) at once.
12. **Default pipeline parameters live in a YAML file (`params.yaml`,
    package root), not in a profile**. Profiles carry executor/deployment
    settings only; see [Configuration](configuration.md).
13. **The pipeline runs containerized by default**: one Docker image
    bundles the Python package, its dependencies and (for `EMBED_CELLS`) the
    CUDA/torch stack. Docker is the default; `-profile apptainer` runs the
    same image through Apptainer, and `-profile local` opts out entirely
    (what the test suite and CI use) -- see
    [Nextflow Workflow](nextflow.md#profiles-and-containers).
14. **The CellProfiler-feature track is the same shared modules, not a fork.**
    `NORMALIZE_CP_FEATURES`, `AGGREGATE_FEATURE_TYPE_CP_FEATURES` and
    `OVWT_BATCHWISE_CP_FEATURES` are the shared `FILTER`, `AGGREGATE` and `OVWT_BATCHWISE`
    modules, run on `cp_features.parquet` with `feature_selector=features` and published
    under `*_cp_features` directories.
15. **QC filtering is computed once, reused by both tracks.** Both tracks
    score the same cells, and QC filtering (edit distance / barcode
    counts / variant barcode counts) only ever looks at `meta_*` columns
    -- never the feature space -- so `NORMALIZE_CP_FEATURES` joins directly
    against `QC_FILTER`'s existing `filtered_cells.parquet` rather than
    running a second `QC_FILTER` process. See decision 17 for where that
    single `QC_FILTER` sits in the graph.
16. **The pipeline reads starcall-workflow's per-well outputs; it doesn't run
    starcall.** starcall cuts the cell crops itself (its `make_cell_webdataset`
    rule, one cell dataset per well) and writes the well's cell table
    (`cells_full.csv`), so an experiment is just those two paths per well, and
    the image carries no starcall code or environment. Two stages read them,
    each one kind: `BUILD_CELL_TABLE` is the only stage that reads the cell
    table CSVs, and `EMBED_CELLS` the only one that reads crops.
    `BUILD_CELL_TABLE` reads each CSV with
    `fisseq_common.starcall.scan_starcall_csv` (only the columns it needs, at
    stated dtypes), renames the genotype columns (named per experiment:
    `barcode_col_name`/`aa_changes_col_name`/`edit_distance_col_name`) to
    `meta_barcode`/`meta_aa_changes`/`meta_edit_distance`, relabels `wt_label`
    as `WT`, adds `meta_variant_class` and, with `cp_features`, keeps the
    CellProfiler columns `feature_pattern` matches under their own names. So
    nothing downstream needs the column-name overrides, and
    `BUILD_CELL_METADATA` and `BUILD_CP_FEATURES` read only
    `cell_table.parquet`. The sample format lives in one module,
    `cell_dataset.py`, so a change to it on starcall's side is a change there.
17. **`QC_FILTER` hangs off its own metadata stage, so the two tracks
    fail independently.** Since decision 15 has the CellProfiler track reuse
    the cellDINO track's QC output, QC must not depend on anything
    image-reading: an embedding failure would otherwise take down both
    tracks at once, which on a cluster (where every module carries
    `errorStrategy 'ignore'`) shows up only as silently missing outputs.
    `BUILD_CELL_METADATA` (`cell_metadata.py`) projects `BUILD_CELL_TABLE`'s
    `cell_table.parquet` down to the six `meta_*` columns QC reads, and
    feeds QC directly. The trunk both tracks share, `BUILD_CELL_TABLE` ->
    `BUILD_CELL_METADATA` -> `QC_FILTER`, reads no image; off it hang two
    independent chains, each consuming the same QC output but neither
    depending on the other. This
    matches `fisseq-data-pipeline`'s own shape, where `INPUT` -> `QC_FILTER`
    is likewise the shared trunk and QC the fan-out point.
    The projection can't be folded into `QC_FILTER` itself: the cell
    table has no `meta_batch`, the first of the pipeline's `join_keys`,
    and `qcfilter.py`'s `filter_columns` keeps CellProfiler-looking
    columns alongside the `meta_*` ones, so a `cp_features: true`
    experiment's CellProfiler columns would be carried into
    `filtered_cells.parquet`. The projection
    (`utils.cell_table.cell_metadata_exprs`) is shared with
    `BUILD_CP_FEATURES` instead, and `CONCAT_EMBEDDINGS` joins
    `BUILD_CELL_METADATA`'s output onto the embeddings, so the three tables
    can't drift on those columns.

    Missing genotype values are `null`, never the string `"nan"`: every
    stage takes its `meta_*` columns from one polars read of the cell
    table, so a cell's `meta_*` values are identical wherever they appear.
    Nothing joins on the genotype columns (`join_keys` is batch/well/
    cell_index); they only affect how unmatched cells are labeled, and
    those are cells QC exists to drop.

    Consequence: QC sees every row of `cell_table.parquet` rather than
    only the cells that were embedded, so `filtered_cells.parquet` can
    cover strictly more cells than `embeddings.parquet`. Every consumer
    inner-joins it back on `join_keys`, so the extra rows drop where they
    don't apply -- and QC thresholds don't shift with whether the
    embedding pass succeeded. The integration suite pins the decoupling
    by failing `EMBED_CELLS` outright
    (`test_cp_track_survives_embedding_failure`).

18. **Bootstrap feature selection, on the cellDINO track only.** The data pipeline's
    chain: `AGGREGATE_FEATURE_TYPE_BATCHWISE` per method, `GENERATE_SPLIT_BATCHWISE` per
    bootstrap replicate, `AGGREGATE_HALF_BATCHWISE` per (replicate, half, method),
    `CORRELATE_FEATURES_BATCHWISE` per (replicate, method), `BLOCKLIST_BATCHWISE` per method
    as the single synchronization point across replicates, `COMBINE_BLOCKLISTS_BATCHWISE`
    and `FINALIZE_FEATURE_SELECT_BATCHWISE`. Each dimension's blocklist entry is the median,
    across replicates, of the Pearson *r* between the variant-to-variant pattern it reports
    from one random half of an experiment's cells and from the other half. The pipeline applies
    no threshold: fisseqborn keeps a dimension when that median is at least its
    `--min-correlation`. This was first added to improve the embeddings the cross-experiment
    PCA consumes.

    **The CellProfiler track is deliberately excluded.** Its columns are hand-engineered and
    already curated, and its aggregates are meant to stay directly comparable to the
    published CellProfiler analysis.

19. **One implementation, no divergences.** The embeddings pipeline used to run its own
    variant of this chain (synonymous controls at cell level, one multi-method aggregate
    table, its own blocklist-applying stage and a separate passthrough view). It now runs the data pipeline's, with that pipeline's
    outputs: one `aggregates/<method>.parquet` per method and `output.parquet`. What made
    the old divergences necessary is now in the shared stages: split files name cells by
    key (`row_keys(join_keys)`), not by row position, since no stage materializes a
    normalized cell table; an undefined correlation is stored as null, so `BLOCKLIST`'s
    median skips it; and `FINALIZE_FEATURE_SELECT` joins the passthrough columns last, after
    the synonymous z-score and the impact score. Cross-experiment pooling (fisseqborn) reads
    the per-method aggregates and the per-experiment blocklists, not `output.parquet`, so a
    `--min-batches` vote isn't reduced to "reproducible in every experiment".

20. **Every published table has a reproducible row order.** Polars' `group_by`, its joins
    and `value_counts` are free to return rows in an implementation-defined order under
    multithreaded execution. The shared stages sort: `QC_FILTER` on `sort_output_by`, the
    filter stage and every consumer on `row_keys(join_keys)`, the aggregates by label, and
    `get_aggregate_meta_data`'s `*_counts` lists by value. A rerun at the same `random_seed`
    reproduces the same splits, blocklist and scores.
21. **A cell is its row in its well's cell table; the embeddings carry only that
    key.** `join_keys` is (`meta_batch`, `meta_well`, `meta_cell_index`).
    `meta_cell_index` is the cell's 0-based row in its well's `cells_full.csv`,
    which is what each cell dataset sample's json calls `table_row`;
    `meta_well` is the sample json's `well` (`BUILD_CELL_TABLE` reads it off the
    well's first sample, since the CSV doesn't carry it); `meta_batch` is the
    experiment's `batch_stem`, which no starcall output carries.
    `EMBED_CELLS` writes each cell's three key columns and its `emb_*`
    dimensions, nothing else, so it reads no table of `BUILD_CELL_TABLE`'s and
    starts as soon as the plan is ready. `CONCAT_EMBEDDINGS` inner-joins
    `BUILD_CELL_METADATA`'s `metadata.parquet` on the key, so every `meta_*`
    value in `embeddings.parquet` comes from the CSV, exactly as QC's do, and
    `embeddings.parquet` is the six `CELL_METADATA_SCHEMA` columns, then
    `emb_*`. The join is inner: an embedded cell with no table row, or a table
    row starcall cut no crop for, is left out, and both counts are logged.
    `BUILD_CELL_TABLE` warns when a cell dataset's samples name (json `table`)
    a different CSV than the one its `wells:` entry pairs it with, and fails
    when two cell datasets are the same well.

## Repository layout

```text
packages/fisseq-embeddings-pipeline/
  params.yaml                     # every default pipeline parameter
  nextflow.config                 # container/profile settings only (docker default,
                                   # apptainer, local); no executor settings
  main.nf                         # entry point: runs EmbeddingsPipeline
  workflows/
    embeddings.nf                 # the whole DAG: channel wiring, both tracks,
                                   # the feature-selection fan-out
  conf/modules.config             # ext.args / ext.seed / publishDir of each shared module
  modules/local/                  # this pipeline's own processes; the shared ones (and
                                   # functions.nf) are in packages/fisseq-common/nextflow/
    plan_experiments/             # PLAN_EXPERIMENTS: runs config/experiments.py
    build_cell_table/             # BUILD_CELL_TABLE (one task per experiment)
    build_cell_metadata/          # BUILD_CELL_METADATA
    embed_cells/                  # EMBED_CELLS (one task per well)
    concat_embeddings/            # CONCAT_EMBEDDINGS (an experiment's wells stacked)
    build_cp_features/            # BUILD_CP_FEATURES
  Dockerfile                      # this package's image (torch/Cell-DINO/polars)
  src/fisseq_embeddings_pipeline/
    config/
      __init__.py                 # re-exports fisseq_common.stages.config's base classes
      experiments.py              # params validation + per-experiment routing
                                   # (PLAN_EXPERIMENTS' entry point)
    cell_dataset.py               # starcall's cell dataset format: sample keys, json
                                   # fields, readers, and a writer for test fixtures
    build_cell_table.py           # BUILD_CELL_TABLE (cell_table.parquet)
    cell_metadata.py              # BUILD_CELL_METADATA
    embed.py                      # EMBED_CELLS -- Cell-DINO wrapper, one well per task
    concat_embeddings.py          # CONCAT_EMBEDDINGS -- the wells' tables stacked,
                                   # metadata.parquet joined on
    cp_features.py                # BUILD_CP_FEATURES
    vendor/dinov2/                # minimal vendored dinov2 subset
    utils/
      cell_table.py               # the meta_* schemas and the shared projection
                                   # (BUILD_CELL_METADATA, BUILD_CP_FEATURES)
  tests/
    unit/
    integration/                  # end-to-end `nextflow run` + output assertions, on
                                   # synthetic cell tables and cell datasets
```

New dependency versus `fisseq-data-pipeline`'s stack: **`webdataset`**
(`EMBED_CELLS` reads the cell datasets with it; the tests write theirs with
`cell_dataset.write_cell_dataset`), plus whatever `torch` pulls in for the
GPU stage.

## Shared and vendored code

Every stage this pipeline shares with `fisseq-data-pipeline` lives whole in `fisseq-common`
(`fisseq_common.stages`, and its Nextflow modules in `packages/fisseq-common/nextflow/`); see
[fisseq-common](../common/index.md). The column schema, variant classification, normalizer
and output layout are fisseq-common's too.
`dinov2` itself is vendored (not installed as a dependency) directly under
`src/fisseq_embeddings_pipeline/vendor/dinov2/`; see that directory's
`VENDORED_FROM.md` for the exact upstream commit, file list, and the one
deliberate line change versus upstream.

## Data contracts

### Cell table and cell dataset (starcall-workflow output)

Each `experiments:` entry lists its wells, each a pair of starcall-workflow
outputs:

```yaml
- batch_stem: T3_R1
  cp_features: true            # optional
  wells:
    - celltable: /data/output/well1_grid.cellprofiler_111925.cells_full.csv
      celldataset: /data/output/well1_cell_crops_111925_224
```

The cell dataset is written by starcall's `make_cell_webdataset` rule, from
[starcall-workflow PR #5](https://github.com/FowlerLab/starcall-workflow/pull/5),
which isn't merged yet. `cell_dataset.py` is the one place this pipeline
spells the format out (sample keys, the json fields it reads, the readers
and a writer for test fixtures), so if the format changes before it lands,
that module is what follows it.

**Cell table** (`celltable`): `{well}_grid.cellprofiler_{pipeline}.cells_full.csv`,
one row per cell. `BUILD_CELL_TABLE` reads its three genotype columns
(`upBarcode`/`aaChanges`/`editDistance` unless the experiment's
`barcode_col_name`/`aa_changes_col_name`/`edit_distance_col_name` say
otherwise) and, with `cp_features`, the CellProfiler feature columns
(see [below](#cellprofiler-feature-columns-build_cp_features-input)).
A cell's 0-based row in it is its `meta_cell_index`.

**Cell dataset** (`celldataset`): `{well}_cell_crops_{pipeline}_{crop_size}/`,
a directory of WebDataset tar shards (`…-000000.tar`, `-000001.tar`, ...;
`EMBED_CELLS` reads every `*.tar`/`*.tar.gz`, in name order). One sample per
cell, keyed `{well}_{cell_index}`:

- `image.npy` -- `(channels, crop_size, crop_size)`, centred on the cell's
  bbox and zero-padded past the tile edge; `uint16`, or float when starcall
  ran with `use_corrected`. Channel order is the json's `channels`.
- `mask.npy` -- `uint8`, `(len(mask_channels), crop_size, crop_size)`, one
  plane per entry of the json's `mask_channels` (e.g. `['cell', 'nucleus']`),
  1 on this cell's pixels. `EMBED_CELLS` uses the `cell` plane.
- `json` -- the cell's genotype columns plus `well`, `table` (the basename of
  the well's cell table), `table_row` (the cell's 0-based row in it),
  `cell_index`, `tile_index`, `crop_size`, `channels` and `mask_channels`.
  This pipeline requires `well`, `table`, `table_row`, `crop_size` and
  `mask_channels`, and reads no genotype value from it.

The dataset's `crop_size` must equal `cell_dino_crop_size`; `EMBED_CELLS`
fails on the first sample that differs rather than embed crops of another
size.

**`cell_table.parquet`** (`BUILD_CELL_TABLE` output): every well's rows, in
`wells:` order and each CSV's row order:

```text
{pipeline_dir}/cell_table/{batch_stem}/
└── cell_table.parquet   one row per cell; meta_well, meta_cell_index, meta_barcode,
                         meta_aa_changes, meta_edit_distance, meta_variant_class
                         (+ CellProfiler columns, with cp_features)
```

No `meta_batch` (the stages reading it add it). The cell datasets aren't
copied or published: they stay where starcall wrote them, and `EMBED_CELLS`
stages each well's directly. fisseqborn's layout detection still recognises
a run published under the older `cell_images/` directory.

### CellProfiler feature columns (`BUILD_CP_FEATURES` input)

`BUILD_CP_FEATURES` reads no CellProfiler CSV -- it takes every non-`meta_`
column straight out of `BUILD_CELL_TABLE`'s `cell_table.parquet`, which
carries the CellProfiler columns under their own names, so
`cp_features.parquet` has one column per CellProfiler measurement, no
`meta_*` prefix. Which columns those are is the experiment's
`feature_pattern`, a regex (`re.search`) over the cell table's header, as in
the data pipeline; unset, it's `fisseq_common.starcall.CELLPROFILER_FEATURE_PATTERN`
(CellProfiler's `AreaShape`/`Intensity`/`Texture`/`Granularity`/
`RadialDistribution`/`Correlation`/`Neighbors` measurements, with an optional
`Mean_` and object prefix). `BUILD_CELL_TABLE` warns when `cp_features` is set
but nothing matches.

## `EMBED_CELLS` / Cell-DINO inference internals

`dinov2`'s own docs don't publish a documented inference API -- only
training/linear-eval/kNN-eval scripts. This section records what's
actually verified against the real `facebookresearch/dinov2` source
(`vendor/dinov2/VENDORED_FROM.md` has the exact commit).

**Cell-DINO is real, not a fictional stand-in** -- the public `dinov2`
repo ships `docs/README_CELL_DINO.md`, `docs/README_CHANNEL_ADAPTIVE_DINO.md`,
`LICENSE_CELL_DINO_CODE`, and a `channel_adaptive` constructor flag on
`DinoVisionTransformer`.

### 1. Model construction

Construction goes through the architecture factory function directly
(`vision_transformer.vit_large(...)`, dict-dispatched by `cfg.arch`)
rather than `dinov2.eval.setup`/`build_model_from_cfg`, which needs a full
training-style config object this pipeline doesn't have.

### 2. Checkpoint loading

`load_cell_dino()` ports the real `dinov2/utils/utils.py::
load_pretrained_weights(model, path, checkpoint_key)` logic:

1. `torch.load(path, map_location="cpu")`.
2. If `checkpoint_key` (`"teacher"`) is a key in the loaded dict, index into it.
3. Strip `module.` and `backbone.` prefixes from every state-dict key
   (real checkpoints commonly carry these from the training-time
   multicrop/DDP wrapper).
4. `model.load_state_dict(state_dict, strict=False)` -- not strict, since a
   backbone-only checkpoint legitimately won't have `head`/EMA-only keys.

`load_cell_dino()` additionally raises a `RuntimeError` on any non-empty
`missing_keys` (never on `unexpected_keys`, which stays informational) --
since this pipeline's own `head` is always `nn.Identity()` (no parameters
that could ever legitimately be missing), a missing key means the
constructed architecture doesn't match the checkpoint. Without this check,
a shape mismatch could silently leave part of the backbone at its random
initialization while `embed_batch()` ran anyway, no crash, no warning
above INFO level -- just quietly wrong embeddings.

### 3. Pooling / forward path

`DinoVisionTransformer.forward(x, is_training=False)` returns
`self.head(x_norm_clstoken)`, and `head` defaults to `nn.Identity()` -- so
plain `model(x)` on an `(N, 1, H, W)` batch already returns `(N, D)` CLS
embeddings directly: reshape `(B, C, H, W) -> (B*C, 1, H, W)`, call
`model(x)`, reshape back to `(B, C, D)`, then mean/max-pool over the
channel dimension.

One thing worth recording: the model's own `channel_adaptive=True`
constructor flag (what the real repo calls "bag of channels") only changes
behavior inside `get_intermediate_layers()` -- used by the paper's own
*linear-probe* eval scripts, which concatenate several transformer
blocks' tokens and avgpool patch tokens, not just the final CLS token.
That's a heavier protocol built for training a linear classifier, not for
producing one fixed-length embedding per cell. Since this pipeline only
wants a single per-cell embedding for downstream median-pooling/
distinguishability scoring, the simpler plain-`forward()` CLS-token path
is used instead, and `channel_adaptive=True` is passed at construction
time only so the checkpoint's own state dict lines up -- not because
`get_intermediate_layers`'s bag-of-channels branch is invoked.

### 4. Vendoring `dinov2`, not installing it

`dinov2`'s own `requirements.txt` pins `torch==2.0.0`, `xformers==0.0.18`,
`cuml-cu11` -- incompatible with this repo's `torch>=2.4.0`, and
`xformers`/`cuml` are GPU-toolchain-specific and unneeded: every
`xformers` import in the real source is wrapped in `try/except
ImportError`, falling back to plain `torch.nn.functional.
scaled_dot_product_attention`. Only the minimal pure-`torch` file subset
needed for inference is vendored into
`src/fisseq_embeddings_pipeline/vendor/dinov2/`.

### 5. Real checkpoints aren't all the same shape

Real Cell-DINO checkpoints come in genuinely different families --
`README_CELL_DINO.md` describes a plain, fixed-channel-count model,
`README_CHANNEL_ADAPTIVE_DINO.md` describes the bag-of-channels one. Two
real checkpoints have been verified against this pipeline's loader:

| Property | `cell_dino_vits8_pretrain_cp-37d20e9c.pth` | `channel_adaptive_dino_vitl16_pretrain_cells-ef7c17ff.pth` |
| --- | --- | --- |
| Checkpoint key | top-level (no wrapper key) | top-level (no wrapper key) |
| Architecture | `vit_small` (embed_dim 384), patch **8** | `vit_large` (embed_dim 1024), patch 16 |
| `in_chans` | **5** -- a fixed 5-channel backbone | `1` -- bag of channels |
| `channel_adaptive` | `False` (structurally -- each patch is convolved jointly over all 5 channels) | `True` |
| `pos_embed` / native `img_size` | 128 (16x16 patches x patch 8) | 224 (14x14 patches x patch 16) |
| `block_chunks` | 4 | 4 |
| LayerScale | present | present |

None of this is guessable from the filename or from `dinov2`'s public
per-variant docs alone. `load_cell_dino()` doesn't hardcode either shape:
it inspects the (prefix-stripped) checkpoint state dict itself and derives:

- `in_chans` and a cross-checked `patch_size` from `patch_embed.proj.
  weight`'s shape (`(embed_dim, in_chans, patch, patch)`) -- raising a
  clear `ValueError` if `cfg.patch_size` disagrees with the checkpoint's
  own kernel size, rather than silently building the wrong grid.
- `img_size` (for a matching `pos_embed` parameter shape only -- *not* a
  claim about what crop size can be embedded later) from `pos_embed`'s
  patch-token count. `DinoVisionTransformer.interpolate_pos_encoding`
  already reconciles any difference between the checkpoint's native grid
  and the actual input size on every forward call, so construction only
  needs to reproduce the checkpoint's own shape for `load_state_dict` to
  succeed.
- `block_chunks` from whether block keys match the chunked
  `blocks.<chunk>.<pos>.` pattern (chunk count = `block_chunks`) or the
  flat `blocks.<pos>.` pattern (`block_chunks=0`).
- Whether to pass a (placeholder, checkpoint-overwritten) nonzero
  `init_values` at all, from whether any `ls1.gamma`/`ls2.gamma` key
  exists in the checkpoint.

`embed_batch()` correspondingly branches on the *loaded model's own*
`patch_embed.in_chans` rather than assuming bag-of-channels
unconditionally: `in_chans == 1` gets the per-channel split-and-pool
treatment; anything else is fed to the model jointly in one plain forward
pass, raising a clear error if the crop's channel count doesn't match
exactly. Both checkpoints load with zero missing and zero unexpected keys
using their respective architectures -- see
`tests/unit/test_embed.py::test_load_cell_dino_and_embed_batch_against_real_vits8_checkpoint`
and `::test_load_cell_dino_and_embed_batch_against_real_vitl16_checkpoint`
(skipped automatically when the checkpoint file isn't present, e.g. in
CI, since `weights/` is gitignored).

### 5a. Aggregators

The aggregators are `fisseq_common.stages.aggregate`'s, shared with
`fisseq-data-pipeline`: `mean`, `median`, `MAD`, `std`, `KS`, `signedKS`, `QQ`, `AUROC`,
`KSnegLogP`, `AUROCnegLogP` (see [Shared stages](../common/stages.md#aggregators)). The
defaults are the data pipeline's: `feature_select_types` is `mean`, `median`, `MAD`, `std`,
`KS`, `QQ`, `AUROC`. The reference-based ones (`KS`, `QQ`, `AUROC`, the p-value pair) cost far
more than the location statistics, which matters here because an embedding has many
dimensions; `aggregate_feature_chunk_size` bounds their memory. The p-value aggregators
(`-log10(p)`, no multiple-testing correction) are the intended occupants of
`feature_select_passthrough_types`: a median-correlation reproducibility threshold is not a
meaningful test for a p-value.

### 6. Configurable input channels and per-channel masking

`EmbedCellsConfig.channels` (a `list[int]`, default `[0, 1, 2, 3]`)
selects and orders which of the crop's channel indices actually get
embedded -- a crop may legitimately carry more channels than the model
should see (e.g. multiple imaging cycles), and different checkpoints/
experiments may want a different subset or order.
`EmbedCellsConfig.apply_mask` (a plain `bool`, default `True`) controls
whether the shared per-cell segmentation mask gets applied before
embedding -- to every selected channel, or to none of them. One flag
rather than one per channel because there is only ever one mask to
apply: the `cell` plane of the sample's `mask.npy`, picked by the json's
`mask_channels` (`cell_dataset.cell_mask`; a sample without a `cell` mask
is an error), a `(crop_size, crop_size)` uint8 foreground mask shared by
every image channel. The other planes (e.g. `nucleus`) aren't used.
The loader (`cell_dataset.sample_tuple`) also checks each sample's json
`crop_size` and image shape against `crop_size` (`cell_dino_crop_size`)
and fails on a mismatch.

`embed_batch()` applies channel selection and per-channel masking *before*
the bag-of-channels-vs-joint-multichannel branch above -- so, for a
bag-of-channels model, `channel_pool` only ever pools over the selected
channels, and for a fixed-channel-count model, `len(cfg.channels)` must
equal that model's `in_chans` exactly.

Which real checkpoint (the `vit_small`/patch-8/5-channel one or the
`vit_large`/patch-16/bag-of-channels one) is the right choice for a given
deployment is a product decision, not a code question --
`EmbedCellsConfig.checkpoint_path` and `params.yaml`'s
`cell_dino_checkpoint` are deliberately required-with-no-default, since a
checkpoint path is inherently deployment-specific and `weights/` is
gitignored.
