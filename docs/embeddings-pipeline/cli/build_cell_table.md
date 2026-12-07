# Cell Table (`BUILD_CELL_TABLE`)

`python -m fisseq_embeddings_pipeline.build_cell_table` (Nextflow process
`BUILD_CELL_TABLE`, one task per experiment) reads each well's starcall cell
table (`{well}_grid.cellprofiler_{pipeline}.cells_full.csv`, the `celltable`
of the experiment's `wells:` entry) into the experiment's
`cell_table.parquet`. It is the only stage that reads starcall's CSVs;
`BUILD_CELL_METADATA` and `BUILD_CP_FEATURES` read only this table.

A cell's `meta_cell_index` is its 0-based row in its well's CSV, which is what
the cell dataset's sample json calls `table_row`, so `EMBED_CELLS`' embeddings
join back onto this table by `(meta_well, meta_cell_index)`. The CSV doesn't
carry the well's name: it comes from the well's cell dataset (`celldataset`),
whose first sample's json `well` is read (only that sample; `EMBED_CELLS`
reads the rest). If that json's `table` isn't the celltable's file name, a
warning says the `wells:` entry may pair one well's table with another's
dataset. Two cell datasets naming the same well is an error.

The CSVs are read with `fisseq_common.starcall.scan_starcall_csv`: only the
three genotype columns and, with `cp_features`, the feature columns, at stated
dtypes, never inferred. The genotype columns become `meta_barcode`/
`meta_aa_changes`/`meta_edit_distance`, and `wt_label` is relabelled `WT`. A
CSV missing a genotype column raises, naming the well. With `cp_features` set
and no column matching `feature_pattern`, a warning is logged.

## How the pipeline invokes it

`PLAN_EXPERIMENTS` validates the experiment's entry and renders this stage's
overrides (`cp_features`, `feature_pattern`, the `*_col_name` fields,
`wt_label`) from it. The module stages every well's celltable and celldataset
(one directory per well, `celltables/<n>/` and `celldatasets/<n>/`, which keeps
them paired by position and mounts them into the container) and passes them as
`celltables=[...]` and `celldatasets=[...]`. The output is published to
`cell_table/<batch>/cell_table.parquet`.

## Config fields

Extends the [common config fields](#common-config-fields) below.

| Field | Default | Description |
| ----- | ------- | ----------- |
| `celltables` | `[]` | Each well's cell table CSV, in the experiment's `wells:` order. |
| `celldatasets` | `[]` | Each well's cell dataset directory, paired with `celltables` by position. Only its first sample is read, for the well's name. The two lists must be non-empty and the same length. |
| `cp_features` | `false` | Also read the CellProfiler feature columns. |
| `feature_pattern` | `null` | Regex (`re.search`) picking the feature columns out of the header; `null` is `fisseq_common.starcall.CELLPROFILER_FEATURE_PATTERN`. Only read with `cp_features`. |
| `barcode_col_name` | `"upBarcode"` | The CSVs' barcode column, renamed `meta_barcode`. |
| `aa_changes_col_name` | `"aaChanges"` | The CSVs' amino-acid-changes column, renamed `meta_aa_changes`. |
| `edit_distance_col_name` | `"editDistance"` | The CSVs' edit-distance column, renamed `meta_edit_distance`. |
| `wt_label` | `"WT"` | The aa-changes value of this experiment's wildtype cells, relabelled `WT`. |
| `output` | `"cell_table.parquet"` | Output filename under `output_dir`. |

## Output file

`cell_table.parquet` -- one row per cell, every well's rows stacked in `wells:`
order, each well's in its CSV's row order. It leads with `CELL_META_SCHEMA`
(`utils/cell_table.py`): `meta_well`, `meta_cell_index`, `meta_barcode`,
`meta_aa_changes`, `meta_edit_distance`, `meta_variant_class`; then, with
`cp_features`, the CellProfiler feature columns under their own names. It
has no `meta_batch`: `BUILD_CELL_METADATA` and `BUILD_CP_FEATURES` add it.

## Example

```bash
uv run python -m fisseq_embeddings_pipeline.build_cell_table \
    output_dir=./out \
    'celltables=[/data/well1_grid.cellprofiler_111925.cells_full.csv]' \
    'celldatasets=[/data/well1_cell_crops_111925_224]' \
    cp_features=true \
    random_seed=0
```

## Common config fields

Every CLI tool's config extends `AppConfig`, which supplies:

| Field | Default | Description |
| ----- | ------- | ----------- |
| `output_dir` | **required** | Directory for all output files; created if absent. |
| `output_root` | `null` | If set, output files are prefixed `{output_root}.{name}` instead of being placed directly under `output_dir`. |
| `log_level` | `"info"` | Logging verbosity (`debug`, `info`, `warning`, `error`, `critical`). |
| `random_seed` | `0` | Shared seed for every stochastic pipeline stage (unused by this stage). |

See [API Reference: build_cell_table](../api/build_cell_table.md) for full function documentation.
