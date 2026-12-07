# CellProfiler Feature Dataset (`BUILD_CP_FEATURES`)

`python -m fisseq_embeddings_pipeline.cp_features` (Nextflow process `BUILD_CP_FEATURES`) selects the CellProfiler feature columns
of [`BUILD_CELL_TABLE`](build_cell_table.md)'s `cell_table.parquet` (every column without a
`meta_` prefix, already under CellProfiler's own names) into one
per-experiment `cp_features.parquet` -- the CellProfiler-feature analog of
`EMBED_CELLS`' `embeddings.parquet`. Its `meta_*` columns are the same six
`BUILD_CELL_METADATA` writes (`utils.cell_table.cell_metadata_exprs`),
`meta_batch` included. A table with no CellProfiler columns (an experiment
whose `cp_features` was off when `BUILD_CELL_TABLE` ran) logs a warning.

This stage reads no CSV: `BUILD_CELL_TABLE` is the only stage that reads
starcall's cell tables, and it reads their feature columns (those
`feature_pattern` matches) only for an experiment with `cp_features: true`.

## Config fields

Extends the [common config fields](#common-config-fields) below.

| Field | Default | Description |
| ----- | ------- | ----------- |
| `cell_table` | **required** | Path to `BUILD_CELL_TABLE`'s `cell_table.parquet`, which carries this experiment's CellProfiler feature columns alongside its `meta_*` columns. The process takes it as a staged `path` input. |
| `batch_stem` | **required** | This experiment's identifier, written into every row as `meta_batch`. |

Which CellProfiler columns are read (`feature_pattern`) and the genotype
column names are `BUILD_CELL_TABLE` settings.

## Output file

Written to `output_dir`:

- `cp_features.parquet` -- one row per cell: `meta_batch`, `meta_well`,
  `meta_cell_index`, `meta_barcode`, `meta_aa_changes`,
  `meta_edit_distance`, plus every CellProfiler feature column under its
  own CellProfiler name, in the table's order.

## Example

```bash
uv run python -m fisseq_embeddings_pipeline.cp_features \
    output_dir=./out \
    cell_table=/pipeline/cell_table/experiment1/cell_table.parquet \
    batch_stem=experiment1 \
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

See [API Reference: cp_features](../api/cp_features.md) for full function documentation.
