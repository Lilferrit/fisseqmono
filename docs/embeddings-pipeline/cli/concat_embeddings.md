# Concat Embeddings (`CONCAT_EMBEDDINGS`)

`python -m fisseq_embeddings_pipeline.concat_embeddings` (Nextflow process
`CONCAT_EMBEDDINGS`, one task per experiment) stacks an experiment's per-well
[`EMBED_CELLS`](embed.md) tables into its `embeddings.parquet`, the table
everything downstream on the cellDINO track reads, and joins each cell's
`meta_*` columns on from `BUILD_CELL_METADATA`'s `metadata.parquet`.

`EMBED_CELLS` writes only each cell's key (`meta_batch`, `meta_well`,
`meta_cell_index`) and its `emb_*` columns, so every `meta_*` value in the
embeddings comes from the cell table, as `QC_FILTER`'s do. The join, on those
three keys, is inner: an embedded cell with no cell table row, or a cell table
row with no crop in the cell dataset, is left out, and each count is logged as a
warning.

The workflow hands it an experiment's wells only once every one of them has
embedded, so an experiment with a failed well publishes no embeddings rather
than partial ones. The wells are stacked in natural name order (`2` before
`10`) and streamed (`scan_parquet` -> `sink_parquet`), so the experiment's
table never has to fit in memory at once.

## Config fields

Extends the [common config fields](#common-config-fields) below.

| Field | Default | Description |
| ----- | ------- | ----------- |
| `inputs_dir` | **required** | Directory holding the experiment's per-well `EMBED_CELLS` tables; every `*.parquet` in it is stacked. A directory with none raises. The pipeline stages them as `wells/`. |
| `metadata` | **required** | The experiment's `metadata.parquet` (`BUILD_CELL_METADATA`). |
| `output` | `"embeddings.parquet"` | Output filename under `output_dir`. |

## Output file

`embeddings.parquet`, published to `embeddings/<batch>/` -- one row per cell
present in both inputs, in `EMBED_CELLS`' row order: the six
`CELL_METADATA_SCHEMA` columns (`meta_batch`, `meta_well`, `meta_cell_index`,
`meta_barcode`, `meta_aa_changes`, `meta_edit_distance`), then the `emb_*`
columns.

## Example

```bash
uv run python -m fisseq_embeddings_pipeline.concat_embeddings \
    output_dir=./out \
    inputs_dir=./wells \
    metadata=/pipeline/cell_metadata/experiment1/metadata.parquet \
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

See [API Reference: concat_embeddings](../api/concat_embeddings.md) for full function documentation.
