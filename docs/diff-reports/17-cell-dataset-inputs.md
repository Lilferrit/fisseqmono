# The embeddings pipeline reads starcall's cell tables and cell datasets

**Commit:** the embeddings pipeline no longer runs starcall-workflow. Each `experiments:` entry
lists its wells, and each well gives two paths: `celltable`, the well's `cells_full.csv`, and
`celldataset`, the WebDataset of cell crops that starcall writes for the well
(`make_cell_webdataset`, starcall-workflow PR #5). A cell is now
`(meta_batch, meta_well, meta_cell_index)`. `meta_cell_index` is the cell's 0-based row in its
well's cell table, the same number as the sample json's `table_row`. `meta_tile` is gone.

**Why.** starcall now cuts the crops itself, one dataset per well, so the pipeline's nested
snakemake, its crop and shard code, the starcall clone in the image and the cluster profile for
starcall's jobs are no longer needed. Like the data pipeline, the embeddings pipeline now just
reads starcall's outputs.

## Code changes

1. BUILD_CELL_TABLE (`build_cell_table.py`) replaces BUILD_CELL_IMAGES. It reads each well's
   CSV into `cell_table/<batch>/cell_table.parquet`. The well name comes from the first sample
   of the well's cell dataset.
2. EMBED_CELLS runs once per well, straight from the plan, on the well's cell dataset
   (`cell_dataset.py` holds the format). It writes only the key columns and `emb_*`.
3. CONCAT_EMBEDDINGS inner-joins BUILD_CELL_METADATA's `metadata.parquet` on the three keys, so
   every `meta_*` value comes from the cell table CSV.
4. `EMBEDDINGS_JOIN_KEYS` and the embeddings pipeline's `join_keys` and `sort_output_by` drop
   `meta_tile`. `fisseq_common.layout`'s `cell_images` stage becomes `cell_table`, and
   `shard_dir`/`well_shard_dir` are removed.
5. The starcall-only params (`starcall_workflow_dir`, the data dirs, `window`,
   `shard_max_size`, `cellprofiler_*`, `snakemake_*`, `starcall_*`, ...) are warned about and
   ignored. A `wells:` list of bare well names is an error.
6. The integration fixture writes each well's `cells_full.csv` and cell dataset directly
   (`cell_dataset.write_cell_dataset`), not a starcall tree for a stub snakemake.

## Output change

| File | Change |
|---|---|
| `cell_images/<batch>/cell_table.parquet` | moved to `cell_table/<batch>/cell_table.parquet`; `meta_tile` dropped, every other column identical |
| `cell_metadata/`, `qc_filter/`, `cp_features/`, `normalization_cp_features/.../filtered_keys.parquet` | `meta_tile` dropped; every other column identical |
| `embeddings/<batch>/embeddings.parquet` | `meta_tile` dropped; `meta_*` identical; `emb_*` values change |
| cellDINO track (`normalization/`, `feature_select_batchwise/`, `ovwt_batchwise/`, `combat/`) | values change |

The cells, their genotypes and their row order are unchanged: with `meta_tile` dropped, every
metadata, QC and CellProfiler-track table is identical to the previous reference, and so is every
`meta_*` column of `embeddings.parquet`. The CP track's outputs (`normalization_cp_features/`,
`ovwt_batchwise_cp_features/`, `feature_select_batchwise_cp_features/`, `combat_cp_features/`)
are otherwise identical too.

The cellDINO track's values change only because the fixture's crops changed. They used to be cut
from one synthetic tile image; now each cell's crop is drawn directly from a seeded generator,
with a two-plane (`cell`, `nucleus`) mask. Every table downstream of the embeddings changes with
them. In `embeddings_two`, `combat/features.parquet` keeps a different set of `emb_*`
columns for the same reason: ComBat drops value columns that still hold a null, and which
aggregates come out null depends on the values.

**`data`:** unchanged.
