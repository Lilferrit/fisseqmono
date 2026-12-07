# fisseq-embeddings-pipeline

A Nextflow + Python pipeline that scores genetic variants against learned
**Cell-DINO** embeddings from FISSEQ (Fluorescence In-Situ Sequencing)
experiments -- the embedding-space sibling of
[`fisseq-data-pipeline`](../data-pipeline/index.md),
which does the same analysis on hand-engineered CellProfiler features. An
optional, parallel second track (see below) runs that same
CellProfiler-feature analysis directly inside this pipeline too, against
the same cells, for direct comparison against the embedding-space results.

Each cell carries a genetic variant label; the pipeline embeds every cell
with a pretrained Cell-DINO vision transformer and measures how each
variant's cell population differs from wildtype (WT) controls in that
learned embedding space, per experiment.

```text
starcall-workflow's per-well outputs (cell table CSV + cell dataset)
    -> Cell Table (BUILD_CELL_TABLE) -> Cell Metadata (BUILD_CELL_METADATA) -> QC_FILTER
    -> Cell Embeddings (EMBED_CELLS, Cell-DINO, one task per well, in parallel with the
       above; CONCAT_EMBEDDINGS joins the wells to the cell metadata)
    -> NORMALIZE (z-scored against wildtype)
    -> OVWT_BATCHWISE                         -> per-variant distinguishability scores
    -> bootstrap feature selection            -> per-method aggregates, blocklist, output.parquet
```

Downstream of `EMBED_CELLS` it runs fisseq-data-pipeline's stages: the same shared modules
(`fisseq_common.stages`), process names, parameters and publish layout, on the embedding
dimensions instead of CellProfiler features. See [Shared stages](../common/stages.md).

Pooling across experiments (Global Variant Embeddings, global distinguish-ability scores) is
done by `fisseqborn-global` in the fisseqborn package, from these per-experiment outputs.

The pipeline doesn't run starcall-workflow. Its inputs are what starcall already wrote for
each well: the cell table (`{well}_grid.cellprofiler_{pipeline}.cells_full.csv`) and the
cell dataset (`{well}_cell_crops_{pipeline}_{crop_size}/`, a WebDataset with one sample per
cell: its image crop, masks and json metadata). `BUILD_CELL_TABLE` reads each experiment's
cell tables into one `cell_table.parquet`; `EMBED_CELLS` reads each well's cell dataset. A
cell is identified by `(meta_batch, meta_well, meta_cell_index)`, `meta_cell_index` being its
0-based row in the well's cell table (the sample json's `table_row`). See
[Architecture](architecture.md).

A variant's identity is preserved throughout by its label column
(`meta_aa_changes`). The cells are normalized against the wildtype cells; the per-variant
aggregates are z-scored against the experiment's synonymous variants (same amino acid
before/after).

### CellProfiler-feature track (optional)

Setting `cp_features: true` on one of `params.yaml`'s `experiments:`
entries opts that experiment into a second, parallel track:
`BUILD_CELL_TABLE` also reads the CellProfiler feature columns of that
experiment's cell tables into `cell_table.parquet`, `BUILD_CP_FEATURES` selects them back out,
and the same shared stages -- normalize, aggregate, OVWT, without the bootstrap feature
selection -- run again, reusing `QC_FILTER`'s existing output rather than
QC-filtering twice. See [Architecture](architecture.md) and
[Nextflow Workflow](nextflow.md#cellprofiler-feature-track).

## Where to go next

- **[Installation](installation.md)** -- environment setup, Docker image.
- **[Quickstart](quickstart.md)** -- run the pipeline end to end.
- **[Architecture](architecture.md)** -- design decisions, repository
  layout, data contracts, and the Cell-DINO inference internals.
- **[Nextflow Workflow](nextflow.md)** -- how the pipeline's stages
  are orchestrated, running on a cluster with your own profiles, and the
  output directory layout.
- **[Configuration](configuration.md)** -- `params.yaml` reference and Docker
  image versioning.
- **Stage Reference** (sidebar) -- usage, config fields, and outputs for
  each cellDINO-specific stage; the shared stages are in
  [Shared stages](../common/stages.md).

## Related packages and repositories

- [`fisseq-data-pipeline`](../data-pipeline/index.md) -- the CellProfiler-feature version of
  this same analysis; downstream of `EMBED_CELLS` both pipelines run the same stages.
- [`fisseq-common`](../common/index.md) -- the shared stages, Nextflow modules and output
  layout.
- [`fisseqborn`](../fisseqborn/index.md) -- plots and cross-experiment aggregation.
- `starcall-workflow` -- the Snakemake pipeline that writes each well's cell table and cell
  dataset, this pipeline's inputs; see [Architecture](architecture.md#data-contracts).
