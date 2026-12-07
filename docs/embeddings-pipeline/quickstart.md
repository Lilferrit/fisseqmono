# Quickstart

## 1. List one experiment's inputs

The pipeline reads what starcall-workflow wrote for each well: its cell table
(`{well}_grid.cellprofiler_{pipeline}.cells_full.csv`) and its cell dataset
(`{well}_cell_crops_{pipeline}_{crop_size}/`, the directory of WebDataset shards
starcall's `make_cell_webdataset` rule writes). Each experiment is an entry in
`params.yaml`'s `experiments:` list, naming both for every well:

```yaml
# params.yaml
cell_dino_crop_size: 224   # must equal the cell datasets' crop_size

experiments:
  - batch_stem: experiment1
    cp_features: true        # optional: also run the CellProfiler-feature track
    wells:
      - celltable: /data/experiment1/output/well1_grid.cellprofiler_111925.cells_full.csv
        celldataset: /data/experiment1/output/well1_cell_crops_111925_224
      - celltable: /data/experiment1/output/well2_grid.cellprofiler_111925.cells_full.csv
        celldataset: /data/experiment1/output/well2_cell_crops_111925_224
```

A well's name is read from its cell dataset's samples. The optional
`feature_pattern`, `barcode_col_name`/`aa_changes_col_name`/`edit_distance_col_name`
and `wt_label` fields say how to read the cell tables; they all belong to
[`BUILD_CELL_TABLE`](cli/build_cell_table.md). A removed field
(`starcall_workflow_dir`, `window`, ...) is warned about and ignored, and a
`wells:` list of bare well names fails with an example of the form above. See
[Configuration](configuration.md).

## 2. Get a Cell-DINO checkpoint

`--cell_dino_checkpoint` is required, with no default (a checkpoint path is
inherently deployment-specific). Point it at a real `.pth` file; see
[Architecture](architecture.md#embed_cells-cell-dino-inference-internals)
for what checkpoint shapes are supported.

## 3. Run the pipeline

```bash
nextflow run . -params-file params.yaml \
    --pipeline_dir /path/to/run \
    --cell_dino_checkpoint /path/to/checkpoint.pth
```

`-params-file params.yaml` is mandatory -- there is no embedded fallback
for pipeline defaults (see [Configuration](configuration.md)). Any field in
`params.yaml` can be overridden on the command line as `--key value`, e.g.
`--ovwt_min_cells 500`.

That runs every task inside the image named by `container_image`, under
Docker. Add `-profile apptainer` to use Apptainer instead (the usual choice
on a cluster), and `-c site.config` for your cluster's executor settings --
see [Nextflow Workflow](nextflow.md#running-on-a-cluster-bring-your-own-profiles).
On a GPU-less Docker host, also pass `--cell_dino_device cpu` (Docker's
`--gpus` fails outright without a GPU).

Add `-resume` to a rerun to reuse every task whose inputs haven't changed.

## 4. Read the outputs

Every stage's output lands under `<pipeline_dir>/`, one subdirectory per
stage (`cell_table/`, `cell_metadata/`, `qc_filter/`, `embeddings/`,
`normalization/`, `ovwt_batchwise/`, `feature_select_batchwise/`), laid out as
`fisseq_common.layout` says. From `qc_filter/` down the layout is fisseq-data-pipeline's:
`feature_select_batchwise/<batch>/aggregates/<method>.parquet` holds each method's
per-variant aggregates and `output.parquet` the per-variant table after feature selection. See
[Nextflow Workflow](nextflow.md#output-directory-layout) for the full tree
and [Architecture](architecture.md#data-contracts) for what each Parquet
file's columns mean.

## Running multiple experiments together

Add another map to `params.yaml`'s `experiments:` list (with its own
unique `batch_stem`) -- every stage runs once per entry. To pool the
experiments, run `fisseqborn-global <pipeline_dir> --out <dir> --min-correlation 0.5` (the
fisseqborn package) on the finished run: it thresholds each experiment's blocklist
(`median_r`) and votes across experiments, takes each variant's median and runs the PCA, for both tracks,
and pools the OvWT scores.
