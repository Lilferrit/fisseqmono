# Configuration reference

## `params.yaml`, not the configs

Configuration splits in two:

- **`params.yaml`** (repo root) -- every default parameter value, nothing
  else. Loaded explicitly via `-params-file params.yaml`. A per-run
  override goes on the command line as `--key value`
  (`--ovwt_min_cells 500`, which wins over `params.yaml`), or you can pass
  a whole separate copy of the file as a different `-params-file`.
  `experiments:` (a list of maps) only comes from the params file.
- **`nextflow.config`** and your own **`-c site.config`** -- container,
  profile and executor settings only (which executor/queue, per-label
  cpus/memory, extra bind paths). `nextflow.config` ships only container
  and profile settings; everything cluster-specific is yours -- see
  [Nextflow Workflow](nextflow.md#running-on-a-cluster-bring-your-own-profiles).
  Never put a default parameter value in either.

`pipeline_dir`, `cell_dino_checkpoint` and a non-empty `experiments` list
are required with no default. `PLAN_EXPERIMENTS`, the workflow's first
task, runs `config/experiments.py`'s `validate_config` over the run's
params and fails fast with a specific message before anything else is
scheduled (see [Nextflow Workflow](nextflow.md#validation-plan_experiments)),
rather than letting an error surface from inside a task.

Each experiment is one entry of `params.yaml`'s `experiments:` list (see
[Nextflow Workflow](nextflow.md#per-experiment-configs)): what starcall-workflow wrote for
each of its wells, and how to read it.

```yaml
experiments:
  - batch_stem: T3_R1
    cp_features: true                      # optional, default false
    feature_pattern: ...                   # optional regex
    wt_label: silent                       # optional, default WT
    wells:
      - celltable: /data/T3_R1/output/well1_grid.cellprofiler_111925.cells_full.csv
        celldataset: /data/T3_R1/output/well1_cell_crops_111925_224
      - celltable: /data/T3_R1/output/well2_grid.cellprofiler_111925.cells_full.csv
        celldataset: /data/T3_R1/output/well2_cell_crops_111925_224
```

- **`batch_stem`** (required): the experiment's name, unique across the list. It is every
  cell's `meta_batch` and names the experiment's output directories.
- **`wells`** (required, non-empty): one map per well, with exactly two paths.
  `celltable` is the well's starcall cell table,
  `{well}_grid.cellprofiler_{pipeline}.cells_full.csv`; `celldataset` is the well's cell
  dataset, the directory of WebDataset shards starcall writes,
  `{well}_cell_crops_{pipeline}_{crop_size}/`. No path may appear twice in an experiment.
  The well's name is read from the cell dataset's first sample (its json `well`), and each
  sample's `table_row` is its cell's row in the cell table: that row is the cell's
  `meta_cell_index`. A `wells:` list of bare well names (`wells: [well1]`) fails in
  `PLAN_EXPERIMENTS` with an example of this form.
- **`cp_features`** (default `false`): also run this experiment through the
  CellProfiler-feature track; `BUILD_CELL_TABLE` then reads the cell tables' CellProfiler
  feature columns into `cell_table.parquet` (see
  [Nextflow Workflow](nextflow.md#cellprofiler-feature-track)).
- **`feature_pattern`** (default: every CellProfiler feature column): a regex
  (`re.search`) picking the cell table columns the CellProfiler track reads, as in
  fisseq-data-pipeline.
- **`barcode_col_name`/`aa_changes_col_name`/`edit_distance_col_name`** (default
  `upBarcode`/`aaChanges`/`editDistance`): the cell tables' genotype columns, which
  `BUILD_CELL_TABLE` renames to `meta_barcode`/`meta_aa_changes`/`meta_edit_distance`, so
  QC, the embeddings and the CellProfiler track all name a cell's genotype the same way.
- **`wt_label`** (default `"WT"`): the aa-changes value of the experiment's wildtype cells
  (e.g. `"silent"`), relabelled `"WT"`.

Every field but `batch_stem` and `wells` routes to `BUILD_CELL_TABLE`, the only stage that
reads the cell tables; `EMBED_CELLS` reads the cell datasets directly, and
`BUILD_CELL_METADATA`/`BUILD_CP_FEATURES` read `cell_table.parquet`. Any other field on an
entry is an error.

The crop size is the cell datasets' own (starcall's `crop_size`, in each dataset's name and
every sample's json). `cell_dino_crop_size` must equal it: `EMBED_CELLS` fails on a sample
cut at another size.

### Fields

| Key | Default | Stage(s) |
| --- | --- | --- |
| `pipeline_dir` | *(required)* | all |
| `container_image` | `"fisseq-embeddings-pipeline:latest"` | all stages |
| `cell_dino_checkpoint` | *(required)* | `EMBED_CELLS` |
| `experiments` | `[]` (required non-empty) | `BUILD_CELL_TABLE` (its cell tables and fields) and `EMBED_CELLS` (its cell datasets); list of per-experiment maps, each requiring `batch_stem` and `wells` (see above) |
| `embeddings_only` | `false` | the workflow: `true` stops after `CONCAT_EMBEDDINGS` -- no QC-dependent cellDINO stages, no feature selection, no CellProfiler track |
| `publish_mode` | `"link"` | every process's `publishDir` `mode`: `link` hard-links each output from `work/` into `pipeline_dir` (one copy on disk; the published file survives `work/` being deleted), `copy` copies it. `link` needs `work/` and `pipeline_dir` on the same filesystem -- Nextflow aborts the run otherwise. Anything else is rejected |
| `random_seed` | `0` | every stochastic stage |
| `barcode_count_threshold` | `10` | `QC_FILTER` |
| `variant_barcode_count_threshold` | `4` | `QC_FILTER` |
| `edit_distance_threshold` | `1` | `QC_FILTER` |
| `qc_n_variants` | `null` | `QC_FILTER` (cap on the distinct variants of `qc_variant_downsample_classes`; `null` = off) |
| `qc_variant_downsample_classes` | `["Single Missense"]` | `QC_FILTER` |
| `qc_variant_downsample_mode` | `"top"` | `QC_FILTER` (`"top"` or `"random"`) |
| `qc_downsample_amounts` | `null` | `QC_FILTER` (pseudo-variant amounts; `null` = off) |
| `qc_downsample_classes` | `["Synonymous", "Single Missense"]` | `QC_FILTER` |
| `cell_dino_arch` | `"vit_large"` | `EMBED_CELLS` |
| `cell_dino_patch_size` | `16` | `EMBED_CELLS` |
| `cell_dino_crop_size` | `224` | `EMBED_CELLS` (must equal the cell datasets' crop size; a sample of another size fails the task) |
| `cell_dino_channels` | `[0, 1, 2, 3]` | `EMBED_CELLS` |
| `cell_dino_apply_mask` | `true` | `EMBED_CELLS` |
| `cell_dino_channel_pool` | `"mean"` | `EMBED_CELLS` |
| `cell_dino_device` | `"cuda"` | `EMBED_CELLS` |
| `cell_dino_batch_size` | `256` | `EMBED_CELLS` |
| `cell_dino_num_workers` | `4` | `EMBED_CELLS` |
| `filter_label_column` | `"meta_aa_changes"` | `QC_FILTER`, `NORMALIZE`, `OVWT_BATCHWISE`, the feature-selection chain, and their CellProfiler-track counterparts |
| `run_ovwt` | `true` | `OVWT_BATCHWISE`, `OVWT_BATCHWISE_CP_FEATURES` |
| `run_aggregate` | `true` | the cellDINO track's stage-1 aggregates (`AGGREGATE_FEATURE_TYPE_BATCHWISE`, `AGGREGATE_FEATURE_TYPE_PASSTHROUGH`); `run_feature_selection` needs it |
| `run_feature_selection` | `true` | the cellDINO track's bootstrap feature selection (splits through `FINALIZE_FEATURE_SELECT_BATCHWISE`), on top of the stage-1 aggregates |
| `run_combat` | `true` | ComBat across experiments on both tracks: `COMBAT_FEATURES*`, `COMBAT_OVWT*` (skipped with fewer than two experiments). The cellDINO track's `COMBAT_FEATURES` corrects the stage-1 aggregates, so it also needs `run_aggregate` (not `run_feature_selection`); the CP track's reads `AGGREGATE_FEATURE_TYPE_CP_FEATURES` |
| `combat_mean_only` | `false` | `COMBAT_FEATURES*`, `COMBAT_OVWT*`: correct only each experiment's location |
| `combat_exclude_synonymous` | `false` | `COMBAT_FEATURES*`: correct only the non-synonymous variants; the synonymous ones are kept uncorrected |
| `feature_select_types` | `["mean", "median", "MAD", "std", "KS", "QQ", "AUROC"]` | `AGGREGATE_FEATURE_TYPE_BATCHWISE`, `AGGREGATE_HALF_BATCHWISE` |
| `feature_select_passthrough_types` | `[]` | `AGGREGATE_FEATURE_TYPE_PASSTHROUGH`, `FINALIZE_FEATURE_SELECT_BATCHWISE` |
| `feature_select_bootstrap_reps` | `10` | `GENERATE_SPLIT_BATCHWISE`, and the fan-out of every stage downstream of it |
| `feature_select_downsample_wt` | `null` | `AGGREGATE_FEATURE_TYPE_*`, `AGGREGATE_HALF_BATCHWISE` (wildtype downsampling; float fraction or int count) |
| `aggregate_feature_chunk_size` | `32` | every `AGGREGATE_*` process |
| `feature_select_types_cp_features` | `["median"]` | `AGGREGATE_FEATURE_TYPE_CP_FEATURES` |
| `ovwt_wt_label` | `"WT"` | `OVWT_BATCHWISE`, `OVWT_BATCHWISE_CP_FEATURES` |
| `ovwt_cv_mode` | `"kfold"` | `OVWT_BATCHWISE`, `OVWT_BATCHWISE_CP_FEATURES` |
| `ovwt_n_folds` | `5` | `OVWT_BATCHWISE`, `OVWT_BATCHWISE_CP_FEATURES` |
| `ovwt_min_cells` | `250` | `OVWT_BATCHWISE`, `OVWT_BATCHWISE_CP_FEATURES` |
| `ovwt_downsample_wt` | `true` | `OVWT_BATCHWISE`, `OVWT_BATCHWISE_CP_FEATURES` |

Every parameter from `random_seed` down to the `ovwt_*` set, except the `cell_dino_*` ones and
`feature_select_types_cp_features`, has the same name, default and meaning as in
fisseq-data-pipeline: downstream of `EMBED_CELLS` this pipeline runs that pipeline's stages
(see [Shared stages](../common/stages.md)).

Old parameter names are warned about and ignored (`RENAMED_PARAMS` in
`config/experiments.py`); set the data pipeline's name instead: `aggregate_methods` → `feature_select_types`, `aggregate_methods_passthrough` →
`feature_select_passthrough_types`, `aggregate_methods_cp_features` →
`feature_select_types_cp_features`, `reproducibility_bootstrap_reps` →
`feature_select_bootstrap_reps`. `feature_select_min_correlation` (and
`reproducibility_min_correlation`) has no effect: the blocklists report each feature's `median_r`
with no threshold, and `fisseqborn-global --min-correlation` applies one. Setting it is warned
about and ignored.

The cross-experiment (global) stages and their params
(`reproducibility_global_min_batches_ok`,
`global_variant_{embeddings,cp_features}_cumulative_variance_explained`) were removed: every
output but ComBat's is per experiment, and `fisseqborn-global <pipeline_dir> --out <dir>` (the fisseqborn
package) aggregates across experiments, with `--min-batches` and
`--cumulative-variance-explained`. An old `params.yaml` that still sets them runs, with a
warning that they are ignored.

The pipeline doesn't run starcall, so a `params.yaml` that still sets one of the
starcall run's fields runs, with a warning that it is ignored
(`REMOVED_PARAMS`/`REMOVED_EXPERIMENT_FIELDS` in `config/experiments.py`): on an
`experiments` entry, `starcall_workflow_dir`, `phenotyping_dir`/`segmentation_dir`/
`sequencing_dir`, `segmentation_type`, `use_corrected`, `sequencing_reads_params`,
`cellprofiler_pipeline`/`cellprofiler_cycle`, `grid_size`, `window`, `shard_max_size` and
`shard_size`; globally, `window`, `shard_max_size`, `shard_size`, `cellprofiler_pipeline`/
`cellprofiler_cycle`, `snakemake_cores`, `snakemake_cache_dir`, `build_cell_images_max_forks`
and the `starcall_*` params. The crop size and the shards are the cell datasets' own.

`filter_label_column` is shared pipeline-wide so overriding it changes the
variant label column everywhere at once, rather than each stage needing
its own override. Every aggregate column is suffixed with its method
(`emb_0000_median`, `emb_0000_KS`, ...), in both tracks.

### Feature selection and passthrough aggregates

The `feature_select_*` params drive the cellDINO track's bootstrap feature selection
(`GENERATE_SPLIT_BATCHWISE` through `FINALIZE_FEATURE_SELECT_BATCHWISE`); see
[Shared stages](../common/stages.md#the-two-method-lists). The CellProfiler track has no
feature selection, so its only counterpart is `feature_select_types_cp_features`.

`feature_select_bootstrap_reps` must be at least 2 (`BLOCKLIST_BATCHWISE` medians
across replicates, so one replicate is a single coin flip, not a test) and
sets the fan-out directly: per experiment, it produces `reps`
`GENERATE_SPLIT_BATCHWISE` tasks, `reps x 2 x len(feature_select_types)`
`AGGREGATE_HALF_BATCHWISE` tasks, and `reps x len(feature_select_types)`
`CORRELATE_FEATURES_BATCHWISE` tasks.

`feature_select_passthrough_types` must not overlap `feature_select_types` --
`validate_config` rejects that in `PLAN_EXPERIMENTS`, before any other task
is scheduled, because both lists are interpolated into task scripts and
publish paths. Its intended occupants are `KSnegLogP`/`AUROCnegLogP`:
statistics wanted in the output that must not influence which dimensions
are kept. Passthrough columns are joined onto `output.parquet` raw and last
([finalize](../common/stages.md#finalize)).

Every per-type aggregate (`aggregates/<method>.parquet`, both tracks) is z-scored against the
experiment's synonymous variants, so every experiment needs at least two synonymous variants;
with fewer, those columns come out null.

`aggregate_feature_chunk_size` is shared with the
CellProfiler track, because it is sized to the memory one task is granted
rather than to the feature space. It is a pure memory dial -- identical
output at every value -- and `params.yaml`'s own comment carries the
measured per-aggregator sizing rule.

`ovwt_*` is shared between both tracks' OVWT stages (scoring methodology, not tied to
feature type) -- see [Nextflow Workflow](nextflow.md#cellprofiler-feature-track).
See [Shared stages](../common/stages.md) and each Stage Reference page (e.g. [Cell Embeddings](cli/embed.md))
for the full field list a stage's Hydra config accepts beyond what `params.yaml` exposes.

## Docker image versioning & publishing

`.github/workflows/docker-fisseq-embeddings-pipeline.yml` (through the reusable `_docker.yml`)
builds the image from the workspace root.

- **Registry:** GitHub Container Registry, `ghcr.io/<owner>/fisseqmono/fisseq-embeddings-pipeline`.
- **Tags, on every push to `main`:** `:latest` (moving -- convenience/dev
  use) and `:<short-sha>` (exact, 7-character commit SHA -- what
  `params.yaml`'s `container_image` should point at for anything that
  needs to pin a specific build instead of floating on `:latest`, e.g. a
  reproducibility-sensitive run).
- **Tags, on a pushed `v*` git tag** (a workspace release): additionally
  `:<version>` (the tag with its `v` prefix stripped, e.g. `v2.0.0` ->
  `2.0.0`). Every tag push builds.
- **Pull requests:** no image is built.
- **Path filter:** a push to `main` builds only when a file the `Dockerfile` copies changes
  (this package's `src/` and `README.md`, fisseq-common's `src/`, the
  `pyproject.toml` files, `uv.lock`, ...). Nextflow files, tests and docs never reach the image.

One CUDA-capable base image serves every stage, including the CPU-only
ones (`QC_FILTER`, `NORMALIZE`, etc.) -- simpler to build/publish/
version as a single artifact than a GPU image plus a slimmer CPU image, at
the cost of a larger pull for CPU-only processes. Worth splitting into two
images later if that pull cost matters in practice; not required for v1.

The image holds one Python 3.13 venv (this package, fisseq-common, torch and the rest of
the dependencies, installed with `uv sync --frozen`) and nothing else: no conda env and no
starcall-workflow checkout, since the pipeline only reads what starcall wrote. Its layers
are split to ~1 GB compressed each (the `Dockerfile` header says why).
