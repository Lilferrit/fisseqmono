# Nextflow workflow reference

## Entry point

`main.nf` runs the single `EmbeddingsPipeline` workflow
(`workflows/embeddings.nf`). The cellDINO-specific processes live in this package's
`modules/local/<name>/main.nf`; every process downstream of them is a shared module,
`packages/fisseq-common/nextflow/modules/local/<stage>/main.nf` (see
[Shared modules](#shared-modules)).

```bash
nextflow run . -params-file params.yaml \
    --pipeline_dir /path/to/run \
    --cell_dino_checkpoint /path/to/checkpoint.pth \
    [-profile apptainer|local] [-c site.config] [-resume] [--key value ...]
```

`--key value` on the command line wins over `-params-file`. Nextflow's own
`work/` directory and `.nextflow/` state land in the directory you launch
from, not in `pipeline_dir`; published results go to `pipeline_dir` (see the
[output tree](#output-directory-layout)).

### Validation: `PLAN_EXPERIMENTS`

The workflow's first task is `PLAN_EXPERIMENTS`. The workflow serializes the
run's `params` to JSON (`<workDir>/fisseq_params.json`) and the task runs
`python -m fisseq_embeddings_pipeline.config.experiments` over it, which
validates everything and writes back one plan per experiment: every stage's
Hydra override string, already rendered, plus the host paths
`BUILD_CELL_IMAGES` needs bound (see [Bind mounts](#bind-mounts)).

A missing `pipeline_dir` or `cell_dino_checkpoint`, an empty `experiments`
list, an unknown or overlapping aggregator name, fewer than two bootstrap
replicates, an `ovwt_cv_mode` outside `kfold`/`barcode_holdout` (or an
`ovwt_n_folds` below 2, or `null` outside `barcode_holdout`), or a
`starcall_profile` without a `starcall_job_image` all fail
there, with a specific `ERROR: ...` message in the task's error output,
before any other task is scheduled. `PLAN_EXPERIMENTS` is the one process
without `errorStrategy 'ignore'`: a bad params file stops the run.

Keeping validation and routing in `config/experiments.py` rather than in
`workflows/embeddings.nf`'s Groovy keeps it ordinary, unit-tested Python
(`tests/unit/test_experiments.py`), and running it as a task means it runs
in the pipeline image like everything else. The launching host needs
nothing but Nextflow.

## Per-experiment configs

Every entry in `params.yaml`'s `experiments:` list supplies fields for
`BUILD_CELL_IMAGES` (starcall-workflow-facing: `starcall_workflow_dir`,
`phenotyping_dir`, `segmentation_dir`, `sequencing_dir`, `wells`,
`use_corrected`, `window`, the `*_col_name` overrides naming
the reads tables' genotype columns, ...). The two stages reading its
`cell_table.parquet`, `BUILD_CELL_METADATA` and `BUILD_CP_FEATURES`
(`BUILD_CP_FEATURES` runs only for `cp_features: true` entries), have no
per-experiment fields of their own. `batch_stem` is a required key inside
each entry and must be unique across the list.

`config/experiments.py` routes each key to the stage(s) owning it and
renders the plan's `cell_images_args` and `cell_table_args` as Hydra CLI
overrides; `cell_table_args` goes to both cell-table readers and is empty
today, since `BUILD_CELL_IMAGES` already renames the genotype columns to
`meta_*` in both the table and the shards. `window` has a
pipeline-wide default (`params.window`) filled into an entry's
`BUILD_CELL_IMAGES`-bound overrides when the entry doesn't set its own --
it's the crop size each tile's shard is cut at, and it names the shard
target. `shard_max_size` (a WebDataset shard's size on disk; it reaches
`BUILD_CELL_IMAGES` as `shard_max_bytes`) and
`cellprofiler_pipeline`/`cellprofiler_cycle` work the same way. An
entry's own value always wins.

## Stage graph

```text
PLAN_EXPERIMENTS  (validates params; one plan per experiment)
    │
    ▼
BUILD_CELL_IMAGES  (nested starcall snakemake, incl. make_cell_shard/make_well_shards:
    │               one gzipped WebDataset per well; cell_table.parquet + shards/<well>/)
    │
    ├──► BUILD_CELL_METADATA ──► QC_FILTER   (shared by BOTH tracks; see below)
    │                                │
    ▼                                │
EMBED_CELLS  (one task per well)     │
    │                                │
    ▼                                │
CONCAT_EMBEDDINGS  (the wells, stacked)
    │                                │
    ▼                                │
NORMALIZE  ◄─────────────────────────┘  (filtered_keys + WT-fitted normalizer)
    │
    ├──► OVWT_BATCHWISE                                       (params.run_ovwt)
    │
    └──► feature selection     (aggregates: params.run_aggregate; the rest: params.run_feature_selection)
           AGGREGATE_FEATURE_TYPE_BATCHWISE    (x methods; z-scored to the synonymous variants)
           AGGREGATE_FEATURE_TYPE_PASSTHROUGH  (x passthrough methods; raw)
           GENERATE_SPLIT_BATCHWISE            (x reps)
             └► AGGREGATE_HALF_BATCHWISE       (x reps x 2 halves x methods)
                  └► CORRELATE_FEATURES_BATCHWISE   (x reps x methods)
                       └► BLOCKLIST_BATCHWISE       (x methods; gathers every replicate)
                            └► COMBINE_BLOCKLISTS_BATCHWISE
                                 └► FINALIZE_FEATURE_SELECT_BATCHWISE  (aggregates + blocklist
                                                                         + passthrough -> output.parquet)
```

Downstream of `EMBED_CELLS` this is fisseq-data-pipeline's graph: the same shared modules,
process names, parameters and publish layout. Only the cell table differs (embedding
dimensions instead of CellProfiler features), and with it the cell identity (`join_keys`) and
`feature_selector`, which `conf/modules.config` sets. See [Shared stages](../common/stages.md).

Every process runs per experiment. Pooling experiments is done afterwards by
`fisseqborn-global` (the fisseqborn package), from the published outputs.

`BUILD_CELL_IMAGES` runs unconditionally for every experiment (not gated
on `cp_features`) -- both the cellDINO track above and the CellProfiler
track below depend on its output.

`QC_FILTER` runs off `BUILD_CELL_METADATA`, not the image-reading
cellDINO track.
`BUILD_CELL_METADATA` (`cell_metadata.py`) is a flat projection of
`BUILD_CELL_IMAGES`' `cell_table.parquet` down to the seven `meta_*`
columns QC reads (`meta_batch`/`meta_well`/`meta_tile`/`meta_cell_index` --
the pipeline's `join_keys` -- plus `meta_barcode`/`meta_aa_changes`/
`meta_edit_distance`). That makes `QC_FILTER` the point where the two
tracks fan out: see
[Track independence](#track-independence) below. `QC_FILTER` is the data
pipeline's, including `qc_n_variants` and the pseudo-variant downsampling
(`qc_downsample_amounts`); both are off by default.

`EMBED_CELLS` streams one well's WebDataset shards per task (cut and packed
inside `BUILD_CELL_IMAGES`' nested snakemake by `make_cell_shard` and
`make_well_shards` -- see [Cell Shards](cli/tile_shard.md) and
[Well Shards](cli/well_shards.md)), so a task killed partway (walltime,
preemption) loses one well and `-resume` reruns only that one. Each task
carries its experiment's well count, and `groupKey` releases an
experiment's per-well tables to `CONCAT_EMBEDDINGS` as soon as the last
one lands; `CONCAT_EMBEDDINGS` stacks them into the published
`embeddings.parquet`. A failed well leaves its experiment's group short,
and `groupTuple` drops short groups, so that experiment gets no
embeddings (and no cellDINO track) rather than a partial table; the
per-well tables are never published. `EMBED_CELLS` has no dependency on
`QC_FILTER` --
the whole point of building the shards up front is that this expensive
GPU pass runs once per experiment regardless of how many times QC
thresholds get retuned afterward. Each shard sample's `meta.json` carries
the cell's key, QC fields and variant class, so `EMBED_CELLS` takes its
`meta_*` columns from there (adding `meta_batch` from `batch_stem`) and
doesn't wait for `BUILD_CELL_METADATA`: it starts as soon as
`BUILD_CELL_IMAGES` finishes.
`NORMALIZE` joins `EMBED_CELLS`' output against `QC_FILTER`'s
`filtered_cells.parquet` (only that one of `QC_FILTER`'s three outputs;
the other two are informational QC-report files) and fits the normalizer on the wildtype
cells. Every later stage takes the same three inputs (`embeddings.parquet`,
`filtered_keys.parquet`, `normalizer.parquet`) and rebuilds the QC-passed, normalized table
itself; none reads a pre-normalized file.

`params.embeddings_only: true` stops the cellDINO track after
`EMBED_CELLS` and skips everything downstream of it, the CellProfiler
track included -- for when all you want is the embeddings. The
containerized real-starcall integration tests use it.

### Feature selection

`AGGREGATE_FEATURE_TYPE_BATCHWISE` through `FINALIZE_FEATURE_SELECT_BATCHWISE` are the data
pipeline's bootstrap feature selection, on the cellDINO track only (see
[Shared stages](../common/stages.md#aggregate) for what each computes). About the wiring:

- **The fan-out is channel combinatorics.** `GENERATE_SPLIT_BATCHWISE` gets one task per
  `channel.of(1..feature_select_bootstrap_reps)`; each split's two halves are combined with
  `feature_select_types` into one `AGGREGATE_HALF_BATCHWISE` task per (replicate, half,
  method). `PLAN_EXPERIMENTS` has already rejected an unknown or overlapping method name,
  because both lists are interpolated straight into task scripts and publish paths.
- **`BLOCKLIST_BATCHWISE` is the one gather across replicates**, and
  `COMBINE_BLOCKLISTS_BATCHWISE` the gather across methods. Both use `groupTuple` keyed on
  the experiment (and method), so a failed member task leaves its group short: that method's
  blocklist is computed from the replicates that finished.
- **Passthrough methods** (`feature_select_passthrough_types`, default `[]`) are aggregated
  on every cell, raw, and joined onto `output.parquet` by `FINALIZE_FEATURE_SELECT_BATCHWISE`
  last. With an empty list no `AGGREGATE_FEATURE_TYPE_PASSTHROUGH` task runs.

Across experiments, `fisseqborn-global` reads each experiment's per-method
`aggregates/<method>.parquet` plus its `blocklist.parquet` and votes; it does not read
`output.parquet`, whose columns are already filtered per experiment.

## CellProfiler-feature track

An optional, parallel second track processes the same experiments'
hand-engineered CellProfiler measurements. There's no separate list to
keep in sync with `experiments:` -- an entry opts itself in by setting
`cp_features: true`, which does two things: `BUILD_CELL_IMAGES` (always
run, for every experiment) additionally forces that experiment's
CellProfiler CSV to exist and folds its columns into `cell_table.parquet`,
and `BUILD_CP_FEATURES` runs against that same output, selecting them back
out. No entry setting `cp_features: true` -- the default -- skips
`BUILD_CP_FEATURES` onward entirely. This track reuses that same
experiment's `QC_FILTER` output rather than running QC a second time, and
gets no bootstrap feature selection: its columns are hand-engineered and
meant to stay comparable to the published CellProfiler analysis.

```text
experiments with cp_features: true  +  BUILD_CELL_IMAGES' cell_table.parquet
    │
    ▼
BUILD_CP_FEATURES
    │
QC_FILTER ──┐  (the SAME QC_FILTER output NORMALIZE uses -- no
             │   second QC pass)
             ▼
      NORMALIZE_CP_FEATURES
             │
    ┌────────┴──────────────────────────┐
    ▼                                    ▼
AGGREGATE_FEATURE_TYPE_CP_FEATURES   OVWT_BATCHWISE_CP_FEATURES (params.run_ovwt)
(x feature_select_types_cp_features; z-scored to the synonymous variants)
```

`BUILD_CP_FEATURES` is a flat read + column-select against
`BUILD_CELL_IMAGES`' `cell_table.parquet` (no tile discovery, no CSV
reads of its own -- see
[Architecture](architecture.md#cell-images-build_cell_images-output-from-starcall-workflow)).
The other three processes are the same shared modules as the cellDINO track's, run with
`feature_selector=features` and publishing under `*_cp_features` directories.

### Track independence

`BUILD_CELL_IMAGES` is the only stage both tracks depend on. Everything
after it is two independent chains meeting nowhere, joined only by the
`QC_FILTER` output they both consume -- and `QC_FILTER` itself depends on
neither, since `BUILD_CELL_METADATA` feeds it straight from
`cell_table.parquet`. Combined with every per-experiment process's
`errorStrategy 'ignore'`, a failure anywhere in the cellDINO track
(`EMBED_CELLS`, `NORMALIZE`, ...) leaves the CellProfiler track
running to completion, and vice versa.
`tests/integration/test_integration.py::test_cp_track_survives_embedding_failure`
pins this by failing `EMBED_CELLS` outright and asserting the
CellProfiler outputs still land.

`errorStrategy 'ignore'` also means `nextflow run` **exits 0** when a task
failed; the failure shows up as an `Error executing process` line and as
missing output files, not as an exit code.

QC sees every row of `cell_table.parquet`, so `filtered_cells.parquet`
can cover cells that never reached `embeddings.parquet` (say, a tile whose
shard job failed). Every consumer inner-joins it back on the pipeline's
`join_keys`, so the extra rows drop out where they don't apply -- and QC
thresholds don't shift depending on whether the embedding pass
succeeded.

## Profiles and containers

`nextflow.config` carries only container and profile settings -- no
executor, queue or resource settings, and no default parameter values
(those are all in `params.yaml`). Three profiles:

- **default (no `-profile`)** -- Docker, running every task in
  `params.container_image` as the invoking user
  (`docker.runOptions = '-u $(id -u):$(id -g)'`, so published outputs
  aren't root-owned).
- **`-profile apptainer`** -- the same `docker://` image through Apptainer
  (`apptainer.autoMounts = true`); the usual choice on an HPC cluster.
- **`-profile local`** -- no container at all: every task runs its `python -m`
  module against the invoking environment
  (this repo's own `uv` venv). What `tests/integration/` and CI use. There
  is no `ops` env here, so the nested starcall `snakemake` is whatever
  `snakemake` is on `PATH` -- the test suite puts a stub there.

`process.ext.snakemake_bin` (`/opt/conda/envs/ops/bin/snakemake`) points
`BUILD_CELL_IMAGES` at the image's `ops` env by absolute path, and
`process.ext.fisseq_snakefile`
(`/opt/fisseq-embeddings-pipeline/snakemake/Snakefile`) at the Snakefile it
runs -- starcall's own, cloned into the image at a pinned commit,
plus `make_cell_shard`/`make_well_shards`. That env is deliberately kept off
`PATH` so bare `python` always resolves to this repo's own Python 3.13
venv. Conda's base `bin` (`/opt/conda/bin`, which holds `conda` itself) is
on the image's `PATH`, after the venv, because `--use-conda` shells out to
a bare `conda` -- in the nested snakemake and in every starcall child job
(see [The nested starcall run](#the-nested-starcall-run-starcall_profile)).
`-profile local` resets `snakemake_bin` to the `snakemake` on `PATH`, and
points `fisseq_snakefile` at `${projectDir}/snakemake/Snakefile`.

### Bind mounts

Nextflow mounts each task's own work directory into its container; any
other host path a task reaches has to be bound explicitly. Two processes
need that, via `containerOptions` closures in `nextflow.config` (`-v` under
Docker, `-B` under Apptainer):

- **`BUILD_CELL_IMAGES`** -- the plan's `bind_paths` (the experiment's
  `starcall_workflow_dir` plus any data dir set explicitly in its entry),
  the snakemake cache dir, and `starcall_profile` if set. Plus `--nv` /
  `--gpus all` when `starcall_gpu` is true.
- **`EMBED_CELLS`** -- `cell_dino_checkpoint` only: the shards are
  staged inputs (one well's `shards/<well>/`). Plus `--nv` /
  `--gpus all` unless `cell_dino_device` is `cpu`.

Every path is bound at its own unchanged absolute location (`src:src`).
That is mandatory, not tidiness: starcall-workflow's rules build every
output path by literal string concatenation onto
`phenotyping_dir`/`segmentation_dir`/`sequencing_dir`.

A data dir resolved from the starcall project's own `config.yaml` to
somewhere *outside* `starcall_workflow_dir` isn't known before the run, so
isn't in `bind_paths`: either set it explicitly on the experiment entry, or
bind its storage root in your site config (`apptainer.runOptions = '-B
/shared/storage'`, or `docker.runOptions`).

!!! warning "Docker's `--gpus` fails on a GPU-less host"

    `apptainer exec --nv` on a GPU-less host warns and proceeds;
    `docker run --gpus all` fails outright before the container starts.
    `starcall_gpu` defaults to `true`, so set it to `false` (and
    `cell_dino_device` to `cpu`) when running under Docker without a GPU.

## Running on a cluster: bring your own profiles

Nothing scheduler-specific lives in this repo. A cluster run takes two
pieces of site configuration, both yours:

1. a **Nextflow config** for the outer pipeline, passed with `-c`, and
2. optionally, a **snakemake 7 profile** for the nested starcall run,
   passed as `--starcall_profile`, so starcall's own rules fan out across
   the cluster too.

### The outer pipeline: `-c site.config`

Executor, queue, per-label resources, the Apptainer cache and any extra
bind paths. Every module carries one of `process_single`/`process_low`/
`process_medium`/`process_high` (plus `process_gpu` on `EMBED_CELLS`) for
this purpose. A generic example:

```groovy
// site.config -- pass with: nextflow run . -profile apptainer -c site.config ...
process {
    executor = 'slurm'          // or 'sge', 'pbspro', 'lsf', ...
    queue    = 'general'
    withLabel: 'process_low'    { cpus = 2; memory = 8.GB }
    withLabel: 'process_medium' { cpus = 4; memory = 32.GB }
    withLabel: 'process_high'   { cpus = 8; memory = 64.GB }
    withName:  'EMBED_CELLS'    { clusterOptions = '--gres=gpu:1' }
    // BUILD_CELL_IMAGES is a babysitter for the nested snakemake in
    // cluster mode, but runs every starcall rule itself in local mode.
    withName:  'BUILD_CELL_IMAGES' { cpus = 4; memory = 32.GB; time = '72h' }
}
apptainer {
    cacheDir   = '/shared/apptainer-cache'
    runOptions = '-B /shared/storage'
}
```

Each task exports `POLARS_MAX_THREADS`/`OMP_NUM_THREADS`/... from its own
`task.cpus` (see [Modules](#modules)), so setting `cpus` per label is also
what keeps several tasks on one node from oversubscribing it.

### The nested starcall run: `starcall_profile`

By default `BUILD_CELL_IMAGES`' nested snakemake runs in **local mode**:
`--cores {snakemake_cores}`, every starcall rule a subprocess of the one
task. There is parallelism *across* experiments and none *within* one.

Set three params (plus, optionally, `starcall_job_binds`) to fan starcall's rules out instead:

| Param | What it is |
|---|---|
| `starcall_profile` | A snakemake **7** profile directory (a `config.yaml` inside it) saying how to submit jobs: `cluster:`, `cluster-cancel:`, `jobs:`, and optionally `default-resources`/`set-resources`, `latency-wait`, `retries`. Bound into the task's container automatically. The workflow parses its `config.yaml` at launch and stops with an error if it is missing or not valid YAML. |
| `starcall_job_image` | A `.sif` of `container_image` on storage every compute node can read. Required with `starcall_profile` (`PLAN_EXPERIMENTS` fails fast without it). |
| `starcall_container_bin` | What a child job re-enters the image with. Default `apptainer`; some nodes only ship `singularity`. |
| `starcall_job_binds` | Optional. Extra host paths every child job binds (a list, or a comma-separated string on the command line), e.g. the shared-storage root your site config binds for the outer tasks, so data a starcall config reaches through a symlink elsewhere is visible too. Default `[]`. |

A minimal profile looks like:

```yaml
# my-starcall-profile/config.yaml -- snakemake 7 syntax
cluster: "submit-job --cpus {threads} --mem {resources.mem_mb}M"   # your scheduler's submit command; must print the job id first
cluster-cancel: "cancel-job"
jobs: 64
latency-wait: 120
default-resources: [cuda=0]
# starcall-workflow's devel branch has `cuda = 1` commented out on its
# segmentation rules, so request the GPU explicitly if your submit
# command keys off resources.cuda:
set-resources: [segment_nuclei:cuda=1, segment_cells:cuda=1]
```

On SGE, start from starcall-workflow's own launcher (`run.sh` at the pinned
commit): its `--cluster`, `--cluster-cancel`, `-j`, `--cores`, `--resources`,
`--set-resource-scopes`, `--default-resources`, `--keep-incomplete` and
`--latency-wait` carry over to the profile as they are. `cluster:` runs
through a shell. `cluster-cancel:` doesn't (snakemake 7 runs it as one
executable plus the job ids), so a cancel command that needs any setup
first has to be a script.

With `starcall_profile` set, the nested invocations become

```text
snakemake --snakefile /opt/fisseq-embeddings-pipeline/snakemake/Snakefile --directory <starcall_workflow_dir> \
    --profile <starcall_profile> --jobscript $PWD/starcall_jobscript.sh \
    --use-conda --conda-frontend conda --rerun-triggers mtime --rerun-incomplete \
    --configfile $PWD/snakemake_config.yaml -- <target>
```

once with `<target>` = `fisseq_shards` (every well's shards, alone), then
with `$PWD/tiles_manifest.csv`. Building the shards in a pass of their own
keeps snakemake from rerunning CellProfiler when, with `use_corrected`, it
regenerates the `temp()` `corrected_tiles.tif` missing shards need; with
raw images it's harmless ([Architecture](architecture.md) decision 17).

with no `--cores`: in cluster mode that's the budget across all submitted
jobs and silently caps every rule's own `threads:`, so it belongs in the
profile (or leave it to `jobs:`).

How the pieces fit:

- **The submitter runs inside `BUILD_CELL_IMAGES`' container.** snakemake
  bakes its own `sys.executable` -- the image's
  `/opt/conda/envs/ops/bin/python3.10` -- into every jobscript, so the
  submitter has to be the in-image snakemake. That means your profile's
  `cluster:` command runs **inside the container** too: the scheduler
  client (`qsub`, `sbatch`, ...) and whatever environment it needs must be
  reachable there. Bind its install and config in via your site config
  (`apptainer.runOptions`), and set any environment it reads
  (`apptainer.envWhitelist`, or `env` in the site config).
- **Every child job re-enters the image.** A child job lands on a bare
  node, but starcall's rules are overwhelmingly `run:` blocks, which
  execute inside the child snakemake's own interpreter and import
  numpy/tifffile/starcall/tensorflow -- snakemake never containerizes a
  `run:` body. So `BUILD_CELL_IMAGES`' prepare phase writes
  `starcall_jobscript.sh` (`render_starcall_jobscript` in
  `build_cell_images_prepare.py`) and passes it as `--jobscript`. It
  re-executes itself once inside `starcall_job_image` (`<starcall_container_bin>
  exec [--nv] --bind ... <image> /bin/sh -c "$(cat "$0")" "$0"`, guarded by an environment
  variable Apptainer passes through), then runs the job as usual. Inside the
  image the job has the image's own `PATH`, not its submitter's, so the
  `conda` that `--use-conda` rules need comes from the image's `PATH` too.
  `run_cellprofiler`'s `conda: 'cp4'` names an env rather than an env file,
  and snakemake only activates a named env, never creates it: the image
  builds `cp4` from the pinned starcall checkout's `workflow/envs/cp4.yaml`.
- **Binds are baked in.** The jobscript binds, at unchanged paths, the
  resolved `phenotyping_dir`/`segmentation_dir`/`sequencing_dir`,
  `starcall_workflow_dir`, the snakemake cache dir, `starcall_job_binds`
  and the task's own work directory -- each also at its symlink-resolved
  path. Snakemake prefixes every cluster job with `cd <workdir>`, and it
  records that workdir with `os.getcwd()` after changing into
  `--directory`, so a `starcall_workflow_dir` reached through a symlink
  comes out resolved. The Nextflow work directory has to be on shared
  storage, as it already must be for any cluster executor.
- **GPU.** `starcall_gpu: true` adds `--nv` to every child job's re-entry;
  Apptainer only warns on a GPU-less node. Which jobs get a GPU *node* is
  your profile's business (`set-resources` above).
- **Stale locks.** A killed run leaves a lock in
  `<starcall_workflow_dir>/.snakemake/locks/`; every run clears it first
  with a `snakemake --unlock`. That is safe only because each experiment
  has its own `starcall_workflow_dir` and concurrent runs against one tree
  are forbidden.
- **OOM retries.** `starcall_retries: N` passes `--retries N`: a failed
  child job is resubmitted up to N more times. The wrapper Snakefile
  doubles every rule's `mem_mb` on each of snakemake's attempts
  (`snakemake/fisseq_resources.py`): starcall's own lambdas, and your
  profile's `default-resources`/`set-resources` alike. So a job SGE killed
  for memory comes back asking for 2x, then 4x. Any failure is retried, not
  just OOM, so keep N small.
- **No `cluster-status` needed.** A child job's jobscript ends by touching
  a `jobfinished` or `jobfailed` marker, which is how snakemake learns its
  fate, starcall's own SGE launcher included. A job the scheduler kills
  outright (`h_rt`, or one that never gets as far as its snakemake) writes
  neither, and the submitter waits on it until its own `h_rt`. A
  `cluster-status:` command would catch that, but it runs inside the
  container as well, so whatever it reads (SGE's `qacct` and its
  accounting file, for one) must be bound there.
- **Orphans.** snakemake runs your profile's `cluster-cancel` on a
  graceful shutdown; a SIGKILLed submitter can leave child jobs queued, to
  sweep by hand with your scheduler's tools.

The nested snakemake is pinned to **7.32.4** in the `Dockerfile`,
deliberately: the `ops` env is Python 3.10 and every snakemake >=8
requires >=3.11. `--cluster`/`--cluster-cancel`/`--jobscript` are 7.x
features; snakemake 8 replaced them with the executor-plugin interface,
which is out of reach until `ops` moves to Python >=3.11. The integration
suite's `test_real_starcall_profile_mode` exercises this path with real
snakemake 7 and a fake "cluster" -- everything except a real `apptainer`
re-entering the `.sif` on a node, which only a real cluster can check.

## Shared modules

The processes both pipelines run have one copy, in fisseq-common:
`packages/fisseq-common/nextflow/modules/local/<stage>/main.nf` (QC_FILTER, FILTER,
OVWT_BATCHWISE, AGGREGATE, GENERATE_SPLIT, CORRELATE_FEATURES, BLOCKLIST, COMBINE_BLOCKLISTS,
FINALIZE_FEATURE_SELECT), plus `functions.nf` (`threadEnv`, `hydraList`). Each hardcodes its
entry point, `python -m fisseq_common.stages.<stage>`, and passes what both pipelines pass
alike. The workflow includes them under the data pipeline's process names
(`include { FILTER as NORMALIZE } from '../../fisseq-common/nextflow/modules/local/filter/main.nf'`),
and this pipeline's `conf/modules.config` sets, per process name, only:

- `ext.args`: `join_keys` (`[meta_batch,meta_well,meta_tile,meta_cell_index]`),
  `feature_selector` (`embeddings`; `features` on the CP track), QC_FILTER's
  `sort_output_by`, the aggregate processes' `downsample_wt` and `normalize_to_synonymous`, and
  BLOCKLIST's `minimum_correlation`;
- `ext.seed`: `AGGREGATE_HALF_BATCHWISE`'s per-half seed, `random_seed + rep * 2 + half`;
- `publishDir`: where its outputs go under `pipeline_dir`, matching
  `fisseq_common.layout.EmbeddingsPipelineLayout` (`tests/unit/test_publish_layout.py` checks).

See [Shared Nextflow modules](../common/nextflow.md).

## Modules

This pipeline's own modules (`PLAN_EXPERIMENTS`, `BUILD_CELL_IMAGES`, `BUILD_CELL_METADATA`,
`EMBED_CELLS`, `CONCAT_EMBEDDINGS`, `BUILD_CP_FEATURES`) follow the same shape as the shared
ones:

```groovy
include { threadEnv } from '../../../../fisseq-common/nextflow/modules/local/functions'

process CONCAT_EMBEDDINGS {
    errorStrategy 'ignore'
    label 'process_low'
    container "${params.container_image}"
    publishDir { "${params.pipeline_dir}/embeddings/${batch_stem}" }, mode: params.publish_mode
    ...
    script:
    """
    ${threadEnv(task.cpus)}
    python -m fisseq_embeddings_pipeline.concat_embeddings \\
        output_dir=. \\
        ... \\
        random_seed=${params.random_seed}
    """
}
```

- **`errorStrategy 'ignore'`** on every per-experiment process, so
  independent branches keep running when one fails (`PLAN_EXPERIMENTS` is
  the exception).
- **`publishDir ..., mode: params.publish_mode`** into `pipeline_dir`: hard links by
  default (`link`), so a published file takes no second copy on disk and still
  survives `work/` being deleted; `copy` when `work/` is on another filesystem
  (see [Configuration](configuration.md#fields)). `EMBED_CELLS` publishes nothing:
  its per-well tables stay in `work/` (for `-resume`) and `CONCAT_EMBEDDINGS` publishes
  the stacked one. `BUILD_CELL_IMAGES` publishes
  `cell_table.parquet` and `shards/<well>/`; its scratch files
  (`snakemake_config.yaml`, `tiles_manifest.csv`, `shards_manifest.csv`, the
  jobscript) stay in its work directory.
- **`threadEnv(task.cpus)`** (fisseq-common's `functions.nf`) exports
  `POLARS_MAX_THREADS`/`OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/... inside
  the script itself -- not as a `beforeScript`, which runs on the host,
  outside the container. `hydraList(key, values)` renders a list as one
  shell-safe `'key=[a,b]'` override.
- **`output_dir=.`** and a trailing **`random_seed=...`** on every stage invocation.

`BUILD_CELL_IMAGES` is the one exception to "one `python -m` call": three
phases, the middle one a nested `snakemake` (which itself runs `python -m
fisseq_embeddings_pipeline.tile_shard` once per tile, as
`make_cell_shard`, and `python -m fisseq_embeddings_pipeline.well_shards`
once per well, as `make_well_shards`). See
[`build_cell_images_prepare`](cli/build_cell_images_prepare.md),
[Cell Shards](cli/tile_shard.md) and [Well Shards](cli/well_shards.md).

### `-resume`

`-resume` reuses a task whenever its inputs hash the same. For
`BUILD_CELL_IMAGES` the inputs are the experiment's plan -- values, not
files -- so `-resume` won't notice new or changed data under
`starcall_workflow_dir`. Rerun without `-resume` (or with
`-resume` after deleting that task's work directory) to pick those up; the
nested snakemake's own mtime-based rerun then recomputes only what
changed.

## Output directory layout

The paths are `fisseq_common.layout.EmbeddingsPipelineLayout`'s. Everything from
`qc_filter/` down is laid out exactly as in fisseq-data-pipeline.

```text
<pipeline_dir>/
  cell_images/<batch>/
    cell_table.parquet                    # the ONE self-sufficient cell table: key + QC meta_* columns + meta_variant_class (+ CellProfiler columns if cp_features)
    shards/<well>/                        # one WebDataset per well: well_<n>_shard_<k>.tar.gz, hard links to starcall's (below)
  cell_metadata/<batch>/
    metadata.parquet                      # QC_FILTER's input: meta_batch + the table's key and QC columns
  qc_filter/<batch>/
    filtered_cells.parquet                # QC-passed cells (+ pseudo-variant rows, if enabled)
    barcode_counts.parquet
    variants_per_barcode.parquet
  embeddings/<batch>/embeddings.parquet   # unfiltered, all cells
  normalization/<batch>/
    filtered_keys.parquet                 # QC-passed cells' meta_* columns + meta_is_control -- no emb_* columns
    normalizer.parquet                    # z-score stats fitted on the wildtype cells
  ovwt_batchwise/<batch>/
    results.parquet                       # auroc_pooled, auroc_median_barcode, auroc_folds, auroc_median_fold
    cell_scores.parquet                   # per-cell out-of-fold scores, one row per cell per variant scored against
    models.pkl                            # dict[variant] -> list[(model, calibrator)], one pair per CV fold
  feature_select_batchwise/<batch>/
    aggregates/<method>.parquet           # every cell, one method, z-scored to the synonymous variants
    passthrough_aggregates/<method>.parquet   # one per feature_select_passthrough_types entry, raw
    splits/bootstrap_<N>/half{1,2}.parquet    # which cells are in which half (row keys only)
    half_aggregates/bootstrap_<N>/<method>/half<K>_agg.parquet   # lean: label + that method's stat columns
    correlations/<method>/bootstrap_<N>.parquet   # feature, r, r_squared
    blocklists/<method>.parquet           # feature, median_r, feature_ok -- per method
    blocklist.parquet                     # the per-method blocklists concatenated
    output.parquet                        # FINALIZE: blocklist applied, synonymous z-score, impact score, metadata, passthrough
  cp_features/<batch>/cp_features.parquet # unfiltered, all cells -- CellProfiler feature columns
  normalization_cp_features/<batch>/
    filtered_keys.parquet
    normalizer.parquet
  ovwt_batchwise_cp_features/<batch>/
    results.parquet
    cell_scores.parquet
    models.pkl
  feature_select_batchwise_cp_features/<batch>/
    aggregates/<method>.parquet           # one per feature_select_types_cp_features entry
  .snakemake_cache/                       # the nested starcall snakemake's $XDG_CACHE_HOME/$HOME (snakemake_cache_dir)
```

Each stage's own `<stage>.log` (written by `fisseq_common.utils.log` into
`output_dir`) stays in that task's hashed `work/` directory alongside
Nextflow's `.command.log`/`.command.err`; it isn't published.

The `cp_features/`, `normalization_cp_features/`, `ovwt_batchwise_cp_features/` and
`feature_select_batchwise_cp_features/` directories only
appear when at least one `params.experiments` entry sets `cp_features:
true` (see [CellProfiler-feature track](#cellprofiler-feature-track)
above).

The WebDataset shards -- per well,
`<well>_grid<N>/<segmentation_type>_{raw|corrected}_shards_<window>_{<bytes>B|all}/well_<n>_shard_<k>.tar.gz`,
about `shard_max_size` each on disk, all cells, unfiltered -- are written under
starcall's `phenotyping_dir`, next to that well's tiles, where snakemake's
own mtime check reuses them on a rerun, and hard-linked into
`cell_images/<batch>/shards/<well>/` above, which is what each well's `EMBED_CELLS` task reads. The per-tile shards they're packed from are
`temp()` outputs and not targets, so snakemake deletes them once the well
is packed; the tile image and mask those are cut from are stitched in the
job and never written under `phenotyping_dir` -- see
[Architecture](architecture.md) decision 17.

See the [Stage Reference](cli/tile_shard.md) pages and
[Shared stages](../common/stages.md) for each file's exact column set.
