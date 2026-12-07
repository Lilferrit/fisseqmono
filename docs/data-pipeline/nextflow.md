# Nextflow Workflow

## Running

Run from `packages/fisseq-data-pipeline/` in a checkout of the workspace (`nextflow run .`), or
pass that directory instead of `.`: the workflow includes the shared modules from
`packages/fisseq-common/nextflow/`, so it needs the whole repository, not just this package.

```bash
# Local, no container
nextflow run . --pipeline_dir /path/to/experiment -params-file params.yaml -profile local

# With the published container (the default)
nextflow run . --pipeline_dir /path/to/experiment -params-file params.yaml

# Resume after interruption (Nextflow task caching)
nextflow run . --pipeline_dir /path/to/experiment -params-file params.yaml -resume
```

`-params-file params.yaml` is effectively mandatory: `nextflow.config` holds no
parameter defaults, so without it the workflow fails fast on the first required
parameter. See [Configuration](configuration.md).

## Layout

| Path | Role |
| ---- | ---- |
| `main.nf` | Entry point. Includes and calls one workflow. |
| `workflows/fisseq.nf` | The DAG, plus `experiments:` validation and channel wiring. |
| `modules/local/input.nf` | This pipeline's own process, INPUT. |
| `../fisseq-common/nextflow/modules/local/<stage>/main.nf` | The processes shared with the embeddings pipeline (see [Shared modules](#shared-modules)). |
| `conf/modules.config` | This pipeline's `ext.args`, `ext.seed` and `publishDir` for each shared process. |
| `params.yaml` | Every parameter default. |
| `nextflow.config` | Executor, profile and container settings only. |
| `Dockerfile` | The single image every process runs in. |

## Processes

| Process | Cardinality | Gate |
| ------- | ----------- | ---- |
| `INPUT` | per experiment | always |
| `QC_FILTER` | per experiment | always |
| `NORMALIZE` | per experiment | always |
| `OVWT_BATCHWISE` | per experiment | `run_ovwt` |
| `AGGREGATE_FEATURE_TYPE_BATCHWISE` | per experiment × feature type | `run_aggregate` |
| `AGGREGATE_FEATURE_TYPE_PASSTHROUGH` | per experiment × passthrough type | `run_aggregate` |
| `GENERATE_SPLIT_BATCHWISE` | per experiment × bootstrap | `run_feature_selection` |
| `AGGREGATE_HALF_BATCHWISE` | per experiment × bootstrap × half × feature type | `run_feature_selection` |
| `CORRELATE_FEATURES_BATCHWISE` | per experiment × bootstrap × feature type | `run_feature_selection` |
| `BLOCKLIST_BATCHWISE` | per experiment × feature type | `run_feature_selection` |
| `COMBINE_BLOCKLISTS_BATCHWISE` | per experiment | `run_feature_selection` |
| `FINALIZE_FEATURE_SELECT_BATCHWISE` | per experiment | `run_feature_selection` |

Every process but INPUT runs a [shared stage](../common/stages.md). The three
`AGGREGATE_*` processes are one shared module, `AGGREGATE`, included three times.

`BLOCKLIST_BATCHWISE`'s `groupTuple` — gathering every bootstrap replicate for one feature
type before computing a median-`r` threshold — is the pipeline's only
cross-bootstrap synchronization point. Everything else in the
split/aggregate/correlate chain is fully parallel.

Every process listed runs per experiment. ComBat (`COMBAT_FEATURES`, `COMBAT_OVWT`;
`run_combat`) is the one cross-experiment stage; other combining is done downstream by
[fisseqborn](../fisseqborn/index.md) from the published
per-experiment outputs (see
[Architecture](architecture.md#cross-experiment-aggregation)).

## Shared modules

Every process but INPUT is one of fisseq-common's
[shared Nextflow modules](../common/nextflow.md),
`packages/fisseq-common/nextflow/modules/local/<stage>/main.nf`. A module hardcodes its entry
point (`python -m fisseq_common.stages.<stage>`) and carries everything both pipelines pass
alike. This pipeline's `conf/modules.config` sets, per process name, only:

- `ext.args`: this pipeline's config fields — QC_FILTER's raw starcall column names
  (`upBarcode`, `aaChanges`, `editDistance`), `sort_output_by=[meta_cell_index,meta_variant_tag]`
  and `assign_cell_index=true`; NORMALIZE's `batch_name`; the aggregate processes'
  `downsample_wt` and `normalize_to_synonymous`. The
  stages' default `join_keys` and `feature_selector` are this pipeline's.
- `ext.seed`: `AGGREGATE_HALF_BATCHWISE`'s `random_seed + rep * 2 + half`.
- `publishDir`: where its outputs go under `pipeline_dir`, matching
  `fisseq_common.layout.DataPipelineLayout` (`tests/unit/test_publish_layout.py` checks).

Where this pipeline runs one shared process under another name, the workflow includes it
with an alias:

```groovy
include { FILTER    as NORMALIZE                        } from '../../fisseq-common/nextflow/modules/local/filter/main'
include { AGGREGATE as AGGREGATE_HALF_BATCHWISE         } from '../../fisseq-common/nextflow/modules/local/aggregate/main'
```

## Module conventions

Every process declares:

- `errorStrategy 'ignore'` — a failed stage drops that experiment from the run
  rather than aborting everything. A "missing" output may therefore mean its
  task failed, not that it was never requested; check the run log.
- a resource `label` (`process_low` / `process_medium` / `process_high`) —
  currently inert placeholders, sized by no profile
- `container "${params.container_image}"`
- `publishDir` under `params.pipeline_dir` (set in `conf/modules.config` for the shared modules)
- `when: task.ext.when == null || task.ext.when` — lets a config disable a
  process without editing the workflow
- a script block whose last argument is `random_seed=${params.random_seed}` (the shared
  modules; AGGREGATE passes `ext.seed` instead when it is set)
- a named `emit:`

Pipeline-wide scalars are read directly off `params.*` inside the process
script. Only genuinely per-task values (an experiment's `input_paths`, a feature
type, a bootstrap index, a publish subpath) travel through the input tuple. This
keeps `-resume` cache keys narrow: a process's key then depends only on what
actually varies per task.

## Channel idioms

A few conventions in `workflows/fisseq.nf` worth knowing before editing it.

**Filter channels, don't `if`.** Optional fan-out is expressed as an empty
channel rather than a conditional. `channel.fromList(params.feature_select_passthrough_types)`
is empty under the default `[]`, so `AGGREGATE_FEATURE_TYPE_PASSTHROUGH`
simply runs zero tasks — no explicit gate needed. (The pipeline-wide run gates
`run_ovwt` / `run_aggregate` / `run_feature_selection` are the exception: they wrap
whole subgraphs in an `if`.)

**A `.join()` whose right side may be empty needs `remainder: true`.** The
finalize stage joins the passthrough aggregates; with the default empty
passthrough list, a plain `.join()` emits nothing and `FINALIZE_FEATURE_SELECT_BATCHWISE`
never runs for any experiment, silently.

**`.join()` is not a broadcast operator.** For a many-to-one key relationship it
silently keeps one match per key and drops the rest, starving every downstream
stage. Use `.combine(other, by: 0)` to broadcast one per-experiment value across
a fan-out (as `AGGREGATE_HALF_BATCHWISE`'s input does), and reserve `.join()` for cases
where both sides are already collapsed to exactly one item per key (as the
finalize-stage joins are).

**Collect real path channels, not glob strings.** A `val` glob passed to a
process hashes only the glob *text*, not the resolved file set, so `-resume`
fails to invalidate when the underlying files change. The gathering processes
(`BLOCKLIST`, `COMBINE_BLOCKLISTS`, `FINALIZE_FEATURE_SELECT`) therefore take
`path(...)` inputs built with `groupTuple`, never a glob string.

**Never bind a variable named `channel`.** It is a reserved Nextflow binding —
the lowercase alias for the `Channel` class — and silently resolves to
`nextflow.Channel` itself rather than failing loudly. Use a name like `chan`
instead. (The `channel.fromList(...)` *factory call* is fine; that is not a
variable binding.)

## Linting

```bash
nextflow lint . ../fisseq-common/nextflow
```

CI runs it (`root.yml`) over both pipelines' `workflows/`, `modules/` and `conf/` and
`packages/fisseq-common/nextflow`. Run it after any change to `workflows/*.nf`,
`modules/local/*.nf`, the shared modules, `conf/modules.config` or `nextflow.config`.

Note that DSL2 forbids bare statements at script scope: a top-level helper must
be a `def someFunction() { ... }`, not a `def x = { ... }` closure binding.
