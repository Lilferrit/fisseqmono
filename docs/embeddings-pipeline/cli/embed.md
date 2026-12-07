# Cell Embeddings (`EMBED_CELLS`)

`python -m fisseq_embeddings_pipeline.embed` (Nextflow process
`EMBED_CELLS`, the pipeline's only GPU-bound stage) streams every cell of
one well's cell dataset -- the WebDataset starcall-workflow writes per well,
`{well}_cell_crops_{pipeline}_{crop_size}/` -- through a pretrained Cell-DINO
checkpoint (Meta's `dinov2`) and writes one row per cell to `output`. Not gated by
`QC_FILTER` -- this GPU pass runs once per experiment regardless of how many
times QC thresholds get retuned afterward.

The workflow runs one `EMBED_CELLS` task per well, straight from
`PLAN_EXPERIMENTS`' plan (it doesn't wait on `BUILD_CELL_TABLE`), each writing
`embeddings_<n>.parquet` (`<n>` the well's position in the experiment's
`wells:` list), so a task killed partway (walltime, preemption) loses one well,
and `-resume` reruns only that one. `CONCAT_EMBEDDINGS` then stacks an
experiment's wells into its published `embeddings/<batch>/embeddings.parquet`
and joins each cell's `meta_*` columns on from `BUILD_CELL_METADATA`'s
`metadata.parquet`; it runs only once every well of the experiment has embedded,
so a failed well leaves the experiment with no embeddings rather than partial
ones. See [Concat Embeddings](concat_embeddings.md). The per-well tables aren't
published.

## Input: the cell dataset

The shards are every `*.tar` / `*.tar.gz` in the well's cell dataset directory
(`celldataset`), read in name order; a directory with none raises. Each sample
is one cell, keyed `{well}_{cell_index}`:

- `image.npy` -- `(channels, crop_size, crop_size)`, centred on the cell and
  zero-padded past the tile edge; `uint16`, or float when starcall ran with
  `use_corrected`. Channel order is the json's `channels`.
- `mask.npy` -- `uint8`, one plane per entry of the json's `mask_channels`
  (e.g. `["cell", "nucleus"]`), 1 on this cell's pixels. This stage masks with
  the `cell` plane; a sample whose `mask_channels` has no `cell` raises.
- `json` -- the cell's genotype row plus `well`, `table`, `table_row`,
  `cell_index`, `tile_index`, `crop_size`, `channels` and `mask_channels`. This
  stage requires `well`, `table`, `table_row`, `crop_size` and `mask_channels`.

`fisseq_embeddings_pipeline.cell_dataset` is the one place this format is
spelled out (see [API Reference: cell_dataset](../api/cell_dataset.md)).

Each sample's `crop_size` (and its image's size) must equal this stage's
`crop_size` (the pipeline's `cell_dino_crop_size`): the stage raises
otherwise, rather than recropping. A sample whose `table_row` is null (starcall
found no cell table row for it) has no key to join on: it is skipped, and the
number skipped is logged as a warning. The json's genotype fields are never
read: a cell's `meta_*` values come from the cell table alone, via
`CONCAT_EMBEDDINGS`' join.

Progress goes to stderr as a tqdm bar counting cells embedded and cells/s (no total: the
cell count isn't known until the shards are read). Under Nextflow, where stderr is the task's
`.command.err` rather than a terminal, it refreshes once a minute.

See [Architecture](../architecture.md#embed_cells-cell-dino-inference-internals)
for how the checkpoint's architecture is inferred from its own state dict
rather than assumed, and what real checkpoint shapes have been verified.

## Config fields

Extends the [common config fields](#common-config-fields) below.

| Field | Default | Description |
| ----- | ------- | ----------- |
| `celldataset` | **required** | One well's cell dataset: a directory of WebDataset shards, every `*.tar`/`*.tar.gz` of which is read, in name order. The pipeline stages it as `celldataset/`. |
| `batch_stem` | **required** | This experiment's identifier, written into every row as `meta_batch` (the samples don't carry it). |
| `output` | `"embeddings.parquet"` | Output filename under `output_dir`. The pipeline writes `embeddings_<n>.parquet`. |
| `checkpoint_path` | **required** | Path to the Cell-DINO checkpoint (`.pth`). |
| `arch` | `"vit_large"` | Backbone architecture: `vit_small` / `vit_base` / `vit_large` / `vit_giant2`. |
| `patch_size` | `16` | ViT patch size. |
| `crop_size` | `224` | The cell dataset's crop size: every sample's json `crop_size` and image size must equal it, or the stage raises. Also the model-construction fallback when the checkpoint's `pos_embed` can't be inspected. |
| `channels` | `[0, 1, 2, 3]` | Which of the crop's channel indices to feed into the model, in order. |
| `apply_mask` | `true` | Whether background pixels are zeroed with the sample's `cell` mask plane before embedding -- on every selected channel, or on none. |
| `channel_pool` | `"mean"` | How per-channel CLS embeddings are pooled (`"mean"` or `"max"`) -- only consulted for a bag-of-channels model. |
| `device` | `"cuda"` | torch device string. |
| `batch_size` | `256` | Cells per dataloader batch. |
| `num_workers` | `4` | `webdataset`/`DataLoader` worker processes. |

## Output file

`embeddings.parquet` (in the pipeline, `embeddings_<n>.parquet`) -- one row per
keyed cell, in shard order: the cell's key (`CELL_KEY_SCHEMA`: `meta_batch`, from
`batch_stem`; `meta_well`, the json's `well`; `meta_cell_index`, its `table_row`),
then `emb_0000`..`emb_{D-1}` (`D` = the loaded checkpoint's actual embed dim --
e.g. 1024 for ViT-L/16, 384 for ViT-S/8). No other `meta_*` columns:
`CONCAT_EMBEDDINGS` joins them on. A well with no keyed cells gives an empty
table with just the three key columns. Column-naming convention: zero-padded
`emb_%04d`, matched downstream by `EMBEDDING_SELECTOR = cs.matches(r"^emb_\d+$")`
(the shared stages' `feature_selector=embeddings`).

## Example

```bash
uv run python -m fisseq_embeddings_pipeline.embed \
    output_dir=./out \
    celldataset=/data/experiment1/output/well1_cell_crops_111925_224 \
    batch_stem=experiment1 \
    checkpoint_path=/path/to/checkpoint.pth \
    device=cpu \
    'channels=[0,1,2,3]' \
    apply_mask=true \
    random_seed=0
```

## Common config fields

Every CLI tool's config extends `AppConfig`, which supplies:

| Field | Default | Description |
| ----- | ------- | ----------- |
| `output_dir` | **required** | Directory for all output files; created if absent. |
| `output_root` | `null` | If set, output files are prefixed `{output_root}.{name}` instead of being placed directly under `output_dir`. |
| `log_level` | `"info"` | Logging verbosity (`debug`, `info`, `warning`, `error`, `critical`). |
| `random_seed` | `0` | Shared seed for every stochastic pipeline stage (unused by this stage -- inference is deterministic given a fixed checkpoint). |

See [API Reference: embed](../api/embed.md) for full function documentation.
