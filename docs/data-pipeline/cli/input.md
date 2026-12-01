# Input

`python -m fisseq_data_pipeline.input` (Nextflow process `INPUT`, runs once per
`experiments:` entry — see
[Configuration](../configuration.md#declaring-experiments))
reads a YAML config describing one or more raw cell-score files
(CSV or Parquet) and merges them into a single `input/`-ready cell-level
Parquet file. The Nextflow process writes that YAML from the experiment's entry. INPUT is the
only stage this package owns; every later stage is a
[shared stage](../../common/stages.md).

Variant-class/count-based restriction (previously done here via
`top_n_missense`) now happens downstream, in `QC_FILTER`'s `n_variants` /
`variant_downsample_classes` / `variant_downsample_mode` (see
[Shared stages: qcfilter](../../common/stages.md#qcfilter)), so it applies uniformly to every
batch.

## Config fields

Extends the common `output_dir` / `output_root` / `log_level` fields (see
[Common config fields](#common-config-fields) below).

| Field | Default | Description |
| ----- | ------- | ----------- |
| `config_path` | **required** | Path to a separate YAML file (see below) describing the input files and variant selection behavior. Parsed independently of the Hydra CLI config. |

### `config_path` YAML schema

```yaml
input_paths: [/path/to/file1.parquet, /path/to/file2.csv]
feature_pattern: null             # optional, regex; default null (CellProfiler measurements)
feature_allowlist_file: null      # optional, default null (no allowlist)
feature_blocklist_file: null      # optional, default null (no blocklist)
barcode_col: upBarcode            # optional, raw name of the barcode column
aa_changes_col: aaChanges         # optional, raw name of the aa-changes column
edit_distance_col: editDistance   # optional, raw name of the edit-distance column
wt_label: WT                      # optional, this experiment's wildtype aa-changes value
```

- `input_paths` — one or more raw cell-score files (CSV or Parquet), concatenated; a column missing from some files is null for their rows.
  **Required, and per-experiment only** — there is no pipeline-wide default for a
  per-experiment list of raw data files (see
  [Declaring experiments](../configuration.md#declaring-experiments)).
- `feature_pattern` — optional regular expression (Python `re.search`) picking
  the feature columns out of each file's header. INPUT reads only those and the
  three identity columns: every other column of starcall's cell table
  (`bbox_*`, `read_*`, `barcode_matches_*`, `ImageNumber`, `Location_*`,
  `Metadata_*`, ...) is never read, and no dtype is inferred. Features are read
  as Float64 (`nan`, `inf`, `-inf` and empty fields are fine; any other
  non-number is an error); a parquet source's are cast to Float64. `null`
  (the default) means `fisseq_common.starcall.CELLPROFILER_FEATURE_PATTERN`:
  CellProfiler measurements by category (`AreaShape`, `Intensity`, `Texture`,
  `Granularity`, `RadialDistribution`, `Correlation`, `Neighbors`) -- a
  per-object export's own (`AreaShape_Area`) and its related objects'
  (`Mean_Cytoplasm_Texture_...`), or a combined export's `<Object>_` ones
  (`Cells_AreaShape_Area`). CellProfiler's bookkeeping (`ImageNumber`,
  `ObjectNumber`, `Number_Object_Number`, `Location_*`, `Parent_*`,
  `Children_*` counts, `Metadata_*`, `FileName_*`) is not a feature.
- `feature_allowlist_file` / `feature_blocklist_file` — optional paths to plain
  text files, one fnmatch-style glob pattern per line (e.g.
  `Cells_AreaShape_*`), matched against the feature columns `feature_pattern`
  selected. If an allowlist
  is given, only feature columns matching at least one of its patterns are
  kept; if a blocklist is also given, matching columns are then dropped from
  what remains (allowlist is applied first). Identity columns (`upBarcode`,
  `editDistance`, `aaChanges`) and metadata columns are unaffected.
- `barcode_col` / `aa_changes_col` / `edit_distance_col` — optional, the raw
  names of the three identity columns, for experiments whose files renamed
  them; every file must have them. Whatever they are called, the output has
  `upBarcode` and `aaChanges` (String) and `editDistance` (Int64): the columns
  are renamed and cast. A CSV's edit distance is read as Float64 (pandas writes
  a column with gaps as `1.0`); a float edit distance (nulls allowed) is cast if every non-null value is a
  whole number, and is an error otherwise.
- `wt_label` — optional, default `WT`: the aa-changes value of this experiment's
  wildtype cells (e.g. `silent`). Values equal to it are relabelled `WT`, the
  one wildtype label every later stage and fisseqborn use.

NaN and ±inf in every float column (features and edit distance) are written as null,
including overflowing numbers like `1e999`.

Except for `input_paths`, every field above is also a
plain `params.yaml` pipeline-wide default (`params.feature_allowlist_file`,
`params.feature_blocklist_file`, `params.feature_pattern`, `params.barcode_col`, `params.aa_changes_col`,
`params.edit_distance_col`, `params.wt_label`) — set one on
the command line or in `params.yaml` to apply it to every experiment, and/or
override it for one experiment in its `experiments:` entry. See
[Declaring experiments](../configuration.md#declaring-experiments).

## Output files

Written to `output_dir`, prefixed `{output_root}.` when `output_root` is set:

- `output.parquet` — the selected/filtered cells. The Nextflow process publishes it as
  `<pipeline_dir>/input/<batch_stem>.parquet`.

## Example

```bash
uv run python -m fisseq_data_pipeline.input \
    output_dir=./out \
    config_path=configs/batch1.yaml
```

## Common config fields

Every config extends `AppConfig` (`output_dir`, `output_root`, `log_level`, `random_seed`); see
[Shared stages: Common config fields](../../common/stages.md#common-config-fields).

See [API Reference: input](../api/input.md) for full function documentation.
