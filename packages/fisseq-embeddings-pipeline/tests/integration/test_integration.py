"""Integration tests for the Nextflow pipeline. Modeled on
fisseq-data-pipeline's tests/integration/test_integration.py: a synthetic
fixture, a subprocess-driven `nextflow run` of the real pipeline end to
end, and output-file/column assertions against the result -- not a mock of
any individual stage.

Every test here is skipped automatically whenever `nextflow` isn't on PATH
(conftest.py). `-profile local` is what makes the suite work without a
built image: every task runs `python -m fisseq_embeddings_pipeline.<module>`
(or, for the stages shared with fisseq-data-pipeline,
`python -m fisseq_common.stages.<stage>`) directly against this repo's own
venv.

The fixture is what starcall-workflow leaves for each well: its cell table
(`{well}_grid.cellprofiler_{pipeline}.cells_full.csv`, written with pandas'
`to_csv()` as starcall writes it) and its cell dataset (a directory of
WebDataset shards, `cell_dataset.write_cell_dataset`, in the format starcall's
make_cell_webdataset rule writes).

EMBED_CELLS (the one GPU-bound, real-checkpoint-dependent stage) is
exercised via a from-scratch, randomly-initialized vit_small checkpoint
saved to a temp file, `device=cpu` -- the wrapper's real control flow
(weight loading, forward pass, shape handling), not Cell-DINO's actual
pretrained-checkpoint output quality.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
import webdataset as wds
import yaml

from fisseq_common.stages.config import EMBEDDINGS_JOIN_KEYS as JOIN_KEYS
from fisseq_common.stages.config import row_keys
from fisseq_embeddings_pipeline.cell_dataset import shard_urls, write_cell_dataset
from fisseq_embeddings_pipeline.utils.cell_table import (
    CELL_META_SCHEMA,
    CELL_METADATA_SCHEMA,
)
from fisseq_embeddings_pipeline.vendor.dinov2.models.vision_transformer import (
    vit_small,
)

_PROJECT_ROOT = Path(__file__).parents[2]

# A row of a cell table: the cell's keys plus QC's variant tag (pseudo-variant
# rows share their source cell's keys). What the splits name.
ROW_KEYS = row_keys(JOIN_KEYS)

# params.yaml's default feature_select_types: one aggregates/<method>.parquet
# each, and the bootstrap feature selection fans out over all of them.
_FEATURE_SELECT_TYPES = yaml.safe_load((_PROJECT_ROOT / "params.yaml").read_text())[
    "feature_select_types"
]
_PASSTHROUGH_TYPE = "KSnegLogP"

_SYNONYMOUS = ["A1A", "A2A"]

# Small enough to run fast on CPU; large enough for a 2x2 patch grid at
# patch_size=16.
_WINDOW = 32
_NUM_CHANNELS = 4

# 2 barcodes x 3 cells each of WT, two synonymous variants ("A1A", "A2A") and a
# missense one ("M1K"): 24 cells per well. Two
# synonymous variants, because the aggregates are z-scored against them (one
# leaves the standard deviation undefined). Every threshold below is lowered to
# match this fixture's small size (see _EXTRA_PARAMS).
_VARIANTS = {
    "WT": ("bc_wt_{i}", 2, 3),
    "A1A": ("bc_syn_{i}", 2, 3),
    "A2A": ("bc_syn2_{i}", 2, 3),
    "M1K": ("bc_mis_{i}", 2, 3),
}

# Every threshold lowered to match this fixture's small size. Passed as
# `--key value` pairs, which win over -params-file.
_EXTRA_PARAMS = {
    "barcode_count_threshold": 2,
    "variant_barcode_count_threshold": 2,
    "edit_distance_threshold": 5,
    "feature_select_bootstrap_reps": 3,
    "ovwt_n_folds": 2,
    "ovwt_min_cells": 2,
    "ovwt_downsample_wt": "false",
    "cell_dino_arch": "vit_small",
    "cell_dino_patch_size": 16,
    "cell_dino_crop_size": _WINDOW,
    "cell_dino_device": "cpu",
    "cell_dino_batch_size": 4,
    "cell_dino_num_workers": 0,
}


def _nf_params(params: dict) -> list[str]:
    return [
        token for key, value in params.items() for token in (f"--{key}", str(value))
    ]


def _write_failing_process_config(path: Path, process_name: str) -> Path:
    """A `-c` config that makes exactly one process fail before its script
    runs, without corrupting any input."""
    path.write_text(
        f"process {{ withName: '{process_name}' {{ beforeScript = 'exit 1' }} }}\n"
    )
    return path


_CELLPROFILER_PIPELINE = "test_pipeline"
# Samples per shard: a well's 24 cells come in three shards.
_SHARD_MAXCOUNT = 10
_N_CELLS = sum(n_b * n_c for _, n_b, n_c in _VARIANTS.values())


def _disk(radius: float) -> np.ndarray:
    yy, xx = np.mgrid[:_WINDOW, :_WINDOW] - (_WINDOW - 1) / 2
    return (xx**2 + yy**2 <= radius**2).astype(np.uint8)


def _write_well(output_dir: Path, well: str, seed: int) -> dict:
    """What starcall-workflow leaves for one well: its cell table CSV and its
    cell dataset, cell i of which is the table's row i. Returns the well's
    ``wells:`` entry."""
    labels = [
        (label, pattern.format(i=b))
        for label, (pattern, n_barcodes, n_cells) in _VARIANTS.items()
        for b in range(n_barcodes)
        for _ in range(n_cells)
    ]
    n = len(labels)
    table = (
        output_dir / f"{well}_grid.cellprofiler_{_CELLPROFILER_PIPELINE}.cells_full.csv"
    )
    pd.DataFrame(
        {
            "bbox_x1": np.arange(n, dtype=float),
            "read_0": ["ACGT"] * n,
            "upBarcode": [barcode for _, barcode in labels],
            "aaChanges": [label for label, _ in labels],
            "editDistance": [0] * n,
            "ObjectNumber": np.arange(1, n + 1),
            "Cells_AreaShape_Area": [float(100 + i) for i in range(n)],
        },
        # starcall's own index, which isn't the row: the row is the cell's key.
        index=pd.RangeIndex(1, n + 1),
    ).to_csv(table)

    rng = np.random.default_rng(seed)
    mask = np.stack([_disk(_WINDOW / 3), _disk(_WINDOW / 6)])
    dataset = output_dir / f"{well}_cell_crops_{_CELLPROFILER_PIPELINE}_{_WINDOW}"
    write_cell_dataset(
        dataset,
        [
            {
                "image": rng.integers(
                    0, 255, size=(_NUM_CHANNELS, _WINDOW, _WINDOW), dtype=np.uint16
                ),
                "mask": mask,
                "meta": {
                    "well": well,
                    "table": table.name,
                    "table_row": i,
                    "cell_index": i + 1,
                    "tile_index": 0,
                    "object_number": i + 1,
                    "crop_size": _WINDOW,
                    "channels": [f"ch{c}" for c in range(_NUM_CHANNELS)],
                    "mask_channels": ["cell", "nucleus"],
                    "upBarcode": barcode,
                    "aaChanges": label,
                    "editDistance": 0,
                },
            }
            for i, (label, barcode) in enumerate(labels)
        ],
        maxcount=_SHARD_MAXCOUNT,
    )
    return {"celltable": str(table), "celldataset": str(dataset)}


def _write_synthetic_experiment(
    exp_dir: Path,
    wells: tuple[str, ...] = ("well1",),
    seed: int = 0,
) -> Path:
    """Write starcall-workflow's output for one experiment -- each well's cell
    table and cell dataset -- under exp_dir/starcall_output, and a params.yaml
    (repo defaults plus one `experiments:` entry, batch1, with `cp_features:
    true` opting it into the CellProfiler-feature track too) under exp_dir.
    Returns exp_dir.

    Each well holds the same cells (a cell's identity includes its well, so
    they stay distinct), with images drawn from ``seed``. The default, one
    well and seed 0, is what the reference outputs were captured from."""
    output_dir = exp_dir / "starcall_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = [
        _write_well(output_dir, well, seed=seed * 1000 + i)
        for i, well in enumerate(wells)
    ]

    params = yaml.safe_load((_PROJECT_ROOT / "params.yaml").read_text())
    # Exercise the passthrough path for real: KSnegLogP must reach
    # output.parquet (through passthrough_aggregates/) and must never be
    # bootstrapped or blocklisted. (feature_select_bootstrap_reps is lowered
    # in _EXTRA_PARAMS.)
    params["feature_select_passthrough_types"] = [_PASSTHROUGH_TYPE]
    params["experiments"] = [
        {"batch_stem": "batch1", "cp_features": True, "wells": entries}
    ]
    with open(exp_dir / "params.yaml", "w") as f:
        yaml.safe_dump(params, f)

    return exp_dir


def _write_tiny_checkpoint(path: Path) -> None:
    """A from-scratch, randomly-initialized vit_small checkpoint -- see the
    module docstring's EMBED_CELLS note, matching
    tests/unit/test_embed.py's `test_main_runs_end_to_end_via_cli`."""
    reference = vit_small(
        patch_size=16, in_chans=1, channel_adaptive=True, img_size=_WINDOW
    )
    torch.save({"teacher": reference.state_dict()}, path)


def _run_nextflow(
    exp_dir: Path,
    checkpoint_path: Path | None,
    extra_args: tuple[str, ...] = (),
    extra_params: dict | None = None,
    params_file: Path | None = None,
    profile: str | None = "local",
    timeout: int = 900,
) -> subprocess.CompletedProcess:
    """Shared `nextflow run` invocation, factored out of `pipeline_outputs`
    so `reproducibility_outputs` (below) can drive two independent, fully
    from-scratch runs against two separate `pipeline_dir`s with identical
    params (including `random_seed`) -- never `-resume`, so the second run
    genuinely recomputes.

    extra_args are appended verbatim (e.g. an extra `-c <config>`);
    extra_params are `--key value` overrides on top of _EXTRA_PARAMS.
    """
    params_file = params_file or exp_dir / "params.yaml"
    params = {"pipeline_dir": exp_dir, **_EXTRA_PARAMS, **(extra_params or {})}
    if checkpoint_path is not None:
        params["cell_dino_checkpoint"] = checkpoint_path
    return subprocess.run(
        [
            "nextflow",
            "run",
            str(_PROJECT_ROOT),
            "-ansi-log",
            "false",
            *(("-profile", profile) if profile else ()),
            "-params-file",
            str(params_file),
            *_nf_params(params),
            *extra_args,
        ],
        cwd=exp_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.fixture(scope="session")
def pipeline_outputs(tmp_path_factory):

    exp_dir = tmp_path_factory.mktemp("nf_experiment")
    _write_synthetic_experiment(exp_dir)

    checkpoint_path = tmp_path_factory.mktemp("weights") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)

    result = _run_nextflow(exp_dir, checkpoint_path)
    return exp_dir, result


def test_pipeline_exits_cleanly(pipeline_outputs):
    exp_dir, result = pipeline_outputs
    assert result.returncode == 0, result.stdout + result.stderr
    # errorStrategy 'ignore' exits 0 even when a task failed -- so check
    # the log for ignored failures too.
    assert "Error is ignored" not in result.stdout, result.stdout


def test_cell_table_produced(pipeline_outputs):
    """BUILD_CELL_TABLE's own output -- the cell table in the data
    pipeline's shape (meta_* columns, then CellProfiler's own), each cell
    keyed by its row in the well's CSV."""
    exp_dir, _ = pipeline_outputs
    cell_table_dir = exp_dir / "cell_table" / "batch1"
    assert [p.name for p in cell_table_dir.iterdir()] == ["cell_table.parquet"]
    cell_table = pl.read_parquet(cell_table_dir / "cell_table.parquet")
    assert cell_table.height == _N_CELLS
    assert cell_table.columns == [*CELL_META_SCHEMA, "Cells_AreaShape_Area"]
    assert cell_table["meta_cell_index"].to_list() == list(range(_N_CELLS))
    assert cell_table["meta_well"].unique().to_list() == ["well1"]
    assert cell_table["Cells_AreaShape_Area"].to_list() == [
        float(100 + i) for i in range(_N_CELLS)
    ]


def test_cell_metadata_produced(pipeline_outputs):
    """BUILD_CELL_METADATA's metadata.parquet -- QC_FILTER's input, and
    what CONCAT_EMBEDDINGS joins each cell's meta_* columns on from (see
    cell_metadata.py's module docstring)."""
    exp_dir, _ = pipeline_outputs
    metadata = pl.read_parquet(
        exp_dir / "cell_metadata" / "batch1" / "metadata.parquet"
    )
    assert metadata.height == _N_CELLS
    assert metadata.columns == list(CELL_METADATA_SCHEMA)


def test_qc_filter_runs_off_cell_metadata(pipeline_outputs):
    """QC sees every cell in the cell table, whether or not the cell dataset
    has its crop."""
    exp_dir, _ = pipeline_outputs
    metadata = pl.read_parquet(
        exp_dir / "cell_metadata" / "batch1" / "metadata.parquet"
    )
    filtered = pl.read_parquet(
        exp_dir / "qc_filter" / "batch1" / "filtered_cells.parquet"
    )
    assert set(JOIN_KEYS).issubset(filtered.columns)
    assert 0 < filtered.height <= metadata.height


def test_cp_track_survives_embedding_failure(tmp_path_factory):
    """The regression test for decoupling the two tracks: with
    EMBED_CELLS failing outright, the whole cellDINO branch
    (EMBED_CELLS -> NORMALIZE -> ...) produces nothing, but
    QC_FILTER and the entire CellProfiler branch still run to completion.

    EMBED_CELLS is failed via an extra `-c` config (a `beforeScript`
    that exits 1) rather than by corrupting its inputs, so the failure is
    unambiguous and isolated to that one process. errorStrategy 'ignore'
    is what then lets the rest of the DAG finish."""
    exp_dir = tmp_path_factory.mktemp("nf_experiment_embed_fail")
    _write_synthetic_experiment(exp_dir)
    checkpoint_path = tmp_path_factory.mktemp("weights_fail") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)
    fail_config = _write_failing_process_config(exp_dir / "fail.config", "EMBED_CELLS")

    result = _run_nextflow(
        exp_dir, checkpoint_path, extra_args=("-c", str(fail_config))
    )
    # errorStrategy 'ignore' exits 0 with the failed branch simply missing.
    assert result.returncode == 0, result.stdout + result.stderr

    # The cellDINO branch is gone...
    assert not (exp_dir / "embeddings" / "batch1" / "embeddings.parquet").exists()
    assert not (exp_dir / "normalization" / "batch1").exists()
    assert not (exp_dir / "ovwt_batchwise" / "batch1").exists()
    assert not (exp_dir / "feature_select_batchwise" / "batch1").exists()

    # ...while QC and the whole CellProfiler branch are unaffected.
    assert (exp_dir / "qc_filter" / "batch1" / "filtered_cells.parquet").exists()
    assert (exp_dir / "cp_features" / "batch1" / "cp_features.parquet").exists()
    assert (
        exp_dir / "normalization_cp_features" / "batch1" / "filtered_keys.parquet"
    ).exists()
    assert (
        exp_dir
        / "feature_select_batchwise_cp_features"
        / "batch1"
        / "aggregates"
        / "median.parquet"
    ).exists()
    assert (
        exp_dir / "ovwt_batchwise_cp_features" / "batch1" / "results.parquet"
    ).exists()


def test_each_embedding_carries_its_own_cells_metadata(pipeline_outputs):
    """CONCAT_EMBEDDINGS joins each embedding to its cell's row by the
    sample's table_row: every cell's meta_barcode is its own sample's
    upBarcode, cell for cell."""
    exp_dir, _ = pipeline_outputs
    embeddings = pl.read_parquet(
        exp_dir / "embeddings" / "batch1" / "embeddings.parquet"
    )
    dataset = next((exp_dir / "starcall_output").glob("well1_cell_crops_*"))
    samples = list(wds.WebDataset(shard_urls(dataset), shardshuffle=False).decode())
    barcodes = {s["json"]["table_row"]: s["json"]["upBarcode"] for s in samples}
    assert len(barcodes) == embeddings.height
    assert embeddings["meta_barcode"].to_list() == [
        barcodes[i] for i in embeddings["meta_cell_index"]
    ]


def test_embeddings_produced_with_joined_metadata(pipeline_outputs):
    """Every cell in the cell dataset is embedded, with the same six meta_*
    columns QC saw."""
    exp_dir, _ = pipeline_outputs
    metadata = pl.read_parquet(
        exp_dir / "cell_metadata" / "batch1" / "metadata.parquet"
    )
    assert metadata.height == _N_CELLS
    embeddings = pl.read_parquet(
        exp_dir / "embeddings" / "batch1" / "embeddings.parquet"
    )
    assert embeddings.height == metadata.height
    assert any(c.startswith("emb_") for c in embeddings.columns)
    meta_cols = list(CELL_METADATA_SCHEMA)
    assert embeddings.columns[: len(meta_cols)] == meta_cols
    assert embeddings.select(meta_cols).sort(JOIN_KEYS).equals(metadata.sort(JOIN_KEYS))
    assert not (exp_dir / "dataset").exists()


@pytest.fixture(scope="module")
def two_experiment_outputs(tmp_path_factory):
    """Two experiments, the first with two wells: EMBED_CELLS' per-well fan-out
    and CONCAT_EMBEDDINGS, and ComBat across experiments (which needs two).
    batch2's images are seeded differently, so the experiments differ."""
    exp_dir = tmp_path_factory.mktemp("nf_two_experiments")
    _write_synthetic_experiment(exp_dir, wells=("well1", "well2"))
    other = exp_dir / "experiment2"
    other.mkdir()
    _write_synthetic_experiment(other, seed=1)
    params_path = exp_dir / "params.yaml"
    params = yaml.safe_load(params_path.read_text())
    (entry,) = yaml.safe_load((other / "params.yaml").read_text())["experiments"]
    params["experiments"].append({**entry, "batch_stem": "batch2"})
    params_path.write_text(yaml.safe_dump(params))

    checkpoint_path = tmp_path_factory.mktemp("weights_two") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)
    result = _run_nextflow(exp_dir, checkpoint_path)
    assert result.returncode == 0, result.stdout + result.stderr
    return exp_dir, result


def _submitted(exp_dir: Path, process: str) -> list[str]:
    """The tags of every ``process`` task submitted, from the run's
    ``.nextflow.log`` (``Submitted process > <workflow>:NAME (tag)``)."""
    lines = (exp_dir / ".nextflow.log").read_text().splitlines()
    return sorted(
        line.rsplit("(", 1)[1].rstrip(")")
        for line in lines
        if "Submitted process >" in line and f":{process} (" in line
    )


def test_embed_cells_runs_once_per_well(two_experiment_outputs):
    """One EMBED_CELLS task per well, and one CONCAT_EMBEDDINGS per experiment."""
    exp_dir, _ = two_experiment_outputs
    assert _submitted(exp_dir, "EMBED_CELLS") == [
        "batch1 well 1",
        "batch1 well 2",
        "batch2 well 1",
    ]
    assert _submitted(exp_dir, "CONCAT_EMBEDDINGS") == ["batch1", "batch2"]


def test_concat_embeddings_stacks_every_well(two_experiment_outputs):
    """batch1's embeddings.parquet holds both wells' cells, and only the
    stacked table is published -- never the per-well parts."""
    exp_dir, _ = two_experiment_outputs
    n_cells = _N_CELLS
    published = exp_dir / "embeddings" / "batch1"
    assert [p.name for p in published.glob("*.parquet")] == ["embeddings.parquet"]
    embeddings = pl.read_parquet(published / "embeddings.parquet")
    assert embeddings.height == 2 * n_cells
    assert embeddings["meta_well"].value_counts().sort("meta_well").to_dicts() == [
        {"meta_well": "well1", "count": n_cells},
        {"meta_well": "well2", "count": n_cells},
    ]
    metadata = pl.read_parquet(
        exp_dir / "cell_metadata" / "batch1" / "metadata.parquet"
    )
    meta_cols = list(CELL_METADATA_SCHEMA)
    assert embeddings.select(meta_cols).sort(JOIN_KEYS).equals(metadata.sort(JOIN_KEYS))


@pytest.mark.parametrize("track_dir", ["combat", "combat_cp_features"])
def test_combat_runs_across_experiments(two_experiment_outputs, track_dir):
    """run_combat (on by default): each track's aggregates and OvWT scores,
    ComBat-corrected across the two experiments into one table each."""
    exp_dir, _ = two_experiment_outputs
    for name in ("features.parquet", "ovwt_scores.parquet"):
        table = pl.read_parquet(exp_dir / track_dir / name)
        assert table.height > 0, name
        assert sorted(table["meta_experiment"].unique()) == ["batch1", "batch2"]


def _feature_select_dir(exp_dir: Path) -> Path:
    return exp_dir / "feature_select_batchwise" / "batch1"


def _read_aggregates(exp_dir: Path) -> dict[str, pl.DataFrame]:
    """Every aggregates/<method>.parquet, by method."""
    base = _feature_select_dir(exp_dir) / "aggregates"
    return {m: pl.read_parquet(base / f"{m}.parquet") for m in _FEATURE_SELECT_TYPES}


def test_normalization_has_no_embedding_columns(pipeline_outputs):
    """filtered_keys.parquet must never carry emb_* columns, only QC's keys
    and meta_* columns plus the control flag."""
    exp_dir, _ = pipeline_outputs
    df = pl.read_parquet(exp_dir / "normalization" / "batch1" / "filtered_keys.parquet")
    assert not any(c.startswith("emb_") for c in df.columns)
    assert set(ROW_KEYS) <= set(df.columns)


def test_wildtype_cells_are_the_controls(pipeline_outputs):
    """NORMALIZE fits the normalizer on the wildtype cells (the shared filter
    stage's default), not on the synonymous variants."""
    exp_dir, _ = pipeline_outputs
    df = pl.read_parquet(exp_dir / "normalization" / "batch1" / "filtered_keys.parquet")
    assert df["meta_is_control"].to_list() == (df["meta_aa_changes"] == "WT").to_list()
    assert df["meta_is_control"].any()


def test_aggregates_are_one_file_per_method(pipeline_outputs):
    """Every feature_select_types method has its own aggregates file, columns
    suffixed `_<method>`. The wildtype cells are the reference, never a row;
    the synonymous variants are ordinary rows."""
    exp_dir, _ = pipeline_outputs
    n_dims = sum(
        c.startswith("emb_")
        for c in pl.read_parquet(
            exp_dir / "embeddings" / "batch1" / "embeddings.parquet"
        ).columns
    )
    for method, agg in _read_aggregates(exp_dir).items():
        assert agg.columns == ["meta_aa_changes"] + [
            f"emb_{d:04d}_{method}" for d in range(n_dims)
        ], method
        assert agg["meta_aa_changes"].to_list() == ["A1A", "A2A", "M1K"], method


def test_aggregates_are_zscored_to_the_synonymous_variants(pipeline_outputs):
    """AGGREGATE_FEATURE_TYPE_BATCHWISE z-scores every column against the
    experiment's synonymous variants (ddof=1): with two of them, they come
    out at mean 0 and standard deviation 1 in every non-constant column."""
    exp_dir, _ = pipeline_outputs
    agg = _read_aggregates(exp_dir)["median"]
    synonymous = agg.filter(pl.col("meta_aa_changes").is_in(_SYNONYMOUS)).drop(
        "meta_aa_changes"
    )
    np.testing.assert_allclose(synonymous.mean().row(0), 0.0, atol=1e-9)
    np.testing.assert_allclose(synonymous.std().row(0), 1.0)


def test_ovwt_scores_every_variant_against_wildtype(pipeline_outputs):
    exp_dir, _ = pipeline_outputs
    results = pl.read_parquet(exp_dir / "ovwt_batchwise" / "batch1" / "results.parquet")
    assert {"auroc_folds", "auroc_median_fold"}.issubset(results.columns)
    assert sorted(results["meta_aa_changes"].to_list()) == ["A1A", "A2A", "M1K"]
    assert (exp_dir / "ovwt_batchwise" / "batch1" / "models.pkl").exists()
    assert not (exp_dir / "ovwt_batchwise" / "batch1" / "cell_scores.parquet").exists()


# ---------------------------------------------------------------------------
# Feature selection + passthrough aggregates (cellDINO track)
# ---------------------------------------------------------------------------


def test_feature_selection_outputs_exist(pipeline_outputs):
    """Every stage of GENERATE_SPLIT -> ... -> FINALIZE_FEATURE_SELECT
    produced its file, at the fan-out the workflow declares
    (feature_select_bootstrap_reps replicates x 2 halves x every
    feature_select_types method)."""
    exp_dir, _ = pipeline_outputs
    base = _feature_select_dir(exp_dir)
    reps = range(1, _EXTRA_PARAMS["feature_select_bootstrap_reps"] + 1)

    for rep in reps:
        assert (base / "splits" / f"bootstrap_{rep}" / "half1.parquet").exists()
        assert (base / "splits" / f"bootstrap_{rep}" / "half2.parquet").exists()
        for method in _FEATURE_SELECT_TYPES:
            for half in (1, 2):
                assert (
                    base
                    / "half_aggregates"
                    / f"bootstrap_{rep}"
                    / method
                    / f"half{half}_agg.parquet"
                ).exists()
            assert (
                base / "correlations" / method / f"bootstrap_{rep}.parquet"
            ).exists()

    for method in _FEATURE_SELECT_TYPES:
        assert (base / "aggregates" / f"{method}.parquet").exists()
        assert (base / "blocklists" / f"{method}.parquet").exists()
    assert (base / "blocklist.parquet").exists()
    assert (base / "output.parquet").exists()
    assert (base / "passthrough_aggregates" / f"{_PASSTHROUGH_TYPE}.parquet").exists()


def test_no_global_dir(pipeline_outputs):
    """Every output is per experiment: fisseqborn aggregates across experiments."""
    exp_dir, _ = pipeline_outputs
    assert not (exp_dir / "global").exists()


def test_halves_partition_the_qc_passed_rows(pipeline_outputs):
    """A split names rows by the cell keys plus QC's variant tag, and the two
    halves of a replicate partition NORMALIZE's keys."""
    exp_dir, _ = pipeline_outputs
    base = _feature_select_dir(exp_dir)
    keys = pl.read_parquet(
        exp_dir / "normalization" / "batch1" / "filtered_keys.parquet"
    ).select(ROW_KEYS)

    half1 = pl.read_parquet(base / "splits" / "bootstrap_1" / "half1.parquet")
    half2 = pl.read_parquet(base / "splits" / "bootstrap_1" / "half2.parquet")

    assert half1.columns == ROW_KEYS
    assert half1.height + half2.height == keys.height
    assert half1.join(half2, on=ROW_KEYS, how="inner", nulls_equal=True).height == 0
    both = pl.concat([half1, half2])
    assert both.join(keys, on=ROW_KEYS, how="anti", nulls_equal=True).height == 0


def test_blocklist_covers_every_aggregate_column(pipeline_outputs):
    """The blocklist keys features by column name, so its coverage of the
    aggregates' feature columns is what makes fisseqborn's drop meaningful. A
    mismatch here (a different suffix, say) would silently filter nothing at
    all."""
    exp_dir, _ = pipeline_outputs
    blocklist = pl.read_parquet(_feature_select_dir(exp_dir) / "blocklist.parquet")

    feature_cols = {
        c
        for agg in _read_aggregates(exp_dir).values()
        for c in agg.columns
        if not c.startswith("meta_")
    }
    assert feature_cols == set(blocklist["feature"].to_list())
    assert blocklist["feature"].to_list() == sorted(blocklist["feature"].to_list())
    assert blocklist.columns == ["feature", "median_r"]


def test_output_is_every_aggregate_column(pipeline_outputs):
    """output.parquet (FINALIZE_FEATURE_SELECT): one row per aggregated
    variant, every aggregate column (the pipeline applies no blocklist) plus the
    passthrough ones, the synonymous variants flagged meta_is_control, and the
    impact score and per-variant metadata."""
    exp_dir, _ = pipeline_outputs
    base = _feature_select_dir(exp_dir)
    blocklist = pl.read_parquet(base / "blocklist.parquet")
    output = pl.read_parquet(base / "output.parquet")

    assert output["meta_aa_changes"].to_list() == ["A1A", "A2A", "M1K"]
    assert output["meta_is_control"].to_list() == [True, True, False]
    assert {"meta_impact_score", "meta_num_cells", "meta_barcode_num_unique"} <= set(
        output.columns
    )
    # 2 barcodes x 3 cells per variant, every cell passing QC.
    assert output["meta_num_cells"].to_list() == [6, 6, 6]

    selected = {
        c
        for c in output.columns
        if not c.startswith("meta_") and not c.endswith(f"_{_PASSTHROUGH_TYPE}")
    }
    assert selected == set(blocklist["feature"].to_list())


def test_passthrough_columns_reach_only_the_output(pipeline_outputs):
    """feature_select_passthrough_types is ["KSnegLogP"] in this fixture.
    Those columns reach output.parquet, raw, from their own directory -- and
    never the z-scored aggregates/ the blocklist is built from."""
    exp_dir, _ = pipeline_outputs
    base = _feature_select_dir(exp_dir)

    passthrough = pl.read_parquet(
        base / "passthrough_aggregates" / f"{_PASSTHROUGH_TYPE}.parquet"
    )
    output = pl.read_parquet(base / "output.parquet")
    pt_cols = [c for c in passthrough.columns if c != "meta_aa_changes"]
    assert pt_cols and all(c.endswith(f"_{_PASSTHROUGH_TYPE}") for c in pt_cols)
    assert output.select("meta_aa_changes", *pt_cols).equals(
        passthrough.sort("meta_aa_changes")
    )
    # Raw -log10 p-values, not z-scores.
    assert (passthrough.select(pt_cols).to_numpy() >= 0).all()
    assert not (base / "aggregates" / f"{_PASSTHROUGH_TYPE}.parquet").exists()


def test_passthrough_methods_are_not_blocklisted(pipeline_outputs):
    """A passthrough method never goes through the bootstrap halves, so it
    has no reproducibility verdict at all -- that is the entire point of
    the second list."""
    exp_dir, _ = pipeline_outputs
    base = _feature_select_dir(exp_dir)

    blocklist = pl.read_parquet(base / "blocklist.parquet")
    assert not any(
        f.endswith(f"_{_PASSTHROUGH_TYPE}") for f in blocklist["feature"].to_list()
    )
    assert not (base / "blocklists" / f"{_PASSTHROUGH_TYPE}.parquet").exists()
    assert not (base / "correlations" / _PASSTHROUGH_TYPE).exists()
    assert not (base / "half_aggregates" / "bootstrap_1" / _PASSTHROUGH_TYPE).exists()


def test_run_ovwt_and_run_feature_selection_gate_their_stages(tmp_path_factory):
    """--run_ovwt false skips OVWT_BATCHWISE on both tracks and
    --run_feature_selection false the cellDINO track's bootstrap feature selection,
    while its stage-1 aggregates (run_aggregate, on) still publish; normalization and
    the CellProfiler track's aggregates still run. Passed as CLI strings, which the
    workflow must not take as Groovy-truthy."""
    exp_dir = tmp_path_factory.mktemp("nf_experiment_gates")
    _write_synthetic_experiment(exp_dir)
    checkpoint_path = tmp_path_factory.mktemp("weights_gates") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)

    result = _run_nextflow(
        exp_dir,
        checkpoint_path,
        extra_params={"run_ovwt": "false", "run_feature_selection": "false"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Error is ignored" not in result.stdout, result.stdout

    assert (exp_dir / "normalization" / "batch1" / "filtered_keys.parquet").exists()
    assert (
        exp_dir / "feature_select_batchwise_cp_features" / "batch1" / "aggregates"
    ).is_dir()
    for skipped in ("ovwt_batchwise", "ovwt_batchwise_cp_features"):
        assert not (exp_dir / skipped).exists(), skipped

    base = exp_dir / "feature_select_batchwise" / "batch1"
    assert any((base / "aggregates").glob("*.parquet"))
    assert (base / "passthrough_aggregates" / f"{_PASSTHROUGH_TYPE}.parquet").exists()
    for skipped in (
        "splits",
        "half_aggregates",
        "correlations",
        "blocklists",
        "blocklist.parquet",
        "output.parquet",
    ):
        assert not (base / skipped).exists(), skipped


def _one_experiment_params(tmp_path: Path) -> Path:
    """The repo's params.yaml with one (never-run) experiment in it."""
    params = yaml.safe_load((_PROJECT_ROOT / "params.yaml").read_text())
    params["experiments"] = [
        {
            "batch_stem": "e1",
            "wells": [
                {
                    "celltable": str(tmp_path / "well1.csv"),
                    "celldataset": str(tmp_path / "well1_cell_crops"),
                }
            ],
        }
    ]
    path = tmp_path / "one_experiment_params.yaml"
    path.write_text(yaml.safe_dump(params))
    return path


def _run_validation_only(tmp_path, experiments_file=None, **nf_params):
    """A run against the repo's own params.yaml (or experiments_file) that
    PLAN_EXPERIMENTS -- the workflow's first task -- is expected to reject
    before anything else is scheduled."""
    params_file = experiments_file or _PROJECT_ROOT / "params.yaml"
    return subprocess.run(
        [
            "nextflow",
            "run",
            str(_PROJECT_ROOT),
            "-ansi-log",
            "false",
            "-profile",
            "local",
            "-params-file",
            str(params_file),
            *_nf_params(nf_params),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_fails_fast_when_pipeline_dir_missing(tmp_path):
    """A required-with-no-default key left unset must fail with this
    pipeline's own specific message, not a generic error from deep inside a
    task -- and it must fail before any other task is scheduled."""
    result = _run_validation_only(tmp_path)
    assert result.returncode != 0
    assert "pipeline_dir is required" in result.stderr + result.stdout


def test_fails_fast_when_cell_dino_checkpoint_missing(tmp_path):
    """Same as above, for the other required-with-no-default key."""
    result = _run_validation_only(tmp_path, pipeline_dir=tmp_path)
    assert result.returncode != 0
    assert "cell_dino_checkpoint is required" in result.stderr + result.stdout


def test_fails_fast_when_experiments_is_empty(tmp_path):
    """params.yaml ships `experiments: []`, so this is the third required
    key and the one a real run is most likely to forget."""
    result = _run_validation_only(
        tmp_path, pipeline_dir=tmp_path, cell_dino_checkpoint=tmp_path / "ckpt.pth"
    )
    assert result.returncode != 0
    assert "experiments must be a non-empty list" in result.stderr + result.stdout


def test_fails_fast_when_a_wells_file_is_missing(tmp_path):
    """A wells: path that isn't there stops the run when the workflow stages
    it, naming the path, rather than surfacing as an ignored task failure."""
    result = _run_validation_only(
        tmp_path,
        experiments_file=_one_experiment_params(tmp_path),
        pipeline_dir=tmp_path,
        cell_dino_checkpoint=tmp_path / "ckpt.pth",
    )
    assert result.returncode != 0
    assert "well1.csv" in result.stderr + result.stdout


# ---------------------------------------------------------------------------
# CellProfiler-feature track (BUILD_CP_FEATURES onward)
# ---------------------------------------------------------------------------


def test_cp_features_produced(pipeline_outputs):
    exp_dir, _ = pipeline_outputs
    cp_features = pl.read_parquet(
        exp_dir / "cp_features" / "batch1" / "cp_features.parquet"
    )
    metadata = pl.read_parquet(
        exp_dir / "cell_metadata" / "batch1" / "metadata.parquet"
    )
    assert cp_features.height == metadata.height
    assert "Cells_AreaShape_Area" in cp_features.columns


def test_cp_normalization_has_no_feature_columns(pipeline_outputs):
    """filtered_keys.parquet must never carry CellProfiler feature columns,
    only QC's keys and meta_* columns plus the control flag -- same no-copy
    design as the cellDINO track's NORMALIZE."""
    exp_dir, _ = pipeline_outputs
    df = pl.read_parquet(
        exp_dir / "normalization_cp_features" / "batch1" / "filtered_keys.parquet"
    )
    assert "Cells_AreaShape_Area" not in df.columns
    assert df["meta_is_control"].to_list() == (df["meta_aa_changes"] == "WT").to_list()


def test_aggregate_and_ovwt_cp_features_outputs_exist(pipeline_outputs):
    exp_dir, _ = pipeline_outputs
    base = exp_dir / "feature_select_batchwise_cp_features" / "batch1"
    # feature_select_types_cp_features defaults to ["median"]: suffixed like
    # every other aggregate, z-scored to the synonymous variants.
    agg = pl.read_parquet(base / "aggregates" / "median.parquet")
    assert agg["meta_aa_changes"].to_list() == ["A1A", "A2A", "M1K"]
    assert "Cells_AreaShape_Area_median" in agg.columns
    synonymous = agg.filter(pl.col("meta_aa_changes").is_in(_SYNONYMOUS))
    assert synonymous["Cells_AreaShape_Area_median"].mean() == pytest.approx(
        0.0, abs=1e-9
    )
    # No bootstrap feature selection on this track: aggregates only.
    assert [p.name for p in base.iterdir()] == ["aggregates"]

    results = pl.read_parquet(
        exp_dir / "ovwt_batchwise_cp_features" / "batch1" / "results.parquet"
    )
    assert {"auroc_folds", "auroc_median_fold"}.issubset(results.columns)


@pytest.fixture(scope="session")
def reproducibility_outputs(tmp_path_factory):
    """Two independent, fully from-scratch `nextflow run` invocations
    against the same synthetic experiment fixture and the same
    `random_seed` (params.yaml's default, 0, unoverridden by
    `_EXTRA_PARAMS`) -- the test this backs is what actually proves the
    reproducibility claim end to end, not just that a `random_seed` field
    exists and is threaded through (that half is
    already covered per-stage at the unit level, in fisseq-common's stage
    tests). Each run writes into
    its own from-scratch `pipeline_dir` (a fresh `tmp_path_factory.mktemp`,
    each with its own freshly-written phenotyping/configs input) so the
    second run cannot `-resume`-cache-hit the first's outputs -- comparing
    two runs that both had to fully recompute is the only way this test
    would fail if determinism actually broke."""

    checkpoint_path = tmp_path_factory.mktemp("weights_repro") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)

    runs = []
    for i in range(2):
        exp_dir = tmp_path_factory.mktemp(f"nf_repro_{i}")
        _write_synthetic_experiment(exp_dir)
        result = _run_nextflow(exp_dir, checkpoint_path)
        assert result.returncode == 0, result.stderr
        base = _feature_select_dir(exp_dir)
        runs.append(
            {
                "ovwt": pl.read_parquet(
                    exp_dir / "ovwt_batchwise" / "batch1" / "results.parquet"
                ),
                "blocklist": pl.read_parquet(base / "blocklist.parquet"),
                **{
                    f"aggregates/{method}": agg
                    for method, agg in _read_aggregates(exp_dir).items()
                },
                "split": pl.read_parquet(
                    base / "splits" / "bootstrap_1" / "half1.parquet"
                ),
                "output": pl.read_parquet(base / "output.parquet"),
            }
        )
    return runs


def test_rerunning_with_same_seed_reproduces_ovwt_scores(reproducibility_outputs):
    """A fixed `random_seed` makes OVWT_BATCHWISE's
    per-variant AUROC scores exactly reproducible across independent runs
    -- not merely structurally identical (same columns, same row count),
    the actual numeric scores must match, since it's the numbers
    (auroc_median_fold) downstream analyses actually
    compare across pipeline versions/reruns."""
    first, second = (r["ovwt"] for r in reproducibility_outputs)
    first = first.sort("meta_aa_changes")
    second = second.sort("meta_aa_changes")

    assert first["meta_aa_changes"].to_list() == second["meta_aa_changes"].to_list()
    assert first["meta_n_barcodes"].to_list() == second["meta_n_barcodes"].to_list()
    assert first["meta_n_cells"].to_list() == second["meta_n_cells"].to_list()
    np.testing.assert_allclose(
        first["auroc_median_fold"].to_numpy(), second["auroc_median_fold"].to_numpy()
    )


def test_rerunning_with_same_seed_reproduces_the_blocklist(reproducibility_outputs):
    """The reproducibility chain is itself reproducible. Each replicate's
    50/50 split is drawn at random_seed + bootstrap_idx, so two independent
    from-scratch runs at the same seed must reach the same blocklist --
    the same median r per dimension, not merely the same set of dimensions.

    This is the assertion that would catch the split silently depending on
    row order, or an unsorted group_by leaking into a correlation."""
    first, second = (r["blocklist"] for r in reproducibility_outputs)
    first = first.sort("feature")
    second = second.sort("feature")

    assert first["feature"].to_list() == second["feature"].to_list()
    np.testing.assert_allclose(
        first["median_r"].to_numpy(), second["median_r"].to_numpy()
    )


def test_rerunning_reproduces_the_published_tables(reproducibility_outputs):
    """Every aggregates/<method>.parquet, a split and output.parquet are
    identical across runs, row order included. Polars' group_by and joins are
    not order-preserving under multithreaded execution, so this only holds
    because QC_FILTER, NORMALIZE and the aggregation sort -- without which the
    blocklist above would still match while the published files quietly
    differed."""
    first, second = reproducibility_outputs
    for key in first:
        if key in ("ovwt", "blocklist"):
            continue
        assert first[key].equals(second[key]), key
