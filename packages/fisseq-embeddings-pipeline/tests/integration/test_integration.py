"""Integration tests for the Nextflow pipeline. Modeled on
fisseq-data-pipeline's tests/integration/test_integration.py: a synthetic
fixture, a subprocess-driven `nextflow run` of the real pipeline end to
end, and output-file/column assertions against the result -- not a mock of
any individual stage.

TWO MODES, mutually exclusive, selected by tests/integration/conftest.py's
`--container` flag (see that file for why they can't run together):

- `pytest tests/integration` -- the synthetic suite, `-profile local` (no
  container), with the nested starcall `snakemake` stubbed. What CI runs.
- `pytest tests/integration --container` -- only the tests marked
  `container`: a real, containerized starcall run on a tiny real-data
  fixture, at the bottom of this file.

Every test here is skipped automatically whenever `nextflow` isn't on PATH
-- centralized in conftest.py's collection hook. `-profile local` is what
makes the synthetic suite work without a built image: every task runs
`python -m fisseq_embeddings_pipeline.<module>` (or, for the stages shared
with fisseq-data-pipeline, `python -m fisseq_common.stages.<stage>`)
directly against this repo's own venv.

EMBED_CELLS (the one GPU-bound, real-checkpoint-dependent stage) is
exercised via a from-scratch, randomly-initialized vit_small checkpoint
saved to a temp file, `device=cpu` -- the wrapper's real control flow
(weight loading, forward pass, shape handling), not Cell-DINO's actual
pretrained-checkpoint output quality.

BUILD_CELL_IMAGES' nested starcall `snakemake` is a stub prepended onto
PATH (under `-profile local`, `process.ext.snakemake_bin` is bare
`snakemake`). The synthetic fixture pre-populates a starcall-shaped
phenotyping_dir/sequencing_dir tree the way a real run would have left it
-- per-tile cell/reads tables plus each well's WebDataset shards, cut by
`tile_shard.write_tile_shard` and packed by `well_shards.write_well_shards`
(the same code the real `make_cell_shard`/`make_well_shards` rules run) --
and the stub records its argv and does the one thing left for a real run
to do: snakemake/Snakefile's `fisseq_tiles_manifest` rule, through the real
`fisseq_targets.py`. So tile listing, the table build, the crop, the
packing and the embedding all run for real; only snakemake itself is
faked. The real rule, through real snakemake, is the
`--container` suite's job.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
import pytest
import tifffile
import torch
import webdataset as wds
import yaml

from fisseq_common.stages.config import EMBEDDINGS_JOIN_KEYS as JOIN_KEYS
from fisseq_common.stages.config import row_keys
from fisseq_embeddings_pipeline.config.experiments import parse_size
from fisseq_embeddings_pipeline.tile_shard import TileShardConfig, write_tile_shard
from fisseq_embeddings_pipeline.utils.cell_table import (
    CELL_META_SCHEMA,
    CELL_METADATA_SCHEMA,
)
from fisseq_embeddings_pipeline.vendor.dinov2.models.vision_transformer import (
    vit_small,
)
from fisseq_embeddings_pipeline.well_shards import write_well_shards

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

# params.yaml's default shard_max_size, in bytes: it names each well's shard
# directory in starcall's tree (cells_raw_shards_<window>_<bytes>B), so the
# fixture packs its shards where the nested snakemake will look for them.
_SHARD_MAX_BYTES = parse_size(
    yaml.safe_load((_PROJECT_ROOT / "params.yaml").read_text())["shard_max_size"]
)
_SHARD_DIR_SUFFIX = "all" if _SHARD_MAX_BYTES is None else f"{_SHARD_MAX_BYTES}B"
_SYNONYMOUS = ["A1A", "A2A"]

# Small enough to run fast on CPU; large enough for a 2x2 patch grid at
# patch_size=16.
_WINDOW = 32
_NUM_CHANNELS = 4

# 2 barcodes x 3 cells each of WT, two synonymous variants ("A1A", "A2A") and a
# missense one ("M1K"): 24 cells, within the tile's 25 cell positions. Two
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
    "ovwt_calibrate": "false",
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


_STUB_SNAKEMAKE_SCRIPT = """#!/usr/bin/env python
# Stub snakemake for integration testing. The fixture pre-populates every
# starcall-shaped tile file a real run would leave behind, so all that's
# left of the real run is snakemake/Snakefile's two targets: list the tiles
# and shard directories (with the real fisseq_targets.py, next to
# --snakefile), check each is there, and for fisseq_tiles_manifest write the
# two manifests. See this test
# module's own docstring.
import os
import sys
import yaml
import importlib.util

argv = sys.argv[1:]
print("stub snakemake invoked: " + " ".join(argv), file=sys.stderr)
# Record the full argv so a test can assert on the command line
# BUILD_CELL_IMAGES actually built -- local vs profile mode is decided
# entirely by those flags, and nothing else in this suite can see them. One
# line per invocation, appended: each batch invokes it three times
# (--unlock, then the fisseq_shards and manifest passes).
log = os.environ.get("SNAKEMAKE_STUB_ARGV_LOG")
if log:
    with open(log, "a") as f:
        f.write(" ".join(argv) + "\\n")
if "--unlock" in argv:
    sys.exit(0)

def option(name):
    return argv[argv.index(name) + 1]

with open(option("--configfile")) as f:
    config = yaml.safe_load(f)
# starcall's own wells (the fallback) and sequencing_grid_size (always the
# tile grid): the project's config.yaml, else default-config.yaml
# (workflow/Snakefile's precedence).
project = {}
for name in ("config.yaml", "default-config.yaml"):
    path = os.path.join(option("--directory"), name)
    if os.path.isfile(path):
        with open(path) as f:
            project = yaml.safe_load(f) or {}
        break

spec = importlib.util.spec_from_file_location(
    "fisseq_targets",
    os.path.join(os.path.dirname(option("--snakefile")), "fisseq_targets.py"),
)
targets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(targets)
wells = config.get("fisseq_wells") or project["wells"]
grid_size = int(project.get("sequencing_grid_size", 1))
shard_dirs = targets.well_shard_dirs(
    phenotyping_dir=config["phenotyping_dir"],
    wells=wells,
    grid_size=grid_size,
    segmentation_type=config["fisseq_segmentation_type"],
    image=config["fisseq_image"],
    window=config["fisseq_window"],
    shard_max_bytes=config["fisseq_shard_max_bytes"],
)
rows = targets.tile_rows(
    phenotyping_dir=config["phenotyping_dir"],
    sequencing_dir=config["sequencing_dir"],
    wells=wells,
    grid_size=grid_size,
    segmentation_type=config["fisseq_segmentation_type"],
    sequencing_reads_params=config["fisseq_sequencing_reads_params"],
    cp_features=config["fisseq_cp_features"],
    cellprofiler_cycle=config["fisseq_cellprofiler_cycle"],
    cellprofiler_pipeline=config["fisseq_cellprofiler_pipeline"],
)
requested = argv[argv.index("--") + 1 :]
if requested == ["fisseq_shards"]:
    needed = targets.shard_targets(shard_dirs)
else:
    assert requested == [config["fisseq_manifest"]], requested
    needed = targets.row_targets(rows) + targets.shard_targets(shard_dirs)
missing = [p for p in needed if not os.path.exists(p)]
if missing:
    sys.exit("stub snakemake: no rule to make " + ", ".join(missing))
if requested == ["fisseq_shards"]:
    sys.exit(0)
import csv
for path, fieldnames, manifest_rows in (
    (config["fisseq_manifest"], targets.MANIFEST_FIELDNAMES, rows),
    (
        config["fisseq_shards_manifest"],
        targets.SHARDS_MANIFEST_FIELDNAMES,
        targets.shard_rows(shard_dirs),
    ),
):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
"""


def _write_stub_snakemake(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "snakemake"
    script.write_text(_STUB_SNAKEMAKE_SCRIPT)
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


def _write_failing_process_config(path: Path, process_name: str) -> Path:
    """A `-c` config that makes exactly one process fail before its script
    runs, without corrupting any input."""
    path.write_text(
        f"process {{ withName: '{process_name}' {{ beforeScript = 'exit 1' }} }}\n"
    )
    return path


_TILE_SIZE = 128


def _make_tile_image(channels: int) -> np.ndarray:
    """A synthetic whole-tile phenotype image in starcall's own
    (cycles, channels, H, W) `raw_pt.tif` layout."""
    rng = np.random.default_rng(0)
    return rng.integers(
        0, 255, size=(1, channels, _TILE_SIZE, _TILE_SIZE), dtype=np.uint16
    )


def _make_tile_mask(centers: Sequence[Tuple[int, int]]) -> np.ndarray:
    """A synthetic whole-tile label mask: cell i is a 3x3 blob labelled
    i + 1 around its centre (starcall's row-i-is-label-i+1 convention)."""
    mask = np.zeros((_TILE_SIZE, _TILE_SIZE), dtype=np.uint16)
    for i, (cx, cy) in enumerate(centers):
        mask[cx - 1 : cx + 2, cy - 1 : cy + 2] = i + 1
    return mask


_CELLPROFILER_PIPELINE = "test_pipeline"


def _write_starcall_tile(
    phenotyping_dir: Path,
    sequencing_dir: Path,
    well: str,
    grid_size: int,
    tile: str,
    cell_ids: Sequence[int],
    centers: Sequence[Tuple[int, int]],
    barcodes: Sequence[str],
    aa_changes: Sequence[str],
    write_cellprofiler_csv: bool = False,
) -> None:
    """Write one starcall-workflow-shaped tile across the phenotyping and
    sequencing trees BUILD_CELL_IMAGES actually reads from -- the
    segmentation-side cell table (phenotyping_dir, bbox/orig_index/mask8
    only, matching `rule split_grid_table`'s real output columns) and the
    sequencing-side reads table (sequencing_dir, editDistance/upBarcode/
    aaChanges, matching `rule merge_final_tables`) are deliberately kept
    separate -- matching the real starcall-workflow data flow this
    pipeline now correctly follows (see build_cell_images_table.py's
    index-value join). The tile's shard is cut from a synthetic whole-tile
    image and mask the way make_cell_shard would, then packed into the
    well's shards (params.yaml's default shard_max_size; one shard at this
    size) the way make_well_shards would -- so a well of this fixture has
    one tile."""
    grid_dir = f"{well}_grid{grid_size}"
    pheno_tile_dir = phenotyping_dir / grid_dir / tile
    seq_tile_dir = sequencing_dir / grid_dir / tile
    pheno_tile_dir.mkdir(parents=True, exist_ok=True)
    seq_tile_dir.mkdir(parents=True, exist_ok=True)

    seg_table = pd.DataFrame(
        {
            "bbox_x1": [cx for cx, _ in centers],
            "bbox_y1": [cy for _, cy in centers],
            "bbox_x2": [cx for cx, _ in centers],
            "bbox_y2": [cy for _, cy in centers],
            "orig_index": list(cell_ids),
            "mask8": [0] * len(cell_ids),
        },
        index=list(cell_ids),
    )
    seg_table.to_csv(pheno_tile_dir / "cells.csv")

    reads_table = pd.DataFrame(
        {
            "editDistance": [0] * len(cell_ids),
            "upBarcode": list(barcodes),
            "aaChanges": list(aa_changes),
        },
        index=list(cell_ids),
    )
    reads_table.to_csv(seq_tile_dir / "cells_reads.csv")

    # What make_well_shards leaves behind: the well's shards, packed from
    # tile shards cut from the whole-tile image and mask -- all temp(), so
    # snakemake then deletes them. So those go to a scratch dir, not the
    # tile.
    scratch = phenotyping_dir.parent / ".tile_inputs" / grid_dir / tile
    scratch.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        scratch / "raw_pt.tif",
        _make_tile_image(_NUM_CHANNELS),
        photometric="minisblack",
    )
    tifffile.imwrite(scratch / "cells_mask.tif", _make_tile_mask(centers))
    write_tile_shard(
        TileShardConfig(
            output_dir=str(scratch),
            image_tif=str(scratch / "raw_pt.tif"),
            mask_tif=str(scratch / "cells_mask.tif"),
            segmentation_csv=str(pheno_tile_dir / "cells.csv"),
            reads_csv=str(seq_tile_dir / "cells_reads.csv"),
            well=well,
            tile=tile,
            window=_WINDOW,
            output_tar=str(scratch / f"cells_raw_shard_{_WINDOW}.tar"),
        )
    )
    write_well_shards(
        [str(scratch / f"cells_raw_shard_{_WINDOW}.tar")],
        well,
        _SHARD_MAX_BYTES,
        str(
            phenotyping_dir
            / grid_dir
            / f"cells_raw_shards_{_WINDOW}_{_SHARD_DIR_SUFFIX}"
        ),
    )

    if write_cellprofiler_csv:
        # Row-position matched to the cell table (cell_ids here are already
        # 0..N-1 in the same order the cell table itself is written in, so
        # row position and cell_id value coincide -- see
        # build_cell_images_table.py's module docstring on the row-position
        # join for CellProfiler specifically).
        cp_table = pd.DataFrame(
            {"Cells_AreaShape_Area": [float(100 + cid) for cid in cell_ids]},
            index=list(cell_ids),
        )
        cp_table.to_csv(pheno_tile_dir / f"cellprofiler_{_CELLPROFILER_PIPELINE}.csv")


def _write_synthetic_experiment(
    exp_dir: Path,
    grid_from_project_config: bool = False,
    omit_data_dirs: bool = False,
    project_config_dir_names: dict | None = None,
    wells: Sequence[str] = ("well1",),
) -> Path:
    """Write a tiny synthetic starcall-workflow-shaped tree (phenotyping_dir
    + sequencing_dir) under exp_dir, a stub `snakemake` executable, and a
    params.yaml (repo defaults + a single `experiments:` entry for this
    batch, with `cp_features: true` opting it into the CellProfiler-feature
    track too) also under exp_dir, matching BUILD_CELL_IMAGES' real input
    contract closely enough to run end to end. Returns exp_dir.

    grid_from_project_config=True omits wells from the entry and sets it,
    with the tile grid, in a starcall-workflow-shaped `config.yaml` under
    starcall_workflow_dir instead (`wells`, `sequencing_grid_size`),
    exercising the nested snakemake's fallback to starcall's own.

    omit_data_dirs=True places phenotyping_dir/segmentation_dir/
    sequencing_dir directly under starcall_workflow_dir (as
    `starcall_workflow_dir/{phenotyping,segmentation,sequencing}`, matching
    starcall-workflow's own default-config.yaml naming) and omits all
    three keys from the experiment entry, exercising build_cell_images.nf's
    default-to-subdirectory-of-starcall_workflow_dir behavior through the
    real Nextflow/Hydra plumbing, not just by construction.

    project_config_dir_names, e.g. {"phenotyping_dir": "custom_pheno"},
    writes a starcall-workflow-shaped `config.yaml` under
    starcall_workflow_dir mapping those keys to those (nonstandard)
    subdirectory names, places the actual tile tree under them instead of
    the plain defaults, and (like omit_data_dirs) omits the corresponding
    keys from the experiment entry -- exercising
    build_cell_images_prepare.py's resolve_data_dir reading a project's
    own config.yaml through the real Nextflow/Hydra plumbing, not just a
    bare subdirectory-name default. Implies omit_data_dirs semantics for
    any key it sets; segmentation_dir (unused by the stub) is left at its
    plain default either way.

    The entry sets neither `window` nor `cellprofiler_pipeline` itself --
    both are set only via this params.yaml's top-level `window`/
    `cellprofiler_pipeline` globals instead, exercising
    workflows/embeddings.nf's per-experiment fallback-to-global-default
    wiring end to end (an entry's own value, if present, would still win
    -- see workflows/embeddings.nf).

    wells: each well gets the same one tile of cells (a cell's identity
    includes its well, so they stay distinct). The default, one well, is
    what the reference outputs were captured from."""
    project_config_dir_names = project_config_dir_names or {}
    starcall_workflow_dir = exp_dir / "starcall-workflow"

    def _resolved_dir(key: str, plain_default: Path) -> Path:
        if key in project_config_dir_names:
            return starcall_workflow_dir / project_config_dir_names[key]
        if omit_data_dirs:
            return starcall_workflow_dir / plain_default.name
        return plain_default

    phenotyping_dir = _resolved_dir("phenotyping_dir", exp_dir / "phenotyping")
    segmentation_dir = _resolved_dir("segmentation_dir", exp_dir / "segmentation")
    sequencing_dir = _resolved_dir("sequencing_dir", exp_dir / "sequencing")

    (starcall_workflow_dir / "workflow").mkdir(parents=True, exist_ok=True)
    (starcall_workflow_dir / "workflow" / "Snakefile").write_text(
        "# stub, never read\n"
    )
    project_config = {k: f"{v}/" for k, v in project_config_dir_names.items()}
    if grid_from_project_config:
        project_config.update(wells=list(wells), sequencing_grid_size=1)
    if project_config:
        (starcall_workflow_dir / "config.yaml").write_text(
            yaml.safe_dump(project_config)
        )
    segmentation_dir.mkdir(parents=True, exist_ok=True)
    _write_stub_snakemake(exp_dir / "stub_bin")

    cell_id = 0
    centers = []
    barcodes = []
    aa_changes = []
    grid_positions = [(20 + 15 * i, 20 + 15 * j) for i in range(5) for j in range(5)]
    pos_iter = iter(grid_positions)
    for label, (barcode_pattern, n_barcodes, n_cells_per_barcode) in _VARIANTS.items():
        for b in range(n_barcodes):
            barcode = barcode_pattern.format(i=b)
            for _c in range(n_cells_per_barcode):
                centers.append(next(pos_iter))
                barcodes.append(barcode)
                aa_changes.append(label)
                cell_id += 1

    cell_ids = list(range(cell_id))
    for well in wells:
        _write_starcall_tile(
            phenotyping_dir,
            sequencing_dir,
            well,
            1,
            "tile00x00y",
            cell_ids,
            centers,
            barcodes,
            aa_changes,
            write_cellprofiler_csv=True,
        )

    batch_config = {
        "starcall_workflow_dir": str(starcall_workflow_dir),
        "cp_features": True,
    }
    if not grid_from_project_config:
        batch_config.update(wells=list(wells))
    for key, value in (
        ("phenotyping_dir", phenotyping_dir),
        ("segmentation_dir", segmentation_dir),
        ("sequencing_dir", sequencing_dir),
    ):
        if not omit_data_dirs and key not in project_config_dir_names:
            batch_config[key] = str(value)
    params = yaml.safe_load((_PROJECT_ROOT / "params.yaml").read_text())
    params["window"] = _WINDOW
    params["cellprofiler_pipeline"] = _CELLPROFILER_PIPELINE
    params["snakemake_cores"] = 1
    # Exercise the passthrough path for real: KSnegLogP must reach
    # output.parquet (through passthrough_aggregates/) and must never be
    # bootstrapped or blocklisted. (feature_select_bootstrap_reps is lowered
    # in _EXTRA_PARAMS.)
    params["feature_select_passthrough_types"] = [_PASSTHROUGH_TYPE]
    params["experiments"] = [{"batch_stem": "batch1", **batch_config}]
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
    env_overrides: dict | None = None,
) -> subprocess.CompletedProcess:
    """Shared `nextflow run` invocation, factored out of `pipeline_outputs`
    so `reproducibility_outputs` (below) can drive two independent, fully
    from-scratch runs against two separate `pipeline_dir`s with identical
    params (including `random_seed`) -- never `-resume`, so the second run
    genuinely recomputes.

    PATH is prepended with exp_dir's own stub_bin/ (written by
    _write_synthetic_experiment) so BUILD_CELL_IMAGES' nested `snakemake`
    resolves to the stub -- see this module's own docstring.

    extra_args are appended verbatim (e.g. an extra `-c <config>`);
    extra_params are `--key value` overrides on top of _EXTRA_PARAMS.
    """
    params_file = params_file or exp_dir / "params.yaml"
    env = os.environ.copy()
    env["PATH"] = f"{exp_dir / 'stub_bin'}{os.pathsep}{env.get('PATH', '')}"
    # Where the stub snakemake appends each invocation's argv (see
    # _STUB_SNAKEMAKE_SCRIPT). Always set, so any test can read it.
    env["SNAKEMAKE_STUB_ARGV_LOG"] = str(exp_dir / "stub_snakemake_argv.log")
    env.update(env_overrides or {})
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
        env=env,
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


def test_cell_images_produced(pipeline_outputs):
    """BUILD_CELL_IMAGES' own output -- the cell table in the data
    pipeline's shape (meta_* columns, then CellProfiler's own), plus the
    shards."""
    exp_dir, _ = pipeline_outputs
    cell_images_dir = exp_dir / "cell_images" / "batch1"
    cell_table = pl.read_parquet(cell_images_dir / "cell_table.parquet")
    n_cells = sum(n_b * n_c for _, n_b, n_c in _VARIANTS.values())
    assert cell_table.height == n_cells
    assert cell_table.columns == [*CELL_META_SCHEMA, "Cells_AreaShape_Area"]
    # The shards are published under shards/<well>/, one WebDataset per well:
    # hard links to the ones snakemake left in starcall's tree, so they take no
    # space twice.
    (well_dir,) = (cell_images_dir / "shards").iterdir()
    assert well_dir.name == "well1"
    (published,) = well_dir.iterdir()
    assert published.name == "well_1_shard_000000.tar.gz"
    (starcall,) = [
        p
        for p in exp_dir.rglob(
            f"cells_raw_shards_{_WINDOW}_{_SHARD_DIR_SUFFIX}/{published.name}"
        )
        if cell_images_dir not in p.parents
    ]
    assert published.stat().st_ino == starcall.stat().st_ino
    assert not list(cell_images_dir.glob("*_grid*"))


def test_cell_metadata_produced(pipeline_outputs):
    """BUILD_CELL_METADATA's metadata.parquet -- QC_FILTER's input, and
    what EMBED_CELLS joins each cell's meta_* columns back from (see
    cell_metadata.py's module docstring)."""
    exp_dir, _ = pipeline_outputs
    metadata = pl.read_parquet(
        exp_dir / "cell_metadata" / "batch1" / "metadata.parquet"
    )
    assert metadata.height == sum(n_b * n_c for _, n_b, n_c in _VARIANTS.values())
    assert metadata.columns == list(CELL_METADATA_SCHEMA)


def test_qc_filter_runs_off_cell_metadata(pipeline_outputs):
    """QC sees every cell in the cell table, not just the cells that made
    it into a WebDataset shard."""
    exp_dir, _ = pipeline_outputs
    metadata = pl.read_parquet(
        exp_dir / "cell_metadata" / "batch1" / "metadata.parquet"
    )
    filtered = pl.read_parquet(
        exp_dir / "qc_filter" / "batch1" / "filtered_cells.parquet"
    )
    assert set(JOIN_KEYS).issubset(filtered.columns)
    assert 0 < filtered.height <= metadata.height


def _read_stub_argv(exp_dir: Path) -> list[str]:
    """Every `snakemake` command line BUILD_CELL_IMAGES built during a run,
    one per invoked batch, as recorded by the stub on PATH (see
    _STUB_SNAKEMAKE_SCRIPT / _run_nextflow)."""
    log = exp_dir / "stub_snakemake_argv.log"
    assert log.exists(), (
        "stub snakemake never ran -- BUILD_CELL_IMAGES didn't invoke it"
    )
    return [line for line in log.read_text().splitlines() if line.strip()]


def _main_invocations(exp_dir: Path) -> list[str]:
    """The real nested runs -- every invocation but the --unlock preflight."""
    return [argv for argv in _read_stub_argv(exp_dir) if "--unlock" not in argv]


def test_nested_snakemake_runs_starcalls_own_snakefile_locally(pipeline_outputs):
    """Default (no starcall_profile): every starcall rule runs inside the
    one task, `--cores snakemake_cores`, against this repo's wrapper
    Snakefile (the image's pinned starcall-workflow clone's own, plus
    make_cell_shard) in the experiment's own directory -- and not one flag
    of profile mode."""
    exp_dir, _ = pipeline_outputs
    swd = exp_dir / "starcall-workflow"
    invocations = _read_stub_argv(exp_dir)

    assert any("--unlock" in argv for argv in invocations), invocations
    main_runs = _main_invocations(exp_dir)
    # The shards alone first, then the manifest (see
    # test_shards_pass_runs_before_the_manifest_pass).
    assert len(main_runs) == 2, main_runs
    assert main_runs[0].split(" -- ", 1)[0] == main_runs[1].split(" -- ", 1)[0]
    argv = main_runs[1]
    assert f"--snakefile {_PROJECT_ROOT}/snakemake/Snakefile" in argv, argv
    assert f"--directory {swd}" in argv, argv
    # _write_synthetic_experiment pins snakemake_cores to 1.
    assert "--cores 1" in argv, argv
    assert "--rerun-incomplete" in argv, argv
    assert "--profile" not in argv and "--jobscript" not in argv, argv
    # starcall_retries defaults to null: no --retries, the profile's own wins.
    assert "--retries" not in argv, argv
    # make_cell_shard's interpreter: this task's own python.
    config = yaml.safe_load(
        Path(argv.split("--configfile ", 1)[1].split()[0]).read_text()
    )
    assert Path(config["fisseq_python"]).is_absolute(), config
    assert config["phenotyping_dir"].endswith("/"), config
    # One target, the manifest: its rule lists every tile's files, so
    # snakemake builds the rest of the DAG itself.
    _options, targets = argv.split(" -- ", 1)
    assert targets.split() == [targets.strip()], targets
    assert targets.strip().endswith("/tiles_manifest.csv"), targets


def test_shards_pass_runs_before_the_manifest_pass(pipeline_outputs):
    """BUILD_CELL_IMAGES asks for fisseq_shards on its own before the
    manifest. A missing shard makes snakemake regenerate starcall's temp()
    whole-tile image and mask, and in a DAG holding the CellProfiler and
    reads tables too, every job downstream of those reruns, outputs on disk
    or not (the 2026-10-08 cluster run redid CellProfiler on every tile).
    Built alone, the shards keep those jobs out of the DAG."""
    exp_dir, _ = pipeline_outputs
    shards_run, manifest_run = _main_invocations(exp_dir)
    assert shards_run.split(" -- ", 1)[1].split() == ["fisseq_shards"], shards_run
    assert manifest_run.split(" -- ", 1)[1].strip().endswith("/tiles_manifest.csv")


def test_starcall_profile_switches_to_profile_mode(tmp_path_factory):
    """starcall_profile adds --profile and our --jobscript, drops --cores
    (the profile owns the job budget), starcall_retries becomes --retries,
    and BUILD_CELL_IMAGES writes a
    jobscript that re-enters starcall_job_image with every host path a
    child job can touch bound. Nothing about the scheduler is ours: the
    profile here is a one-line config.yaml, and the stub never reads it."""
    exp_dir = tmp_path_factory.mktemp("nf_experiment_profile")
    _write_synthetic_experiment(exp_dir)
    checkpoint_path = tmp_path_factory.mktemp("weights_profile") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)
    profile_dir = exp_dir / "my_site_profile"
    profile_dir.mkdir()
    # The workflow parses this on the head node; the stub never reads it.
    (profile_dir / "config.yaml").write_text("jobs: 1\n")

    result = _run_nextflow(
        exp_dir,
        checkpoint_path,
        extra_params={
            "starcall_profile": profile_dir,
            "starcall_job_image": "/images/pipeline.sif",
            "starcall_container_bin": "singularity",
            "starcall_gpu": "false",
            "starcall_job_binds": "/site/shared,/site/scratch",
            "starcall_retries": 2,
            "embeddings_only": "true",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr

    shards_run, argv = _main_invocations(exp_dir)
    options = argv.split(" -- ", 1)[0]
    assert shards_run.split(" -- ", 1)[0] == options, shards_run
    assert f"--profile {profile_dir}" in options, argv
    assert "--jobscript " in options and "starcall_jobscript.sh" in options, argv
    assert "--cores" not in options, argv
    assert "--retries 2" in options, argv

    jobscript_path = Path(options.split("--jobscript ", 1)[1].split()[0])
    jobscript = jobscript_path.read_text()
    assert "{exec_job}" in jobscript and "# properties = {properties}" in jobscript
    reentry = next(
        line for line in jobscript.splitlines() if "exec singularity" in line
    )
    assert "/images/pipeline.sif" in reentry
    assert "--nv" not in reentry
    for bound in (
        exp_dir / "starcall-workflow",
        exp_dir / "phenotyping",
        exp_dir / "sequencing",
        exp_dir / ".snakemake_cache",
        jobscript_path.parent,  # the task dir
        "/site/shared",  # starcall_job_binds
        "/site/scratch",
    ):
        assert f"{bound}:{bound}" in reentry, (bound, reentry)


def test_starcall_profile_without_job_image_fails_fast(tmp_path):
    (tmp_path / "config.yaml").write_text("jobs: 1\n")
    result = _run_validation_only(
        tmp_path,
        pipeline_dir=tmp_path,
        cell_dino_checkpoint=tmp_path / "ckpt.pth",
        starcall_profile=tmp_path,
        experiments_file=_one_experiment_params(tmp_path),
    )
    assert result.returncode != 0
    assert "starcall_job_image is required" in result.stdout + result.stderr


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


def test_shard_meta_json_matches_the_cell_table(pipeline_outputs):
    """Every sample's meta.json is its cell's row of cell_table.parquet's
    meta_* columns: the two are built by the same function from the same
    CSVs, and join on (meta_well, meta_tile, meta_cell_index)."""
    exp_dir, _ = pipeline_outputs
    cell_images_dir = exp_dir / "cell_images" / "batch1"
    cell_table = pl.read_parquet(cell_images_dir / "cell_table.parquet")
    (shard,) = (cell_images_dir / "shards" / "well1").iterdir()
    metas = [
        json.loads(sample["meta.json"])
        for sample in wds.WebDataset(str(shard), shardshuffle=False)
    ]
    assert len(metas) == cell_table.height
    assert all(list(meta) == list(CELL_META_SCHEMA) for meta in metas)
    assert pl.DataFrame(metas, schema=CELL_META_SCHEMA).equals(
        cell_table.select(list(CELL_META_SCHEMA))
    )


def test_embeddings_produced_with_joined_metadata(pipeline_outputs):
    """Every cell in the shards is embedded, with the same seven meta_*
    columns QC saw -- from each sample's meta.json, plus meta_batch."""
    exp_dir, _ = pipeline_outputs
    metadata = pl.read_parquet(
        exp_dir / "cell_metadata" / "batch1" / "metadata.parquet"
    )
    assert metadata.height == sum(n_b * n_c for _, n_b, n_c in _VARIANTS.values())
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
    batch2's tile image is seeded differently, so the experiments differ."""
    global _make_tile_image
    exp_dir = tmp_path_factory.mktemp("nf_two_experiments")
    _write_synthetic_experiment(exp_dir, wells=("well1", "well2"))
    original = _make_tile_image

    def _other_image(channels: int) -> np.ndarray:
        rng = np.random.default_rng(1)
        return rng.integers(
            0, 255, size=(1, channels, _TILE_SIZE, _TILE_SIZE), dtype=np.uint16
        )

    other = exp_dir / "experiment2"
    other.mkdir()
    try:
        _make_tile_image = _other_image
        _write_synthetic_experiment(other)
    finally:
        _make_tile_image = original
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


def test_each_well_publishes_its_own_webdataset(two_experiment_outputs):
    exp_dir, _ = two_experiment_outputs
    shards = exp_dir / "cell_images" / "batch1" / "shards"
    assert sorted(p.name for p in shards.iterdir()) == ["well1", "well2"]
    assert [p.name for p in (shards / "well2").iterdir()] == [
        "well_2_shard_000000.tar.gz"
    ]


def test_embed_cells_runs_once_per_well(two_experiment_outputs):
    """One EMBED_CELLS task per well, and one CONCAT_EMBEDDINGS per experiment."""
    exp_dir, _ = two_experiment_outputs
    assert _submitted(exp_dir, "EMBED_CELLS") == [
        "batch1 well1",
        "batch1 well2",
        "batch2 well1",
    ]
    assert _submitted(exp_dir, "CONCAT_EMBEDDINGS") == ["batch1", "batch2"]


def test_concat_embeddings_stacks_every_well(two_experiment_outputs):
    """batch1's embeddings.parquet holds both wells' cells, and only the
    stacked table is published -- never the per-well parts."""
    exp_dir, _ = two_experiment_outputs
    n_cells = sum(n_b * n_c for _, n_b, n_c in _VARIANTS.values())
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
    assert {
        "auroc_pooled",
        "auroc_median_barcode",
        "auroc_folds",
        "auroc_median_fold",
    }.issubset(results.columns)
    assert sorted(results["meta_aa_changes"].to_list()) == ["A1A", "A2A", "M1K"]
    assert (exp_dir / "ovwt_batchwise" / "batch1" / "cell_scores.parquet").exists()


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
    aggregates' feature columns is what makes FINALIZE_FEATURE_SELECT's drop
    meaningful. A mismatch here (a different suffix, say) would silently
    filter nothing at all."""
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


def test_output_is_the_aggregates_after_the_blocklist(pipeline_outputs):
    """output.parquet (FINALIZE_FEATURE_SELECT): one row per aggregated
    variant, exactly the reproducible aggregate columns plus the passthrough
    ones, the synonymous variants flagged meta_is_control, and the impact
    score and per-variant metadata."""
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
    reproducible = set(blocklist.filter(pl.col("feature_ok"))["feature"].to_list())
    assert selected == reproducible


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


def test_pipeline_takes_wells_and_grid_from_starcall_config_when_omitted(
    tmp_path_factory,
):
    """wells can be omitted from an experiment entry entirely: the nested
    snakemake then takes starcall's own `wells`, and the tile grid is
    always its `sequencing_grid_size`. Proves BUILD_CELL_IMAGES leaves
    wells out of its --configfile rather than passing an empty override
    (the stub reads the project config the way starcall's Snakefile
    does)."""

    exp_dir = tmp_path_factory.mktemp("nf_experiment_auto_grid")
    _write_synthetic_experiment(exp_dir, grid_from_project_config=True)

    checkpoint_path = tmp_path_factory.mktemp("weights_auto_grid") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)

    result = _run_nextflow(exp_dir, checkpoint_path)
    assert result.returncode == 0, result.stderr

    embeddings = pl.read_parquet(
        exp_dir / "embeddings" / "batch1" / "embeddings.parquet"
    )
    assert embeddings.height == sum(n_b * n_c for _, n_b, n_c in _VARIANTS.values())


def test_pipeline_defaults_data_dirs_under_starcall_workflow_dir_when_omitted(
    tmp_path_factory,
):
    """phenotyping_dir/segmentation_dir/sequencing_dir can be omitted from
    an experiment entry entirely -- proves build_cell_images_prepare.py's
    resolve_data_dir default to a subdirectory of starcall_workflow_dir
    (matching starcall-workflow's own default-config.yaml naming, when no
    project config.yaml exists to say otherwise) works through the real
    Snakemake/Hydra plumbing, not just by construction."""

    exp_dir = tmp_path_factory.mktemp("nf_experiment_default_dirs")
    _write_synthetic_experiment(exp_dir, omit_data_dirs=True)

    checkpoint_path = tmp_path_factory.mktemp("weights_default_dirs") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)

    result = _run_nextflow(exp_dir, checkpoint_path)
    assert result.returncode == 0, result.stderr


def test_pipeline_reads_data_dirs_from_project_config_yaml_when_nonstandard(
    tmp_path_factory,
):
    """A starcall-workflow project's own config.yaml can remap
    phenotyping_dir/sequencing_dir to nonstandard subdirectory names --
    proves resolve_data_dir reads that real project config (not just a
    fixed 'phenotyping'/'sequencing' guess) through the real Nextflow/Hydra
    plumbing, the actual case this behavior exists for ("handle cases
    where the output looks different for whatever reason")."""

    exp_dir = tmp_path_factory.mktemp("nf_experiment_custom_dirs")
    _write_synthetic_experiment(
        exp_dir,
        project_config_dir_names={
            "phenotyping_dir": "custom_pheno",
            "sequencing_dir": "custom_seq",
        },
    )

    checkpoint_path = tmp_path_factory.mktemp("weights_custom_dirs") / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)

    result = _run_nextflow(exp_dir, checkpoint_path)
    assert result.returncode == 0, result.stderr

    cell_table = pl.read_parquet(
        exp_dir / "cell_images" / "batch1" / "cell_table.parquet"
    )
    assert cell_table.height == sum(n_b * n_c for _, n_b, n_c in _VARIANTS.values())


def _one_experiment_params(tmp_path: Path) -> Path:
    """The repo's params.yaml with one (never-run) experiment in it."""
    params = yaml.safe_load((_PROJECT_ROOT / "params.yaml").read_text())
    params["experiments"] = [
        {"batch_stem": "e1", "starcall_workflow_dir": str(tmp_path / "swd")}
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
    assert {
        "auroc_pooled",
        "auroc_median_barcode",
        "auroc_folds",
        "auroc_median_fold",
    }.issubset(results.columns)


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
    (auroc_pooled/auroc_median_barcode/auroc_median_fold) downstream analyses actually
    compare across pipeline versions/reruns."""
    first, second = (r["ovwt"] for r in reproducibility_outputs)
    first = first.sort("meta_aa_changes")
    second = second.sort("meta_aa_changes")

    assert first["meta_aa_changes"].to_list() == second["meta_aa_changes"].to_list()
    assert first["meta_n_barcodes"].to_list() == second["meta_n_barcodes"].to_list()
    assert first["meta_n_cells"].to_list() == second["meta_n_cells"].to_list()
    for col in ("auroc_pooled", "auroc_median_barcode", "auroc_median_fold"):
        np.testing.assert_allclose(
            first[col].to_numpy(), second[col].to_numpy(), err_msg=col
        )


def test_rerunning_with_same_seed_reproduces_the_blocklist(reproducibility_outputs):
    """The reproducibility chain is itself reproducible. Each replicate's
    50/50 split is drawn at random_seed + bootstrap_idx, so two independent
    from-scratch runs at the same seed must reach the same verdict -- the
    same median r per dimension, not merely the same set of dimensions.

    This is the assertion that would catch the split silently depending on
    row order, or an unsorted group_by leaking into a correlation."""
    first, second = (r["blocklist"] for r in reproducibility_outputs)
    first = first.sort("feature")
    second = second.sort("feature")

    assert first["feature"].to_list() == second["feature"].to_list()
    assert first["feature_ok"].to_list() == second["feature_ok"].to_list()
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


# ===========================================================================
# The real-starcall tests: containerized, opt-in via `--container`.
#
# Everything above fakes the nested `snakemake` with a stub on PATH. These
# run starcall-workflow for real -- background correction, stitching,
# stardist/cellpose segmentation, base calling -- inside a real build of the
# root Dockerfile (its `ops` env), on a deliberately tiny slice of real
# data: testing_data/lmna_t3_mini (12 cycles of one 512 px sequencing tile,
# one 512 px phenotype tile; generate it with
# `uv run python scripts/prepare_real_starcall_test_data.py --minimal`).
# Minutes, not the hour-plus the old full-size fixture took.
#
# Both stop after EMBED_CELLS (params.embeddings_only): everything
# downstream is covered by the synthetic suite, and a few dozen real cells
# are too few for QC thresholds and OVWT folds to mean anything.
#
# They self-skip unless the fixture exists and `docker` is on PATH. Set
# FISSEQ_TEST_IMAGE to an already-built image tag to skip the
# `docker build` (the slow part of a first run).
#
# KNOWN GOTCHA: a container runtime with its own file-sharing allowlist
# (Docker Desktop on macOS/Windows) can silently refuse to bind paths
# outside that list. BUILD_CELL_IMAGES then fails inside the container with
# "No such file or directory" on a path that `ls` shows fine from the host
# -- a container-visibility problem, not a pipeline bug. Add this repo's
# temp dirs to the runtime's shared paths.
# ===========================================================================

_MINI_FIXTURE_DIR = _PROJECT_ROOT / "testing_data" / "lmna_t3_mini"
_MINI_INPUT_DIR = _MINI_FIXTURE_DIR / "starcall_input"
_MINI_CONFIG = Path(__file__).parent / "fixtures" / "lmna_t3_mini_config.yaml"
_IMAGE_TAG = "fisseq-embeddings-pipeline:real-starcall-test"
_MINI_WELL = "well1_subset1"
_MINI_TILE = "tile00x00y"  # the one tile of grid size 1, in starcall's naming


def _skip_reason() -> str | None:
    if not (_MINI_INPUT_DIR / _MINI_WELL).is_dir():
        return (
            "real-data fixture not present -- generate it with "
            "`uv run python scripts/prepare_real_starcall_test_data.py --minimal` "
            "(see testing_data/README.md)"
        )
    if shutil.which("docker") is None:
        return "docker not on PATH -- needed to build and run the pipeline image"
    return None


def _write_starcall_workflow_dir(dest: Path) -> Path:
    """One experiment's `starcall_workflow_dir`: just the fixture's
    config.yaml and its input/ tree. starcall's code comes from the pinned
    clone baked into the image (snakemake/Snakefile includes it), so no
    checkout lives here -- the same shape a real experiment directory has.
    snakemake's --directory is also its lock directory, so it must be
    per-experiment."""
    dest.mkdir(parents=True)
    shutil.copy(_MINI_CONFIG, dest / "config.yaml")
    shutil.copytree(_MINI_INPUT_DIR, dest / "input")
    return dest


@pytest.fixture(scope="session")
def real_starcall_image():
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    prebuilt = os.environ.get("FISSEQ_TEST_IMAGE")
    if prebuilt:
        return prebuilt
    subprocess.run(
        # Built from the workspace root (fisseq-common and uv.lock live there).
        [
            "docker",
            "build",
            "-f",
            str(_PROJECT_ROOT / "Dockerfile"),
            "-t",
            _IMAGE_TAG,
            str(_PROJECT_ROOT.parents[1]),
        ],
        check=True,
        timeout=3600,
    )
    return _IMAGE_TAG


@pytest.fixture(scope="session")
def real_starcall_experiment(tmp_path_factory):
    """One starcall_workflow_dir + checkpoint shared by both tests, so
    starcall's expensive chain runs once (in local mode)."""
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    root = tmp_path_factory.mktemp("real_starcall")
    swd = _write_starcall_workflow_dir(root / "starcall-workflow")
    checkpoint_path = root / "checkpoint.pth"
    _write_tiny_checkpoint(checkpoint_path)
    return swd, checkpoint_path


@pytest.fixture(scope="session")
def real_starcall_local_run(
    real_starcall_image, real_starcall_experiment, tmp_path_factory
):
    """The from-raw local-mode run, shared: test_real_starcall_local checks
    it, and test_real_starcall_profile_mode builds on its starcall outputs."""
    swd, checkpoint_path = real_starcall_experiment
    pipeline_dir, result = _run_real_pipeline(
        tmp_path_factory.mktemp("real_starcall_local"),
        real_starcall_image,
        swd,
        checkpoint_path,
    )
    return swd, checkpoint_path, pipeline_dir, result


def _run_real_pipeline(
    tmp_path: Path,
    image: str,
    swd: Path,
    checkpoint_path: Path,
    timeout: int = 3600,
    **extra_params,
) -> tuple[Path, subprocess.CompletedProcess]:
    """The outer pipeline under Docker (nextflow.config's default), nested
    starcall running inside BUILD_CELL_IMAGES' container, stopping after
    EMBED_CELLS."""
    pipeline_dir = tmp_path / "pipeline"
    pipeline_dir.mkdir()
    params = yaml.safe_load((_PROJECT_ROOT / "params.yaml").read_text())
    params["experiments"] = [
        {
            "batch_stem": "lmna_t3",
            "starcall_workflow_dir": str(swd),
            "wells": [_MINI_WELL],
        }
    ]
    params_file = tmp_path / "params.yaml"
    params_file.write_text(yaml.safe_dump(params))

    start = time.monotonic()
    result = _run_nextflow(
        pipeline_dir,
        checkpoint_path,
        params_file=params_file,
        profile=None,  # nextflow.config's default: Docker
        timeout=timeout,
        extra_params={
            "container_image": image,
            "window": _WINDOW,
            "embeddings_only": "true",
            # Every image here is ~512 px, so two nested jobs at once --
            # even both segmentation models -- fit in well under 8GB.
            "snakemake_cores": 2,
            # Docker's --gpus fails outright on a GPU-less host.
            "starcall_gpu": "false",
            **extra_params,
        },
    )
    print(f"real-starcall run took {time.monotonic() - start:.0f}s")
    return pipeline_dir, result


def _assert_cells_embedded(pipeline_dir: Path, result: subprocess.CompletedProcess):
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Error is ignored" not in result.stdout, output

    cell_table = pl.read_parquet(
        pipeline_dir / "cell_images" / "lmna_t3" / "cell_table.parquet"
    )
    assert cell_table.height > 0
    assert cell_table.columns[: len(CELL_META_SCHEMA)] == list(CELL_META_SCHEMA)

    embeddings = pl.read_parquet(
        pipeline_dir / "embeddings" / "lmna_t3" / "embeddings.parquet"
    )
    assert embeddings.height == cell_table.height
    assert any(c.startswith("emb_") for c in embeddings.columns)
    meta_cols = list(CELL_METADATA_SCHEMA)
    assert embeddings.columns[: len(meta_cols)] == meta_cols
    return cell_table


@pytest.mark.container
def test_image_path_has_conda_after_the_venv(real_starcall_image):
    """A starcall child job re-enters the image with the image's own PATH,
    and --use-conda shells out to a bare `conda` there. Bare `python` must
    still be the venv's."""
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            real_starcall_image,
            "/bin/sh",
            "-c",
            "command -v conda && command -v python",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    assert result.stdout.split() == [
        "/opt/conda/bin/conda",
        "/opt/fisseqmono/.venv/bin/python",
    ]


@pytest.mark.container
def test_image_has_cp4_cellprofiler(real_starcall_image):
    """run_cellprofiler's `conda: 'cp4'` is a named env, which --use-conda
    only activates, never creates: the image has to ship it. Activated the
    way snakemake does in a child job. Neither real-starcall run below has
    cp_features, so this is the only check that CellProfiler can start."""
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            real_starcall_image,
            "/bin/bash",
            "-c",
            "source /opt/conda/bin/activate cp4 && cellprofiler --version",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "4.2.4" in result.stdout + result.stderr


@pytest.mark.container
def test_real_starcall_local(real_starcall_local_run):
    """Real starcall, local mode: every starcall rule, and make_cell_shard
    and make_well_shards, run inside BUILD_CELL_IMAGES' own container,
    through snakemake/Snakefile (the image's pinned starcall Snakefile plus
    our rules), from raw input (the tile grid, the fixture config.yaml's
    sequencing_grid_size, needs no pre-existing tile directories)."""
    swd, _, pipeline_dir, result = real_starcall_local_run
    _assert_cells_embedded(pipeline_dir, result)

    grid_dir = swd / "phenotyping" / f"{_MINI_WELL}_grid1"
    shard_dir = grid_dir / f"cells_raw_shards_{_WINDOW}_{_SHARD_DIR_SUFFIX}"
    assert [p.name for p in shard_dir.iterdir()] == [
        f"well_{_MINI_WELL.removeprefix('well')}_shard_000000.tar.gz"
    ]
    # The tile shard is temp(), so snakemake deleted it once the well's
    # shards were packed; make_cell_shard stitches the tile in memory, so
    # starcall's temp() raw_pt.tif is never written for it -- see
    # docs/architecture.md decision 17.
    tile_dir = grid_dir / _MINI_TILE
    assert not (tile_dir / f"cells_raw_shard_{_WINDOW}.tar").exists()
    assert not (tile_dir / "raw_pt.tif").exists()


@pytest.mark.container
def test_shard_matches_starcall_stitched_tile(
    real_starcall_image, real_starcall_local_run
):
    """make_cell_shard stitches the tile's image and mask itself, in memory,
    with starcall's stitch_well_section/stitch_segmentation_section. Its
    samples must equal a shard cut from the raw_pt.tif / cells_mask.tif
    starcall's own stitch_tile_pt / stitch_tile_segmentation write, crop
    for crop."""
    swd, _, pipeline_dir, _ = real_starcall_local_run
    if not (pipeline_dir / "cell_images" / "lmna_t3" / "cell_table.parquet").exists():
        pytest.skip("the local-mode run failed -- see test_real_starcall_local")
    grid_dir = swd / "phenotyping" / f"{_MINI_WELL}_grid1"
    tile_dir = grid_dir / _MINI_TILE
    starcall_tifs = [tile_dir / "raw_pt.tif", tile_dir / "cells_mask.tif"]
    (reads_csv,) = (swd / "sequencing" / f"{_MINI_WELL}_grid1" / _MINI_TILE).glob(
        "cells_reads*.csv"
    )

    try:
        # starcall's own Snakefile alone; --notemp keeps the two temp() tifs.
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-u",
                f"{os.getuid()}:{os.getgid()}",
                "-e",
                "HOME=/tmp",
                "-e",
                "XDG_CACHE_HOME=/tmp",
                "-v",
                f"{swd}:{swd}",
                real_starcall_image,
                "/opt/conda/envs/ops/bin/snakemake",
                "--snakefile",
                "/opt/fisseq-embeddings-pipeline/starcall-workflow/workflow/Snakefile",
                "--directory",
                str(swd),
                "--cores",
                "2",
                "--notemp",
                "--rerun-triggers",
                "mtime",
                "--",
                *map(str, starcall_tifs),
            ],
            check=True,
            timeout=1800,
        )
        expected_tar = swd / "expected_shard.tar"
        write_tile_shard(
            TileShardConfig(
                output_dir=str(swd / "expected_shard_log"),
                image_tif=str(starcall_tifs[0]),
                mask_tif=str(starcall_tifs[1]),
                segmentation_csv=str(tile_dir / "cells.csv"),
                reads_csv=str(reads_csv),
                well=_MINI_WELL,
                tile=_MINI_TILE,
                window=_WINDOW,
                output_tar=str(expected_tar),
            )
        )
    finally:
        for path in starcall_tifs:
            path.unlink(missing_ok=True)

    (packed,) = (grid_dir / f"cells_raw_shards_{_WINDOW}_{_SHARD_DIR_SUFFIX}").glob(
        "*.tar.gz"
    )
    expected = list(wds.WebDataset(str(expected_tar), shardshuffle=False).decode())
    actual = list(wds.WebDataset(str(packed), shardshuffle=False).decode())
    assert len(actual) == len(expected) > 0
    for want, got in zip(expected, actual):
        assert got["__key__"] == want["__key__"]
        np.testing.assert_array_equal(got["crop.npy"], want["crop.npy"])
        np.testing.assert_array_equal(got["mask.npy"], want["mask.npy"])
        assert got["meta.json"] == want["meta.json"]


_FAKE_RUNTIME = """#!/bin/sh
# Stands in for apptainer on a compute node. The job already runs inside the
# pipeline image here (the fake "cluster" backgrounds it inside
# BUILD_CELL_IMAGES' own container), so check what the jobscript passed
# and run the job as the real runtime would.
#   exec --bind SRC:DST,... IMAGE /bin/sh -c SCRIPT_TEXT JOBSCRIPT
[ "$1" = exec ] || { echo "fake runtime: expected 'exec', got $1" >&2; exit 90; }
[ "$2" = --bind ] || { echo "fake runtime: expected --bind, got $2" >&2; exit 91; }
for pair in $(echo "$3" | tr ',' ' '); do
    [ -e "${pair%%:*}" ] || { echo "fake runtime: bind source missing: $pair" >&2; exit 92; }
done
echo "entered $4 for $8" >> "$(dirname "$0")/fake_runtime.log"
shift 4
exec "$@"
"""


@pytest.mark.container
def test_real_starcall_profile_mode(
    real_starcall_image, real_starcall_local_run, tmp_path
):
    """Real starcall under a starcall_profile: the nested snakemake 7
    submits each starcall job through the profile's `cluster:` command and
    our --jobscript, which re-enters starcall_job_image.

    The "cluster" is `sh` backgrounding the jobscript, and the container
    runtime is a fake that validates the jobscript's arguments and then
    runs the job in place -- the job is already inside the image, since the
    submit command runs inside BUILD_CELL_IMAGES' container. That exercises
    snakemake's real profile/--jobscript handling and our template's
    formatting, guard and bind list end to end; the one thing only a real
    cluster can check is apptainer itself re-entering the .sif on a node.

    Builds on the local-mode run, re-submitting only the last few cheap
    per-tile jobs: the fake cluster has no status command, so a job killed
    outright (say, out of memory) would never report back and the run
    would hang rather than fail.
    """
    swd, checkpoint_path, local_dir, _ = real_starcall_local_run
    if not (local_dir / "cell_images" / "lmna_t3" / "cell_table.parquet").exists():
        pytest.skip("the local-mode run failed -- see test_real_starcall_local")
    # Remove the tile's cell table and the well's shards, and let
    # mtime-based rerun rebuild them (and only them) through the "cluster"
    # -- make_cell_shard and make_well_shards included.
    grid_dir = swd / "phenotyping" / f"{_MINI_WELL}_grid1"
    tile_dir = grid_dir / _MINI_TILE
    shard_dir = grid_dir / f"cells_raw_shards_{_WINDOW}_{_SHARD_DIR_SUFFIX}"
    (tile_dir / "cells.csv").unlink(missing_ok=True)
    shutil.rmtree(shard_dir, ignore_errors=True)

    fake_runtime = swd / "fake_apptainer"
    fake_runtime.write_text(_FAKE_RUNTIME)
    fake_runtime.chmod(0o755)
    profile_dir = swd / "fake_cluster_profile"
    profile_dir.mkdir(exist_ok=True)
    (profile_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                # snakemake appends the jobscript path; print a job id first.
                "cluster": 'sh -c \'sh "$0" > "$0.out" 2>&1 & echo $!\'',
                "jobs": 1,
                "latency-wait": 30,
            }
        )
    )

    pipeline_dir, result = _run_real_pipeline(
        tmp_path,
        real_starcall_image,
        swd,
        checkpoint_path,
        starcall_profile=profile_dir,
        starcall_job_image="/images/pipeline.sif",
        starcall_container_bin=fake_runtime,
        timeout=1200,
    )
    _assert_cells_embedded(pipeline_dir, result)
    assert len(list(shard_dir.glob("*.tar.gz"))) == 1
    assert not (tile_dir / "raw_pt.tif").exists()

    log = swd / "fake_runtime.log"
    assert log.exists(), result.stdout
    assert "entered /images/pipeline.sif" in log.read_text()
