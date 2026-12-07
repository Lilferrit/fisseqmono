"""Tests for build_cell_table.py -- BUILD_CELL_TABLE, which reads each well's
starcall cell table CSV into the experiment's cell_table.parquet."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from fisseq_embeddings_pipeline.build_cell_table import (
    BuildCellTableConfig,
    build_cell_table,
)
from fisseq_embeddings_pipeline.cell_dataset import write_cell_dataset
from fisseq_embeddings_pipeline.utils.cell_table import CELL_META_SCHEMA

CROP = 4


def _celltable(path: Path, aa_changes: list, index_start: int = 1, **renames) -> Path:
    """A starcall cells_full.csv, written the way starcall writes it
    (``DataFrame.to_csv()``: an unnamed index first), with bookkeeping and
    reads columns this stage must not read."""
    n = len(aa_changes)
    frame = pd.DataFrame(
        {
            "bbox_x1": np.arange(n, dtype=float),
            "read_0": ["ACGT"] * n,
            "upBarcode": [f"bc{i}" for i in range(n)],
            "aaChanges": aa_changes,
            # pandas writes an integer column with gaps as floats.
            "editDistance": [0.0 if i % 2 else 1.0 for i in range(n)],
            "ObjectNumber": np.arange(1, n + 1),
            "AreaShape_Area": np.arange(n, dtype=float) * 10,
            "Mean_Nuclei_Intensity_MeanIntensity_DAPI": np.full(n, 0.5),
        },
        index=pd.RangeIndex(index_start, index_start + n),
    ).rename(columns=renames)
    frame.to_csv(path)
    return path


def _celldataset(path: Path, well: str, table: str) -> Path:
    write_cell_dataset(
        path,
        [
            {
                "image": np.zeros((1, CROP, CROP), dtype=np.uint16),
                "mask": np.ones((1, CROP, CROP), dtype=np.uint8),
                "meta": {
                    "well": well,
                    "table": table,
                    "table_row": 0,
                    "cell_index": 1,
                    "crop_size": CROP,
                    "mask_channels": ["cell"],
                },
            }
        ],
    )
    return path


def _well(tmp_path: Path, well: str, aa_changes: list, **renames) -> tuple[str, str]:
    table = _celltable(
        tmp_path / f"{well}_grid.cellprofiler_p.cells_full.csv", aa_changes, **renames
    )
    dataset = _celldataset(tmp_path / f"{well}_cell_crops_p_{CROP}", well, table.name)
    return str(table), str(dataset)


def _cfg(wells: list[tuple[str, str]], **overrides) -> BuildCellTableConfig:
    return BuildCellTableConfig(
        celltables=[t for t, _ in wells],
        celldatasets=[d for _, d in wells],
        **overrides,
    )


def test_cell_index_is_the_row_in_the_wells_csv(tmp_path: Path):
    """Not starcall's own index (here starting at 7): the row, which is what the
    cell dataset's table_row points at."""
    table = _celltable(tmp_path / "t.csv", ["WT", "M1K", "WT"], index_start=7)
    dataset = _celldataset(tmp_path / "ds", "well1", "t.csv")

    out = build_cell_table(_cfg([(str(table), str(dataset))]))

    assert out.columns == list(CELL_META_SCHEMA)
    assert out.schema == pl.Schema(CELL_META_SCHEMA)
    assert out["meta_cell_index"].to_list() == [0, 1, 2]
    assert out["meta_well"].to_list() == ["well1"] * 3
    assert out["meta_barcode"].to_list() == ["bc0", "bc1", "bc2"]
    assert out["meta_edit_distance"].to_list() == [1, 0, 1]


def test_wells_stack_in_order_each_named_by_its_cell_dataset(tmp_path: Path):
    wells = [
        _well(tmp_path, "B02", ["WT", "M1K"]),
        _well(tmp_path, "A01", ["WT"]),
    ]

    out = build_cell_table(_cfg(wells))

    assert out["meta_well"].to_list() == ["B02", "B02", "A01"]
    assert out["meta_cell_index"].to_list() == [0, 1, 0]


def test_wildtype_label_is_relabelled_and_variant_class_derived(tmp_path: Path):
    wells = [_well(tmp_path, "well1", ["silent", "M1K", None])]

    out = build_cell_table(_cfg(wells, wt_label="silent"))

    assert out["meta_aa_changes"].to_list() == ["WT", "M1K", None]
    assert out["meta_variant_class"].to_list()[0] == "WT"
    assert out["meta_variant_class"].to_list()[2] is None


def test_genotype_column_names_are_per_experiment(tmp_path: Path):
    wells = [
        _well(
            tmp_path,
            "well1",
            ["WT"],
            upBarcode="barcode",
            aaChanges="aa",
            editDistance="dist",
        )
    ]

    with pytest.raises(ValueError, match="barcode_col_name"):
        build_cell_table(_cfg(wells))
    out = build_cell_table(
        _cfg(
            wells,
            barcode_col_name="barcode",
            aa_changes_col_name="aa",
            edit_distance_col_name="dist",
        )
    )
    assert out["meta_barcode"].to_list() == ["bc0"]


def test_features_only_with_cp_features(tmp_path: Path):
    wells = [_well(tmp_path, "well1", ["WT", "M1K"])]

    assert build_cell_table(_cfg(wells)).columns == list(CELL_META_SCHEMA)
    out = build_cell_table(_cfg(wells, cp_features=True))
    assert out.columns == [
        *CELL_META_SCHEMA,
        "AreaShape_Area",
        "Mean_Nuclei_Intensity_MeanIntensity_DAPI",
    ]
    assert out["AreaShape_Area"].to_list() == [0.0, 10.0]


def test_feature_pattern_picks_the_features(tmp_path: Path):
    wells = [_well(tmp_path, "well1", ["WT"])]

    out = build_cell_table(_cfg(wells, cp_features=True, feature_pattern=r"^Area\w+$"))

    assert out.columns == [*CELL_META_SCHEMA, "AreaShape_Area"]


def test_two_datasets_of_one_well_are_an_error(tmp_path: Path):
    wells = []
    for run in ("a", "b"):
        (tmp_path / run).mkdir()
        wells.append(_well(tmp_path / run, "well1", ["WT"]))

    with pytest.raises(ValueError, match="are both well 'well1'"):
        build_cell_table(_cfg(wells))


def test_tables_and_datasets_must_pair_up(tmp_path: Path):
    table, dataset = _well(tmp_path, "well1", ["WT"])

    with pytest.raises(ValueError, match="one celldataset per celltable"):
        build_cell_table(BuildCellTableConfig(celltables=[table], celldatasets=[]))
    with pytest.raises(ValueError, match="one celldataset per celltable"):
        build_cell_table(BuildCellTableConfig())


def test_a_dataset_indexing_another_table_is_warned_about(tmp_path: Path, caplog):
    table = _celltable(tmp_path / "well1_table.csv", ["WT"])
    dataset = _celldataset(tmp_path / "ds", "well1", "well2_table.csv")

    with caplog.at_level(logging.WARNING):
        build_cell_table(_cfg([(str(table), str(dataset))]))

    assert "well2_table.csv" in caplog.text


def test_main_runs_via_cli(tmp_path: Path):
    """The way BUILD_CELL_TABLE calls it: Hydra lists of the staged paths, and
    PLAN_EXPERIMENTS' quoted overrides (a regex included)."""
    wells = [_well(tmp_path, "well1", ["silent"]), _well(tmp_path, "well2", ["M1K"])]
    output_dir = tmp_path / "out"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fisseq_embeddings_pipeline.build_cell_table",
            f"output_dir={output_dir}",
            f"celltables=[{','.join(t for t, _ in wells)}]",
            f"celldatasets=[{','.join(d for _, d in wells)}]",
            "cp_features=true",
            "feature_pattern='^AreaShape_\\w+$'",
            "wt_label='silent'",
            "random_seed=0",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    out = pl.read_parquet(output_dir / "cell_table.parquet")
    assert out["meta_well"].to_list() == ["well1", "well2"]
    assert out["meta_aa_changes"].to_list() == ["WT", "M1K"]
    assert out.columns[-1] == "AreaShape_Area"
