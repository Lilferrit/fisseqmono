"""Tests for concat_embeddings -- CONCAT_EMBEDDINGS, which stacks EMBED_CELLS'
per-well tables into the experiment's embeddings.parquet and joins each cell's
meta_* columns on from BUILD_CELL_METADATA."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from fisseq_embeddings_pipeline.concat_embeddings import (
    concat_embeddings,
    well_tables,
)
from fisseq_embeddings_pipeline.utils.cell_table import (
    CELL_KEY_SCHEMA,
    CELL_METADATA_SCHEMA,
)

EMB = ["emb_0000", "emb_0001", "emb_0002"]


def _well_table(path: Path, well: str, rows: list[int], n_dims: int = 3) -> Path:
    """One well's EMBED_CELLS output: CELL_KEY_SCHEMA, then emb_*."""
    if not rows:
        frame = pl.DataFrame(schema=CELL_KEY_SCHEMA)
    else:
        frame = pl.DataFrame(
            {
                "meta_batch": ["batch1"] * len(rows),
                "meta_well": [well] * len(rows),
                "meta_cell_index": rows,
                **{f"emb_{d:04d}": [float(r + d) for r in rows] for d in range(n_dims)},
            },
            schema_overrides=CELL_KEY_SCHEMA,
        )
    frame.write_parquet(path)
    return path


def _metadata(path: Path, cells: dict[str, int]) -> Path:
    """BUILD_CELL_METADATA's metadata.parquet: ``cells[well]`` rows per well."""
    rows = [
        {
            "meta_batch": "batch1",
            "meta_well": well,
            "meta_cell_index": i,
            "meta_barcode": f"{well}_bc{i}",
            "meta_aa_changes": "WT" if i % 2 else "M1K",
            "meta_edit_distance": 0,
        }
        for well, n in cells.items()
        for i in range(n)
    ]
    pl.DataFrame(rows, schema=CELL_METADATA_SCHEMA).write_parquet(path)
    return path


def test_well_tables_are_in_natural_order(tmp_path: Path):
    for i in (10, 2, 1):
        _well_table(tmp_path / f"embeddings_{i}.parquet", f"well{i}", [0])

    assert [p.name for p in well_tables(str(tmp_path))] == [
        "embeddings_1.parquet",
        "embeddings_2.parquet",
        "embeddings_10.parquet",
    ]


def test_well_tables_requires_at_least_one(tmp_path: Path):
    with pytest.raises(ValueError, match="no \\*.parquet"):
        well_tables(str(tmp_path))


def test_concat_stacks_every_well_and_joins_its_metadata(tmp_path: Path):
    """Every cell gets its own well's row: the cell index alone recurs across
    wells."""
    paths = [
        _well_table(tmp_path / "embeddings_1.parquet", "well1", [1, 0]),
        _well_table(tmp_path / "embeddings_2.parquet", "well2", [0, 1, 2]),
    ]
    metadata = _metadata(tmp_path / "metadata.parquet", {"well1": 2, "well2": 3})

    out = concat_embeddings(paths, str(metadata)).collect()

    assert out.columns == [*CELL_METADATA_SCHEMA, *EMB]
    assert out.schema == pl.Schema(
        {**CELL_METADATA_SCHEMA, **dict.fromkeys(EMB, pl.Float64)}
    )
    assert out["meta_well"].to_list() == ["well1"] * 2 + ["well2"] * 3
    # EMBED_CELLS' row order, not the metadata's.
    assert out["meta_barcode"].to_list() == [
        "well1_bc1",
        "well1_bc0",
        "well2_bc0",
        "well2_bc1",
        "well2_bc2",
    ]
    assert out["emb_0000"].to_list() == [1.0, 0.0, 0.0, 1.0, 2.0]


def test_concat_leaves_out_cells_missing_from_either_side(tmp_path: Path):
    """An embedded cell with no cell table row (row 5), and a row with no crop
    (row 1): neither is in embeddings.parquet."""
    paths = [_well_table(tmp_path / "embeddings_1.parquet", "well1", [0, 2, 5])]
    metadata = _metadata(tmp_path / "metadata.parquet", {"well1": 3})

    out = concat_embeddings(paths, str(metadata)).collect()

    assert out["meta_cell_index"].to_list() == [0, 2]


def test_concat_keeps_an_empty_wells_place(tmp_path: Path):
    """A well with no cells has no emb_* columns; it adds no rows, and the
    other wells' columns come through whichever well is first."""
    paths = [
        _well_table(tmp_path / "embeddings_1.parquet", "well1", []),
        _well_table(tmp_path / "embeddings_2.parquet", "well2", [0, 1]),
    ]
    metadata = _metadata(tmp_path / "metadata.parquet", {"well2": 2})

    out = concat_embeddings(paths, str(metadata)).collect()

    assert out.height == 2
    assert out.columns == [*CELL_METADATA_SCHEMA, *EMB]


def test_concat_of_only_empty_wells_is_the_bare_schema(tmp_path: Path):
    paths = [_well_table(tmp_path / "embeddings_1.parquet", "well1", [])]
    metadata = _metadata(tmp_path / "metadata.parquet", {})

    out = concat_embeddings(paths, str(metadata)).collect()

    assert out.height == 0
    assert out.schema == pl.Schema(CELL_METADATA_SCHEMA)


def test_main_runs_via_cli(tmp_path: Path):
    wells = tmp_path / "wells"
    wells.mkdir()
    _well_table(wells / "embeddings_1.parquet", "well1", [0, 1, 7])
    _well_table(wells / "embeddings_2.parquet", "well2", [0])
    metadata = _metadata(tmp_path / "metadata.parquet", {"well1": 3, "well2": 2})
    output_dir = tmp_path / "out"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fisseq_embeddings_pipeline.concat_embeddings",
            f"output_dir={output_dir}",
            f"inputs_dir={wells}",
            f"metadata={metadata}",
            "random_seed=0",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    out = pl.read_parquet(output_dir / "embeddings.parquet")
    assert out["meta_well"].to_list() == ["well1", "well1", "well2"]
    log = result.stdout + result.stderr
    assert "1 embedded cell(s) have no row in the cell table" in log
    assert "2 of the cell table's 5 cell(s) have no crop" in log
