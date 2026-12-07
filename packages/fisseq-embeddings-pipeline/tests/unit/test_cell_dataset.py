"""Tests for cell_dataset.py: reading starcall's per-well cell dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import webdataset as wds

from fisseq_embeddings_pipeline.cell_dataset import (
    first_sample_meta,
    sample_tuple,
    shard_urls,
    write_cell_dataset,
)

CROP = 8


def _sample(row: int, well: str = "well1", mask_channels=("cell", "nucleus"), **meta):
    """One cell, as starcall's make_cell_webdataset writes it."""
    mask = np.zeros((len(mask_channels), CROP, CROP), dtype=np.uint8)
    mask[list(mask_channels).index("cell"), : CROP // 2] = 1
    return {
        "image": np.full((2, CROP, CROP), row, dtype=np.uint16),
        "mask": mask,
        "meta": {
            "well": well,
            "table": f"{well}_grid.cellprofiler_p.cells_full.csv",
            "table_row": row,
            "cell_index": row + 1,
            "tile_index": 0,
            "crop_size": CROP,
            "channels": ["DAPI", "GFP"],
            "mask_channels": list(mask_channels),
            "upBarcode": f"bc{row}",
            **meta,
        },
    }


def _decoded(directory: Path) -> list[dict]:
    return list(wds.WebDataset(shard_urls(directory), shardshuffle=False).decode())


def test_shard_urls_lists_tar_and_tar_gz_shards_in_name_order(tmp_path: Path):
    for name in ("b-000001.tar", "b-000000.tar.gz", "notes.txt"):
        (tmp_path / name).touch()

    assert [Path(u).name for u in shard_urls(tmp_path)] == [
        "b-000000.tar.gz",
        "b-000001.tar",
    ]


@pytest.mark.parametrize("make_dir", [True, False])
def test_shard_urls_raises_without_shards(tmp_path: Path, make_dir: bool):
    directory = tmp_path / "ds"
    if make_dir:
        directory.mkdir()
    with pytest.raises(ValueError, match="holds no shards"):
        shard_urls(directory)


def test_write_cell_dataset_names_shards_and_keys_like_starcall(tmp_path: Path):
    directory = tmp_path / "well1_cell_crops_p_8"
    shards = write_cell_dataset(directory, [_sample(i) for i in range(3)], maxcount=2)

    assert [p.name for p in shards] == [
        "well1_cell_crops_p_8-000000.tar",
        "well1_cell_crops_p_8-000001.tar",
    ]
    assert [s["__key__"] for s in _decoded(directory)] == [
        "well1_1",
        "well1_2",
        "well1_3",
    ]


def test_first_sample_meta_reads_the_first_samples_json(tmp_path: Path):
    write_cell_dataset(tmp_path / "ds", [_sample(i, well="B03") for i in range(2)])

    meta = first_sample_meta(tmp_path / "ds")

    assert meta["well"] == "B03"
    assert meta["table_row"] == 0


def test_first_sample_meta_skips_an_empty_first_shard(tmp_path: Path):
    directory = tmp_path / "ds"
    directory.mkdir()
    with wds.TarWriter(str(directory / "ds-000000.tar")):
        pass
    write_cell_dataset(directory / "later", [_sample(5)])
    (directory / "later" / "later-000000.tar").rename(directory / "ds-000001.tar")

    assert first_sample_meta(directory)["table_row"] == 5


def test_first_sample_meta_raises_without_samples(tmp_path: Path):
    directory = tmp_path / "ds"
    directory.mkdir()
    with wds.TarWriter(str(directory / "ds-000000.tar")):
        pass

    with pytest.raises(ValueError, match="holds no samples"):
        first_sample_meta(directory)


def test_first_sample_meta_raises_on_a_json_without_the_fields_read(tmp_path: Path):
    sample = _sample(0)
    del sample["meta"]["table_row"]
    write_cell_dataset(tmp_path / "ds", [sample])

    with pytest.raises(ValueError, match="no table_row"):
        first_sample_meta(tmp_path / "ds")


@pytest.mark.parametrize(
    "mask_channels", [("cell", "nucleus"), ("nucleus", "cell"), ("cell",)]
)
def test_sample_tuple_keeps_the_cell_mask_plane(tmp_path: Path, mask_channels):
    write_cell_dataset(tmp_path / "ds", [_sample(3, mask_channels=mask_channels)])

    key, image, mask, meta = sample_tuple(_decoded(tmp_path / "ds")[0], CROP)

    assert key == "well1_4"
    assert image.shape == (2, CROP, CROP)
    assert mask.shape == (CROP, CROP)
    assert mask[: CROP // 2].all() and not mask[CROP // 2 :].any()
    assert meta["table_row"] == 3


def test_sample_tuple_raises_without_a_cell_mask(tmp_path: Path):
    write_cell_dataset(tmp_path / "ds", [_sample(0, mask_channels=("cell",))])
    sample = _decoded(tmp_path / "ds")[0]
    sample["json"]["mask_channels"] = ["nucleus"]

    with pytest.raises(ValueError, match="no 'cell' mask"):
        sample_tuple(sample, CROP)


def test_sample_tuple_raises_on_another_crop_size(tmp_path: Path):
    write_cell_dataset(tmp_path / "ds", [_sample(0)])

    with pytest.raises(ValueError, match="cell_dino_crop_size is 16"):
        sample_tuple(_decoded(tmp_path / "ds")[0], 16)
