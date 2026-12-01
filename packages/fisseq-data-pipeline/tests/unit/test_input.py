from __future__ import annotations

import pathlib
from unittest.mock import patch

import polars as pl
import pytest
import yaml
from omegaconf import OmegaConf

import fisseq_data_pipeline.input as m
from fisseq_data_pipeline.input import (
    InputStageConfig,
    load_and_concat,
    load_and_tag,
    load_feature_patterns,
    select_output_columns,
)

# ---------------------------------------------------------------------------
# load_and_tag / load_and_concat
# ---------------------------------------------------------------------------


def _identity(n, **features):
    """n rows of the three identity columns, plus ``features``."""
    return {
        "upBarcode": [f"bc{i}" for i in range(n)],
        "aaChanges": ["M1K"] * n,
        "editDistance": [0] * n,
        **features,
    }


def test_load_and_tag_parquet_adds_origin_columns(tmp_path):
    p = tmp_path / "cells.parquet"
    pl.DataFrame(_identity(2)).write_parquet(p)

    result = load_and_tag(str(p)).collect()

    assert result["origin_file"].to_list() == [str(p), str(p)]
    assert result["origin_row_idx"].to_list() == [0, 1]


def test_load_and_tag_rejects_unsupported_extension(tmp_path):
    p = tmp_path / "cells.txt"
    p.write_text("aaChanges\nWT\n")

    with pytest.raises(ValueError):
        load_and_tag(str(p)).collect()


# starcall's merged cell table: unnamed index, segmentation and reads columns (sparse,
# strings), the barcode map's identity columns, CellProfiler bookkeeping and measurements.
_STARCALL_CSV = """\
,bbox_x1,read_0,barcode_matches_0,upBarcode,aaChanges,editDistance,ImageNumber,Cells_Location_Center_X,Metadata_Well,Cells_AreaShape_Area,Nuclei_Intensity_MeanIntensity_DAPI
1,10,ACGT,bcA;bcB,bcA,WT,0.0,1,3.5,A1,100.0,inf
2,,,,bcB,M1K,,1,4.5,A1,,2.0
3,30.5,TTTT,bcC,bcC,M1K,1.0,1,5.5,A1,300.0,nan
"""


def test_load_and_tag_csv_reads_only_identity_and_feature_columns(tmp_path):
    p = tmp_path / "cells.csv"
    p.write_text(_STARCALL_CSV)

    result = load_and_tag(str(p)).collect()

    assert dict(result.schema) == (
        {
            "upBarcode": pl.String,
            "aaChanges": pl.String,
            "editDistance": pl.Float64,
            "Cells_AreaShape_Area": pl.Float64,
            "Nuclei_Intensity_MeanIntensity_DAPI": pl.Float64,
            "origin_row_idx": pl.UInt32,
            "origin_file": pl.String,
        }
    )
    assert result["editDistance"].to_list() == [0.0, None, 1.0]
    assert result["Nuclei_Intensity_MeanIntensity_DAPI"].to_list() == [None, 2.0, None]


def test_load_and_tag_custom_feature_pattern(tmp_path):
    p = tmp_path / "cells.csv"
    p.write_text(_STARCALL_CSV)

    result = load_and_tag(str(p), feature_pattern="^Cells_").collect()

    # Cells_Location_Center_X matches now; Nuclei_* doesn't.
    assert "Cells_Location_Center_X" in result.columns
    assert "Cells_AreaShape_Area" in result.columns
    assert "Nuclei_Intensity_MeanIntensity_DAPI" not in result.columns


def test_load_and_tag_csv_non_numeric_feature_raises(tmp_path):
    p = tmp_path / "cells.csv"
    p.write_text("upBarcode,aaChanges,editDistance,Cells_AreaShape_Area\nbc,WT,0,big\n")

    with pytest.raises(pl.exceptions.ComputeError):
        load_and_tag(str(p)).collect()


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_load_and_tag_missing_identity_column_raises(tmp_path, suffix):
    p = tmp_path / f"cells{suffix}"
    df = pl.DataFrame({"upBarcode": ["a"], "aaChanges": ["WT"]})
    df.write_csv(p) if suffix == ".csv" else df.write_parquet(p)

    with pytest.raises(ValueError, match="editDistance"):
        load_and_tag(str(p))


def test_load_and_tag_parquet_selects_and_casts_features(tmp_path):
    p = tmp_path / "cells.parquet"
    pl.DataFrame(
        _identity(
            2,
            Cells_AreaShape_Area=pl.Series([1, 2], dtype=pl.UInt16),
            bbox_x1=[1, 2],
            Metadata_Well=["A1", "A1"],
        )
    ).write_parquet(p)

    result = load_and_tag(str(p)).collect()

    assert result.schema["Cells_AreaShape_Area"] == pl.Float64
    assert "bbox_x1" not in result.columns
    assert "Metadata_Well" not in result.columns


def test_load_and_concat_sums_row_counts(tmp_path):
    p1 = tmp_path / "a.parquet"
    p2 = tmp_path / "b.parquet"
    pl.DataFrame(_identity(2)).write_parquet(p1)
    pl.DataFrame(_identity(1)).write_parquet(p2)

    result = load_and_concat([str(p1), str(p2)]).collect()

    assert result.shape[0] == 3


def test_load_and_concat_null_fills_missing_columns(tmp_path):
    p1 = tmp_path / "a.parquet"
    p2 = tmp_path / "b.parquet"
    pl.DataFrame(_identity(2, Cells_AreaShape_Area=[1.0, 2.0])).write_parquet(p1)
    pl.DataFrame(_identity(1, Nuclei_AreaShape_Area=[3.0])).write_parquet(p2)

    result = load_and_concat([str(p1), str(p2)]).collect()

    assert result.shape[0] == 3
    assert result["Cells_AreaShape_Area"].to_list() == [1.0, 2.0, None]
    assert result["Nuclei_AreaShape_Area"].to_list() == [None, None, 3.0]


def test_load_and_concat_mixes_csv_and_parquet_identity_dtypes(tmp_path):
    p1 = tmp_path / "a.csv"
    p2 = tmp_path / "b.parquet"
    p1.write_text(_STARCALL_CSV)
    pl.DataFrame(_identity(1)).write_parquet(p2)  # editDistance Int64

    result = select_output_columns(load_and_concat([str(p1), str(p2)])).collect()

    assert result["editDistance"].to_list() == [0, None, 1, 0]


# ---------------------------------------------------------------------------
# select_output_columns
# ---------------------------------------------------------------------------


def test_select_output_columns_keeps_identity_columns_unprefixed():
    lf = pl.DataFrame(
        {
            "upBarcode": ["bc1"],
            "aaChanges": ["M1K"],
            "editDistance": [0],
            "origin_file": ["f1"],
            "origin_row_idx": [0],
            "Cells_AreaShape_Area": [1.0],
        }
    ).lazy()

    result = select_output_columns(lf).collect()

    for col in ("upBarcode", "aaChanges", "editDistance"):
        assert col in result.columns


def _tagged_lf():
    return pl.DataFrame(
        {
            "upBarcode": ["bc1"],
            "aaChanges": ["M1K"],
            "editDistance": [0],
            "origin_file": ["f1"],
            "origin_row_idx": [0],
            "Cells_AreaShape_Area": [1.0],
            "Nuclei_Texture_Contrast": [2.0],
        }
    ).lazy()


def test_select_output_columns_no_duplicate_or_lost_columns():
    result = select_output_columns(_tagged_lf()).collect()

    assert len(result.columns) == len(set(result.columns))
    assert set(result.columns) == {
        "upBarcode",
        "aaChanges",
        "editDistance",
        "meta_origin_file",
        "meta_origin_row_idx",
        "Cells_AreaShape_Area",
        "Nuclei_Texture_Contrast",
    }
    for unprefixed in ("origin_file", "origin_row_idx"):
        assert unprefixed not in result.columns


def test_select_output_columns_allowlist_blocklist_ignore_metadata_columns():
    result = select_output_columns(
        _tagged_lf(), feature_allowlist=["Cells_*"]
    ).collect()

    assert "Cells_AreaShape_Area" in result.columns
    assert "Nuclei_Texture_Contrast" not in result.columns
    # metadata columns still present, correctly prefixed, unaffected by allowlist
    assert "meta_origin_file" in result.columns
    assert "meta_origin_row_idx" in result.columns


def test_select_output_columns_blocked_feature_not_recovered_via_meta_catchall():
    result = select_output_columns(
        _tagged_lf(), feature_blocklist=["Nuclei_Texture_*"]
    ).collect()

    assert "Nuclei_Texture_Contrast" not in result.columns
    assert "meta_Nuclei_Texture_Contrast" not in result.columns


# ---------------------------------------------------------------------------
# load_feature_patterns
# ---------------------------------------------------------------------------


def test_load_feature_patterns_strips_and_skips_blank_lines(tmp_path):
    p = tmp_path / "patterns.txt"
    p.write_text("Cells_AreaShape_*\n\n  Nuclei_Texture_*  \n\n")

    result = load_feature_patterns(str(p))

    assert result == ["Cells_AreaShape_*", "Nuclei_Texture_*"]


# ---------------------------------------------------------------------------
# select_output_columns — allowlist/blocklist
# ---------------------------------------------------------------------------


def _feature_lf():
    return pl.DataFrame(
        {
            "upBarcode": ["bc1"],
            "aaChanges": ["M1K"],
            "editDistance": [0],
            "Cells_AreaShape_Area": [1.0],
            "Cells_Intensity_Mean": [2.0],
            "Nuclei_Texture_Contrast": [3.0],
        }
    ).lazy()


def test_select_output_columns_allowlist_keeps_only_matches():
    result = select_output_columns(
        _feature_lf(), feature_allowlist=["Cells_AreaShape_*"]
    ).collect()

    assert "Cells_AreaShape_Area" in result.columns
    assert "Cells_Intensity_Mean" not in result.columns
    assert "Nuclei_Texture_Contrast" not in result.columns
    for col in ("upBarcode", "aaChanges", "editDistance"):
        assert col in result.columns


def test_select_output_columns_blocklist_drops_matches():
    result = select_output_columns(
        _feature_lf(), feature_blocklist=["Nuclei_Texture_*"]
    ).collect()

    assert "Cells_AreaShape_Area" in result.columns
    assert "Cells_Intensity_Mean" in result.columns
    assert "Nuclei_Texture_Contrast" not in result.columns


def test_select_output_columns_allowlist_then_blocklist():
    result = select_output_columns(
        _feature_lf(),
        feature_allowlist=["Cells_*"],
        feature_blocklist=["Cells_Intensity_*"],
    ).collect()

    assert "Cells_AreaShape_Area" in result.columns
    assert "Cells_Intensity_Mean" not in result.columns
    assert "Nuclei_Texture_Contrast" not in result.columns


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------


def _write_source(path, variants):
    rows = []
    for i, v in enumerate(variants):
        rows.append(
            {
                "upBarcode": f"bc{i}",
                "aaChanges": v,
                "editDistance": 0,
                "Cells_AreaShape_Area": float(i),
            }
        )
    df = pl.DataFrame(rows)
    if pathlib.Path(path).suffix.lower() == ".csv":
        df.write_csv(path)
    else:
        df.write_parquet(path)


def _write_config(path, source_path):
    sources = source_path if isinstance(source_path, list) else [source_path]
    config = {"input_paths": [str(p) for p in sources]}
    with open(path, "w") as f:
        yaml.safe_dump(config, f)


def _make_cfg(tmp_path, config_path, output_root=None):
    return OmegaConf.structured(
        InputStageConfig(
            output_dir=str(tmp_path / "out"),
            output_root=output_root,
            log_level="info",
            config_path=str(config_path),
        )
    )


def test_main_keeps_all_variants(tmp_path):
    source = tmp_path / "source.parquet"
    _write_source(source, ["M1K", "M2L", "M3Q"])
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, source)

    with patch("fisseq_data_pipeline.input.setup_logging"):
        m.main.__wrapped__(_make_cfg(tmp_path, config_path))

    result = pl.read_parquet(tmp_path / "out" / "output.parquet")
    assert set(result["aaChanges"].to_list()) == {"M1K", "M2L", "M3Q"}


def test_main_relabels_the_experiments_wt_label(tmp_path):
    source = tmp_path / "source.parquet"
    _write_source(source, ["silent", "M1K", "silent:tag"])
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, source)
    config = yaml.safe_load(config_path.read_text())
    config_path.write_text(yaml.safe_dump({**config, "wt_label": "silent"}))

    with patch("fisseq_data_pipeline.input.setup_logging"):
        m.main.__wrapped__(_make_cfg(tmp_path, config_path))

    result = pl.read_parquet(tmp_path / "out" / "output.parquet")
    assert result["aaChanges"].to_list() == ["WT", "M1K", "silent:tag"]


def test_main_output_root_names_output_file(tmp_path):
    source = tmp_path / "source.parquet"
    _write_source(source, ["M1K"] * 10)
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, source)

    with patch("fisseq_data_pipeline.input.setup_logging"):
        m.main.__wrapped__(_make_cfg(tmp_path, config_path, output_root="batch1"))

    assert (tmp_path / "out" / "batch1.output.parquet").exists()


def test_main_merges_multiple_sources(tmp_path):
    csv_path = tmp_path / "sources" / "a.csv"
    parquet_path = tmp_path / "sources" / "b.parquet"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    _write_source(csv_path, ["WT", "A1A"])
    _write_source(parquet_path, ["M1K", "M2L"])
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, [csv_path, parquet_path])

    with patch("fisseq_data_pipeline.input.setup_logging"):
        m.main.__wrapped__(_make_cfg(tmp_path, config_path))

    result = pl.read_parquet(tmp_path / "out" / "output.parquet")
    assert result.shape[0] == 4
    assert set(result["aaChanges"].to_list()) == {"WT", "A1A", "M1K", "M2L"}


# ---------------------------------------------------------------------------
# main() — feature_blocklist_file
# ---------------------------------------------------------------------------


def test_main_blocked_feature_absent_from_output(tmp_path):
    source = tmp_path / "source.parquet"
    rows = [
        {
            "upBarcode": f"bc{i}",
            "aaChanges": "M1K",
            "editDistance": 0,
            "Cells_AreaShape_Area": float(i),
            "Nuclei_Texture_Contrast": float(i),
        }
        for i in range(10)
    ]
    pl.DataFrame(rows).write_parquet(source)

    blocklist_file = tmp_path / "blocklist.txt"
    blocklist_file.write_text("Nuclei_Texture_*\n")

    config_path = tmp_path / "config.yaml"
    config = {
        "input_paths": [str(source)],
        "feature_blocklist_file": str(blocklist_file),
    }
    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)

    with patch("fisseq_data_pipeline.input.setup_logging"):
        m.main.__wrapped__(_make_cfg(tmp_path, config_path))

    result = pl.read_parquet(tmp_path / "out" / "output.parquet")
    assert "Cells_AreaShape_Area" in result.columns
    assert "Nuclei_Texture_Contrast" not in result.columns


# ---------------------------------------------------------------------------
# main() — feature_pattern
# ---------------------------------------------------------------------------


def test_main_starcall_csv_output_columns(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(_STARCALL_CSV)
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, source)

    with patch("fisseq_data_pipeline.input.setup_logging"):
        m.main.__wrapped__(_make_cfg(tmp_path, config_path))

    result = pl.read_parquet(tmp_path / "out" / "output.parquet")
    assert result.columns == [
        "Cells_AreaShape_Area",
        "Nuclei_Intensity_MeanIntensity_DAPI",
        "upBarcode",
        "editDistance",
        "aaChanges",
        "meta_origin_row_idx",
        "meta_origin_file",
    ]
    assert result["editDistance"].to_list() == [0, None, 1]


def test_main_feature_pattern_from_config(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(_STARCALL_CSV)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({"input_paths": [str(source)], "feature_pattern": r"^Nuclei_"})
    )

    with patch("fisseq_data_pipeline.input.setup_logging"):
        m.main.__wrapped__(_make_cfg(tmp_path, config_path))

    result = pl.read_parquet(tmp_path / "out" / "output.parquet")
    features = [c for c in result.columns if c.startswith(("Cells_", "Nuclei_"))]
    assert features == ["Nuclei_Intensity_MeanIntensity_DAPI"]


# ---------------------------------------------------------------------------
# per-experiment identity column names and dtypes
# ---------------------------------------------------------------------------


def test_select_output_columns_renames_and_casts_identity_columns():
    lf = pl.DataFrame(
        {
            "upBarcode": ["a", "b", "c"],
            "aa_changes": ["WT", "M1K", "M1K"],
            "edit_distance": [0.0, None, 1.0],
            "Cells_Area": [1.0, 2.0, 3.0],
        }
    ).lazy()

    out = select_output_columns(
        lf, aa_changes_col="aa_changes", edit_distance_col="edit_distance"
    ).collect()

    assert out.columns == ["Cells_Area", "upBarcode", "editDistance", "aaChanges"]
    assert out.schema["editDistance"] == pl.Int64
    assert out["editDistance"].to_list() == [0, None, 1]
    assert out["aaChanges"].to_list() == ["WT", "M1K", "M1K"]


def test_select_output_columns_relabels_wt_label_exactly():
    lf = pl.DataFrame(
        {
            "upBarcode": ["a", "b", "c", "d"],
            "aaChanges": ["silent", "M1K", "WT", None],
            "editDistance": [0, 0, 0, 0],
        }
    ).lazy()

    out = select_output_columns(lf, wt_label="silent").collect()

    assert out["aaChanges"].to_list() == ["WT", "M1K", "WT", None]


def test_select_output_columns_casts_default_named_columns():
    lf = pl.DataFrame(
        {"upBarcode": [1, 2], "aaChanges": ["WT", "M1K"], "editDistance": [0.0, 1.0]}
    ).lazy()

    out = select_output_columns(lf).collect()

    assert out.schema == {
        "upBarcode": pl.String,
        "editDistance": pl.Int64,
        "aaChanges": pl.String,
    }


def test_select_output_columns_rejects_fractional_edit_distance():
    lf = pl.DataFrame(
        {"upBarcode": ["a"], "aaChanges": ["WT"], "editDistance": [0.5]}
    ).lazy()

    with pytest.raises(ValueError, match="non-integer"):
        select_output_columns(lf).collect()


def test_select_output_columns_missing_identity_column():
    lf = pl.DataFrame({"upBarcode": ["a"], "aaChanges": ["WT"]}).lazy()

    with pytest.raises(ValueError, match="edit_distance"):
        select_output_columns(lf, edit_distance_col="edit_distance")


# ---------------------------------------------------------------------------
# NaN / ±inf -> null
# ---------------------------------------------------------------------------

INF = float("inf")
NAN = float("nan")


def test_load_and_tag_replaces_non_finite_floats_with_null(tmp_path):
    path = tmp_path / "a.parquet"
    pl.DataFrame(
        _identity(
            5,
            Cells_AreaShape_Area=pl.Series([1.0, NAN, INF, -INF, None]),
            Nuclei_AreaShape_Area=pl.Series(
                [NAN, 2.0, -INF, INF, None], dtype=pl.Float32
            ),
        )
    ).write_parquet(path)

    out = load_and_tag(str(path)).collect()

    assert out["Cells_AreaShape_Area"].to_list() == [1.0, None, None, None, None]
    assert out["Nuclei_AreaShape_Area"].to_list() == [None, 2.0, None, None, None]


def test_load_and_tag_csv_non_finite_tokens_become_null(tmp_path):
    path = tmp_path / "a.csv"
    rows = ["1.5", "NaN", "inf", "-inf", "1e999"]
    path.write_text(
        "upBarcode,aaChanges,editDistance,Cells_AreaShape_Area\n"
        + "".join(f"bc,WT,0,{v}\n" for v in rows)
    )

    out = load_and_tag(str(path)).collect()

    assert out.schema["Cells_AreaShape_Area"] == pl.Float64
    assert out["Cells_AreaShape_Area"].to_list() == [1.5, None, None, None, None]


def test_non_finite_edit_distance_becomes_null(tmp_path):
    path = tmp_path / "a.parquet"
    pl.DataFrame(
        {
            "upBarcode": ["a", "b", "c", "d"],
            "aaChanges": ["WT"] * 4,
            "editDistance": [0.0, NAN, INF, 1.0],
        }
    ).write_parquet(path)

    out = select_output_columns(load_and_tag(str(path))).collect()

    assert out.schema["editDistance"] == pl.Int64
    assert out["editDistance"].to_list() == [0, None, None, 1]


def test_main_output_has_no_non_finite_values(tmp_path):
    source = tmp_path / "source.parquet"
    pl.DataFrame(
        {
            "upBarcode": ["bc0", "bc1", "bc2"],
            "aaChanges": ["M1K", "M2L", "M3Q"],
            "editDistance": [0, 0, 0],
            "Cells_AreaShape_Area": [NAN, INF, 3.0],
            "Nuclei_Intensity_Mean": [-INF, 2.0, None],
        }
    ).write_parquet(source)
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, source)

    with patch("fisseq_data_pipeline.input.setup_logging"):
        m.main.__wrapped__(_make_cfg(tmp_path, config_path))

    result = pl.read_parquet(tmp_path / "out" / "output.parquet")
    assert result["Cells_AreaShape_Area"].to_list() == [None, None, 3.0]
    assert result["Nuclei_Intensity_Mean"].to_list() == [None, 2.0, None]
