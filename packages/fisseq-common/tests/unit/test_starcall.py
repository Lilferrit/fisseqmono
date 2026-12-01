import polars as pl
import pytest

from fisseq_common.starcall import (
    CELLPROFILER_FEATURE_PATTERN,
    csv_header,
    feature_columns,
    scan_starcall_csv,
)

# starcall's DataFrame.to_csv(): unnamed index first, then a mix of columns.
_CSV = """\
,bbox_x1,read_0,upBarcode,aaChanges,editDistance,Cells_AreaShape_Area,Nuclei_Intensity_MeanIntensity_DAPI,Cells_Location_Center_X,Metadata_Well
1,10,ACGT,bcA,WT,0.0,100.5,inf,3.5,A1
2,,TTTT,bcB,M1K,1.0,,nan,4.5,A1
3,30,,bcC,silent,,-inf,2.0,5.5,A1
"""


@pytest.fixture
def cell_csv(tmp_path):
    path = tmp_path / "cells.csv"
    path.write_text(_CSV)
    return path


def test_csv_header(cell_csv):
    assert csv_header(cell_csv)[:3] == ["", "bbox_x1", "read_0"]


def test_feature_columns_default_pattern(cell_csv):
    assert feature_columns(csv_header(cell_csv), CELLPROFILER_FEATURE_PATTERN) == [
        "Cells_AreaShape_Area",
        "Nuclei_Intensity_MeanIntensity_DAPI",
    ]


@pytest.mark.parametrize(
    "name",
    [
        # starcall's per-object Cells.csv: the object's own, then related objects'.
        "AreaShape_Area",
        "AreaShape_Zernike_3_1",
        "Intensity_MeanIntensity_DAPI",
        "Correlation_Costes_DAPI_GFP",
        "Mean_Cytoplasm_Texture_Contrast_GFP_3_00_256",
        "Mean_NucleiExpanded_RadialDistribution_FracAtD_GFP_1of4",
        "Mean_Nuclei_AreaShape_Area",
        "Mean_NuclearBoundary_Intensity_MeanIntensity_GFP",
        "Mean_Cytoplasm_Granularity_1_GFP",
        # A combined export's <Object>_ prefix.
        "Nuclei_Neighbors_NumberOfNeighbors_Adjacent",
    ],
)
def test_default_pattern_matches_measurements(name):
    assert feature_columns([name], CELLPROFILER_FEATURE_PATTERN) == [name]


@pytest.mark.parametrize(
    "name",
    [
        "ImageNumber",
        "ObjectNumber",
        "Number_Object_Number",
        "Mean_Nuclei_Number_Object_Number",
        "Location_Center_X",
        "Mean_Nuclei_Location_Center_X",
        "Parent_Nuclei",
        "Children_Nuclei_Count",
        "Mean_Nuclei_Children_Cytoplasm_Count",
        "Metadata_Well",
        "FileName_DAPI",
        "bbox_x1",
        "read_0",
        "barcode_matches_0",
        "upBarcode",
        "editDistance",
    ],
)
def test_default_pattern_skips_bookkeeping(name):
    assert feature_columns([name], CELLPROFILER_FEATURE_PATTERN) == []


def test_scan_reads_only_requested_columns_at_their_dtypes(cell_csv):
    df = scan_starcall_csv(
        cell_csv,
        {"upBarcode": pl.String, "editDistance": pl.Float64},
        feature_pattern=CELLPROFILER_FEATURE_PATTERN,
        index="tile_cell_index",
    ).collect()

    assert df.schema == pl.Schema(
        {
            "tile_cell_index": pl.Int64,
            "upBarcode": pl.String,
            "editDistance": pl.Float64,
            "Cells_AreaShape_Area": pl.Float64,
            "Nuclei_Intensity_MeanIntensity_DAPI": pl.Float64,
        }
    )
    assert df["tile_cell_index"].to_list() == [1, 2, 3]
    assert df["editDistance"].to_list() == [0.0, 1.0, None]
    area = df["Cells_AreaShape_Area"].to_list()
    assert area[:2] == [100.5, None] and area[2] == float("-inf")
    nuclei = df["Nuclei_Intensity_MeanIntensity_DAPI"]
    assert nuclei[0] == float("inf") and nuclei.is_nan()[1]


def test_scan_without_pattern_reads_no_features(cell_csv):
    df = scan_starcall_csv(cell_csv, {"aaChanges": pl.String}).collect()
    assert df.columns == ["aaChanges"]


def test_scan_missing_column_raises(cell_csv):
    with pytest.raises(ValueError, match="no column.*'nope'"):
        scan_starcall_csv(cell_csv, {"nope": pl.String})


def test_scan_non_numeric_feature_raises(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(",Cells_AreaShape_Area\n1,1.0\n2,oops\n")
    with pytest.raises(pl.exceptions.ComputeError):
        scan_starcall_csv(path, feature_pattern=CELLPROFILER_FEATURE_PATTERN).collect()


def test_scan_unparseable_unrequested_column_is_ignored(tmp_path):
    # A sparse/odd column the stage doesn't read never gets parsed.
    path = tmp_path / "cells.csv"
    path.write_text(",editDistance,read_0\n1,0,ACGT\n2,1,1.5\n")
    df = scan_starcall_csv(path, {"editDistance": pl.Float64}).collect()
    assert df["editDistance"].to_list() == [0.0, 1.0]


def test_scan_header_only_csv(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text(",upBarcode,Cells_AreaShape_Area\n")
    df = scan_starcall_csv(
        path,
        {"upBarcode": pl.String},
        feature_pattern=CELLPROFILER_FEATURE_PATTERN,
        index="i",
    ).collect()
    assert df.height == 0
    assert df.schema == pl.Schema(
        {"i": pl.Int64, "upBarcode": pl.String, "Cells_AreaShape_Area": pl.Float64}
    )
