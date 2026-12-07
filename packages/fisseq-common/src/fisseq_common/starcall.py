"""Reading starcall-workflow's cell CSVs with stated dtypes.

starcall writes its cell tables with pandas' ``DataFrame.to_csv()``: an unnamed index column
first, then segmentation columns (``bbox_*``), reads columns (``read_0``,
``barcode_matches_0``, ...), the barcode map's columns (barcode, amino-acid changes, edit
distance) and, once merged with phenotyping, CellProfiler's. Most of them are of no use
downstream, and some are sparse or hold strings, which is where type inference goes wrong.

:func:`scan_starcall_csv` reads only the columns a stage asks for, at the dtypes it asks for,
plus the CellProfiler features :data:`CELLPROFILER_FEATURE_PATTERN` matches, as Float64. No
column is ever inferred: the header is read first, and every other column stays unparsed.
"""

import re
from collections.abc import Mapping
from os import PathLike

import polars as pl

# CellProfiler measurements, by category. A per-object export (starcall's Cells.csv) names
# the object's own as <Category>_... and its related objects' as Mean_<Object>_<Category>_...
# (RelateObjects); a combined export prefixes <Object>_. Location_*, Number_*, Parent_*,
# Children_* (counts), Metadata_*, FileName_*, ImageNumber and ObjectNumber are bookkeeping
# and are never read.
CELLPROFILER_FEATURE_PATTERN = (
    r"^(Mean_)?([A-Z][A-Za-z0-9]*_)?"
    r"(AreaShape|Intensity|Texture|Granularity|RadialDistribution|Correlation|Neighbors)_"
)


def csv_header(path: str | PathLike) -> list[str]:
    """A CSV's column names, without reading its rows.

    Parameters
    ----------
    path
        CSV file.
    """
    return pl.scan_csv(path, infer_schema=False).collect_schema().names()


def feature_columns(names: list[str], feature_pattern: str) -> list[str]:
    """The names ``feature_pattern`` matches (:func:`re.search`), in order.

    Parameters
    ----------
    names
        Column names.
    feature_pattern
        Regex searched in each name.
    """
    pattern = re.compile(feature_pattern)
    return [name for name in names if pattern.search(name)]


def scan_starcall_csv(
    path: str | PathLike,
    columns: Mapping[str, pl.DataType] | None = None,
    feature_pattern: str | None = None,
    index: str | None = None,
) -> pl.LazyFrame:
    """Scan a starcall cell CSV, reading only the columns asked for.

    Parameters
    ----------
    path : str or PathLike
        The CSV.
    columns : mapping of str to polars dtype, optional
        Columns to read and their dtypes. Each must be in the header.
    feature_pattern : str, optional
        Every other column whose name this regex matches (:func:`re.search`) is read as
        Float64: ``nan``/``inf``/``-inf`` parse as such and empty fields as null, and any
        other non-number is an error.
    index : str, optional
        Read the first column (starcall's unnamed index) as Int64, under this name.

    Returns
    -------
    pl.LazyFrame
        The index (if asked for), then the other columns in the header's order.

    Raises
    ------
    ValueError
        If a column of ``columns`` is not in the header.
    """
    columns = dict(columns or {})
    header = csv_header(path)
    missing = [name for name in columns if name not in header]
    if missing:
        raise ValueError(
            f"{path}: no column(s) {missing} -- it has {_abbreviate(header)}"
        )

    dtypes = dict(columns)
    if feature_pattern is not None:
        for name in feature_columns(header, feature_pattern):
            dtypes.setdefault(name, pl.Float64)
    index_col = header[0] if index is not None and header else None
    if index_col is not None:
        dtypes[index_col] = pl.Int64

    lf = pl.scan_csv(
        path,
        infer_schema=False,
        schema_overrides={n: d for n, d in dtypes.items() if d != pl.String},
    )
    selected = [pl.col(index_col).alias(index)] if index_col is not None else []
    selected += [
        pl.col(name) for name in header if name in dtypes and name != index_col
    ]
    return lf.select(selected)


def _abbreviate(names: list[str], limit: int = 20) -> str:
    shown = ", ".join(repr(n) for n in names[:limit])
    return f"[{shown}{', ...' if len(names) > limit else ''}] ({len(names)} columns)"
