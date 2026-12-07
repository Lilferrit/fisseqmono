"""Load and merge raw input files from a YAML spec.

Hydra entry point (``python -m fisseq_data_pipeline.input``) and Nextflow process ``INPUT``
(runs once per ``experiments:`` entry of ``params.yaml``). Reads a hand-authored YAML config
(``config_path``, parsed separately from the Hydra CLI config) describing one or
more input cell-score files (CSV or Parquet), and merges them into a single
``input/``-ready cell-level Parquet file.

Pipeline
--------
1. Load every file in ``input_paths`` (CSV or parquet, detected by
   extension), reading only the three identity columns and the CellProfiler
   feature columns ``feature_pattern`` matches (Float64). Nothing else in
   starcall's cell table (``bbox_*``, ``read_*``, ``Location_*``, ...) is read,
   and no dtype is inferred (:func:`fisseq_common.starcall.scan_starcall_csv`).
   Each row is tagged with which file it came from and its row index within
   that file (``origin_file`` / ``origin_row_idx`` — these end up as
   ``meta_origin_file`` / ``meta_origin_row_idx`` in the output). NaN and ±inf
   in every feature become null. Concatenate everything into one lazy frame;
   a feature missing from some files is null for their rows (logged as a
   warning).
2. Select/rename columns (feature columns vs. auto-prefixed ``meta_*``
   columns) and write the result to a single output Parquet file.

Variant-class/count-based restriction is not done here; it happens in
:func:`fisseq_common.stages.qcfilter.select_variants`, so it applies uniformly to every
batch.

Config file
-----------
``config_path`` points to a YAML file with:

    input_paths: [/path/to/file1.parquet, /path/to/file2.csv]
    feature_pattern: null             # optional, regex; null = CELLPROFILER_FEATURE_PATTERN
    feature_allowlist_file: null      # optional, default null (no allowlist)
    feature_blocklist_file: null      # optional, default null (no blocklist)
    barcode_col: upBarcode            # optional, raw name of the barcode column
    aa_changes_col: aaChanges         # optional, raw name of the aa-changes column
    edit_distance_col: editDistance   # optional, raw name of the edit-distance column
    wt_label: WT                      # optional, this experiment's wildtype aa-changes value

``feature_pattern`` is a regular expression (:func:`re.search`) picking the
feature columns out of each file's header. It defaults to
:data:`fisseq_common.starcall.CELLPROFILER_FEATURE_PATTERN`: CellProfiler
measurements by category (``AreaShape``, ``Intensity``, ``Texture``,
``Granularity``, ``RadialDistribution``, ``Correlation``, ``Neighbors``),
optionally behind ``Mean_<Object>_`` or ``<Object>_``; never CellProfiler's
bookkeeping (``ObjectNumber``, ``Number_*``, ``Location_*``, ``Children_*``, ...). A matched CSV column must hold numbers
(``nan``/``inf``/empty allowed); anything else is an error.

``feature_allowlist_file`` / ``feature_blocklist_file`` each point to a plain
text file with one fnmatch-style glob pattern per line (e.g.
``Cells_AreaShape_*``), matched against the feature column names
``feature_pattern`` selected. If an allowlist is given, only feature columns
matching at least one of its patterns are kept; if a blocklist is also given,
matching columns are then dropped from what remains (allowlist is applied
first).

``barcode_col`` / ``aa_changes_col`` / ``edit_distance_col`` name the three identity
columns in this experiment's raw files, for experiments that renamed them; every file must
have them. Whatever they are called, the output has ``upBarcode`` and ``aaChanges`` (String)
and ``editDistance`` (Int64): the columns are renamed to those and cast. A CSV's edit
distance is read as Float64 (pandas writes a column with gaps as ``1.0``); a float edit
distance (nulls allowed; NaN and ±inf become null) is cast to Int64 if every non-null value
is a whole number, and an error otherwise.

``wt_label`` is the aa-changes value this experiment's wildtype cells carry (e.g. ``silent``).
Cells whose value equals it exactly are relabelled ``WT``, the one wildtype label every
downstream stage and fisseqborn use.

Usage
-----
    uv run python -m fisseq_data_pipeline.input \\
        output_dir=./out \\
        config_path=/path/to/config.yaml
"""

import dataclasses
import fnmatch
import logging
import pathlib

import hydra
import polars as pl
import polars.selectors as cs
import yaml
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf

from fisseq_common.starcall import (
    CELLPROFILER_FEATURE_PATTERN,
    feature_columns,
    scan_starcall_csv,
)
from fisseq_common.utils.log import setup_logging
from fisseq_common.variant import WT, relabel_wildtype

from .config import AppConfig

logger = logging.getLogger(__name__)

# The output's identity columns, which QC_FILTER reads (conf/modules.config).
BARCODE_COL = "upBarcode"
AA_CHANGES_COL = "aaChanges"
EDIT_DISTANCE_COL = "editDistance"

KNOWN_METADATA_COLUMNS = {
    "origin_file",
    "origin_row_idx",
}


@dataclasses.dataclass
class InputStageConfig(AppConfig):
    """
    Hydra structured configuration for the input-generation entry point.

    Attributes
    ----------
    config_path : str
        Path to the YAML config describing the input files and variant
        selection behavior (see the module docstring's "Config file"
        section). Parsed separately via ``yaml.safe_load`` — intentionally
        not flattened into individual Hydra CLI fields, since
        ``input_paths`` is a list of arbitrary length. Required.
    """

    config_path: str = MISSING


_cs = ConfigStore.instance()
_cs.store(name="input_main", node=InputStageConfig)


def non_finite_to_null(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Replace NaN and ±inf with null in every float column."""
    # Not cs.float().replace([inf, -inf], None): across a wide CellProfiler table,
    # that exhausts memory where this streams in about the memory of leaving them alone.
    floats = cs.float()
    return lf.with_columns(pl.when(floats.is_finite()).then(floats).name.keep())


def load_and_tag(
    path: str,
    barcode_col: str = BARCODE_COL,
    aa_changes_col: str = AA_CHANGES_COL,
    edit_distance_col: str = EDIT_DISTANCE_COL,
    feature_pattern: str = CELLPROFILER_FEATURE_PATTERN,
) -> pl.LazyFrame:
    """
    Scan a CSV or parquet file's identity and feature columns, replace NaN and ±inf with
    null in its float columns (:func:`non_finite_to_null`) and tag each row with its file
    and row index.

    Parameters
    ----------
    path : str
        Path to the CSV or parquet file to scan.
    barcode_col, aa_changes_col, edit_distance_col : str
        The file's identity columns, read as String, String and Float64 from a CSV (a
        parquet file keeps its own dtypes; :func:`select_output_columns` casts them).
    feature_pattern : str
        Regex picking the feature columns, read (CSV) or cast (parquet) as Float64.
        Every other column is never read.

    Returns
    -------
    pl.LazyFrame
        Identity and feature columns plus ``origin_row_idx`` and ``origin_file``.

    Raises
    ------
    ValueError
        If the file's extension is neither ``.csv`` nor ``.parquet``, or it lacks an
        identity column.
    """
    identity = {
        barcode_col: pl.String,
        aa_changes_col: pl.String,
        edit_distance_col: pl.Float64,
    }
    suffix = pathlib.Path(path).suffix.lower()
    if suffix == ".csv":
        lf = scan_starcall_csv(path, identity, feature_pattern)
    elif suffix == ".parquet":
        lf = pl.scan_parquet(path)
        names = lf.collect_schema().names()
        missing = [name for name in identity if name not in names]
        if missing:
            raise ValueError(f"{path}: no column(s) {missing}")
        features = [
            n for n in feature_columns(names, feature_pattern) if n not in identity
        ]
        lf = lf.select(
            *(pl.col(n) for n in names if n in identity),
            *(pl.col(n).cast(pl.Float64) for n in features),
        )
    else:
        raise ValueError(f"Unsupported input file extension '{suffix}' for {path}")

    lf = non_finite_to_null(lf)

    return lf.with_row_index(name="origin_row_idx").with_columns(
        pl.lit(str(path)).alias("origin_file")
    )


def load_and_concat(paths: list[str], **columns: str) -> pl.LazyFrame:
    """
    Load and tag every input file, then concatenate them into one lazy frame.

    Parameters
    ----------
    paths : list[str]
        Input CSV or parquet files.
    **columns : str
        The identity column names and ``feature_pattern``, forwarded to each
        :func:`load_and_tag` call.

    Returns
    -------
    pl.LazyFrame
        All files stacked; a column a file lacks is null for its rows.
    """
    logger.info("Loading and tagging %d input file(s)", len(paths))
    for p in paths:
        logger.info("  - %s", p)
    lfs = [load_and_tag(p, **columns) for p in paths]

    names = [lf.collect_schema().names() for lf in lfs]
    all_names = list(dict.fromkeys(n for ns in names for n in ns))
    for p, ns in zip(paths, names):
        missing = [n for n in all_names if n not in set(ns)]
        if missing:
            logger.warning(
                "%s lacks %d column(s), null for its rows: %s%s",
                p,
                len(missing),
                missing[:10],
                " ..." if len(missing) > 10 else "",
            )

    # "diagonal_relaxed" fills columns a file lacks with null and reconciles a parquet
    # file's identity dtypes with a CSV's, rather than erroring.
    return pl.concat(lfs, how="diagonal_relaxed")


def load_feature_patterns(path: str) -> list[str]:
    """Return the non-blank lines of a text file, one glob pattern per line."""
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def _canonical_identity_columns(
    lf: pl.LazyFrame,
    barcode_col: str,
    aa_changes_col: str,
    edit_distance_col: str,
    wt_label: str = WT,
) -> pl.LazyFrame:
    """
    Rename the raw identity columns to ``upBarcode``/``aaChanges``/``editDistance`` and cast
    them to String/String/Int64, relabelling ``wt_label`` aa-changes values ``WT``.

    A non-integral edit distance raises rather than being truncated; nulls are kept (QC_FILTER's
    edit-distance filter drops them).
    """
    raw = {
        BARCODE_COL: barcode_col,
        AA_CHANGES_COL: aa_changes_col,
        EDIT_DISTANCE_COL: edit_distance_col,
    }
    schema_names = lf.collect_schema().names()
    missing = [name for name in raw.values() if name not in schema_names]
    if missing:
        raise ValueError(f"Identity column(s) {missing} not found in the input columns")

    edit_distance = pl.col(edit_distance_col)
    if lf.collect_schema()[edit_distance_col].is_float():
        fractional = lf.select((edit_distance != edit_distance.round()).any()).collect()
        if fractional.item():
            raise ValueError(
                f"Edit distance column {edit_distance_col!r} has non-integer values"
            )

    return lf.with_columns(
        pl.col(barcode_col).cast(pl.String).alias(BARCODE_COL),
        relabel_wildtype(pl.col(aa_changes_col).cast(pl.String), wt_label).alias(
            AA_CHANGES_COL
        ),
        edit_distance.cast(pl.Int64).alias(EDIT_DISTANCE_COL),
    )


def select_output_columns(
    lf: pl.LazyFrame,
    feature_allowlist: list[str] | None = None,
    feature_blocklist: list[str] | None = None,
    barcode_col: str = BARCODE_COL,
    aa_changes_col: str = AA_CHANGES_COL,
    edit_distance_col: str = EDIT_DISTANCE_COL,
    wt_label: str = WT,
) -> pl.LazyFrame:
    """
    Select feature columns, canonical identity columns and ``meta_``-prefixed origin columns.

    Feature columns are everything :func:`load_and_tag` read besides the identity and origin
    columns. The identity columns are renamed to ``upBarcode``, ``editDistance`` and
    ``aaChanges`` and cast to String, Int64 and String (see
    :func:`_canonical_identity_columns`); ``origin_file``/``origin_row_idx`` are prefixed
    with ``meta_``.

    Parameters
    ----------
    lf : pl.LazyFrame
        Output of :func:`load_and_concat`.
    feature_allowlist : list[str] or None
        fnmatch glob patterns; if given, only feature columns matching at least one are kept.
    feature_blocklist : list[str] or None
        fnmatch glob patterns; matching feature columns are dropped after the allowlist is
        applied.
    barcode_col, aa_changes_col, edit_distance_col : str
        Raw names of the three identity columns, for inputs that renamed them.
    wt_label : str
        The input's wildtype aa-changes value, relabelled ``WT``.

    Returns
    -------
    pl.LazyFrame
        Feature columns, then the identity columns, then the ``meta_`` columns.
    """
    identity_columns = {barcode_col, aa_changes_col, edit_distance_col}
    schema_names = lf.collect_schema().names()

    feature_cols = [
        c
        for c in schema_names
        if c not in identity_columns
        and c not in KNOWN_METADATA_COLUMNS
        and not c.startswith("meta_")
    ]
    if feature_allowlist is not None:
        feature_cols = [c for c in feature_cols if _matches_any(c, feature_allowlist)]
    if feature_blocklist is not None:
        feature_cols = [
            c for c in feature_cols if not _matches_any(c, feature_blocklist)
        ]

    metadata_cols = [c for c in schema_names if c in KNOWN_METADATA_COLUMNS]

    lf = _canonical_identity_columns(
        lf, barcode_col, aa_changes_col, edit_distance_col, wt_label
    )
    return lf.select(
        cs.by_name(*feature_cols),
        cs.by_name(BARCODE_COL, EDIT_DISTANCE_COL, AA_CHANGES_COL),
        cs.by_name(*metadata_cols).name.prefix("meta_"),
    )


@hydra.main(version_base=None, config_path=None, config_name="input_main")
def main(cfg: DictConfig) -> None:
    """
    Load and merge the raw input files named in a YAML spec into one Parquet file.

    Reads ``config_path`` (see the module docstring's "Config file"), concatenates all
    ``input_paths`` with :func:`load_and_concat`, selects and renames output columns with
    :func:`select_output_columns`, and writes the result.

    Parameters
    ----------
    cfg : DictConfig
        Hydra config for :class:`InputStageConfig`.

    Output file
    -----------
    ``{prefix}output.parquet``, where ``prefix`` is ``{output_root}.`` when
    ``output_root`` is set, otherwise empty.
    """
    in_cfg: InputStageConfig = OmegaConf.to_object(cfg)

    output_dir = pathlib.Path(in_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    in_cfg.output_dir = output_dir
    setup_logging(in_cfg, "input")

    logger.info("Reading config file %s", in_cfg.config_path)
    with open(in_cfg.config_path) as f:
        config = yaml.safe_load(f)

    input_paths = config["input_paths"]

    feature_allowlist = None
    if config.get("feature_allowlist_file"):
        logger.info(
            "Loading feature allowlist from %s", config["feature_allowlist_file"]
        )
        feature_allowlist = load_feature_patterns(config["feature_allowlist_file"])

    feature_blocklist = None
    if config.get("feature_blocklist_file"):
        logger.info(
            "Loading feature blocklist from %s", config["feature_blocklist_file"]
        )
        feature_blocklist = load_feature_patterns(config["feature_blocklist_file"])

    if "csv_schema_scan_rows" in config:
        logger.warning(
            "csv_schema_scan_rows is no longer used and is ignored: CSV columns are read "
            "at stated dtypes, never inferred"
        )
    columns = dict(
        barcode_col=config.get("barcode_col") or BARCODE_COL,
        aa_changes_col=config.get("aa_changes_col") or AA_CHANGES_COL,
        edit_distance_col=config.get("edit_distance_col") or EDIT_DISTANCE_COL,
    )
    feature_pattern = config.get("feature_pattern") or CELLPROFILER_FEATURE_PATTERN
    logger.info("Feature columns: those matching %r", feature_pattern)
    data_lf = load_and_concat(input_paths, **columns, feature_pattern=feature_pattern)

    logger.info("Selecting output columns")
    combined_lf = select_output_columns(
        data_lf,
        feature_allowlist,
        feature_blocklist,
        **columns,
        wt_label=config.get("wt_label") or WT,
    )

    prefix = f"{in_cfg.output_root}." if in_cfg.output_root is not None else ""
    output_path = output_dir / f"{prefix}output.parquet"
    logger.info("Writing data to %s", output_path)
    combined_lf.sink_parquet(output_path)

    logger.info("Done")


if __name__ == "__main__":
    main()
