"""BUILD_CELL_TABLE.

Hydra entry point (``python -m fisseq_embeddings_pipeline.build_cell_table``),
run once per experiment. Reads each well's starcall cell table
(``{well}_grid.cellprofiler_{pipeline}.cells_full.csv``, the ``celltable`` of
an experiment's ``wells:`` entry) into the experiment's
``cell_table.parquet``: one row per cell, :data:`CELL_META_SCHEMA` first
(``utils/cell_table.py``) and then, with ``cp_features``, the CellProfiler
feature columns ``feature_pattern`` matches, under their own names.

A cell's ``meta_cell_index`` is its 0-based row in its well's CSV: what
starcall's cell dataset calls ``table_row``, so EMBED_CELLS' embeddings join
back onto this table by ``(meta_well, meta_cell_index)``. The well's name
comes from the cell dataset (``celldataset``): its first sample's json
``well`` (:func:`fisseq_embeddings_pipeline.cell_dataset.first_sample_meta`),
since the CSV doesn't carry it.

The CSVs are read with :func:`fisseq_common.starcall.scan_starcall_csv`: the
three genotype columns (named per experiment by ``barcode_col_name``/
``aa_changes_col_name``/``edit_distance_col_name``) and the features, at stated
dtypes, never inferred. The genotype columns become ``meta_barcode``/
``meta_aa_changes``/``meta_edit_distance``, and ``wt_label`` is relabelled
``WT``.
"""

import dataclasses
import logging
import pathlib
from typing import List, Optional

import hydra
import polars as pl
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from fisseq_common.schema import (
    META_BARCODE_COL,
    META_EDIT_DISTANCE_COL,
    META_VARIANT_CLASS,
)
from fisseq_common.starcall import CELLPROFILER_FEATURE_PATTERN, scan_starcall_csv
from fisseq_common.utils.log import setup_logging
from fisseq_common.variant import relabel_wildtype, variant_type_expr

from .cell_dataset import first_sample_meta
from .config import AppConfig
from .utils.cell_table import (
    CELL_META_SCHEMA,
    META_AA_CHANGES_COL,
    META_CELL_INDEX_COL,
    META_WELL_COL,
)


@dataclasses.dataclass
class BuildCellTableConfig(AppConfig):
    """
    Hydra structured configuration for BUILD_CELL_TABLE.

    ``random_seed`` (inherited from AppConfig) is unused by this stage.

    Attributes
    ----------
    celltables : list[str]
        Each well's cell table CSV, in the experiment's ``wells:`` order.
    celldatasets : list[str]
        Each well's cell dataset directory, paired with ``celltables`` by
        position. Only its first sample is read, for the well's name.
    cp_features : bool
        Also read the CellProfiler feature columns. Defaults to ``False``.
    feature_pattern : str or None
        Regex (:func:`re.search`) picking the feature columns out of the
        header; ``None`` is
        :data:`~fisseq_common.starcall.CELLPROFILER_FEATURE_PATTERN`.
    barcode_col_name, aa_changes_col_name, edit_distance_col_name : str
        The CSVs' genotype columns. Default ``upBarcode``/``aaChanges``/
        ``editDistance``.
    wt_label : str
        The aa-changes value of this experiment's wildtype cells, relabelled
        ``WT``. Defaults to ``"WT"``.
    output : str
        Output parquet filename (relative to ``output_dir``). Defaults to
        ``"cell_table.parquet"``.
    """

    celltables: List[str] = dataclasses.field(default_factory=list)
    celldatasets: List[str] = dataclasses.field(default_factory=list)
    cp_features: bool = False
    feature_pattern: Optional[str] = None
    barcode_col_name: str = "upBarcode"
    aa_changes_col_name: str = "aaChanges"
    edit_distance_col_name: str = "editDistance"
    wt_label: str = "WT"
    output: str = "cell_table.parquet"


def well_cell_table(
    celltable: str, well: str, cfg: BuildCellTableConfig
) -> pl.DataFrame:
    """One well's rows of ``cell_table.parquet``, in the CSV's row order.

    Parameters
    ----------
    celltable : str
        Path to the well's starcall cell table CSV.
    well : str
        Well name, written to ``meta_well``.
    cfg : BuildCellTableConfig
        Supplies the genotype column names, ``wt_label``, ``cp_features`` and
        ``feature_pattern``.

    Returns
    -------
    pl.DataFrame
        ``CELL_META_SCHEMA`` columns, then the CellProfiler feature columns if
        ``cp_features`` is set.

    Raises
    ------
    ValueError
        If the CSV lacks one of the genotype columns.
    """
    genotype = {
        cfg.barcode_col_name: pl.String,
        cfg.aa_changes_col_name: pl.String,
        # pandas writes an integer column with gaps as floats (1.0).
        cfg.edit_distance_col_name: pl.Float64,
    }
    feature_pattern = (
        (cfg.feature_pattern or CELLPROFILER_FEATURE_PATTERN)
        if cfg.cp_features
        else None
    )
    try:
        raw = scan_starcall_csv(celltable, genotype, feature_pattern).collect()
    except ValueError as e:
        raise ValueError(
            f"{well}: {e}. Set barcode_col_name/aa_changes_col_name/"
            "edit_distance_col_name for this experiment."
        ) from e

    meta = (
        raw.with_row_index(META_CELL_INDEX_COL)
        .select(
            pl.lit(well).alias(META_WELL_COL),
            pl.col(META_CELL_INDEX_COL).cast(pl.Int64),
            pl.col(cfg.barcode_col_name).alias(META_BARCODE_COL),
            relabel_wildtype(pl.col(cfg.aa_changes_col_name), cfg.wt_label).alias(
                META_AA_CHANGES_COL
            ),
            pl.col(cfg.edit_distance_col_name)
            .cast(pl.Int64)
            .alias(META_EDIT_DISTANCE_COL),
        )
        .with_columns(variant_type_expr(META_AA_CHANGES_COL).alias(META_VARIANT_CLASS))
        .cast(CELL_META_SCHEMA)
    )
    features = raw.drop(list(genotype))
    if cfg.cp_features and not features.width:
        logging.warning(
            "%s: cp_features is set but no column matches feature_pattern %r",
            celltable,
            feature_pattern,
        )
    return meta.hstack(features)


def build_cell_table(cfg: BuildCellTableConfig) -> pl.DataFrame:
    """Every well's rows (:func:`well_cell_table`), stacked in ``wells:`` order.

    Parameters
    ----------
    cfg : BuildCellTableConfig
        Supplies ``celltables`` and ``celldatasets`` plus what
        :func:`well_cell_table` reads.

    Returns
    -------
    pl.DataFrame
        One row per cell across all wells.

    Raises
    ------
    ValueError
        If ``celltables`` and ``celldatasets`` differ in length or are empty,
        or two cell datasets name the same well.
    """
    if not cfg.celltables or len(cfg.celltables) != len(cfg.celldatasets):
        raise ValueError(
            f"Need one celldataset per celltable, got {len(cfg.celltables)} "
            f"celltable(s) and {len(cfg.celldatasets)} celldataset(s)."
        )
    frames, wells = [], {}
    for celltable, celldataset in zip(cfg.celltables, cfg.celldatasets):
        meta = first_sample_meta(celldataset)
        well = str(meta["well"])
        if well in wells:
            raise ValueError(
                f"Cell datasets {wells[well]!r} and {celldataset!r} are both well "
                f"{well!r}: each wells: entry must be a different well."
            )
        wells[well] = celldataset
        if meta["table"] != pathlib.Path(celltable).name:
            logging.warning(
                "%s: its samples index into %s, but its celltable is %s -- check "
                "that the wells: entry pairs this well's own table and dataset.",
                celldataset,
                meta["table"],
                celltable,
            )
        table = well_cell_table(celltable, well, cfg)
        logging.info("%s: %d cell(s) from %s", well, table.height, celltable)
        frames.append(table)
    return pl.concat(frames, how="diagonal_relaxed")


_cs = ConfigStore.instance()
_cs.store(name="build_cell_table_main", node=BuildCellTableConfig)


@hydra.main(version_base=None, config_path=None, config_name="build_cell_table_main")
def main(cfg: DictConfig) -> None:
    """
    Write one experiment's wells to one ``cell_table.parquet`` in ``output_dir``.

    Parameters
    ----------
    cfg : DictConfig
        Hydra config for :class:`BuildCellTableConfig`.

    Configuration
    -------------
    Override any field on the command line, e.g.::

        python -m fisseq_embeddings_pipeline.build_cell_table \\
            output_dir=./out \\
            'celltables=[/data/well1_grid.cellprofiler_X.cells_full.csv]' \\
            'celldatasets=[/data/well1_cell_crops_X_224]' \\
            cp_features=true
    """
    table_cfg: BuildCellTableConfig = OmegaConf.to_object(cfg)

    output_dir = pathlib.Path(table_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_cfg.output_dir = str(output_dir)
    setup_logging(table_cfg, "build_cell_table")

    table = build_cell_table(table_cfg)
    output_path = output_dir / table_cfg.output
    table.write_parquet(output_path)
    logging.info(
        "Wrote %s (%d cell(s) across %d well(s))",
        output_path,
        table.height,
        len(table_cfg.celltables),
    )


if __name__ == "__main__":
    main()
