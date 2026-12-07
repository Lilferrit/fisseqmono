"""BUILD_CELL_METADATA.

Projects BUILD_CELL_TABLE's ``cell_table.parquet`` down to the six
``meta_*`` columns QC_FILTER reads (``utils.cell_table.CELL_METADATA_SCHEMA``:
``meta_batch``, added here, plus the table's own key and QC fields), as one
per-experiment ``metadata.parquet`` -- no images, no feature columns.

QC depends only on the cell table, so QC thresholds can be retuned without touching the
cell datasets. The table already has canonical ``meta_*`` names; this adds ``meta_batch``
(a run-level name the table doesn't carry) and leaves out ``meta_variant_class``, which QC
and later stages derive from ``meta_aa_changes``.

CONCAT_EMBEDDINGS joins this table onto the embeddings, so a cell's ``meta_*`` values are
identical in QC's input and in ``embeddings.parquet``. This stage sees every row of
``cell_table.parquet``; extra rows drop out at the inner join on ``JOIN_KEYS``.
"""

import dataclasses
import logging
import pathlib

import hydra
import polars as pl
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf

from fisseq_common.utils.log import setup_logging

from .config import AppConfig
from .utils.cell_table import CELL_METADATA_SCHEMA, cell_metadata_exprs


@dataclasses.dataclass
class CellMetadataConfig(AppConfig):
    """
    Hydra structured configuration for BUILD_CELL_METADATA.

    ``random_seed`` (inherited from AppConfig) is unused by this stage.

    Attributes
    ----------
    cell_table : str
        Path to BUILD_CELL_TABLE's ``cell_table.parquet``.
    batch_stem : str
        This experiment's identifier, written into every row as
        ``meta_batch`` -- one run covers exactly one experiment, matching
        BUILD_CP_FEATURES' convention.
    """

    cell_table: str = MISSING
    batch_stem: str = MISSING


def build_cell_metadata(cfg: CellMetadataConfig) -> pl.DataFrame:
    """
    Project one experiment's cell table down to its ``meta_*`` columns.

    Parameters
    ----------
    cfg : CellMetadataConfig
        Supplies ``cell_table`` and ``batch_stem``.

    Returns
    -------
    pl.DataFrame
        One row per cell, with exactly ``CELL_METADATA_SCHEMA``'s columns:
        ``meta_batch``, ``meta_well``, ``meta_cell_index``,
        ``meta_barcode``, ``meta_aa_changes``, ``meta_edit_distance``.
        An empty frame carrying that schema if the cell table has no rows
        (nothing to infer column types from otherwise).
    """
    cell_table_path = pathlib.Path(cfg.cell_table)
    table = pl.read_parquet(cell_table_path)

    if table.height == 0:
        logging.info("cell table at %s has no rows", cell_table_path)
        return pl.DataFrame(schema=CELL_METADATA_SCHEMA)

    return table.select(*cell_metadata_exprs(cfg.batch_stem))


_cs = ConfigStore.instance()
_cs.store(name="cell_metadata_main", node=CellMetadataConfig)


@hydra.main(version_base=None, config_path=None, config_name="cell_metadata_main")
def main(cfg: DictConfig) -> None:
    """
    Build one experiment's QC metadata table with :func:`build_cell_metadata`.

    Writes ``{prefix}metadata.parquet`` to ``output_dir``, where ``prefix`` is
    ``{output_root}.`` when ``output_root`` is set, otherwise empty.

    Parameters
    ----------
    cfg : DictConfig
        Hydra config for :class:`CellMetadataConfig`.

    Configuration
    -------------
    Override any field on the command line, e.g.::

        python -m fisseq_embeddings_pipeline.cell_metadata \\
            output_dir=./out \\
            cell_table=/pipeline/cell_table/experiment1/cell_table.parquet \\
            batch_stem=experiment1 \\
            random_seed=0
    """
    meta_cfg: CellMetadataConfig = OmegaConf.to_object(cfg)

    output_dir = pathlib.Path(meta_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_cfg.output_dir = str(output_dir)
    setup_logging(meta_cfg, "cell_metadata")

    logging.info(
        "Building cell metadata for batch %s from %s",
        meta_cfg.batch_stem,
        meta_cfg.cell_table,
    )
    metadata_df = build_cell_metadata(meta_cfg)

    prefix = f"{meta_cfg.output_root}." if meta_cfg.output_root is not None else ""
    out_path = output_dir / f"{prefix}metadata.parquet"
    logging.info("Writing %s (%d cells)", out_path, metadata_df.height)
    metadata_df.write_parquet(out_path)

    logging.info("Done")


if __name__ == "__main__":
    main()
