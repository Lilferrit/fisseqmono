"""CONCAT_EMBEDDINGS.

Hydra entry point (`python -m fisseq_embeddings_pipeline.concat_embeddings`).
EMBED_CELLS runs once per well, so a GPU task killed partway loses one
well rather than the experiment (and ``-resume`` reruns only that well).
This stage stacks those per-well tables into the experiment's
``embeddings.parquet``, the table everything downstream reads, and joins each
cell's ``meta_*`` columns on from BUILD_CELL_METADATA's ``metadata.parquet``
(on ``CELL_KEY_SCHEMA``: batch, well and the cell's row in the well's cell
table). EMBED_CELLS writes only that key, so every ``meta_*`` value in the
embeddings comes from the cell table, as QC_FILTER's do.

The join is inner: an embedded cell with no cell table row, or a cell table row
starcall cut no crop for, isn't in ``embeddings.parquet``. Both counts are
logged.

The wells are stacked in natural order (``1`` before ``10``: EMBED_CELLS names
each table by the well's position in ``wells:``) and streamed (``scan_parquet``
-> ``sink_parquet``), so the experiment's table never has to fit in memory at
once. A well with no cells has no ``emb_*`` columns (EMBED_CELLS writes just
``CELL_KEY_SCHEMA`` for it); the diagonal concat leaves it no rows to fill.
"""

import dataclasses
import logging
import pathlib
import re
from typing import List

import hydra
import polars as pl
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf
from polars import selectors as cs

from fisseq_common.utils.log import setup_logging

from .config import AppConfig
from .utils.cell_table import CELL_KEY_SCHEMA, CELL_METADATA_SCHEMA


@dataclasses.dataclass
class ConcatEmbeddingsConfig(AppConfig):
    """
    Hydra structured configuration for CONCAT_EMBEDDINGS.

    ``random_seed`` (inherited from AppConfig) is unused by this stage.

    Attributes
    ----------
    inputs_dir : str
        Directory holding one experiment's per-well EMBED_CELLS tables
        (``*.parquet``, e.g. ``embeddings_well1.parquet``); every one is
        stacked.
    metadata : str
        The experiment's ``metadata.parquet`` (BUILD_CELL_METADATA), whose
        ``meta_*`` columns are joined on.
    output : str
        Output parquet filename (relative to ``output_dir``). Defaults to
        ``"embeddings.parquet"``.
    """

    inputs_dir: str = MISSING
    metadata: str = MISSING
    output: str = "embeddings.parquet"


def _natural_key(path: pathlib.Path) -> List[object]:
    """``embeddings_10`` after ``embeddings_2``."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.name)]


def well_tables(inputs_dir: str) -> List[pathlib.Path]:
    """Every ``*.parquet`` in ``inputs_dir``, in natural name order.

    Parameters
    ----------
    inputs_dir : str
        Directory of per-well EMBED_CELLS tables.

    Raises
    ------
    ValueError
        If there are none.
    """
    paths = sorted(pathlib.Path(inputs_dir).glob("*.parquet"), key=_natural_key)
    if not paths:
        raise ValueError(f"inputs_dir={inputs_dir!r} holds no *.parquet tables")
    return paths


def stack_wells(paths: List[pathlib.Path]) -> pl.LazyFrame:
    """The wells' EMBED_CELLS tables stacked: ``CELL_KEY_SCHEMA``, then the
    ``emb_*`` columns.

    Parameters
    ----------
    paths : list[pathlib.Path]
        Per-well tables, in the order their rows are stacked.
    """
    stacked = pl.concat([pl.scan_parquet(p) for p in paths], how="diagonal_relaxed")
    return stacked.select(*CELL_KEY_SCHEMA, cs.starts_with("emb_"))


def concat_embeddings(paths: List[pathlib.Path], metadata: str) -> pl.LazyFrame:
    """The wells' tables stacked (:func:`stack_wells`) with each cell's
    ``meta_*`` columns joined on from ``metadata``: ``CELL_METADATA_SCHEMA``
    first, then the ``emb_*`` columns, in EMBED_CELLS' own row order.

    Parameters
    ----------
    paths : list[pathlib.Path]
        Per-well tables, as for :func:`stack_wells`.
    metadata : str
        Path to BUILD_CELL_METADATA's ``metadata.parquet``.
    """
    meta = pl.scan_parquet(metadata).select(*CELL_METADATA_SCHEMA)
    return (
        stack_wells(paths)
        .join(meta, on=list(CELL_KEY_SCHEMA), how="inner", maintain_order="left")
        .select(*CELL_METADATA_SCHEMA, cs.starts_with("emb_"))
    )


def _count(lf: pl.LazyFrame) -> int:
    return lf.select(pl.len()).collect().item()


_cs = ConfigStore.instance()
_cs.store(name="concat_embeddings_main", node=ConcatEmbeddingsConfig)


@hydra.main(version_base=None, config_path=None, config_name="concat_embeddings_main")
def main(cfg: DictConfig) -> None:
    """
    Stack one experiment's per-well embeddings into ``embeddings.parquet`` in ``output_dir``.

    Logs a warning for embedded cells with no cell table row and for cell table rows with
    no embedding.

    Parameters
    ----------
    cfg : DictConfig
        Hydra config for :class:`ConcatEmbeddingsConfig`.

    Configuration
    -------------
    Override any field on the command line, e.g.::

        python -m fisseq_embeddings_pipeline.concat_embeddings \\
            output_dir=./out \\
            inputs_dir=./wells \\
            metadata=./metadata.parquet \\
            random_seed=0
    """
    concat_cfg: ConcatEmbeddingsConfig = OmegaConf.to_object(cfg)

    output_dir = pathlib.Path(concat_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    concat_cfg.output_dir = str(output_dir)
    setup_logging(concat_cfg, "concat_embeddings")

    paths = well_tables(concat_cfg.inputs_dir)
    logging.info(
        "Stacking %d well(s): %s", len(paths), ", ".join(p.name for p in paths)
    )
    output_path = output_dir / concat_cfg.output
    concat_embeddings(paths, concat_cfg.metadata).sink_parquet(output_path)
    n_cells = _count(pl.scan_parquet(output_path))
    n_embedded = _count(stack_wells(paths))
    n_table = _count(pl.scan_parquet(concat_cfg.metadata))
    if n_embedded > n_cells:
        logging.warning(
            "%d embedded cell(s) have no row in the cell table and are left out.",
            n_embedded - n_cells,
        )
    if n_table > n_cells:
        logging.warning(
            "%d of the cell table's %d cell(s) have no crop in the cell dataset "
            "and are left out.",
            n_table - n_cells,
            n_table,
        )
    logging.info("Wrote %s (%d cells)", output_path, n_cells)


if __name__ == "__main__":
    main()
