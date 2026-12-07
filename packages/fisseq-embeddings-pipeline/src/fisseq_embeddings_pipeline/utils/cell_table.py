"""The per-cell ``meta_*`` columns BUILD_CELL_TABLE writes, and their projections.

BUILD_CELL_TABLE reads each well's starcall cell table (``cells_full.csv``)
into ``cell_table.parquet``, which leads with :data:`CELL_META_SCHEMA`: the
cell's key within its experiment (well, and its row in the well's CSV), the
three genotype fields QC_FILTER thresholds on, and the variant class. The
row is also what each WebDataset sample's json calls ``table_row``, which is
how EMBED_CELLS' embeddings find their cell (``cell_dataset.py``).

BUILD_CELL_METADATA and BUILD_CP_FEATURES each add ``meta_batch`` and keep
:data:`CELL_METADATA_SCHEMA`'s six columns -- the embeddings pipeline's
``join_keys`` plus the three QC fields. The variant class stays out of them:
every downstream stage derives it from ``meta_aa_changes`` itself.

Not to be confused with ``utils/metadata.py``, which is the vendored
*per-variant* aggregation helper (``get_aggregate_meta_data``).
"""

import polars as pl

from fisseq_common.schema import (
    META_BARCODE_COL,
    META_BATCH_COL,
    META_EDIT_DISTANCE_COL,
    META_VARIANT_CLASS,
)

META_WELL_COL: str = "meta_well"
META_CELL_INDEX_COL: str = "meta_cell_index"
META_AA_CHANGES_COL: str = "meta_aa_changes"

#: What ``cell_table.parquet`` leads with, in this order. ``meta_cell_index``
#: is the cell's 0-based row in its well's cell table CSV.
CELL_META_SCHEMA: dict[str, pl.DataType] = {
    META_WELL_COL: pl.String,
    META_CELL_INDEX_COL: pl.Int64,
    META_BARCODE_COL: pl.String,
    META_AA_CHANGES_COL: pl.String,
    META_EDIT_DISTANCE_COL: pl.Int64,
    META_VARIANT_CLASS: pl.String,
}

#: The per-batch projection BUILD_CELL_METADATA and BUILD_CP_FEATURES write:
#: ``meta_batch`` plus :data:`CELL_META_SCHEMA` without the variant class.
#: Also the schema of an empty frame.
CELL_METADATA_SCHEMA: dict[str, pl.DataType] = {
    META_BATCH_COL: pl.String,
    **{k: v for k, v in CELL_META_SCHEMA.items() if k != META_VARIANT_CLASS},
}

#: A cell's key within the run: the embeddings pipeline's ``join_keys``.
#: EMBED_CELLS writes it, plus the ``emb_*`` columns.
CELL_KEY_SCHEMA: dict[str, pl.DataType] = {
    name: CELL_METADATA_SCHEMA[name]
    for name in (META_BATCH_COL, META_WELL_COL, META_CELL_INDEX_COL)
}


def cell_metadata_exprs(batch_stem: str) -> list[pl.Expr]:
    """
    The :data:`CELL_METADATA_SCHEMA` columns out of ``cell_table.parquet``,
    in order.

    Parameters
    ----------
    batch_stem : str
        This experiment's identifier, written into every row as
        ``meta_batch`` -- a literal, since the cell table doesn't carry it.

    Returns
    -------
    list[pl.Expr]
        Six expressions for a ``select()``, optionally followed by
        further ones (BUILD_CP_FEATURES appends its CellProfiler columns).
    """
    return [pl.lit(batch_stem).alias(META_BATCH_COL)] + [
        pl.col(name).cast(dtype)
        for name, dtype in CELL_METADATA_SCHEMA.items()
        if name != META_BATCH_COL
    ]
