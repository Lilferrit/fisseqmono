"""BLOCKLIST: the median-across-replicates split-half correlation for one aggregation method.

Reports each column's median per-replicate correlation (``median_r``); null when the
correlation was undefined in every replicate. The stage applies no threshold: fisseqborn turns
``median_r`` into a reproducibility verdict (``Blocklists.rethreshold``,
``fisseqborn-global --min-correlation``). The output is sorted by ``feature``.

Entry point: ``python -m fisseq_common.stages.blocklist``.
"""

import dataclasses
import glob
import logging
import pathlib

import polars as pl
from omegaconf import MISSING

from .config import AppConfig, stage_main


def compute_blocklist(corr_df: pl.DataFrame) -> pl.DataFrame:
    """
    Median-across-replicates correlation for every dimension.

    Parameters
    ----------
    corr_df : pl.DataFrame
        Concatenated CORRELATE_FEATURES output: ``feature``, ``r``, and
        (unused here) ``r_squared``, one row per (dimension, replicate).

    Returns
    -------
    pl.DataFrame
        ``feature``, ``median_r``, sorted by ``feature`` so the file is
        byte-reproducible across runs. ``median_r`` skips null replicates and
        is null when every replicate was.
    """
    return (
        corr_df.group_by("feature")
        .agg(pl.col("r").median().alias("median_r"))
        .sort("feature")
    )


@dataclasses.dataclass
class BlocklistParams(AppConfig):
    """
    Hydra structured configuration for BLOCKLIST.

    Attributes
    ----------
    correlation_files : str
        Glob pattern matching every bootstrap replicate's
        CORRELATE_FEATURES output for ONE aggregation method. Required.
    output_name : str
        Basename (without ``.parquet``) of the single output file. The Nextflow module
        sets it to the aggregation method, so one experiment's per-method
        blocklists can share a directory. Defaults to ``"blocklist"``.
    """

    correlation_files: str = MISSING
    output_name: str = "blocklist"


def run_blocklist(cfg: BlocklistParams) -> None:
    """
    Run BLOCKLIST: write the median correlation per feature for one aggregation method.

    Parameters
    ----------
    cfg : BlocklistParams
        Stage configuration; ``output_dir`` must already exist (see
        :func:`fisseq_common.stages.config.prepare_output`).

    Raises
    ------
    ValueError
        If ``cfg.correlation_files`` matches no file.

    Notes
    -----
    Writes ``{output_root.}{output_name}.parquet`` to ``cfg.output_dir`` and logs progress.
    """
    output_dir = pathlib.Path(cfg.output_dir)

    prefix = f"{cfg.output_root}." if cfg.output_root is not None else ""

    paths = sorted(glob.glob(cfg.correlation_files))
    if not paths:
        raise ValueError(f"No files matched glob pattern: {cfg.correlation_files!r}")
    logging.info("Found %d bootstrap replicate correlation file(s)", len(paths))
    corr_df = pl.concat([pl.read_parquet(p) for p in paths])

    blocklist_df = compute_blocklist(corr_df)
    logging.info(
        "%d dimension(s), %d with a null median r",
        blocklist_df.height,
        blocklist_df["median_r"].null_count(),
    )

    out_path = output_dir / f"{prefix}{cfg.output_name}.parquet"
    logging.info("Writing %s", out_path)
    blocklist_df.write_parquet(out_path)

    logging.info("Done")


main = stage_main("blocklist_main", BlocklistParams, run_blocklist)

if __name__ == "__main__":
    main()
