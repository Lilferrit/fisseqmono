"""COMBINE_BLOCKLISTS: one experiment's per-method blocklists (``feature``, ``median_r``) in a
single table, sorted by ``feature``.

Entry point: ``python -m fisseq_common.stages.combineblocklists``.
"""

import dataclasses
import glob
import logging
import pathlib

import polars as pl
from omegaconf import MISSING

from .config import AppConfig, stage_main


@dataclasses.dataclass
class CombineBlocklistsParams(AppConfig):
    """
    Hydra structured configuration for COMBINE_BLOCKLISTS.

    Attributes
    ----------
    blocklist_files : str
        Glob pattern matching every per-method BLOCKLIST output for one
        experiment. Required.
    """

    blocklist_files: str = MISSING


def run_combine_blocklists(cfg: CombineBlocklistsParams) -> None:
    """
    Run COMBINE_BLOCKLISTS: concatenate the per-method blocklists into one table.

    Parameters
    ----------
    cfg : CombineBlocklistsParams
        Stage configuration; ``output_dir`` must already exist (see
        :func:`fisseq_common.stages.config.prepare_output`).

    Raises
    ------
    ValueError
        If ``cfg.blocklist_files`` matches no file.

    Notes
    -----
    Writes ``{output_root.}blocklist.parquet`` to ``cfg.output_dir`` and logs progress.
    """
    output_dir = pathlib.Path(cfg.output_dir)

    prefix = f"{cfg.output_root}." if cfg.output_root is not None else ""

    paths = sorted(glob.glob(cfg.blocklist_files))
    if not paths:
        raise ValueError(f"No files matched glob pattern: {cfg.blocklist_files!r}")
    logging.info("Found %d per-method blocklist file(s)", len(paths))
    combined = pl.concat([pl.read_parquet(p) for p in paths]).sort("feature")

    out_path = output_dir / f"{prefix}blocklist.parquet"
    logging.info("Writing %s (%d dimension(s))", out_path, combined.height)
    combined.write_parquet(out_path)

    logging.info("Done")


main = stage_main(
    "combine_blocklists_main", CombineBlocklistsParams, run_combine_blocklists
)

if __name__ == "__main__":
    main()
