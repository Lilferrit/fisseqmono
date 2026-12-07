"""COMBAT_FEATURES: every experiment's per-variant aggregates, stacked and ComBat-corrected
(:mod:`fisseq_common.combat`), one row per (variant, experiment).

The inputs are the aggregate stage's outputs (``aggregates/<method>.parquet``: ``[label] +
<feature>_<method>``, every feature, before any blocklist), one file per method per
experiment. Each experiment's methods are joined on the label (inner) into one wide table;
every non-``meta_`` column is corrected in place; the output adds ``batch_column``.

With ``exclude_synonymous`` only the non-control variants are corrected: the untagged
synonymous variants (:func:`~fisseq_common.stages.filter.variant_classification`, the rows the
aggregates are z-scored against) are kept in the output with their values unchanged.

Entry point: ``python -m fisseq_common.stages.combatfeatures``.
"""

import dataclasses
import logging
import pathlib

import polars as pl

from fisseq_common.combat import combat_frame, stack_batches
from fisseq_common.schema import CONTROL_COLUMN_NAME, FEATURE_SELECTOR

from .config import CombatInput, read_batches, stage_main
from .filter import variant_classification


def _join_methods(frames: list[pl.DataFrame], label_column: str) -> pl.DataFrame:
    """One experiment's per-method aggregates side by side, on the variants they share."""
    joined = frames[0]
    for frame in frames[1:]:
        clash = (set(joined.columns) & set(frame.columns)) - {label_column}
        if clash:
            raise ValueError(
                f"Two aggregate files share column(s) {sorted(clash)[:5]}; pass each "
                "method once"
            )
        joined = joined.join(frame, on=label_column, how="inner")
    return joined


@dataclasses.dataclass
class CombatFeaturesParams(CombatInput):
    """
    Hydra structured configuration for COMBAT_FEATURES (see :class:`CombatInput`).

    Attributes
    ----------
    exclude_synonymous : bool
        Correct only the non-synonymous variants; the untagged synonymous ones are kept in
        the output uncorrected. Defaults to ``False`` (every variant is corrected).
    """

    exclude_synonymous: bool = False


def run_combat_features(cfg: CombatFeaturesParams) -> None:
    """
    Run COMBAT_FEATURES: stack every experiment's aggregates and ComBat-correct the features.

    Parameters
    ----------
    cfg : CombatFeaturesParams
        Stage configuration; ``output_dir`` must already exist (see
        :func:`fisseq_common.stages.config.prepare_output`).

    Raises
    ------
    ValueError
        If ``input_files`` and ``batch_names`` differ in length, or two files of one
        experiment share a column other than ``label_column``.

    Notes
    -----
    Writes ``{output_root.}features.parquet`` to ``cfg.output_dir`` and logs progress.
    """
    prefix = f"{cfg.output_root}." if cfg.output_root is not None else ""
    batches = {
        name: _join_methods(frames, cfg.label_column)
        for name, frames in read_batches(cfg).items()
    }
    stacked = stack_batches(batches, batch_column=cfg.batch_column)
    features = stacked.select(FEATURE_SELECTOR).columns
    synonymous = None
    if cfg.exclude_synonymous:
        marked = variant_classification(stacked.lazy(), cfg.label_column).collect()
        is_control = pl.col(CONTROL_COLUMN_NAME)
        synonymous = marked.filter(is_control).drop(CONTROL_COLUMN_NAME)
        stacked = marked.filter(~is_control).drop(CONTROL_COLUMN_NAME)
        logging.info("Leaving %d synonymous row(s) uncorrected", synonymous.height)
    logging.info(
        "Correcting %d feature(s) over %d row(s) from %d experiment(s)",
        len(features),
        stacked.height,
        len(batches),
    )
    corrected = combat_frame(
        stacked,
        features,
        label_column=cfg.label_column,
        batch_column=cfg.batch_column,
        mean_only=cfg.mean_only,
    )
    if synonymous is not None:
        corrected = pl.concat(
            [corrected, synonymous.select(corrected.columns)], how="vertical_relaxed"
        ).sort(cfg.label_column, cfg.batch_column, maintain_order=True)
    out_path = pathlib.Path(cfg.output_dir) / f"{prefix}features.parquet"
    logging.info("Writing %s (%d rows)", out_path, corrected.height)
    corrected.write_parquet(out_path)


main = stage_main("combat_features_main", CombatFeaturesParams, run_combat_features)

if __name__ == "__main__":
    main()
