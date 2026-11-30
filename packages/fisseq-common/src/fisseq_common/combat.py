"""ComBat batch correction of per-variant tables stacked across experiments.

ComBat itself is `neuroCombat <https://github.com/Jfortin1/neuroCombat>`_ (parametric empirical
Bayes, Johnson et al. 2007), from the ``combat`` extra (``fisseq-common[combat]``, part of
``stages``); it is imported only when :func:`combat` runs, so the base install doesn't need it.

The design is the batch plus the covariates the caller chooses (:func:`combat_frame`'s
``covariates``; none by default). The ``combatfeatures`` and ``combatovwt`` stages use
:func:`pooled_synonymous` as a categorical covariate: the variant, with every synonymous label
(tagged or not, per :func:`fisseq_common.variant.variant_type_expr`) pooled into one
``"Synonymous"`` level. Each non-synonymous variant's effect and the synonymous controls' shared
effect are kept, and each experiment's location and scale are removed.

A level of a categorical covariate seen in a single experiment can't be told apart from that
experiment's batch effect, so :func:`combat_frame` drops its rows (with the stages' covariate:
a non-synonymous variant measured in one experiment).

neuroCombat takes no missing values: a single NaN turns every corrected value into NaN (its
pooled variance and priors use plain ``np.var``). :func:`combat_frame` therefore drops, in
order, rows whose values are all null, rows of single-experiment covariate levels, and value
columns still holding a null. NaN and ±inf count as null.

Used by the ``combatfeatures`` and ``combatovwt`` stages and by fisseqborn's
``Profiles.combat`` / ``OvwtScores.combat``.
"""

import logging
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import polars as pl

from fisseq_common.variant import variant_type_expr

logger = logging.getLogger(__name__)

#: How many names a warning lists before eliding the rest.
_SHOW = 5

#: ComBat covariates: a column name, a polars expression, or a list of them.
Covariates = str | pl.Expr | Sequence[str | pl.Expr] | None

_CATEGORICAL = (pl.Boolean, pl.String, pl.Categorical, pl.Enum)


def _names(values: Sequence[Any]) -> str:
    shown = ", ".join(str(v) for v in values[:_SHOW])
    return shown + (", ..." if len(values) > _SHOW else "")


def is_synonymous(label_column: str) -> pl.Expr:
    """Whether ``label_column`` is a synonymous label (tagged or not), as ``is_synonymous``:
    the covariate the ComBat stages use."""
    return (
        (variant_type_expr(label_column) == "Synonymous")
        .fill_null(False)
        .alias("is_synonymous")
    )


def pooled_synonymous(label_column: str) -> pl.Expr:
    """``label_column`` with every synonymous label (tagged or not) replaced by
    ``"Synonymous"``, as ``variant``: the covariate the ComBat stages use. Every other label,
    WT included, keeps its own level."""
    return (
        pl.when(variant_type_expr(label_column) == "Synonymous")
        .then(pl.lit("Synonymous"))
        .otherwise(pl.col(label_column))
        .alias("variant")
    )


def combat(
    x: np.ndarray,
    batch: Sequence[Any] | np.ndarray,
    covariates: Optional[Mapping[str, Sequence[Any] | np.ndarray]] = None,
    *,
    continuous: Sequence[str] = (),
    mean_only: bool = False,
    eb: bool = True,
) -> np.ndarray:
    """ComBat-correct ``x`` (samples × features) for ``batch``, keeping ``covariates``.

    ``covariates`` maps a name to one value per sample. Those named in ``continuous`` enter
    the model as they are; the others are categorical (one-hot, first level dropped).
    ``None`` corrects for the batch alone. ``mean_only`` removes only the location effect. ``eb=False`` uses each
    batch's least-squares location and scale without the empirical-Bayes shrinkage, which is
    also what happens with a single feature (the priors need at least two).

    Raises
    ------
    ValueError
        On a non-finite value, fewer than two batches or a batch with fewer than two rows.
    """
    try:
        import pandas as pd
        from neuroCombat import neuroCombat
    except ImportError as err:
        raise ImportError(
            "ComBat needs neuroCombat and pandas: install fisseq-common[combat]"
        ) from err

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (samples × features), got shape {x.shape}")
    batch = np.asarray(batch, dtype=object)
    if len(batch) != x.shape[0]:
        raise ValueError(f"batch has {len(batch)} entries for {x.shape[0]} samples")
    if not np.isfinite(x).all():
        raise ValueError(
            "x contains null, NaN or infinite values; ComBat needs a complete matrix "
            "(see combat_frame)"
        )
    levels, counts = np.unique(batch.astype(str), return_counts=True)
    if len(levels) < 2:
        raise ValueError(f"ComBat needs at least 2 batches, got {len(levels)}")
    small = levels[counts < 2]
    if len(small):
        raise ValueError(
            f"Every batch needs at least 2 rows; these have fewer: {_names(list(small))}"
        )
    if eb and x.shape[1] < 2:
        logger.info("A single column: ComBat runs without empirical Bayes")
        eb = False

    covars: dict[str, np.ndarray] = {"batch": batch.astype(str)}
    categorical: list[str] = []
    continuous = list(continuous)
    unknown = [c for c in continuous if c not in (covariates or {})]
    if unknown:
        raise ValueError(f"continuous names no covariate: {_names(unknown)}")
    for name, values in (covariates or {}).items():
        if name == "batch":
            raise ValueError("A covariate can't be named 'batch'")
        if name in continuous:
            values = np.asarray(values, dtype=np.float64)
        else:
            values = np.asarray(values, dtype=object).astype(str)
            categorical.append(name)
        if len(values) != x.shape[0]:
            raise ValueError(
                f"covariate {name!r} has {len(values)} entries for {x.shape[0]} samples"
            )
        covars[name] = values
    with warnings.catch_warnings():
        if x.shape[1] < 2:
            # neuroCombat computes the (unused) priors' variance over a single feature
            warnings.simplefilter("ignore", RuntimeWarning)
        # A numpy array, not a DataFrame: neuroCombat casts DataFrames to float32.
        out = neuroCombat(
            dat=x.T,
            covars=pd.DataFrame(covars),
            batch_col="batch",
            categorical_cols=categorical,
            continuous_cols=continuous,
            eb=eb,
            parametric=True,
            mean_only=mean_only,
        )["data"]
    return np.asarray(out, dtype=np.float64).T


def stack_batches(
    frames: Mapping[str, pl.DataFrame], *, batch_column: str = "meta_experiment"
) -> pl.DataFrame:
    """Stack per-experiment tables, tagging each row with its experiment in ``batch_column``.

    Only the columns every table has are kept; a warning names each table's dropped ones.
    """
    if not frames:
        raise ValueError("No tables to stack")
    common = set.intersection(*(set(df.columns) for df in frames.values()))
    for name, df in frames.items():
        dropped = [c for c in df.columns if c not in common]
        if dropped:
            logger.warning(
                "Experiment %s: dropped %d column(s) not in every experiment (%s)",
                name,
                len(dropped),
                _names(dropped),
            )
    first = next(iter(frames.values()))
    columns = [c for c in first.columns if c in common]
    return pl.concat(
        [
            df.select(columns).with_columns(pl.lit(name).alias(batch_column))
            for name, df in frames.items()
        ],
        how="vertical_relaxed",
    )


def _missing(column: str) -> pl.Expr:
    value = pl.col(column).cast(pl.Float64)
    return value.is_null() | ~value.is_finite()


def _drop_single_batch_levels(
    df: pl.DataFrame, column: str, name: str, batch_column: str
) -> pl.DataFrame:
    """Drop the rows whose level of ``column`` occurs in only one batch, with a warning
    naming the levels."""
    n_batches = df.group_by(column).agg(pl.col(batch_column).n_unique().alias("n"))
    # a null level is left for the null check to report
    single = (
        n_batches.filter(pl.col("n") < 2)
        .get_column(column)
        .drop_nulls()
        .sort()
        .to_list()
    )
    if single:
        logger.warning(
            "Dropped the rows of %d level(s) of covariate %s seen in only one experiment "
            "(%s): ComBat can't tell them apart from the batch",
            len(single),
            name,
            _names(single),
        )
        df = df.filter(~pl.col(column).is_in(single).fill_null(False))
    return df


def _as_list(covariates: Covariates) -> list[str | pl.Expr]:
    if covariates is None:
        return []
    if isinstance(covariates, (str, pl.Expr)):
        return [covariates]
    return list(covariates)


def _covariate_exprs(covariates: list[str | pl.Expr]) -> list[tuple[str, pl.Expr]]:
    """(display name, expression) for each covariate."""
    out = []
    for cov in covariates:
        if isinstance(cov, str):
            out.append((cov, pl.col(cov)))
        elif isinstance(cov, pl.Expr):
            name = cov.meta.output_name(raise_if_undetermined=False)
            out.append((name or str(cov), cov))
        else:
            raise TypeError(
                f"A covariate is a column name or a polars expression, got {type(cov).__name__}"
            )
    return out


def combat_frame(
    df: pl.DataFrame,
    columns: Sequence[str],
    *,
    label_column: str,
    batch_column: str = "meta_experiment",
    covariates: Covariates = None,
    mean_only: bool = False,
) -> pl.DataFrame:
    """ComBat-correct ``columns`` of a table stacked across experiments (one row per variant
    and experiment), keeping ``covariates``. Values are replaced in place.

    ``covariates`` is a column name, a polars expression (e.g. :func:`pooled_synonymous`) or
    a list of them; ``None`` models the batch alone. Expressions are evaluated on the whole
    table, before any row is dropped. A numeric covariate is continuous; a boolean, string,
    categorical or enum one is categorical.

    Before correcting, each step logging a warning: rows whose ``columns`` are all null
    (NaN and ±inf included) are dropped, then the rows of a categorical covariate's levels
    seen in only one experiment, then the ``columns`` still holding a null (left out of the
    result), then the covariates left constant. Other columns are carried along
    unchanged. Rows are sorted by ``label_column``, then ``batch_column``.

    Raises
    ------
    ValueError
        If no column survives, a covariate holds a null (or NaN or ±inf) or has an
        unsupported dtype, or as :func:`combat` does.
    """
    columns = list(columns)
    if not columns:
        raise ValueError("No columns to correct")
    covariates = _as_list(covariates)
    covs = _covariate_exprs(covariates)
    named = [c for c in covariates if isinstance(c, str)]
    missing = [
        c for c in (label_column, batch_column, *columns, *named) if c not in df.columns
    ]
    if missing:
        raise ValueError(f"Columns not found: {', '.join(missing)}")
    temp = [f"__combat_cov{i}" for i in range(len(covs))]
    df = df.with_columns(expr.alias(t) for (_, expr), t in zip(covs, temp))

    all_null = pl.all_horizontal(_missing(c) for c in columns)
    n_empty = df.select(all_null.sum()).item()
    if n_empty:
        logger.warning(
            "Dropped %d row(s) with no value in any of the %d column(s) to correct",
            n_empty,
            len(columns),
        )
        df = df.filter(~all_null)

    for (name, _), t in zip(covs, temp):
        if isinstance(df.schema[t], _CATEGORICAL):
            df = _drop_single_batch_levels(df, t, name, batch_column)

    counts = df.select(_missing(c).sum().alias(c) for c in columns).row(0, named=True)
    holey = [c for c in columns if counts[c]]
    if holey:
        logger.warning(
            "Dropped %d of %d column(s) holding a null, NaN or infinite value (%s)",
            len(holey),
            len(columns),
            _names(holey),
        )
        df = df.drop(holey)
        columns = [c for c in columns if c not in holey]
    if not columns:
        raise ValueError(
            "Every column to correct holds a null; nothing left to correct"
        )
    if df.height == 0:
        raise ValueError("No rows left to correct")

    df = df.sort(label_column, batch_column, maintain_order=True)
    values: dict[str, np.ndarray] = {}
    continuous: list[str] = []
    for (name, _), t in zip(covs, temp):
        col = df.get_column(t)
        if col.dtype.is_numeric():
            if df.select(_missing(t).any()).item():
                raise ValueError(
                    f"Covariate {name} holds a null, NaN or infinite value"
                )
        elif isinstance(col.dtype, _CATEGORICAL):
            if col.null_count():
                raise ValueError(f"Covariate {name} holds a null")
        else:
            raise ValueError(
                f"Covariate {name} has dtype {col.dtype}: use a numeric (continuous) or "
                "boolean, string, categorical or enum (categorical) one"
            )
        if col.n_unique() < 2:
            logger.warning(
                "Covariate %s is constant (%s) over the rows corrected: left out",
                name,
                col[0],
            )
            continue
        if col.dtype.is_numeric():
            continuous.append(t)
        values[t] = col.to_numpy()
    if covs and not values:
        logger.warning("No covariate left: ComBat models the batch alone")
    corrected = combat(
        df.select(columns).cast(pl.Float64).to_numpy(),
        df.get_column(batch_column).to_numpy(),
        values or None,
        continuous=continuous,
        mean_only=mean_only,
    )
    return df.drop(temp).with_columns(
        pl.Series(c, corrected[:, i], dtype=pl.Float64) for i, c in enumerate(columns)
    )
