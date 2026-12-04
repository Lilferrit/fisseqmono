"""fisseq_common.combat: ComBat (neuroCombat) with is_synonymous as a covariate, and the null
handling around it."""

import logging

import numpy as np
import polars as pl
import pytest

from fisseq_common.combat import (
    combat,
    combat_frame,
    stack_batches,
)

BATCHES = ("A", "B", "C")
SHIFT = {"A": 0.0, "B": 3.0, "C": -2.0}
SCALE = {"A": 1.0, "B": 2.5, "C": 0.5}


def _label(v: int) -> str:
    """Every fourth variant synonymous (``A<n>A``), the others missense (``A<n>V``)."""
    return f"A{v + 1}A" if v % 4 == 0 else f"A{v + 1}V"


def _table(
    n_variants: int = 40,
    n_features: int = 4,
    seed: int = 0,
    batches: dict[str, tuple[float, float]] | None = None,
    effect_scale: float = 2.0,
) -> pl.DataFrame:
    """Every variant in every batch, as ComBat models it: a per-variant effect shared by every
    batch, plus each batch's shift and its scale of the noise."""
    rng = np.random.default_rng(seed)
    effect = rng.normal(scale=effect_scale, size=(n_variants, n_features))
    if batches is None:
        batches = {b: (SHIFT[b], SCALE[b]) for b in BATCHES}
    rows = []
    for b, (shift, scale) in batches.items():
        noise = rng.normal(scale=0.5, size=(n_variants, n_features))
        values = effect + shift + scale * noise
        for v in range(n_variants):
            rows.append(
                {
                    "meta_aa_changes": _label(v),
                    "meta_experiment": b,
                    **{f"f{j}_median": values[v, j] for j in range(n_features)},
                }
            )
    return pl.DataFrame(rows)


def _features(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith("meta_")]


def _batch_stats(df: pl.DataFrame, column: str) -> pl.DataFrame:
    """Each batch's mean and std."""
    return df.group_by("meta_experiment").agg(
        pl.col(column).mean().alias("mean"), pl.col(column).std().alias("std")
    )


# --- combat ---------------------------------------------------------------------------------


def test_combat_removes_batch_location_and_scale_and_keeps_variant_effects() -> None:
    """Shifts of 5 and noise scales 5x apart, over small variant effects. Variants have no
    effect of their own in the model (only is_synonymous), so ComBat sees each batch's whole
    spread: the locations and the spreads line up."""
    df = _table(
        effect_scale=0.5,
        batches={
            f"B{i}": (shift, scale)
            for i, (shift, scale) in enumerate(
                [(0, 1), (3, 2.5), (-2, 0.5), (1, 1.5), (-1, 0.8), (2, 2)]
            )
        },
    )
    out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    for f in _features(df):
        raw, stats = _batch_stats(df, f), _batch_stats(out, f)
        assert raw["mean"].max() - raw["mean"].min() > 4
        assert stats["mean"].max() - stats["mean"].min() < 0.25
        assert raw["std"].max() / raw["std"].min() > 2
        assert stats["std"].max() / stats["std"].min() < 1.3
        # within a batch the variants keep their order (the fitted synonymous effect is added
        # back unscaled, so the map is affine only within each class)
        both = out.join(df, on=["meta_aa_changes", "meta_experiment"], suffix="_raw")
        for _, group in both.group_by("meta_experiment"):
            assert np.corrcoef(group[f], group[f"{f}_raw"])[0, 1] > 0.95


def test_combat_returns_float64_samples_by_features() -> None:
    """The wrapper passes neuroCombat a features × samples float64 array and transposes
    back (a DataFrame would be cast to float32)."""
    df = _table(n_variants=10, n_features=3)
    x = df.select(_features(df)).to_numpy()
    out = combat(x, df["meta_experiment"].to_numpy(), df["meta_aa_changes"].to_numpy())
    assert out.shape == x.shape
    assert out.dtype == np.float64


def test_combat_without_covariate_and_mean_only() -> None:
    df = _table()
    x = df.select(_features(df)).to_numpy()
    batch = df["meta_experiment"].to_numpy()
    # without empirical Bayes: mean_only's EB (as in sva) shrinks each shift hard toward the
    # batch's average shift across features
    out = combat(x, batch, mean_only=True, eb=False)
    means = np.array([out[batch == b].mean(axis=0) for b in BATCHES])
    assert np.ptp(means, axis=0).max() < 1e-9
    # mean_only leaves each batch's spread alone
    stds = np.array([out[batch == b].std(axis=0) for b in BATCHES])
    raw = np.array([x[batch == b].std(axis=0) for b in BATCHES])
    assert np.allclose(stds, raw)


def test_one_column_skips_empirical_bayes(caplog) -> None:
    df = _table(n_features=1)
    with caplog.at_level(logging.INFO, logger="fisseq_common.combat"):
        out = combat_frame(df, ["f0_median"], label_column="meta_aa_changes")
    assert "without empirical Bayes" in caplog.text
    assert out["f0_median"].is_finite().all()
    stats = _batch_stats(out, "f0_median")
    assert stats["mean"].max() - stats["mean"].min() < 0.1


@pytest.mark.parametrize(
    "batch, match",
    [
        (["A"] * 6, "at least 2 batches"),
        (["A"] * 5 + ["B"], "at least 2 rows"),
    ],
)
def test_combat_rejects_degenerate_batches(batch, match) -> None:
    with pytest.raises(ValueError, match=match):
        combat(np.ones((6, 2)), batch)


def test_combat_rejects_non_finite_input() -> None:
    x = np.arange(12, dtype=float).reshape(6, 2)
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="complete matrix"):
        combat(x, ["A", "A", "A", "B", "B", "B"])


def test_neurocombat_spreads_a_single_nan_everywhere() -> None:
    """Why combat_frame drops nulls first: one NaN given to neuroCombat itself turns every
    corrected value NaN, in every feature."""
    import pandas as pd
    from neuroCombat import neuroCombat

    df = _table(n_variants=10, n_features=3)
    x = df.select(_features(df)).to_numpy()
    x[0, 0] = np.nan
    out = neuroCombat(
        dat=x.T,
        covars=pd.DataFrame({"batch": df["meta_experiment"].to_numpy()}),
        batch_col="batch",
    )["data"]
    assert np.isnan(out).all()


# --- covariate and single-experiment variants ------------------------------------------------


def test_variants_in_one_experiment_are_kept_and_corrected() -> None:
    only_a = pl.DataFrame(
        {
            "meta_aa_changes": ["A99V"],
            "meta_experiment": ["A"],
            **{f"f{j}_median": [1.0] for j in range(4)},
        }
    )
    df = pl.concat([_table(n_variants=10), only_a])
    out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    assert out.height == 31
    row = out.filter(pl.col("meta_aa_changes") == "A99V")
    assert row["meta_experiment"].to_list() == ["A"]
    assert row["f0_median"].is_finite().all()


def test_the_synonymous_difference_survives_and_batch_shifts_go() -> None:
    """Synonymous rows (tagged ones too) sit 4 below the others in every batch; batches are
    shifted and each holds a different mix of variants. The shifts go, the gap stays."""
    rng = np.random.default_rng(0)
    rows = []
    for b, shift in (("A", 0.0), ("B", 5.0), ("C", -3.0)):
        labels = [f"A{i}A" for i in range(10)] + [f"A{i}A:tag" for i in range(3)]
        labels += [f"A{i}V" for i in range(30) if rng.random() < 0.8]
        for label in labels:
            base = -4.0 if label.split(":")[0][-1] == "A" else 0.0
            rows.append(
                {
                    "meta_aa_changes": label,
                    "meta_experiment": b,
                    **{
                        f"f{j}_median": base + shift + rng.normal(scale=0.5)
                        for j in range(3)
                    },
                }
            )
    df = pl.DataFrame(rows)
    out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    synonymous = (
        pl.col("meta_aa_changes").str.split(":").list.first().str.ends_with("A")
    )
    for f in _features(df):
        means = out.group_by("meta_experiment", synonymous.alias("syn")).agg(
            pl.col(f).mean()
        )
        for syn in (True, False):
            m = means.filter(pl.col("syn") == syn)[f]
            assert m.max() - m.min() < 0.5
        gap = (
            means.filter(~pl.col("syn"))[f].mean()
            - means.filter(pl.col("syn"))[f].mean()
        )
        assert gap == pytest.approx(4.0, abs=0.5)


def test_a_constant_covariate_corrects_the_batch_alone(caplog) -> None:
    df = _table(n_variants=10).with_columns(
        pl.col("meta_aa_changes").str.replace(r"A$", "V")
    )
    with caplog.at_level(logging.WARNING, logger="fisseq_common.combat"):
        out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    assert "is_synonymous is constant" in caplog.text
    raw, stats = _batch_stats(df, "f0_median"), _batch_stats(out, "f0_median")
    assert raw["mean"].max() - raw["mean"].min() > 4
    assert stats["mean"].max() - stats["mean"].min() < 0.6


# --- nulls ------------------------------------------------------------------------------------


@pytest.fixture(params=[None, float("nan"), float("inf")], ids=["null", "nan", "inf"])
def missing(request) -> float | None:
    return request.param


def _set(df: pl.DataFrame, row: int, columns: list[str], value) -> pl.DataFrame:
    index = pl.int_range(pl.len()) == row
    return df.with_columns(
        pl.when(index)
        .then(pl.lit(value, dtype=pl.Float64))
        .otherwise(pl.col(c))
        .alias(c)
        for c in columns
    )


def test_a_row_with_every_value_missing_is_dropped(missing, caplog) -> None:
    df = _table(n_variants=10)
    df = _set(df, 0, _features(df), missing)
    with caplog.at_level(logging.WARNING, logger="fisseq_common.combat"):
        out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    assert "Dropped 1 row(s) with no value" in caplog.text
    # every feature column survives
    assert out.height == 29
    assert _features(out) == _features(df)
    assert all(out[c].is_finite().all() for c in _features(out))


def test_a_column_with_a_scattered_missing_value_is_dropped(missing, caplog) -> None:
    df = _table(n_variants=10)
    df = _set(df, 3, ["f1_median"], missing)
    with caplog.at_level(logging.WARNING, logger="fisseq_common.combat"):
        out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    assert "Dropped 1 of 4 column(s)" in caplog.text
    assert "f1_median" in caplog.text
    assert _features(out) == ["f0_median", "f2_median", "f3_median"]
    assert out.height == 30
    assert all(out[c].is_finite().all() for c in _features(out))


def test_a_variant_left_in_one_experiment_by_empty_rows_is_kept() -> None:
    """A1A empty in B and C is left in A alone, and is still corrected."""
    df = _table(n_variants=10)
    rows = [
        i
        for i, (v, b) in enumerate(
            df.select("meta_aa_changes", "meta_experiment").rows()
        )
        if v == "A1A" and b != "A"
    ]
    for i in rows:
        df = _set(df, i, _features(df), None)
    out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    assert out.filter(pl.col("meta_aa_changes") == "A1A")[
        "meta_experiment"
    ].to_list() == ["A"]
    assert out.height == 28
    assert _features(out) == _features(df)


def test_every_column_missing_somewhere_is_an_error() -> None:
    df = _table(n_variants=10, n_features=2)
    df = _set(df, 0, ["f0_median"], None)
    df = _set(df, 1, ["f1_median"], None)
    with pytest.raises(ValueError, match="nothing left to correct"):
        combat_frame(df, _features(df), label_column="meta_aa_changes")


def test_other_columns_are_carried_along_unchanged() -> None:
    df = _table(n_variants=10).with_columns(
        meta_n_cells=pl.int_range(pl.len(), dtype=pl.Int64)
    )
    out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    joined = out.join(df, on=["meta_aa_changes", "meta_experiment"], suffix="_in")
    assert (joined["meta_n_cells"] == joined["meta_n_cells_in"]).all()
    assert out.select("meta_aa_changes", "meta_experiment").rows() == sorted(
        out.select("meta_aa_changes", "meta_experiment").rows()
    )


# --- stacking ---------------------------------------------------------------------------------


def test_stack_batches_keeps_shared_columns_and_warns(caplog) -> None:
    a = pl.DataFrame({"meta_aa_changes": ["x"], "f_median": [1.0], "g_median": [2.0]})
    b = pl.DataFrame({"meta_aa_changes": ["x"], "f_median": [3.0]})
    with caplog.at_level(logging.WARNING, logger="fisseq_common.combat"):
        out = stack_batches({"A": a, "B": b})
    assert out.columns == ["meta_aa_changes", "f_median", "meta_experiment"]
    assert out["meta_experiment"].to_list() == ["A", "B"]
    assert "Experiment A: dropped 1 column(s)" in caplog.text
