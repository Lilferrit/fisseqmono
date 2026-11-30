"""fisseq_common.combat: ComBat (neuroCombat) with the caller's covariates (pooled_synonymous in
the stages), and the row and null handling around it."""

import logging

import numpy as np
import polars as pl
import pytest

from fisseq_common.combat import (
    combat,
    combat_frame,
    is_synonymous,
    pooled_synonymous,
    stack_batches,
)

SYN = is_synonymous("meta_aa_changes")
POOLED = pooled_synonymous("meta_aa_changes")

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
    out = combat_frame(
        df, _features(df), label_column="meta_aa_changes", covariates=SYN
    )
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
    out = combat(
        x,
        df["meta_experiment"].to_numpy(),
        {"label": df["meta_aa_changes"].to_numpy()},
    )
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


def test_pooled_synonymous_pools_only_synonymous_labels() -> None:
    labels = ["A1A", "A2A:tag", "A1V", "WT", "A3*", "A4fs"]
    out = pl.DataFrame({"meta_aa_changes": labels}).select(POOLED)
    assert out.columns == ["variant"]
    assert out["variant"].to_list() == [
        "Synonymous",
        "Synonymous",
        "A1V",
        "WT",
        "A3*",
        "A4fs",
    ]


def test_pooled_synonymous_keeps_each_variants_effect() -> None:
    """Large per-variant effects, shifted and rescaled batches: after correction each
    non-synonymous variant reads about the same in every batch, and the variants keep their order."""
    df = _table(effect_scale=3.0)
    out = combat_frame(
        df, _features(df), label_column="meta_aa_changes", covariates=POOLED
    )
    assert out.columns == df.columns
    missense = out.filter(~pl.col("meta_aa_changes").str.ends_with("A"))
    for f in _features(df):
        stats = _batch_stats(out, f)
        assert stats["mean"].max() - stats["mean"].min() < 0.5
        spread = missense.group_by("meta_aa_changes").agg(pl.col(f).std())[f]
        raw_spread = (
            df.filter(~pl.col("meta_aa_changes").str.ends_with("A"))
            .group_by("meta_aa_changes")
            .agg(pl.col(f).std())[f]
        )
        assert raw_spread.mean() > 2.0
        assert spread.mean() < 0.8
        raw = (
            df.group_by("meta_aa_changes").agg(pl.col(f).mean()).sort("meta_aa_changes")
        )
        new = (
            out.group_by("meta_aa_changes")
            .agg(pl.col(f).mean())
            .sort("meta_aa_changes")
        )
        assert np.corrcoef(raw[f], new[f])[0, 1] > 0.95


def test_pooled_synonymous_drops_non_synonymous_variants_in_one_experiment(
    caplog,
) -> None:
    """A99V (missense, A only) is dropped; A98A (synonymous, A only) shares the pooled level
    and is kept."""
    only_a = pl.DataFrame(
        {
            "meta_aa_changes": ["A99V", "A98A"],
            "meta_experiment": ["A", "A"],
            **{f"f{j}_median": [1.0, 2.0] for j in range(4)},
        }
    )
    df = pl.concat([_table(n_variants=10), only_a])
    with caplog.at_level(logging.WARNING, logger="fisseq_common.combat"):
        out = combat_frame(
            df, _features(df), label_column="meta_aa_changes", covariates=POOLED
        )
    assert "1 level(s) of covariate variant seen in only one experiment (A99V)" in (
        caplog.text
    )
    assert out.height == 31
    assert "A99V" not in out["meta_aa_changes"].to_list()
    assert (
        out.filter(pl.col("meta_aa_changes") == "A98A")["f0_median"].is_finite().all()
    )


def test_a_level_in_one_experiment_is_dropped_for_any_categorical_covariate(
    caplog,
) -> None:
    """With is_synonymous: synonymous rows only in A are dropped (they'd be confounded with
    A's batch effect); the covariate is then constant and left out."""
    df = _table(n_variants=10).with_columns(
        pl.when(pl.col("meta_experiment") == "A")
        .then(pl.col("meta_aa_changes"))
        .otherwise(pl.col("meta_aa_changes").str.replace(r"A$", "V"))
        .alias("meta_aa_changes")
    )
    with caplog.at_level(logging.WARNING, logger="fisseq_common.combat"):
        out = combat_frame(
            df, _features(df), label_column="meta_aa_changes", covariates=SYN
        )
    assert "covariate is_synonymous seen in only one experiment (True)" in caplog.text
    assert out.height == 27
    assert not out["meta_aa_changes"].str.ends_with("A").any()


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
    out = combat_frame(
        df, _features(df), label_column="meta_aa_changes", covariates=SYN
    )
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
        out = combat_frame(
            df, _features(df), label_column="meta_aa_changes", covariates=SYN
        )
    assert "Covariate is_synonymous is constant" in caplog.text
    assert "batch alone" in caplog.text
    raw, stats = _batch_stats(df, "f0_median"), _batch_stats(out, "f0_median")
    assert raw["mean"].max() - raw["mean"].min() > 4
    assert stats["mean"].max() - stats["mean"].min() < 0.6


def _shifted_by_group(seed: int = 0) -> pl.DataFrame:
    """Rows of group ``g1`` sit 4 above ``g0`` in every batch; batches are shifted and hold
    different mixes of the groups."""
    rng = np.random.default_rng(seed)
    rows = []
    for b, shift, n1 in (("A", 0.0, 5), ("B", 5.0, 15), ("C", -3.0, 10)):
        for i in range(20):
            g = "g1" if i < n1 else "g0"
            base = 4.0 if g == "g1" else 0.0
            rows.append(
                {
                    "meta_aa_changes": f"A{i}V",
                    "meta_experiment": b,
                    "meta_group": g,
                    "meta_dose": base,
                    **{
                        f"f{j}_median": base + shift + rng.normal(scale=0.5)
                        for j in range(3)
                    },
                }
            )
    return pl.DataFrame(rows)


def _gap(df: pl.DataFrame, f: str) -> float:
    means = df.group_by("meta_group").agg(pl.col(f).mean())
    return (
        means.filter(pl.col("meta_group") == "g1")[f].item()
        - means.filter(pl.col("meta_group") == "g0")[f].item()
    )


@pytest.mark.parametrize(
    "covariates",
    [
        "meta_group",
        pl.col("meta_group"),
        [pl.col("meta_group") == "g1"],
        "meta_dose",  # numeric: continuous
    ],
    ids=["name", "expr", "list", "continuous"],
)
def test_a_covariate_keeps_its_difference(covariates) -> None:
    df = _shifted_by_group()
    out = combat_frame(
        df, _features(df), label_column="meta_aa_changes", covariates=covariates
    )
    assert out.columns == df.columns
    for f in _features(df):
        assert _gap(out, f) == pytest.approx(4.0, abs=0.5)
        means = out.group_by("meta_experiment", "meta_group").agg(pl.col(f).mean())
        for g in ("g0", "g1"):
            m = means.filter(pl.col("meta_group") == g)[f]
            assert m.max() - m.min() < 0.6


def test_without_covariates_the_batch_alone_is_modelled() -> None:
    """The groups are mixed differently per batch: modelled as batch alone, part of the
    group gap is taken for batch effect."""
    df = _shifted_by_group()
    out = combat_frame(df, _features(df), label_column="meta_aa_changes")
    kept = combat_frame(
        df, _features(df), label_column="meta_aa_changes", covariates="meta_group"
    )
    assert not np.allclose(out["f0_median"], kept["f0_median"])
    assert abs(_gap(out, "f0_median") - 4.0) > abs(_gap(kept, "f0_median") - 4.0)


def test_the_continuous_covariate_reaches_neurocombat(monkeypatch) -> None:
    import neuroCombat

    seen = {}
    real = neuroCombat.neuroCombat

    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(neuroCombat, "neuroCombat", spy)
    df = _shifted_by_group()
    combat_frame(
        df,
        _features(df),
        label_column="meta_aa_changes",
        covariates=[pl.int_range(pl.len()).alias("row"), "meta_group"],
    )
    assert len(seen["continuous_cols"]) == 1
    assert len(seen["categorical_cols"]) == 1
    (cont,) = seen["continuous_cols"]
    assert seen["covars"][cont].dtype == np.float64


def test_covariate_expressions_see_every_row(caplog) -> None:
    """A window expression is evaluated before the empty rows are dropped: every batch has 20
    rows then, so ``full`` is constant (after the drop, A's rows would be False)."""
    df = _shifted_by_group()
    df = _set(df, 0, _features(df), None)
    full = (pl.len().over("meta_experiment") == 20).alias("full")
    with caplog.at_level(logging.WARNING, logger="fisseq_common.combat"):
        out = combat_frame(
            df, _features(df), label_column="meta_aa_changes", covariates=full
        )
    assert "Dropped 1 row(s)" in caplog.text
    assert "Covariate full is constant (True)" in caplog.text
    assert out.columns == df.columns


def test_a_constant_named_covariate_is_left_out(caplog) -> None:
    df = _shifted_by_group().with_columns(meta_plate=pl.lit("P1"))
    with caplog.at_level(logging.WARNING, logger="fisseq_common.combat"):
        out = combat_frame(
            df,
            _features(df),
            label_column="meta_aa_changes",
            covariates=["meta_plate", "meta_group"],
        )
    assert "Covariate meta_plate is constant" in caplog.text
    assert "batch alone" not in caplog.text
    assert _gap(out, "f0_median") == pytest.approx(4.0, abs=0.5)


def test_a_null_covariate_is_an_error() -> None:
    df = _shifted_by_group().with_columns(
        pl.when(pl.int_range(pl.len()) == 3)
        .then(None)
        .otherwise(pl.col("meta_group"))
        .alias("meta_group")
    )
    with pytest.raises(ValueError, match="Covariate meta_group holds a null"):
        combat_frame(
            df, _features(df), label_column="meta_aa_changes", covariates="meta_group"
        )


def test_a_missing_covariate_column_is_an_error() -> None:
    df = _shifted_by_group()
    with pytest.raises(ValueError, match="Columns not found: meta_nope"):
        combat_frame(
            df, _features(df), label_column="meta_aa_changes", covariates="meta_nope"
        )


def test_an_unsupported_covariate_dtype_is_an_error() -> None:
    df = _shifted_by_group().with_columns(meta_list=pl.concat_list("meta_dose"))
    with pytest.raises(ValueError, match="dtype"):
        combat_frame(
            df, _features(df), label_column="meta_aa_changes", covariates="meta_list"
        )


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
