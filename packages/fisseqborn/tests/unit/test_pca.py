import numpy as np
import polars as pl
import pytest

import fisseqborn as fb


@pytest.fixture
def pca_profiles() -> fb.Profiles:
    rng = np.random.default_rng(3)
    n, k = 40, 6
    latent = rng.normal(size=(n, 2))
    x = latent @ rng.normal(size=(2, k)) + rng.normal(0, 0.3, (n, k))
    labels = [f"A{i}A" if i < 10 else f"D{i}V" for i in range(n)]
    return fb.Profiles(
        pl.DataFrame(
            {"meta_aa_changes": labels} | {f"f{i}_median": x[:, i] for i in range(k)}
        )
    ).variant_type()


def test_pca_reduce_keeps_every_components_variance(pca_profiles):
    reduced = pca_profiles.pca_reduce(variance=0.8)
    ev = reduced.pca_explained_variance
    assert ev.height == 6
    assert ev.columns == [
        "component",
        "explained_variance_ratio",
        "cumulative_explained_variance",
        "retained",
    ]
    np.testing.assert_allclose(
        ev["cumulative_explained_variance"], np.cumsum(ev["explained_variance_ratio"])
    )
    assert ev["cumulative_explained_variance"][-1] == pytest.approx(1.0)
    assert ev["retained"].sum() == len(reduced.features)
    assert ev.filter("retained")["component"].to_list() == reduced.features
    # later transforms keep the fit; a new PCA replaces it
    chained = reduced.with_columns(pl.lit(1).alias("meta_x")).filter(
        pl.col("meta_is_control")
    )
    assert chained.pca_explained_variance is ev
    assert chained.pca_loadings is reduced.pca_loadings
    refit = chained.pca_reduce(variance=0.8)
    assert refit.pca_explained_variance is not ev


def test_pca_reduce_whiten(pca_profiles):
    plain = pca_profiles.pca_reduce(variance=0.9)
    white = pca_profiles.pca_reduce(variance=0.9, whiten=True)
    assert white.features == plain.features
    assert white.pca_explained_variance.equals(plain.pca_explained_variance)
    x_plain = plain.df.select(plain.features).to_numpy()
    x_white = white.df.select(white.features).to_numpy()
    np.testing.assert_allclose(x_white.var(axis=0, ddof=1), 1.0)
    np.testing.assert_allclose(x_white, x_plain / x_plain.std(axis=0, ddof=1))


def test_impact_scores_match_pca_reduce(pca_profiles):
    variances = [0.5, 0.9, 1.0]
    scored = pca_profiles.impact_scores(variances)
    assert scored.features == pca_profiles.features
    df = scored.df
    for v in variances:
        col = f"meta_impact_score_{v}"
        expected = (
            pca_profiles.pca_reduce(variance=v).impact_score(output_col=col).df[col]
        )
        np.testing.assert_allclose(df[col], expected)
    assert scored.pca_explained_variance.height == 6
    fb.RocPlot(
        scored,
        label="meta_variant_type",
        positive="Single Missense",
        score=[f"meta_impact_score_{v}" for v in variances],
    ).plot()


def test_impact_scores_requires_variant_type(pca_profiles):
    with pytest.raises(ValueError, match="variant_type"):
        pca_profiles.drop("meta_is_control").impact_scores([0.9])


def _dashed_lines(ax):
    return [ln for ln in ax.get_lines() if ln.get_linestyle() == "--"]


@pytest.mark.parametrize("kind", ["cumulative", "both"])
def test_explained_variance_plot_marks_thresholds(pca_profiles, kind):
    reduced = pca_profiles.pca_reduce(variance=0.9)
    plot = fb.ExplainedVariancePlot(reduced, kind=kind, thresholds=[0.5, 0.9])
    fig, ax = plot.plot()
    curve = ax.get_lines()[0]
    np.testing.assert_allclose(
        curve.get_ydata(),
        reduced.pca_explained_variance["cumulative_explained_variance"],
    )
    labels = ax.get_legend_handles_labels()[1]
    k = plot.n_components(0.9)
    assert f"0.9: {k} PCs" in labels
    assert len(_dashed_lines(ax)) == 4  # a horizontal and a vertical line per threshold
    if kind == "both":
        assert len(fig.axes) == 2 and len(fig.axes[1].patches) == 6


def test_explained_variance_plot_scree_and_fraction(pca_profiles):
    ev = pca_profiles.pca_reduce().pca_explained_variance
    _, ax = fb.ExplainedVariancePlot(ev, kind="scree", x="fraction").plot()
    assert len(ax.patches) == 6
    assert ax.patches[-1].get_x() + ax.patches[-1].get_width() / 2 == pytest.approx(1.0)


def test_explained_variance_plot_needs_a_fit(pca_profiles):
    with pytest.raises(ValueError, match="pca_reduce"):
        fb.ExplainedVariancePlot(pca_profiles)


def test_explained_variance_plot_after_chained_transforms(pca_profiles):
    chained = pca_profiles.pca_reduce(variance=1.0).with_columns(
        pl.lit("x").alias("meta_x")
    )
    _, ax = fb.ExplainedVariancePlot(chained).plot()
    np.testing.assert_allclose(
        ax.get_lines()[0].get_ydata(),
        chained.pca_explained_variance["cumulative_explained_variance"],
    )


@pytest.fixture
def two_fits(pca_profiles):
    narrow = pca_profiles.select(
        "meta_aa_changes", "meta_is_control", *pca_profiles.features[:4]
    )
    return {"Full": pca_profiles.pca_reduce(), "Narrow": narrow.pca_reduce()}


def _solid_lines(ax):
    return [ln for ln in ax.get_lines() if ln.get_linestyle() == "-"]


@pytest.mark.parametrize("kind", ["cumulative", "both"])
def test_explained_variance_plot_several_datasets(two_fits, kind):
    plot = fb.ExplainedVariancePlot(two_fits, kind=kind, thresholds=[0.5, 0.9])
    fig, ax = plot.plot()
    curves = _solid_lines(ax)
    assert len(curves) == 2
    for curve, reduced in zip(curves, two_fits.values()):
        np.testing.assert_allclose(
            curve.get_ydata(),
            reduced.pca_explained_variance["cumulative_explained_variance"],
        )
    labels = ax.get_legend_handles_labels()[1]
    assert {"Full", "Narrow"} <= set(labels)
    for name in two_fits:
        assert f"{name} 0.9: {plot.n_components(0.9, name)} PCs" in labels
    # one horizontal line per threshold, one vertical per threshold and dataset
    assert len(_dashed_lines(ax)) == 2 + 4
    with pytest.raises(ValueError, match="name"):
        plot.n_components(0.9)
    if kind == "both":
        assert len(fig.axes[1].get_lines()) == 2


def test_explained_variance_plot_several_datasets_scree_fraction(two_fits):
    plot = fb.ExplainedVariancePlot(
        two_fits, kind="scree", x="fraction", order=["Narrow", "Full"]
    )
    _, ax = plot.plot()
    assert not ax.patches
    lines = ax.get_lines()
    assert [ln.get_label() for ln in lines] == ["Narrow", "Full"]
    assert len(lines[0].get_xdata()) == 4 and len(lines[1].get_xdata()) == 6
    for ln in lines:
        assert ln.get_xdata()[-1] == pytest.approx(1.0)
