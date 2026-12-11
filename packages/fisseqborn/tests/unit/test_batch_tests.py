import matplotlib
import numpy as np
import polars as pl
import pytest
from scipy import stats

import fisseqborn as fb
from fisseqborn.batch_tests import (
    _permanova_pair,
    _permute_labels,
    _ss_within_distances,
)

matplotlib.use("Agg")


@pytest.fixture
def profiles() -> pl.DataFrame:
    """T1_R1 and T1_R2 replicate v0-v29 (T1_R2 shifted on f0); T1_R3 is T1_R1 plus noise;
    T2_R1 has disjoint variants."""
    rng = np.random.default_rng(0)
    n, k = 30, 4
    base = rng.normal(size=(n, k))
    shift = np.zeros(k)
    shift[0] = 1.5

    def batch(name: str, x: np.ndarray, prefix: str = "v") -> pl.DataFrame:
        return pl.DataFrame(
            {
                "meta_experiment": [name] * len(x),
                "meta_aa_changes": [f"{prefix}{i}" for i in range(len(x))],
                **{f"f{j}": x[:, j] for j in range(k)},
            }
        )

    return pl.concat(
        [
            batch("T1_R1", base + rng.normal(0, 0.3, (n, k))),
            batch("T1_R2", base + shift + rng.normal(0, 0.3, (n, k))),
            batch("T1_R3", base + rng.normal(0, 0.3, (n, k))),
            batch("T2_R1", rng.normal(size=(n, k)), prefix="w"),
        ]
    )


def _pair(df: pl.DataFrame, a: str, b: str, col: str) -> tuple[np.ndarray, np.ndarray]:
    xa = df.filter(pl.col("meta_experiment") == a).sort("meta_aa_changes")[col]
    xb = df.filter(pl.col("meta_experiment") == b).sort("meta_aa_changes")[col]
    return xa.to_numpy(), xb.to_numpy()


def test_anova_is_paired_t_squared(profiles):
    res = fb.BatchTestMatrix.anova(
        profiles, batch="meta_experiment", label="meta_aa_changes", score="f0"
    )
    assert res.batches == ["T1_R1", "T1_R2", "T1_R3", "T2_R1"]
    a, b = _pair(profiles, "T1_R1", "T1_R2", "f0")
    t = stats.ttest_rel(a, b)
    i, j = 0, 1
    assert res.f[i, j] == pytest.approx(t.statistic**2)
    assert res.p[i, j] == pytest.approx(t.pvalue)
    assert res.f[j, i] == res.f[i, j]
    assert np.isnan(np.diag(res.f)).all()
    assert np.isnan(res.f[0, 3]) and res.n_shared[0, 3] == 0
    assert res.n_shared[0, 0] == 30 and res.n_shared[0, 1] == 30


def test_permanova_on_one_feature_matches_anova(profiles):
    kw = {"batch": "meta_experiment", "label": "meta_aa_changes"}
    anova = fb.BatchTestMatrix.anova(profiles, score="f0", **kw)
    perm = fb.BatchTestMatrix.permanova(
        profiles, features=["f0"], metric="euclidean", permutations=99, **kw
    )
    finite = np.isfinite(anova.f)
    assert np.array_equal(finite, np.isfinite(perm.f))
    assert np.allclose(perm.f[finite], anova.f[finite])


def test_permanova_detects_shift(profiles):
    res = fb.BatchTestMatrix.permanova(profiles, permutations=199)
    pos = {b: i for i, b in enumerate(res.batches)}
    shifted = res.p[pos["T1_R1"], pos["T1_R2"]]
    same = res.p[pos["T1_R1"], pos["T1_R3"]]
    assert shifted == pytest.approx(1 / 200)
    assert same > 0.05
    assert res.f[pos["T1_R1"], pos["T1_R2"]] > res.f[pos["T1_R1"], pos["T1_R3"]]
    assert np.allclose(res.f, res.f.T, equal_nan=True)
    assert np.isnan(res.f[pos["T1_R1"], pos["T2_R1"]])
    assert res.params["metric"] == "euclidean" and res.params["n_features"] == 4


def test_permanova_reproducible_across_jobs(profiles):
    one = fb.BatchTestMatrix.permanova(profiles, permutations=99, seed=3)
    two = fb.BatchTestMatrix.permanova(profiles, permutations=99, seed=3, n_jobs=2)
    assert np.array_equal(one.p, two.p, equal_nan=True)


def test_permanova_metric_and_min_shared(profiles):
    res = fb.BatchTestMatrix.permanova(
        profiles, metric="pearson", permutations=19, min_shared=31
    )
    assert np.isnan(res.f).all()
    res = fb.BatchTestMatrix.permanova(profiles, metric="pearson", permutations=19)
    assert np.isfinite(res.f[0, 1]) and res.f[0, 1] >= 0
    assert res.params["metric"] == "pearson" and res.params["sqrt"] is True


def test_permanova_from_profiles(profiles):
    ds = fb.Profiles(profiles)
    res = fb.BatchTestMatrix.permanova(ds, permutations=19)
    assert res.params["batch"] == "meta_experiment"
    assert res.params["n_features"] == 4


def test_permanova_pair_identical_rows_is_nan():
    x = np.arange(10.0)[:, None]
    d = np.abs(np.vstack([x, x]) - np.vstack([x, x]).T)
    f, p = _permanova_pair(d, 10, 9, np.random.default_rng(0))
    assert np.isnan(f) and np.isnan(p)


def test_save_load_round_trip(profiles, tmp_path):
    res = fb.BatchTestMatrix.permanova(profiles, permutations=19)
    path = tmp_path / "sub" / "permanova.parquet"
    assert res.save(path) is res
    back = fb.BatchTestMatrix.load(path)
    assert back.batches == res.batches and back.test == "permanova"
    assert back.params == res.params
    assert np.array_equal(back.f, res.f, equal_nan=True)
    assert np.array_equal(back.p, res.p, equal_nan=True)
    assert np.array_equal(back.n_shared, res.n_shared)
    assert back.pairs().equals(res.pairs())


def test_matrix_views(profiles):
    res = fb.BatchTestMatrix.permanova(profiles, permutations=19)
    f = res.matrix("f")
    assert f.metric.label == "pseudo-F" and f.symmetric
    assert np.array_equal(f.n_shared, res.n_shared)
    logp = res.matrix("-log10p").values
    assert np.allclose(logp, -np.log10(res.p), equal_nan=True)
    with pytest.raises(ValueError, match="value"):
        res.matrix("q")  # type: ignore[arg-type]


def test_partial_r2_is_paired_share_of_variance(profiles):
    res = fb.BatchTestMatrix.anova(
        profiles, batch="meta_experiment", label="meta_aa_changes", score="f0"
    )
    a, b = _pair(profiles, "T1_R1", "T1_R2", "f0")
    d = a - b
    ss_e = len(d) * d.mean() ** 2 / 2
    ss_r = ((d - d.mean()) ** 2).sum() / 2
    pct = res.matrix("partial_r2")
    assert pct.values[0, 1] == pytest.approx(100 * ss_e / (ss_e + ss_r))
    assert pct.metric.label.startswith("% variance explained by batch")
    assert np.isnan(np.diag(pct.values)).all()
    finite = pct.values[np.isfinite(pct.values)]
    assert finite.size and ((finite >= 0) & (finite <= 100)).all()


@pytest.mark.parametrize("value", ["f", "p", "-log10p", "partial_r2"])
def test_heatmaps_draw(profiles, tmp_path, value):
    perm = fb.BatchPermanovaHeatmap(profiles, permutations=19, value=value)
    _, ax = perm.plot()
    mat = perm.matrix()
    assert list(mat.index) == ["T1_R1", "T1_R2", "T1_R3", "T2_R1"]
    assert len(ax.texts) == int(np.isfinite(mat.to_numpy()).sum())
    assert ax.get_facecolor()[:3] == (0.0, 0.0, 0.0)

    perm.result.save(tmp_path / "p.parquet")
    again = fb.BatchPermanovaHeatmap(
        fb.BatchTestMatrix.load(tmp_path / "p.parquet"), value=value
    )
    assert np.allclose(again.matrix(), mat, equal_nan=True)

    anova = fb.BatchAnovaHeatmap(
        profiles,
        batch="meta_experiment",
        label="meta_aa_changes",
        score="f0",
        value=value,
    )
    anova.plot()
    assert anova.pairs().columns == ["batch_a", "batch_b", "f", "p", "n_shared"]


def test_heatmap_stars(profiles):
    from fisseqborn.batch_correlation import _stars

    perm = fb.BatchPermanovaHeatmap(profiles, permutations=19, stars=True)
    _, ax = perm.plot()
    mat = perm.matrix()
    i, j = 0, 1
    expected = f"{mat.iat[i, j]:.2f}\n{_stars(perm.result.p[i, j])}"
    assert expected in [t.get_text() for t in ax.texts]
    assert all("\n" in t.get_text() for t in ax.texts)

    with pytest.warns(UserWarning, match="already show p"):
        fb.BatchAnovaHeatmap(
            profiles,
            batch="meta_experiment",
            label="meta_aa_changes",
            score="f0",
            value="p",
            stars=True,
        )


def test_heatmap_rejects_wrong_result(profiles):
    anova = fb.BatchTestMatrix.anova(
        profiles, batch="meta_experiment", label="meta_aa_changes", score="f0"
    )
    with pytest.raises(ValueError, match="permanova"):
        fb.BatchPermanovaHeatmap(anova)
    with pytest.raises(ValueError, match="score"):
        fb.BatchAnovaHeatmap(profiles, batch="meta_experiment", label="meta_aa_changes")


def _groups(df: pl.DataFrame, col: str, by: str = "meta_experiment") -> list:
    return [
        g.get_column(col).to_numpy()
        for _, g in df.sort(by).group_by(by, maintain_order=True)
    ]


def test_omnibus_anova_matches_f_oneway(profiles):
    res = fb.BatchTest.anova(profiles, score=["f0", "f1"])
    assert res.test == "anova" and res.params == {
        "batch": "meta_experiment",
        "scores": ["f0", "f1"],
    }
    t = res.table
    assert t.get_column("score").to_list() == ["f0", "f1"]
    for row in t.iter_rows(named=True):
        ref = stats.f_oneway(*_groups(profiles, row["score"]))
        assert row["f"] == pytest.approx(ref.statistic)
        assert row["p"] == pytest.approx(ref.pvalue)
        assert row["n"] == 120 and row["n_batches"] == 4
        assert (row["df_between"], row["df_within"]) == (3, 116)
        assert row["r2"] == pytest.approx(row["ss_between"] / row["ss_total"])
    q = stats.false_discovery_control(t.get_column("p").to_numpy())
    assert np.allclose(t.get_column("q").to_numpy(), q)


def test_omnibus_permanova_on_one_feature_matches_anova(profiles):
    anova = fb.BatchTest.anova(profiles, score="f0")
    perm = fb.BatchTest.permanova(profiles, features=["f0"], permutations=99)
    for col in ["f", "ss_between", "ss_within", "ss_total", "r2"]:
        assert perm.table[col][0] == pytest.approx(anova.table[col][0])
    assert perm.table["batch"][0] == "meta_experiment"


def test_omnibus_permanova_paths_agree(profiles):
    # sqrt cosine runs in feature space; the same distances precomputed run on D²
    fast = fb.BatchTest.permanova(profiles, metric="cosine", permutations=49)
    x = profiles.select(["f0", "f1", "f2", "f3"]).to_numpy()
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    d = np.sqrt(np.clip(1 - xn @ xn.T, 0, None))
    labels = np.repeat(np.arange(4), 30)
    counts = np.full(4, 30.0)
    ss_w = _ss_within_distances(d**2, labels, counts)
    ss_t = (d**2).sum() / (2 * len(d))
    assert fast.table["ss_within"][0] == pytest.approx(ss_w)
    assert fast.table["ss_total"][0] == pytest.approx(ss_t)
    # and through the distance-matrix path itself (cityblock on one feature = euclidean)
    eu = fb.BatchTest.permanova(profiles, features=["f0"], permutations=49)
    cb = fb.BatchTest.permanova(
        profiles, features=["f0"], metric="cityblock", permutations=49
    )
    assert cb.table["f"][0] == pytest.approx(eu.table["f"][0])
    assert cb.table["p"][0] == eu.table["p"][0]


def test_omnibus_permanova_detects_shift(profiles):
    pair = profiles.filter(pl.col("meta_experiment").is_in(["T1_R1", "T1_R2"]))
    assert fb.BatchTest.permanova(pair, permutations=199).table["p"][0] == (
        pytest.approx(1 / 200)
    )
    same = profiles.filter(pl.col("meta_experiment").is_in(["T1_R1", "T1_R3"]))
    assert fb.BatchTest.permanova(same, permutations=199).table["p"][0] > 0.05


def test_permute_labels_stays_within_strata():
    rng = np.random.default_rng(0)
    codes = np.array([0, 0, 1, 1, 2, 0, 1, 2])
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    perms = _permute_labels(codes, strata, rng, 50)
    for s in (0, 1):
        idx = strata == s
        for row in perms:
            assert sorted(row[idx]) == sorted(codes[idx])
    assert len({tuple(r) for r in perms}) > 1


def test_omnibus_permanova_strata_and_jobs(profiles):
    df = profiles.with_columns(
        meta_group=(pl.col("meta_aa_changes").str.slice(1).cast(pl.Int64) % 2)
    )
    kw = {"batch": "meta_group", "strata": "meta_experiment", "permutations": 299}
    one = fb.BatchTest.permanova(df, seed=3, **kw)
    two = fb.BatchTest.permanova(df, seed=3, n_jobs=2, **kw)
    assert one.table.equals(two.table)
    assert one.table["n_batches"][0] == 2
    assert one.params["strata"] == "meta_experiment"


def test_omnibus_permanova_from_profiles(profiles):
    res = fb.BatchTest.permanova(fb.Profiles(profiles), permutations=19)
    assert res.params["batch"] == "meta_experiment"
    assert res.params["n_features"] == 4


def test_omnibus_edge_cases(profiles):
    one = profiles.filter(pl.col("meta_experiment") == "T1_R1")
    assert np.isnan(fb.BatchTest.permanova(one, permutations=9).table["f"][0])
    assert np.isnan(fb.BatchTest.anova(one, score="f0").table["p"][0])
    flat = profiles.with_columns(f0=pl.lit(1.0))
    res = fb.BatchTest.permanova(flat, features=["f0"], permutations=9)
    assert np.isnan(res.table["f"][0]) and np.isnan(res.table["p"][0])
    holes = profiles.with_columns(
        f0=pl.when(pl.int_range(pl.len()) < 5).then(None).otherwise(pl.col("f0"))
    )
    assert fb.BatchTest.permanova(holes, permutations=9).table["n"][0] == 115
    assert fb.BatchTest.anova(holes, score="f0").table["n"][0] == 115
    dup = pl.concat([profiles, profiles])
    assert fb.BatchTest.anova(dup, score="f0").table["n"][0] == 240


def test_omnibus_save_load_round_trip(profiles, tmp_path):
    for res in (
        fb.BatchTest.permanova(profiles, permutations=19),
        fb.BatchTest.anova(profiles, score=["f0", "f1"]),
    ):
        path = tmp_path / "sub" / f"{res.test}.parquet"
        assert res.save(path) is res
        back = fb.BatchTest.load(path)
        assert back.test == res.test and back.params == res.params
        assert back.table.equals(res.table)
    fb.BatchTestMatrix.anova(
        profiles, batch="meta_experiment", label="meta_aa_changes", score="f0"
    ).save(tmp_path / "m.parquet")
    with pytest.raises(ValueError, match="BatchTest.save"):
        fb.BatchTest.load(tmp_path / "m.parquet")
