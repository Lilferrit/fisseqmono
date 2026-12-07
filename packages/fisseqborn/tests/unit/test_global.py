import numpy as np
import polars as pl
import pytest
from fisseqborn_testdata import PIPELINE_BATCHES, PIPELINE_VARIANTS

import fisseqborn as fb
from fisseq_common.global_aggregation import blocklist_vote, median_across_batches
from fisseqborn import global_aggregate

TRACK_FILES = {
    "blocklist",
    "median_aggregate",
    "pca_scores",
    "pca_components",
    "pca_variance_explained",
    "pca_reduced",
}


def _files(out):
    return {p.relative_to(out).as_posix() for p in out.rglob("*.parquet")}


def test_cli_writes_the_global_outputs(pipeline_dir, tmp_path, capsys):
    out = tmp_path / "global"
    global_aggregate.main(
        [str(pipeline_dir), "--out", str(out), "--min-correlation", "0.5"]
    )
    assert _files(out) == {f"feature_select/{f}.parquet" for f in TRACK_FILES} | {
        "ovwt_distinguishability/global_scores.parquet"
    }
    assert len(capsys.readouterr().out.splitlines()) == len(TRACK_FILES) + 1

    fs = out / "feature_select"
    # Every method the run aggregated (median and KS); Constant fails the blocklist in
    # every batch.
    median = pl.read_parquet(fs / "median_aggregate.parquet")
    assert median["meta_aa_changes"].to_list() == sorted(PIPELINE_VARIANTS)
    features = [c for c in median.columns if c != "meta_aa_changes"]
    assert features == sorted(
        f"{f}_{s}"
        for f in ("AreaShape_Area", "Mean_Nuclei_Intensity_MeanIntensity_CH1")
        for s in ("median", "KS")
    )

    blocklist = pl.read_parquet(fs / "blocklist.parquet")
    assert blocklist.columns == ["feature", "n_batches", "n_ok", "feature_ok"]
    assert blocklist["feature"].to_list() == sorted(blocklist["feature"].to_list())
    assert blocklist.height == 6

    # Full rank: as many components as the data supports.
    variance = pl.read_parquet(fs / "pca_variance_explained.parquet")
    n = min(len(PIPELINE_VARIANTS), len(features))
    assert variance["meta_component_idx"].to_list() == list(range(1, n + 1))
    scores = pl.read_parquet(fs / "pca_scores.parquet")
    assert scores.columns == [
        "meta_aa_changes",
        *[f"meta_pc_{i}" for i in range(1, n + 1)],
    ]
    components = pl.read_parquet(fs / "pca_components.parquet")
    assert components.columns == ["meta_component_idx", *features]
    reduced = pl.read_parquet(fs / "pca_reduced.parquet")
    k = next(
        i
        for i, c in enumerate(variance["meta_cumulative_variance_explained"], start=1)
        if c >= 0.9
    )
    assert reduced.columns == [
        "meta_aa_changes",
        *[f"meta_pc_{i}" for i in range(1, k + 1)],
        "meta_is_control",
        "meta_impact_score",
    ]

    global_scores = pl.read_parquet(
        out / "ovwt_distinguishability" / "global_scores.parquet"
    )
    assert global_scores.columns == [
        "meta_aa_changes",
        "meta_median_auroc_median_fold",
        "meta_num_experiments",
    ]
    assert global_scores["meta_num_experiments"].to_list() == [
        len(PIPELINE_BATCHES)
    ] * len(PIPELINE_VARIANTS)
    # z-score each experiment against its synonymous controls, then take the median
    raw = fb.OvwtScores.from_pipeline(pipeline_dir).variant_type().df
    controls = (
        raw.filter("meta_is_control")
        .group_by("meta_experiment")
        .agg(
            pl.col("auroc_median_fold").mean().alias("mean"),
            pl.col("auroc_median_fold").std().alias("std"),
        )
    )
    expected = (
        raw.join(controls, on="meta_experiment")
        .group_by("meta_aa_changes")
        .agg(((pl.col("auroc_median_fold") - pl.col("mean")) / pl.col("std")).median())
        .sort("meta_aa_changes")
    )
    np.testing.assert_allclose(
        global_scores["meta_median_auroc_median_fold"].to_numpy(),
        expected["auroc_median_fold"].to_numpy(),
    )


def test_pooling_is_vote_then_drop_then_median(pipeline_dir, tmp_path):
    """median_aggregate: the per-experiment aggregates, minus the features the vote marks
    not OK, medianed across experiments."""
    written = fb.write_global(
        pipeline_dir,
        tmp_path / "global",
        types=["median"],
        min_correlation=0.5,
        ovwt=False,
    )
    blocklists = [
        pl.read_parquet(
            pipeline_dir / "feature_select_batchwise" / b / "blocklists" / f
        ).with_columns((pl.col("median_r") >= 0.5).alias("feature_ok"))
        for b in PIPELINE_BATCHES
        for f in ("median.parquet", "KS.parquet")
    ]
    vote = blocklist_vote(blocklists)
    assert pl.read_parquet(written["feature_select/blocklist"]).equals(vote)
    blocked = vote.filter(~pl.col("feature_ok"))["feature"].to_list()
    frames = [
        pl.scan_parquet(
            pipeline_dir
            / "feature_select_batchwise"
            / b
            / "aggregates"
            / "median.parquet"
        ).drop(blocked, strict=False)
        for b in PIPELINE_BATCHES
    ]
    expected = median_across_batches(frames, "meta_aa_changes").sort("meta_aa_changes")
    assert pl.read_parquet(written["feature_select/median_aggregate"]).equals(expected)


def test_write_global_options(pipeline_dir, tmp_path):
    written = fb.write_global(
        pipeline_dir,
        tmp_path / "global",
        types=["median"],
        exclude="T10_*",
        min_correlation=0.7,
        ovwt=False,
    )
    assert set(written) == {f"feature_select/{f}" for f in TRACK_FILES}
    blocklist = pl.read_parquet(written["feature_select/blocklist"])
    # Both methods' blocklists vote; T10_R1 is excluded.
    assert blocklist["n_batches"].to_list() == [2] * 6
    # intensity has median_r 0.6 in T2_R1, so it fails at 0.7
    ok = dict(blocklist.select("feature", "feature_ok").iter_rows())
    assert ok["AreaShape_Area_median"] and not ok["Constant_median"]
    assert not ok["Mean_Nuclei_Intensity_MeanIntensity_CH1_median"]
    median = pl.read_parquet(written["feature_select/median_aggregate"])
    assert median.columns == ["meta_aa_changes", "AreaShape_Area_median"]


def test_min_batches_and_missing(pipeline_dir, tmp_path):
    # T1_R1's blocklist no longer reports the area feature.
    path = (
        pipeline_dir
        / "feature_select_batchwise"
        / "T1_R1"
        / "blocklists"
        / "median.parquet"
    )
    pl.read_parquet(path).filter(
        pl.col("feature") != "AreaShape_Area_median"
    ).write_parquet(path)

    def area(**kw):
        written = fb.write_global(
            pipeline_dir,
            tmp_path / str(kw),
            types=["median"],
            min_correlation=0.5,
            ovwt=False,
            **kw,
        )
        vote = pl.read_parquet(written["feature_select/blocklist"])
        return vote.filter(pl.col("feature") == "AreaShape_Area_median").row(0)[1:]

    assert area() == (2, 2, True)  # judged on the two batches reporting it
    assert area(missing="fail") == (2, 2, False)
    assert area(min_batches=3) == (2, 2, False)


def test_tilewise_vote(pipeline_dir, tmp_path):
    # At 0.7, intensity fails in T2_R1 only; T2_R1 and T1_R1 share tile A.
    tiles = {"T2_R1": "A", "T1_R1": "A", "T10_R1": "B"}

    def run(fraction):
        written = fb.write_global(
            pipeline_dir,
            tmp_path / str(fraction),
            types=["median"],
            min_correlation=0.7,
            tilewise=True,
            replicate_fraction=fraction,
            tiles=tiles,
            ovwt=False,
        )
        assert set(written) == {f"feature_select/{f}" for f in TRACK_FILES} | {
            "feature_select/blocklist_tiles"
        }
        return written

    written = run(0.5)
    vote = pl.read_parquet(written["feature_select/blocklist"])
    assert vote.columns == ["feature", "n_tiles", "n_tiles_ok", "feature_ok"]
    intensity = "Mean_Nuclei_Intensity_MeanIntensity_CH1_median"
    assert vote.filter(pl.col("feature") == intensity).row(0)[1:] == (2, 2, True)
    per_tile = pl.read_parquet(written["feature_select/blocklist_tiles"])
    assert per_tile.filter(pl.col("feature") == intensity).rows() == [
        ("A", intensity, 2, 1, True),
        ("B", intensity, 1, 1, True),
    ]
    median = pl.read_parquet(written["feature_select/median_aggregate"])
    assert intensity in median.columns and "Constant_median" not in median.columns

    median = pl.read_parquet(run(1.0)["feature_select/median_aggregate"])
    assert intensity not in median.columns

    # min_batches counts tiles: OK in tile B alone is enough.
    written = fb.write_global(
        pipeline_dir,
        tmp_path / "one_tile",
        types=["median"],
        min_correlation=0.7,
        tilewise=True,
        replicate_fraction=1.0,
        min_batches=1,
        tiles=tiles,
        ovwt=False,
    )
    median = pl.read_parquet(written["feature_select/median_aggregate"])
    assert intensity in median.columns


def test_cli_tilewise(pipeline_dir, tmp_path):
    out = tmp_path / "global"
    global_aggregate.main(
        [
            str(pipeline_dir),
            "--out",
            str(out),
            "--tilewise",
            "--replicate-fraction",
            "1",
            "--min-correlation",
            "0.5",
        ]
    )
    # Every tile here has one replicate, so the vote matches the experiment-wise one.
    vote = pl.read_parquet(out / "feature_select" / "blocklist.parquet")
    assert vote["n_tiles"].to_list() == [3] * vote.height
    global_aggregate.main(
        [
            str(pipeline_dir),
            "--out",
            str(out),
            "--tilewise",
            "--min-batches",
            "2",
            "--min-correlation",
            "0.5",
        ]
    )
    vote = pl.read_parquet(out / "feature_select" / "blocklist.parquet")
    assert vote["feature_ok"].to_list() == (vote["n_tiles_ok"] >= 2).to_list()


def test_opt_in_extras(pipeline_dir, tmp_path):
    pytest.importorskip("pycytominer")
    written = fb.write_global(
        pipeline_dir,
        tmp_path / "global",
        types=["median", "KS"],
        passthrough=["KSnegLogP"],
        paired={"_median": "_KSnegLogP"},
        operations=global_aggregate.OPERATIONS,
        impact_score=True,
        impact_metric="pearson",
        metadata=True,
        min_correlation=0.5,
        ovwt=False,
    )
    median = pl.read_parquet(written["feature_select/median_aggregate"])
    assert median["meta_impact_score"].drop_nulls().is_between(0, 1).all()
    assert {"meta_impact_score", "meta_num_cells", "meta_barcode_num_unique"} <= set(
        median.columns
    )
    assert median["meta_num_cells"].to_list() == [60] * len(PIPELINE_VARIANTS)


def test_cli_exclude_regex_and_bad_paired(pipeline_dir, tmp_path):
    out = tmp_path / "global"
    global_aggregate.main(
        [
            str(pipeline_dir),
            "--out",
            str(out),
            "--exclude-regex",
            "^T1_",
            "--min-correlation",
            "0.5",
        ]
    )
    scores = pl.read_parquet(out / "ovwt_distinguishability" / "global_scores.parquet")
    assert scores["meta_num_experiments"].to_list() == [2] * len(PIPELINE_VARIANTS)
    with pytest.raises(SystemExit):
        global_aggregate.main(
            [
                str(pipeline_dir),
                "--out",
                str(out),
                "--paired",
                "median",
                "--min-correlation",
                "0.5",
            ]
        )


def test_pca_argument_is_deprecated(pipeline_dir, tmp_path):
    with pytest.warns(DeprecationWarning, match="pca"):
        fb.write_global(
            pipeline_dir, tmp_path / "global", pca=2, min_correlation=0.5, ovwt=False
        )


def test_blocklist_vote_needs_a_threshold(pipeline_dir, tmp_path):
    """The pipelines report median_r only: the vote has no verdict to count without one."""
    with pytest.raises(ValueError, match="min_correlation"):
        fb.write_global(pipeline_dir, tmp_path / "global", ovwt=False)
    with pytest.raises(SystemExit):
        global_aggregate.main([str(pipeline_dir), "--out", str(tmp_path / "cli")])
    written = fb.write_global(
        pipeline_dir, tmp_path / "pooled", blocklist=False, ovwt=False
    )
    assert "feature_select/blocklist" not in written
