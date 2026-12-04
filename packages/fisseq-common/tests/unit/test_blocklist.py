"""BLOCKLIST -- the median r across replicates, per feature."""

from unittest.mock import patch

import polars as pl
import pytest
from omegaconf import OmegaConf

import fisseq_common.stages.blocklist as m


def _corr(rows: "list[tuple[str, float | None]]") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": [f for f, _ in rows],
            "r": [r for _, r in rows],
        },
        schema={"feature": pl.String, "r": pl.Float64},
    )


def test_median_across_replicates() -> None:
    """Median, not mean: the 0.9 outlier must not lift a dimension whose
    typical replicate says 0.1."""
    corr = _corr(
        [("keep", 0.8), ("keep", 0.7), ("keep", 0.9)]
        + [("drop", 0.1), ("drop", 0.1), ("drop", 0.9)]
    )

    result = m.compute_blocklist(corr)

    assert result.columns == ["feature", "median_r"]
    assert result["feature"].to_list() == ["drop", "keep"]
    assert result["median_r"].to_list() == pytest.approx([0.1, 0.8])


def test_nulls_are_skipped_not_fatal() -> None:
    """A dimension degenerate in one replicate is still measured on the
    replicates that produced a number -- median ignores nulls."""
    result = m.compute_blocklist(_corr([("f", None), ("f", 0.8), ("f", 0.9)]))
    assert result["median_r"][0] == pytest.approx(0.85)


def test_all_null_gives_a_null_median() -> None:
    result = m.compute_blocklist(_corr([("f", None), ("f", None)]))
    assert result["median_r"][0] is None


def test_negative_correlation_is_reported_as_is() -> None:
    result = m.compute_blocklist(_corr([("f", -0.9), ("f", -0.8)]))
    assert result["median_r"][0] == pytest.approx(-0.85)


def test_output_is_sorted_by_feature() -> None:
    """group_by is not order-preserving; sorting keeps the file
    byte-reproducible across runs."""
    result = m.compute_blocklist(_corr([("z", 0.9), ("a", 0.9), ("m", 0.9)]))
    assert result["feature"].to_list() == ["a", "m", "z"]


# ---------------------------------------------------------------------------
# The entry point (python -m fisseq_common.stages.blocklist)
# ---------------------------------------------------------------------------


def _run_main(tmp_path, correlation_files: str, **overrides) -> None:
    cfg = m.BlocklistParams(
        output_dir=str(tmp_path / "out"),
        correlation_files=correlation_files,
        **overrides,
    )
    with patch("fisseq_common.stages.config.setup_logging"):
        m.main.__wrapped__(OmegaConf.structured(cfg))


def test_main_takes_the_median_across_replicate_files(tmp_path) -> None:
    corr_dir = tmp_path / "corr"
    corr_dir.mkdir()
    for i, r in enumerate([0.9, 0.5, 0.7], start=1):
        pl.DataFrame(
            {
                "feature": ["f1_mean", "f2_mean"],
                "r": [r, 0.2],
                "r_squared": [r**2, 0.04],
            }
        ).write_parquet(corr_dir / f"bootstrap_{i}.parquet")

    _run_main(tmp_path, str(corr_dir / "*.parquet"), output_name="mean")

    result = pl.read_parquet(tmp_path / "out" / "mean.parquet")
    assert result["feature"].to_list() == ["f1_mean", "f2_mean"]
    assert result.columns == ["feature", "median_r"]
    assert result["median_r"].to_list() == pytest.approx([0.7, 0.2])


def test_main_raises_on_empty_glob(tmp_path) -> None:
    with pytest.raises(ValueError, match="No files matched"):
        _run_main(tmp_path, str(tmp_path / "nonexistent" / "*.parquet"))
