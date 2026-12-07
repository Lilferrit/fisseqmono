import polars as pl
import pytest

import fisseqborn as fb


def _blocklists(rows):
    """``rows``: (batch, feature, feature_ok)."""
    return fb.Blocklists(
        pl.DataFrame(
            rows,
            schema=["meta_experiment", "feature", "feature_ok"],
            orient="row",
        )
    )


def _votes(rows, fraction):
    return dict(
        _blocklists(rows).tile_table(fraction).select("tile", "feature_ok").iter_rows()
    )


@pytest.mark.parametrize(
    ("n_ok", "n", "fraction", "ok"),
    [
        (1, 3, 0.5, False),
        (2, 3, 0.5, True),
        (1, 2, 0.5, True),
        (2, 3, 2 / 3, True),
        (1, 3, 2 / 3, False),
        (2, 3, 1.0, False),
        (3, 3, 1.0, True),
    ],
)
def test_a_tile_needs_the_fraction_of_its_replicates_rounded_up(n_ok, n, fraction, ok):
    rows = [(f"T1_R{i}", "f", i <= n_ok) for i in range(1, n + 1)]
    assert _votes(rows, fraction) == {"T1": ok}


def test_a_feature_has_to_pass_every_tile():
    bl = _blocklists(
        [
            ("T1_R1", "a", True),
            ("T1_R2", "a", False),
            ("T2_R1", "a", True),
            ("T2_R2", "a", True),
            ("T1_R1", "b", True),
            ("T1_R2", "b", True),
            ("T2_R1", "b", False),
            ("T2_R2", "b", None),
        ]
    )
    per_tile = bl.tile_table()
    assert per_tile.columns == ["tile", "feature", "n_batches", "n_ok", "feature_ok"]
    assert per_tile.rows() == [
        ("T1", "a", 2, 1, True),
        ("T1", "b", 2, 2, True),
        ("T2", "a", 2, 2, True),
        ("T2", "b", 2, 0, False),
    ]
    vote = bl.table(tilewise=True)
    assert vote.rows() == [("a", 2, 2, True), ("b", 2, 1, False)]
    assert vote.columns == ["feature", "n_tiles", "n_tiles_ok", "feature_ok"]
    assert bl.consensus(tilewise=True) == ["a"]
    assert bl.consensus(tilewise=True, replicate_fraction=1.0) == []
    # Experiment-wise is unchanged.
    assert bl.consensus() == []


def test_min_batches_counts_tiles_when_tilewise():
    rows = [(f"T{t}_R1", "a", t != 3) for t in (1, 2, 3)]
    bl = _blocklists(rows)
    assert bl.table(2, tilewise=True).rows() == [("a", 3, 2, True)]
    assert bl.consensus(3, tilewise=True) == []
    assert bl.consensus(tilewise=True) == []


def test_missing_replicates_and_tiles():
    bl = _blocklists(
        [
            ("T1_R1", "a", True),
            ("T1_R2", "a", True),
            ("T1_R3", "a", True),
            ("T1_R1", "b", True),  # absent from T1_R2, T1_R3 and tile T2
            ("T2_R1", "a", True),
        ]
    )
    assert bl.consensus(tilewise=True, replicate_fraction=1.0) == ["a", "b"]
    assert bl.table(tilewise=True, missing="fail").rows() == [
        ("a", 2, 2, True),
        ("b", 2, 0, False),
    ]
    b = bl.tile_table(missing="fail").filter(pl.col("feature") == "b")
    assert b.rows() == [("T1", "b", 3, 1, False)]


def test_tiles_are_parsed_or_mapped():
    rows = [
        ("T1_R1", "a", True),
        ("T1_R2", "a", False),
        ("odd", "a", False),
    ]
    assert _votes(rows, 0.5) == {"T1": True, "odd": False}
    bl = _blocklists(rows)
    mapped = bl.tile_table(1 / 3, tiles={"odd": "T1"})
    assert mapped.rows() == [("T1", "a", 3, 1, True)]


def test_invalid_arguments():
    bl = _blocklists([("T1_R1", "a", True)])
    for fraction in (0, 1.5):
        with pytest.raises(ValueError, match="replicate_fraction"):
            bl.tile_table(fraction)
    with pytest.raises(ValueError, match="missing"):
        bl.tile_table(missing="nope")
