"""Per-batch feature blocklists from the pipeline's feature selection."""

import posixpath
from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Literal, Self

import polars as pl

from fisseq_common.global_aggregation import blocklist_vote

from . import _cache, _pipeline
from .dataset import Dataset
from .fisseq import _parse_batch_name


class Blocklists(Dataset):
    """Each batch's per-feature split-half reproducibility, and the vote across batches.

    One row per (feature, statistic, batch) with ``feature`` (the full column name, e.g.
    ``AreaShape_Area_median``), ``median_r`` (the median split-half correlation),
    ``meta_experiment`` and ``meta_feature_type``. The pipelines apply no threshold:
    `rethreshold` sets ``feature_ok``, which `table`, `tile_table` and `consensus` need. Use
    `consensus` to get the features that pass everywhere, and pass them to
    `Profiles.keep_features`, or `table` for the per-feature counts behind it:

    >>> ok = fb.Blocklists.from_pipeline(run_dir).rethreshold(0.7).consensus()
    >>> profiles.keep_features(ok)

    With ``tilewise=True`` the vote goes per tile: a feature is OK in a tile when at least
    ``replicate_fraction`` of the tile's replicates mark it OK, and OK overall when it is OK
    in at least ``min_batches`` tiles (default: every tile). An experiment's tile is parsed
    from its ``T{tile}_R{replicate}`` name (``"T5_R2"`` is tile ``"T5"``; a name that
    doesn't parse is its own tile) unless ``tiles`` maps it:

    >>> ok = fb.Blocklists.from_pipeline(run_dir).rethreshold(0.5).consensus(
    ...     tilewise=True, replicate_fraction=2 / 3
    ... )

    Parameters
    ----------
    data : pl.DataFrame | pl.LazyFrame | Dataset
        The blocklist rows.
    batch_col : str, default "meta_experiment"
        Batch column.
    """

    def __init__(
        self,
        data: "pl.DataFrame | pl.LazyFrame | Dataset",
        *,
        batch_col: str = "meta_experiment",
    ) -> None:
        super().__init__(data, variant_col="feature")
        self.batch_col = batch_col

    @classmethod
    def from_pipeline(
        cls,
        pipeline_dir: "str | PathLike | _pipeline.Source",
        types: Sequence[str] | None = None,
        *,
        batches: Sequence[str] | None = None,
        exclude: "_pipeline.Patterns | None" = None,
        cache: "_cache.Cache" = False,
        refresh: bool = False,
        layout: "_pipeline.LayoutSpec" = None,
        track: "_pipeline.Track" = "embeddings",
        batch_col: str = "meta_experiment",
    ) -> Self:
        """Read each batch's per-method blocklists
        (``feature_select_batchwise/<batch>/blocklists/<type>.parquet``) for every batch (or
        ``batches``, minus those matching ``exclude``) and statistic type (default: every
        file present). A remote ``pipeline_dir``, ``layout`` and ``track`` are handled as in
        `Profiles.from_pipeline`: with ``types=None`` the blocklists are listed with one
        ssh call, and only they are downloaded. The embeddings pipeline's CellProfiler
        track has no blocklists.

        Parameters
        ----------
        pipeline_dir : str | PathLike | Source
            Run directory, an scp-style ``"[user@]host:path"`` spec, or an open source.
        types : Sequence[str] | None
            Statistic types (blocklist file stems) to read; every file present by default.
        batches : Sequence[str] | None
            Batches to read, in this order; every batch by default.
        exclude : Patterns | None
            Batch-name globs or regexes to leave out.
        cache : bool | str | PathLike
            Where a remote run's files are kept; see `Profiles.from_pipeline`.
        refresh : bool
            Download remote files again even if cached.
        layout : PipelineLayout | {"data", "embeddings"} | None
            The run's layout; detected by default.
        track : {"embeddings", "cp_features"}
            The embeddings pipeline's track.
        batch_col : str
            Name of the batch column added to the rows.

        Returns
        -------
        Blocklists
            All rows, lazily read.

        Raises
        ------
        ValueError
            If the layout writes no blocklists.
        FileNotFoundError
            If a batch has no blocklist file.
        """
        src = _pipeline.source(pipeline_dir, cache, refresh, layout, track)
        lay = src.layout
        names = src.batches("feature_select", batches, exclude)
        if types is not None:
            pairs = [(b, lay.method_blocklist(b, t)) for b in names for t in types]
        else:
            patterns = [lay.method_blocklist(b, "*") for b in names]
            if None in patterns:
                raise ValueError(f"{lay!r} writes no blocklists")
            found = src.glob(patterns)
            pairs = []
            for b, pattern in zip(names, patterns):
                directory = posixpath.dirname(pattern)
                mine = sorted(r for r in found if posixpath.dirname(r) == directory)
                if not mine:
                    raise FileNotFoundError(f"No blocklists in {src}/{directory}")
                pairs += [(b, r) for r in mine]
        if any(r is None for _b, r in pairs):
            raise ValueError(f"{lay!r} writes no blocklists")
        frames = [
            _pipeline.tag(_pipeline.scan(path), b, batch_col).with_columns(
                pl.lit(path.stem, dtype=pl.String).alias("meta_feature_type")
            )
            for (b, _rel), path in zip(pairs, src.files([r for _b, r in pairs]))
        ]
        return cls(pl.concat(frames, how="diagonal_relaxed"), batch_col=batch_col)

    def _require_verdict(self) -> None:
        if "feature_ok" not in self.schema:
            raise ValueError(
                "no feature_ok column: the pipelines report median_r only; call "
                "rethreshold(min_r) first"
            )
        self._require("feature", "feature_ok", self.batch_col)

    def rethreshold(self, min_r: float) -> Self:
        """Set ``feature_ok`` to ``median_r >= min_r``. A null ``median_r`` is not OK.

        Parameters
        ----------
        min_r : float
            Smallest split-half correlation a feature may have and be OK.

        Returns
        -------
        Blocklists
            A new object with the ``feature_ok`` column.
        """
        self._require("median_r")
        return self.with_columns(
            (pl.col("median_r") >= min_r).fill_null(False).alias("feature_ok")
        )

    def tile_table(
        self,
        replicate_fraction: float = 0.5,
        *,
        tiles: Mapping[str, str] | None = None,
        missing: Literal["ignore", "fail"] = "ignore",
    ) -> pl.DataFrame:
        """The vote within each tile: one row per (tile, feature), sorted, with ``tile``,
        ``feature``, ``n_batches`` (the tile's replicates whose blocklist reports the
        feature; with ``missing="fail"``, every replicate of the tile loaded), ``n_ok`` and
        ``feature_ok``: ``n_ok >= ceil(replicate_fraction * n_batches)``.

        ``tiles`` maps experiment names to tiles; experiments it doesn't name get the tile
        parsed from their ``T{tile}_R{replicate}`` name.

        Parameters
        ----------
        replicate_fraction : float
            Share of a tile's replicates that must mark a feature OK, in ``(0, 1]``.
        tiles : Mapping[str, str] | None
            Experiment name to tile.
        missing : {"ignore", "fail"}
            ``"ignore"``: a feature absent from a batch's blocklist is judged on the batches
            that report it. ``"fail"``: it counts as not OK there.

        Returns
        -------
        pl.DataFrame
            Sorted by ``tile`` and ``feature``.

        Raises
        ------
        ValueError
            If ``feature_ok`` is not set (see `rethreshold`), ``missing`` is not allowed or
            ``replicate_fraction`` is outside ``(0, 1]``.
        """
        self._require_verdict()
        _check_missing(missing)
        if not 0 < replicate_fraction <= 1:
            raise ValueError(
                f"replicate_fraction must be in (0, 1], got {replicate_fraction!r}"
            )
        lf = self._with_tile(tiles)
        counts = lf.group_by("tile", "feature").agg(
            pl.col(self.batch_col).n_unique().cast(pl.UInt32).alias("n_batches"),
            pl.col("feature_ok").fill_null(False).sum().cast(pl.UInt32).alias("n_ok"),
        )
        if missing == "fail":
            sizes = lf.group_by("tile").agg(
                pl.col(self.batch_col).n_unique().cast(pl.UInt32).alias("n_batches")
            )
            counts = counts.drop("n_batches").join(sizes, on="tile")
        # The tolerance keeps e.g. 2/3 of 3 replicates at 2, whatever the float rounding.
        required = pl.col("n_batches") * replicate_fraction - 1e-9
        return (
            counts.select(
                "tile",
                "feature",
                "n_batches",
                "n_ok",
                (pl.col("n_ok") >= required).alias("feature_ok"),
            )
            .sort("tile", "feature")
            .collect()
        )

    def _with_tile(self, tiles: Mapping[str, str] | None) -> pl.LazyFrame:
        """The rows with a ``tile`` column (see `tile_table`)."""
        tiles = dict(tiles or {})
        batches = (
            self._lf.select(pl.col(self.batch_col).unique())
            .collect()
            .get_column(self.batch_col)
            .to_list()
        )
        mapping = {b: tiles.get(b, _parse_batch_name(b)[0]) for b in batches}
        return self._lf.with_columns(
            pl.col(self.batch_col)
            .replace_strict(mapping, return_dtype=pl.String)
            .alias("tile")
        )

    def table(
        self,
        min_batches: int | None = None,
        *,
        missing: Literal["ignore", "fail"] = "ignore",
        tilewise: bool = False,
        replicate_fraction: float = 0.5,
        tiles: Mapping[str, str] | None = None,
    ) -> pl.DataFrame:
        """The vote across batches: one row per feature, sorted by ``feature``, with
        ``n_batches`` (the batches whose blocklist reports it), ``n_ok`` (those where it is
        OK) and the consensus ``feature_ok``.

        A feature is OK when ``n_ok >= min_batches``. Without ``min_batches`` it has to be
        OK in every batch that reports it (``missing="ignore"``, the default:
        `fisseq_common.global_aggregation.blocklist_vote`), or with ``missing="fail"`` in every batch loaded, so a batch
        that doesn't report the feature counts against it.

        With ``tilewise`` the vote is per tile (`tile_table`, with ``replicate_fraction``
        and ``tiles``), and the columns are ``feature``, ``n_tiles`` (the tiles reporting
        it; with ``missing="fail"``, every tile loaded), ``n_tiles_ok`` and ``feature_ok``:
        ``n_tiles_ok >= min_batches``, or without ``min_batches`` OK in all ``n_tiles``.

        Parameters
        ----------
        min_batches : int | None
            Fewest batches that must mark a feature OK (with ``tilewise``, fewest tiles it
            must be OK in); every reporting batch (tile) by default.
        missing : {"ignore", "fail"}
            ``"ignore"``: a feature absent from a batch's blocklist is judged on the batches
            that report it. ``"fail"``: it counts as not OK there.
        tilewise : bool
            Vote per tile instead of per batch.
        replicate_fraction : float
            Per-tile share of replicates that must mark a feature OK; only with ``tilewise``.
        tiles : Mapping[str, str] | None
            Experiment name to tile; only with ``tilewise``.

        Returns
        -------
        pl.DataFrame
            One row per feature, sorted by ``feature``.

        Raises
        ------
        ValueError
            If ``feature_ok`` is not set (see `rethreshold`) or ``missing`` is not allowed.
        """
        self._require_verdict()
        _check_missing(missing)
        if tilewise:
            return self._tile_vote(replicate_fraction, tiles, missing, min_batches)
        lf = self._lf
        if missing == "ignore":
            return blocklist_vote(
                [lf.select("feature", "feature_ok").collect()], min_batches
            )
        counts = lf.group_by("feature").agg(
            pl.col(self.batch_col).n_unique().cast(pl.UInt32).alias("n_batches"),
            pl.col("feature_ok").fill_null(False).sum().cast(pl.UInt32).alias("n_ok"),
        )
        required = (
            pl.lit(min_batches)
            if min_batches is not None
            else pl.lit(lf.select(pl.col(self.batch_col).n_unique()).collect().item())
        )
        return (
            counts.with_columns((pl.col("n_ok") >= required).alias("feature_ok"))
            .sort("feature")
            .collect()
        )

    def _tile_vote(
        self,
        replicate_fraction: float,
        tiles: Mapping[str, str] | None,
        missing: str,
        min_batches: int | None,
    ) -> pl.DataFrame:
        per_tile = self.tile_table(replicate_fraction, tiles=tiles, missing=missing)
        counts = per_tile.group_by("feature").agg(
            pl.len().cast(pl.UInt32).alias("n_tiles"),
            pl.col("feature_ok").sum().cast(pl.UInt32).alias("n_tiles_ok"),
        )
        if missing == "fail":
            n_tiles = per_tile.get_column("tile").n_unique()
            counts = counts.with_columns(
                pl.lit(n_tiles, dtype=pl.UInt32).alias("n_tiles")
            )
        required = pl.lit(min_batches) if min_batches is not None else pl.col("n_tiles")
        return counts.with_columns(
            (pl.col("n_tiles_ok") >= required).alias("feature_ok")
        ).sort("feature")

    def consensus(
        self,
        min_batches: int | None = None,
        *,
        missing: Literal["ignore", "fail"] = "ignore",
        tilewise: bool = False,
        replicate_fraction: float = 0.5,
        tiles: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Features that are OK in every batch that reports them, or in at least
        ``min_batches`` batches; with ``tilewise``, OK in every tile or in at least
        ``min_batches`` tiles.

        With ``missing="fail"`` a feature absent from a batch's blocklist counts as not OK
        there. See `table`.

        Parameters
        ----------
        min_batches, missing, tilewise, replicate_fraction, tiles
            As in `table`.

        Returns
        -------
        list[str]
            The ``feature`` names that are OK, sorted.
        """
        table = self.table(
            min_batches,
            missing=missing,
            tilewise=tilewise,
            replicate_fraction=replicate_fraction,
            tiles=tiles,
        )
        return table.filter("feature_ok").get_column("feature").to_list()


def _check_missing(missing: str) -> None:
    if missing not in ("fail", "ignore"):
        raise ValueError(f"missing must be 'fail' or 'ignore', got {missing!r}")
