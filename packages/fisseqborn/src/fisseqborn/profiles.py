"""Per-variant feature profiles from the pipeline's feature-selection outputs."""

import fnmatch
import pathlib
import posixpath
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from os import PathLike
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
import polars as pl
import polars.selectors as cs

from . import _cache, _data, _pipeline, _transforms
from .dataset import Dataset
from .metrics import Metric, MetricMatrix

if TYPE_CHECKING:
    from .ovwt import OvwtScores

#: Aggregate statistics the pipeline appends to feature names (``<feature>_<statistic>``).
STATISTICS: tuple[str, ...] = (
    "median",
    "mean",
    "KS",
    "signedKS",
    "AUROC",
    "KSnegLogP",
    "AUROCnegLogP",
)

#: Feature categories, matched as substrings of the feature name in this order.
CATEGORIES: tuple[str, ...] = (
    "AreaShape",
    "Correlation",
    "Texture",
    "RadialDistribution",
    "Intensity",
    "Granularity",
    "Neighbors",
    "Zernike",
    "Location",
)

_COMPARTMENT_PREFIXES = ("Mean", "Median", "Children")
_CHANNEL_RE = re.compile(r"CH\d+")


class Profiles(Dataset):
    """Feature profiles: one row per variant, or per (variant, batch) before
    `median_across_batches`.

    Feature columns are named ``<feature>_<statistic>`` (e.g. ``AreaShape_Area_median``)
    as the pipeline writes them. Build them from a pipeline run with `from_pipeline`,
    then chain transforms. Every method returns a new `Profiles`:

    >>> profiles = (
    ...     fb.Profiles.from_pipeline(run_dir, types=["median"], passthrough=["KSnegLogP"])
    ...       .median_across_batches(paired={"_median": "_KSnegLogP"})
    ...       .variant_type()
    ...       .clinvar("annotated.tsv")
    ... )
    >>> fb.VolcanoPlot.from_wide(profiles).save("vis/volcano.png")

    Parameters
    ----------
    data : pl.DataFrame | pl.LazyFrame | Dataset
        The profiles.
    variant_col : str, default "meta_aa_changes"
        Variant label column.
    batch_col : str, default "meta_experiment"
        Column naming each row's batch, while there is one row per (variant, batch).
    passthrough : Sequence[str], default ()
        Statistics (column suffixes such as ``"KSnegLogP"``) that are carried along but
        are not profile values: `normalize` leaves them alone and `keep_features` keeps
        them next to their feature. `from_pipeline` sets this.
    """

    def __init__(
        self,
        data: "pl.DataFrame | pl.LazyFrame | Dataset",
        *,
        variant_col: str = "meta_aa_changes",
        batch_col: str = "meta_experiment",
        passthrough: Sequence[str] = (),
    ) -> None:
        super().__init__(data, variant_col=variant_col)
        self.batch_col = batch_col
        self.passthrough = tuple(s.lstrip("_") for s in passthrough)
        #: Loadings from the last `pca` / `pca_reduce` call (kept through later
        #: transforms): a ``component`` and an ``explained_variance_ratio`` column, then one
        #: column per input feature.
        self.pca_loadings: pl.DataFrame | None = None
        #: Explained variance of every fitted component from the last `pca` /
        #: `pca_reduce` / `impact_scores` call (kept through later transforms):
        #: ``component``, ``explained_variance_ratio``, ``cumulative_explained_variance``
        #: and ``retained`` (kept as a feature). Pass it to `ExplainedVariancePlot`.
        self.pca_explained_variance: pl.DataFrame | None = None
        #: From the last `feature_select` call: one row per input feature, with
        #: ``feature`` and ``kept``.
        self.feature_selection: pl.DataFrame | None = None

    @classmethod
    def from_pipeline(
        cls,
        pipeline_dir: "str | PathLike | _pipeline.Source",
        types: Sequence[str] | None = ("median",),
        passthrough: Sequence[str] = (),
        *,
        batches: Sequence[str] | None = None,
        exclude: "_pipeline.Patterns | None" = None,
        features: Literal["union", "intersection"] = "union",
        metadata: bool | Sequence[str] = False,
        cache: "_cache.Cache" = False,
        refresh: bool = False,
        layout: "_pipeline.LayoutSpec" = None,
        track: "_pipeline.Track" = "embeddings",
        variant_col: str = "meta_aa_changes",
        batch_col: str = "meta_experiment",
    ) -> Self:
        """Read each batch's per-variant aggregates, one row per (variant, batch).

        ``pipeline_dir`` is a local run directory or a remote one, ``"user@host:/path"``.
        A remote run is listed over ssh and only the files read here are copied with scp,
        into ``cache`` (``<cache>/remote/<host>/<path>``; ``True`` for the user cache
        directory; default: a temporary directory kept for the session), where later calls
        reuse them unless ``refresh=True``.

        Either pipeline's run can be read. Its layout (`fisseq_common.layout`) is detected
        from the run's directories, or given as ``layout="data"`` / ``"embeddings"``;
        ``track="cp_features"`` reads the embeddings pipeline's CellProfiler track.

        For each batch, the aggregates of ``types`` and the passthrough aggregates of
        ``passthrough`` (e.g. ``"KSnegLogP"``) are joined on the variant; variants missing
        from any of them are dropped. Both pipelines write one file per type
        (``feature_select_batchwise/<batch>/aggregates/<type>.parquet``, columns
        ``<feature>_<type>``) and the passthrough aggregates as
        ``passthrough_aggregates/<type>.parquet``. ``types=None`` reads every method the run aggregated (see
        `batch_aggregates`). Each batch is tagged in ``batch_col`` with its directory name, and batches
        are stacked in natural order (``T2_R1`` before ``T10_R1``). ``batches`` selects a
        subset, and ``exclude`` drops the batches matching any of its patterns
        (``fnmatch`` globs such as ``"T10_*"``, or compiled regexes such as
        ``re.compile(r"_R3$")``).

        ``features="union"`` keeps every feature of any batch (null where a batch lacks
        it). ``"intersection"`` keeps only the features present in every batch, logs a
        warning per batch naming the columns it dropped, and raises if none is shared.

        ``metadata`` left-joins per-variant ``meta_`` columns (such as
        ``meta_num_cells``) from each batch's ``output.parquet``: ``True`` joins all of them,
        a list joins those named. Sum them across batches with
        ``median_across_batches(sum_cols=[...])``. The embeddings pipeline's CellProfiler
        track writes no ``output.parquet``, so it has no metadata to join.

        Both pipelines write the aggregates already z-scored against each batch's
        synonymous variants, so `normalize` is not needed (and, up to rounding, does
        nothing). The passthrough values are raw.

        Parameters
        ----------
        pipeline_dir : str | PathLike | Source
            Local run directory, remote ``"user@host:/path"``, or an open pipeline source.
        types : Sequence[str] | None, default ("median",)
            Aggregate types to read (file stems under ``aggregates/``); ``None`` reads
            every one the run wrote.
        passthrough : Sequence[str], default ()
            Passthrough aggregate types, e.g. ``"KSnegLogP"``; stored on the result's
            ``passthrough``.
        batches : Sequence[str] | None, default None
            Batches to read; ``None`` reads every batch the run has.
        exclude : str | re.Pattern | Sequence | None, default None
            ``fnmatch`` globs or compiled regexes; matching batches are dropped.
        features : {"union", "intersection"}, default "union"
            Keep every feature of any batch or only those present in every batch.
        metadata : bool | Sequence[str], default False
            ``True`` joins all per-variant ``meta_`` columns of ``output.parquet``; a list
            joins those named.
        cache : bool | str | PathLike, default False
            Where remote files are copied; ``True`` for the user cache directory, ``False``
            for a temporary directory kept for the session. Ignored for a local run.
        refresh : bool, default False
            Copy remote files again instead of reusing cached ones.
        layout : str | None, default None
            ``"data"`` or ``"embeddings"``; ``None`` detects it from the run's directories.
        track : str, default "embeddings"
            ``"cp_features"`` reads the embeddings pipeline's CellProfiler track.
        variant_col : str, default "meta_aa_changes"
            Variant label column.
        batch_col : str, default "meta_experiment"
            Column that receives each row's batch name.

        Returns
        -------
        Profiles
            One row per (variant, batch).

        Raises
        ------
        ValueError
            If neither types nor passthrough is given, ``features`` is unknown, no feature
            is shared under ``"intersection"``, or the layout lacks passthrough
            aggregates or ``output.parquet`` when requested.
        FileNotFoundError
            If ``types=None`` finds no aggregates and there is no passthrough.
        """
        if types is not None and not types and not passthrough:
            raise ValueError("Pass at least one aggregate type or passthrough type")
        if features not in ("union", "intersection"):
            raise ValueError(
                f"features must be 'union' or 'intersection', got {features!r}"
            )
        src = _pipeline.source(pipeline_dir, cache, refresh, layout, track)
        names = src.batches("feature_select", batches, exclude)
        frames, meta_paths = batch_aggregates(
            src, names, types, passthrough, variant_col, metadata=metadata is not False
        )
        if features == "intersection":
            present = {
                b: [c for c in lf.collect_schema().names() if c != variant_col]
                for b, lf in frames.items()
            }
            common = _transforms.intersect_features(present)
            frames = {b: lf.select(variant_col, *common) for b, lf in frames.items()}
        if metadata is not False:
            frames = {
                b: lf.join(
                    _output_metadata(meta_paths[b], metadata, variant_col),
                    on=variant_col,
                    how="left",
                    maintain_order="left",
                )
                for b, lf in frames.items()
            }
        return cls(
            pl.concat(
                [_pipeline.tag(lf, b, batch_col) for b, lf in frames.items()],
                how="diagonal_relaxed",
            ),
            variant_col=variant_col,
            batch_col=batch_col,
            passthrough=passthrough,
        )

    @classmethod
    def from_combat(
        cls,
        pipeline_dir: "str | PathLike | _pipeline.Source",
        *,
        cache: "_cache.Cache" = False,
        refresh: bool = False,
        layout: "_pipeline.LayoutSpec" = None,
        track: "_pipeline.Track" = "embeddings",
        variant_col: str = "meta_aa_changes",
        batch_col: str = "meta_experiment",
    ) -> Self:
        """Read the pipeline's ComBat-corrected profiles (``combat/features.parquet``; the
        embeddings pipeline's CellProfiler track: ``combat_cp_features/``): one row per
        (variant, batch), every feature corrected across batches by COMBAT_FEATURES.
        `from_pipeline`. Chain `median_across_batches` for one row per variant.

        Parameters
        ----------
        pipeline_dir : str | PathLike | Source
            Local run directory, remote ``"user@host:/path"``, or an open pipeline source.
        cache : bool | str | PathLike, default False
            Where remote files are copied; ``True`` for the user cache directory, ``False``
            for a temporary directory kept for the session. Ignored for a local run.
        refresh : bool, default False
            Copy remote files again instead of reusing cached ones.
        layout : str | None, default None
            ``"data"`` or ``"embeddings"``; ``None`` detects it from the run's directories.
        track : str, default "embeddings"
            ``"cp_features"`` reads the embeddings pipeline's CellProfiler track.
        variant_col : str, default "meta_aa_changes"
            Variant label column.
        batch_col : str, default "meta_experiment"
            Column that holds each row's batch name.

        Returns
        -------
        Profiles
            One row per (variant, batch).
        """
        src = _pipeline.source(pipeline_dir, cache, refresh, layout, track)
        (path,) = src.files([src.layout.combat_features()])
        return cls(_pipeline.scan(path), variant_col=variant_col, batch_col=batch_col)

    @classmethod
    def from_global(cls, pipeline_dir: str | PathLike, channel: str, **kw: Any) -> Self:
        """Read ``global/<channel>/feature_select/aggregate.parquet`` from an older
        pipeline run (one row per variant, aggregated across batches).

        .. deprecated::
            The pipeline no longer writes ``global/``. Build the same table with the
            ``fisseqborn-global`` command (or `fisseqborn.write_global`) and read its
            ``<out>/feature_select/median_aggregate.parquet`` with `Profiles.read`.

        Parameters
        ----------
        pipeline_dir : str | PathLike
            Local run directory.
        channel : str
            Channel subdirectory of ``global/``.
        **kw
            Passed to the constructor.

        Returns
        -------
        Profiles
            One row per variant.
        """
        warnings.warn(
            "Profiles.from_global reads the pipeline's global/ directory, which it no longer "
            "writes. Run `fisseqborn-global <pipeline_dir> --out <dir>` (or "
            "fisseqborn.write_global) and use "
            "Profiles.read('<dir>/feature_select/median_aggregate.parquet') instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        path = (
            pathlib.Path(pipeline_dir)
            / "global"
            / channel
            / "feature_select"
            / "aggregate.parquet"
        )
        return cls(_pipeline.scan(path), **kw)

    def _replace(self, data: pl.LazyFrame | pl.DataFrame) -> Self:
        new = super()._replace(data)
        new.feature_selection = None
        return new

    def _is_passthrough(self, column: str) -> bool:
        return any(column.endswith(f"_{s}") for s in self.passthrough)

    @property
    def values(self) -> list[str]:
        """Feature columns holding profile values (the features minus passthrough ones)."""
        return [c for c in self.features if not self._is_passthrough(c)]

    def _matrix(self) -> tuple[pl.DataFrame, np.ndarray]:
        df = self.df
        if not self.values:
            raise ValueError("No feature columns to embed")
        x = df.select(self.values).cast(pl.Float64).to_numpy()
        if not np.isfinite(x).all():
            raise ValueError(
                "Features contain null, NaN or infinite values; chain .drop_nonfinite() first"
            )
        return df, x

    def normalize(
        self,
        *,
        by: str | Sequence[str] | None = None,
        types: Sequence[str] | None = None,
        control_col: str = "meta_is_control",
    ) -> Self:
        """Z-score each feature against the control rows: ``(x - mean) / std``.

        ``by`` computes the statistics within groups, e.g. ``by="meta_experiment"`` to
        normalize each batch against its own synonymous variants. ``types`` limits it to
        features with those statistic suffixes (default: every non-passthrough feature).
        NaN is treated as missing, and a feature whose control std is ~0 becomes null.
        Run `variant_type` first to create ``control_col``.

        Parameters
        ----------
        by : str | Sequence[str] | None, default None
            Column(s) to compute the statistics within; ``None`` uses all rows.
        types : Sequence[str] | None, default None
            Statistic suffixes to normalize; ``None`` normalizes every non-passthrough
            feature.
        control_col : str, default "meta_is_control"
            Boolean column marking the control rows.

        Raises
        ------
        ValueError
            If ``control_col`` or a ``by`` column is missing.
        """
        if control_col not in self.columns:
            raise ValueError(
                f"Column {control_col!r} not found; chain .variant_type() before .normalize()"
            )
        if by is not None:
            self._require(*([by] if isinstance(by, str) else by))
        features = self.values
        if types is not None:
            suffixes = tuple(f"_{t.lstrip('_')}" for t in types)
            features = [c for c in features if c.endswith(suffixes)]
        return self.with_columns(
            _transforms.normalize_exprs(features, control_col=control_col, by=by)
        )

    def combat(self, *, mean_only: bool = False) -> Self:
        """ComBat-correct the profile values across batches (`fisseq_common.combat`,
        neuroCombat), with the variant as a covariate: each batch's location and scale are
        removed and each variant's effect is kept. Needs one row per (variant, batch).

        Variants measured in only one batch are dropped, then rows with no value at all and
        then value columns still holding a null, NaN or inf; each step logs a warning.
        Values are replaced in place; passthrough and ``meta_`` columns are untouched.
        ``mean_only`` corrects only each batch's location. The pipeline runs the same
        correction on every feature (`from_combat`).

        Parameters
        ----------
        mean_only : bool, default False
            Correct only each batch's location, not its scale.

        Raises
        ------
        ValueError
            If the variant or batch column is missing.
        """
        from fisseq_common.combat import combat_frame

        self._require(self.variant_col, self.batch_col)
        return self._replace(
            combat_frame(
                self.df,
                self.values,
                label_column=self.variant_col,
                batch_column=self.batch_col,
                mean_only=mean_only,
            )
        )

    def median_across_batches(
        self,
        *,
        paired: Mapping[str, str] | None = None,
        n_col: str = "meta_n_experiments",
        features: Literal["union", "intersection"] = "union",
        sum_cols: Sequence[str] = (),
    ) -> Self:
        """Collapse to one row per variant: each feature's median across batches.

        ``paired`` maps a value suffix to a companion suffix, e.g. ``{"_median":
        "_KSnegLogP"}``: for each feature with both columns, both values come from the
        same batch (the one holding the lower-middle value), so every p-value belongs to
        the median it is shown with. Other ``meta_`` columns keep their first value, except
        ``sum_cols`` (e.g. ``["meta_num_cells"]``), which are summed. ``n_col`` counts the
        batches each variant was measured in.

        ``features="intersection"`` first drops every feature that has no value at all in
        some batch (as stacking batches with different features leaves it), logging a
        warning per batch naming what it dropped; it raises if nothing is left. This runs
        the query once to see which features each batch has.

        Parameters
        ----------
        paired : Mapping[str, str] | None, default None
            Value suffix -> companion suffix whose values are taken from the same batch.
        n_col : str, default "meta_n_experiments"
            Output column counting the batches each variant was measured in.
        features : {"union", "intersection"}, default "union"
            ``"intersection"`` drops features missing in any batch first.
        sum_cols : Sequence[str], default ()
            ``meta_`` columns to sum across batches instead of keeping the first value.

        Raises
        ------
        ValueError
            If ``features`` is unknown, a required column is missing, or no feature is
            shared under ``"intersection"``.
        """
        self._require(self.variant_col, self.batch_col, *sum_cols)
        if features not in ("union", "intersection"):
            raise ValueError(
                f"features must be 'union' or 'intersection', got {features!r}"
            )
        kept = self.features
        lf = self._lf
        if features == "intersection":
            present = _transforms.features_by_batch(lf, kept, batch_col=self.batch_col)
            common = set(_transforms.intersect_features(present))
            dropped = [c for c in kept if c not in common]
            kept = [c for c in kept if c in common]
            lf = lf.drop(dropped)
        return self._replace(
            _transforms.median_across_batches(
                lf,
                kept,
                variant_col=self.variant_col,
                batch_col=self.batch_col,
                paired=paired,
                n_col=n_col,
                sum_cols=sum_cols,
            )
        )

    def keep_features(self, patterns: str | Iterable[str]) -> Self:
        """Keep only the features matching ``patterns`` (names or ``fnmatch`` globs such
        as ``"*_CH1_*"``), plus every ``meta_`` column.

        Names that aren't present are ignored, so a blocklist consensus covering more
        statistics than these profiles can be passed directly. Passthrough columns (e.g.
        ``X_KSnegLogP``) are kept whenever their feature (``X_median``) is.

        Parameters
        ----------
        patterns : str | Iterable[str]
            Feature names or ``fnmatch`` globs (``*``, ``?``, ``[...]``).
        """
        return self.select(self._keep_columns(self._match(patterns)))

    def _keep_columns(self, features: Iterable[str]) -> list[str]:
        """Every ``meta_`` column, ``features``, and the passthrough columns of those
        features, in their current order.
        """
        keep = set(features)
        bases = {c.rsplit("_", 1)[0] for c in keep}
        for col in self.features:
            if self._is_passthrough(col) and any(
                col.removesuffix(f"_{s}") in bases for s in self.passthrough
            ):
                keep.add(col)
        return [c for c in self.columns if c.startswith("meta_") or c in keep]

    def drop_features(self, patterns: str | Iterable[str]) -> Self:
        """Drop the features matching ``patterns`` (names or ``fnmatch`` globs such as
        ``"*CH2*"``).

        Parameters
        ----------
        patterns : str | Iterable[str]
            Feature names or ``fnmatch`` globs (``*``, ``?``, ``[...]``).
        """
        return self.drop(self._match(patterns))

    def _match(self, patterns: str | Iterable[str]) -> list[str]:
        patterns = [patterns] if isinstance(patterns, str) else list(patterns)
        exact = {p for p in patterns if not any(ch in p for ch in "*?[")}
        globs = [p for p in patterns if p not in exact]
        return [
            c
            for c in self.features
            if c in exact or any(fnmatch.fnmatchcase(c, g) for g in globs)
        ]

    def drop_nonfinite(self) -> Self:
        """Drop every feature column that holds a null, NaN or infinite value."""
        df = self.df
        bad = df.select(
            (~_transforms.finite(pl.col(c)).is_not_null().all()).alias(c)
            for c in self.features
        )
        return self._replace(df.drop([c for c in bad.columns if bad[0, c]]))

    def drop_nonfinite_rows(self) -> Self:
        """Drop the rows whose profile values are all null, NaN or infinite (passthrough
        columns don't count).
        """
        if not self.values:
            return self
        return self.filter(
            pl.any_horizontal(
                _transforms.finite(pl.col(c)).is_not_null() for c in self.values
            )
        )

    def feature_select(
        self,
        operations: Sequence[str] = (
            "variance_threshold",
            "blocklist",
            "correlation_threshold",
        ),
        *,
        corr_threshold: float = 0.9,
        corr_method: Literal["pearson", "spearman", "kendall"] = "pearson",
        freq_cut: float = 0.05,
        unique_cut: float = 0.01,
        na_cutoff: float = 0.05,
        blocklist_file: str | PathLike | None = None,
        outlier_cutoff: float = 500.0,
        min_variance: float = 1e-6,
        **pycytominer_kw: Any,
    ) -> Self:
        """Drop redundant and uninformative features with `pycytominer.feature_select`.

        The ``operations`` run in order over the profile values (passthrough columns are
        not inputs, and are kept whenever their feature is). The defaults are the
        pipeline's: near-zero variance (``freq_cut``, ``unique_cut``, ``min_variance``),
        the blocklist, then one of every pair of features correlated above
        ``corr_threshold``. Other pycytominer operations are ``"drop_na_columns"``
        (``na_cutoff``), ``"drop_outliers"`` (``outlier_cutoff``) and ``"noise_removal"``
        (pass ``noise_removal_perturb_groups`` and ``noise_removal_stdev_cutoff`` through
        ``pycytominer_kw``). ``"blocklist"`` uses pycytominer's built-in Cell Painting
        blocklist unless ``blocklist_file`` is given.

        Which features were kept is stored on `feature_selection` (``feature``, ``kept``).
        Needs ``fisseqborn[select]``.

        Parameters
        ----------
        operations : Sequence[str]
            pycytominer operations, run in order; default ``variance_threshold``,
            ``blocklist``, ``correlation_threshold``.
        corr_threshold : float, default 0.9
            Absolute correlation above which one of a feature pair is dropped.
        corr_method : {"pearson", "spearman", "kendall"}, default "pearson"
            Correlation used by ``correlation_threshold``.
        freq_cut : float, default 0.05
            ``variance_threshold`` cutoff on the ratio of the two most common values.
        unique_cut : float, default 0.01
            ``variance_threshold`` cutoff on the share of unique values.
        na_cutoff : float, default 0.05
            Maximum null fraction kept by ``drop_na_columns``.
        blocklist_file : str | PathLike | None, default None
            Blocklist file for ``"blocklist"``; ``None`` uses pycytominer's built-in
            Cell Painting list.
        outlier_cutoff : float, default 500.0
            Absolute-value cutoff used by ``drop_outliers``.
        min_variance : float, default 1e-6
            Features with variance below this are dropped by ``variance_threshold``.
        **pycytominer_kw
            Extra arguments for `pycytominer.feature_select`.

        Raises
        ------
        ValueError
            If there are no profile values.
        ImportError
            If ``fisseqborn[select]`` is not installed.

        Examples
        --------
        >>> selected = (profiles.median_across_batches()
        ...                     .drop_nonfinite()
        ...                     .feature_select(corr_threshold=0.8)
        ...                     .pca_reduce(variance=0.9))
        """
        pycytominer = _transforms.require_extra("pycytominer", "select")
        df = self.df
        values = self.values
        if not values:
            raise ValueError("No feature columns to select from")
        selected = pycytominer.feature_select(
            profiles=df.select(values).to_pandas(),
            features=values,
            image_features=False,
            samples="all",
            operation=list(operations),
            corr_threshold=corr_threshold,
            corr_method=corr_method,
            freq_cut=freq_cut,
            unique_cut=unique_cut,
            na_cutoff=na_cutoff,
            blocklist_file=None if blocklist_file is None else str(blocklist_file),
            outlier_cutoff=outlier_cutoff,
            min_variance=min_variance,
            **pycytominer_kw,
        )
        kept = set(selected.columns)
        new = self._replace(df.select(self._keep_columns(kept)))
        new.feature_selection = pl.DataFrame(
            {"feature": values, "kept": [c in kept for c in values]},
            schema={"feature": pl.String, "kept": pl.Boolean},
        )
        return new

    def impact_score(
        self,
        *,
        metric: str | Metric = "cosine_distance",
        control_col: str = "meta_is_control",
        output_col: str = "meta_impact_score",
    ) -> Self:
        """Add the impact score: the distance between each profile and the median
        control profile.

        By default the cosine distance, halved so it runs from 0 (same direction) to 1
        (opposite). Any `fisseqborn.metrics` metric works: a similarity ``s`` scores
        ``1 - s``, and the score is divided by the largest distance the metric can give
        (2 for cosine, Pearson and Spearman, 1 for their squares) so it lies in [0, 1];
        Euclidean distance is left as is.

        Missing values are skipped per row and feature. Run `variant_type` first.

        Parameters
        ----------
        metric : str | Metric, default "cosine_distance"
            Metric from `fisseqborn.metrics`.
        control_col : str, default "meta_is_control"
            Boolean column marking the control rows.
        output_col : str, default "meta_impact_score"
            Name of the score column.

        Raises
        ------
        ValueError
            If ``control_col`` is missing.
        """
        if control_col not in self.columns:
            raise ValueError(
                f"Column {control_col!r} not found; chain .variant_type() before .impact_score()"
            )
        resolved = Metric.get(metric)
        if _transforms.is_cosine(resolved):  # stays lazy
            return self.with_columns(
                _transforms.impact_score_expr(
                    self.values, control_col=control_col
                ).alias(output_col)
            )
        df = self.df
        scores = _transforms.impact_score_series(
            df, self.values, control_col=control_col, metric=resolved, name=output_col
        )
        return self._replace(df.with_columns(scores))

    def pca(self, n_components: int = 5, *, prefix: str = "meta_pc_") -> Self:
        """Add the first ``n_components`` principal component scores as
        ``meta_pc_1 .. meta_pc_<n>``; loadings are kept on `pca_loadings`.

        Parameters
        ----------
        n_components : int, default 5
            Number of components.
        prefix : str, default "meta_pc_"
            Prefix of the score columns, which are numbered from 1.

        Raises
        ------
        ValueError
            If there are no profile values or they contain null, NaN or infinite values.
        """
        from sklearn.decomposition import PCA

        df, x = self._matrix()
        model = PCA(n_components=n_components)
        scores = model.fit_transform(x)
        names = [f"{prefix}{i + 1}" for i in range(scores.shape[1])]
        new = self._replace(
            df.drop(names, strict=False).with_columns(
                pl.Series(name, scores[:, i]) for i, name in enumerate(names)
            )
        )
        new.pca_loadings = _loadings(model, names, self.values)
        new.pca_explained_variance = _explained_variance(
            model.explained_variance_ratio_, len(names), prefix, start=1
        )
        return new

    def pca_reduce(
        self,
        variance: float = 0.9,
        *,
        whiten: bool = False,
        prefix: str = "X_",
    ) -> Self:
        """Replace the features with their principal components ``X_0 .. X_<k-1>``.

        ``k`` is the fewest components that together explain ``variance`` of the total
        variance. With ``whiten=True`` each component's scores are scaled to unit variance
        (see `sklearn.decomposition.PCA`); the loadings and explained variance are the same
        either way. Loadings of the kept components are stored on `pca_loadings` and the
        explained variance of every component on `pca_explained_variance`:

        >>> reduced = profiles.pca_reduce(variance=0.9)
        >>> fb.ExplainedVariancePlot(reduced.pca_explained_variance, thresholds=[0.9])

        Parameters
        ----------
        variance : float, default 0.9
            Cumulative explained-variance share to reach, in (0, 1].
        whiten : bool, default False
            Scale each component's scores to unit variance.
        prefix : str, default "X_"
            Prefix of the component columns, which are numbered from 0.

        Raises
        ------
        ValueError
            If ``variance`` is outside (0, 1], or the profile values are empty or
            non-finite.
        """
        df, x = self._matrix()
        model, scores = _fit_pca(x, whiten=whiten)
        ratios = model.explained_variance_ratio_
        k = _n_components(ratios, variance)
        names = [f"{prefix}{i}" for i in range(k)]
        new = self._replace(
            df.drop(self.features).with_columns(
                pl.Series(name, scores[:, i]) for i, name in enumerate(names)
            )
        )
        new.passthrough = ()
        new.pca_loadings = _loadings(model, names, self.values, k)
        new.pca_explained_variance = _explained_variance(ratios, k, prefix)
        return new

    def impact_scores(
        self,
        variances: Sequence[float] = (0.7, 0.8, 0.9, 1.0),
        *,
        metric: str | Metric = "cosine_distance",
        control_col: str = "meta_is_control",
        prefix: str = "meta_impact_score_",
    ) -> Self:
        """Add the impact score computed on the principal components, once per
        cumulative-variance threshold.

        PCA is fitted once. For each ratio in ``variances``, the impact score (see
        `impact_score`, with ``metric``) is computed on the fewest components explaining
        that share of the variance, as ``pca_reduce(variance=v).impact_score()`` would,
        and added as
        ``<prefix><v>`` (e.g. ``meta_impact_score_0.9``). The features themselves are kept,
        and `pca_explained_variance` is set (``retained`` marks the largest threshold's
        components).

        >>> scored = profiles.impact_scores([0.7, 0.9])
        >>> fb.RocPlot(scored, label="meta_variant_type", positive="Single Missense",
        ...            score=["meta_impact_score_0.7", "meta_impact_score_0.9"])

        Parameters
        ----------
        variances : Sequence[float], default (0.7, 0.8, 0.9, 1.0)
            Cumulative explained-variance thresholds, each in (0, 1].
        metric : str | Metric, default "cosine_distance"
            Metric from `fisseqborn.metrics`.
        control_col : str, default "meta_is_control"
            Boolean column marking the control rows.
        prefix : str, default "meta_impact_score_"
            Prefix of the output columns, followed by the threshold.

        Raises
        ------
        ValueError
            If ``control_col`` is missing, ``variances`` is empty or out of range, or the
            profile values are empty or non-finite.
        """
        if control_col not in self.columns:
            raise ValueError(
                f"Column {control_col!r} not found; chain .variant_type() before .impact_scores()"
            )
        if not variances:
            raise ValueError("Pass at least one variance ratio")
        df, x = self._matrix()
        model, scores = _fit_pca(x)
        ratios = model.explained_variance_ratio_
        ks = {v: _n_components(ratios, v) for v in variances}
        pcs = [f"__pc_{i}" for i in range(max(ks.values()))]
        tmp = df.select(control_col).with_columns(
            pl.Series(name, scores[:, i]) for i, name in enumerate(pcs)
        )
        outputs = [f"{prefix}{v}" for v in variances]
        resolved = Metric.get(metric)
        impact = pl.DataFrame(
            [
                _transforms.impact_score_series(
                    tmp,
                    pcs[: ks[v]],
                    control_col=control_col,
                    metric=resolved,
                    name=out,
                )
                for v, out in zip(variances, outputs)
            ]
        )
        new = self._replace(df.drop(outputs, strict=False).hstack(impact))
        new.pca_explained_variance = _explained_variance(ratios, max(ks.values()), "X_")
        return new

    def save_pca_loadings(self, path: str | PathLike, **write_kw: Any) -> Self:
        """Write `pca_loadings` (from the last `pca` / `pca_reduce` call) to a parquet
        file, creating parent directories. Returns the profiles unchanged, so it can sit
        in a chain.

        Parameters
        ----------
        path : str | PathLike
            Output parquet file.
        **write_kw
            Passed to `polars.DataFrame.write_parquet`.

        Raises
        ------
        ValueError
            If no PCA has been run.
        """
        if self.pca_loadings is None:
            raise ValueError("No PCA loadings; chain .pca() or .pca_reduce() first")
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pca_loadings.write_parquet(path, **write_kw)
        return self

    def distances(
        self, metric: str | Metric = "pearson", *, key: str | None = None
    ) -> MetricMatrix:
        """``metric`` (see `fisseqborn.metrics`) between every pair of profiles, over
        the profile values, as a `MetricMatrix` keyed by ``key`` (default the variant
        column, so its values should be unique). Compute it once and pass it as
        ``metric=`` to `umap`, `cluster` or `ClusterMap`, or draw it with
        `Heatmap.from_matrix`:

        >>> d = profiles.drop_nonfinite().distances("pearson")
        >>> profiles.umap(metric=d).cluster(metric=d)

        Parameters
        ----------
        metric : str | Metric, default "pearson"
            Metric from `fisseqborn.metrics`.
        key : str | None, default None
            Column labelling the matrix rows and columns; ``None`` uses the variant column.

        Returns
        -------
        MetricMatrix
            Symmetric matrix over the rows.
        """
        key = key or self.variant_col
        df, x = self._matrix()
        matrix = Metric.get(metric).between_rows(x)
        return MetricMatrix(
            matrix.values,
            matrix.metric,
            df.get_column(key).to_list(),
            df.get_column(key).to_list(),
            key=key,
            symmetric=True,
        )

    def _metric_inputs(
        self, metric: str | Metric | MetricMatrix
    ) -> tuple[pl.DataFrame, np.ndarray, str]:
        """``(df, inputs, name)`` for a library that takes a metric name: the profile
        values (prepared, see `Metric.native`) and ``"euclidean"`` / ``"cosine"``, or the
        full distance matrix and ``"precomputed"``.
        """
        if isinstance(metric, MetricMatrix):
            df = self.df
            d = metric.for_rows(df).to_distance().values.copy()
        else:
            resolved = Metric.get(metric)
            df, x = self._matrix()
            native = resolved.native(x)
            if native is not None:
                return df, native[0], native[1]
            d = resolved.between_rows(x).to_distance().values.copy()
        np.fill_diagonal(d, 0.0)
        if not np.isfinite(d).all():
            raise ValueError(
                "The distances contain NaN (e.g. a zero-variance profile under Pearson "
                "/ Spearman); drop those profiles first"
            )
        return df, d, "precomputed"

    def umap(
        self,
        *,
        n_components: int = 2,
        n_neighbors: int = 30,
        min_dist: float = 0.1,
        metric: str | Metric | MetricMatrix = "cosine_distance",
        seed: int = 42,
        output_cols: Sequence[str] | None = None,
        **umap_kw: Any,
    ) -> Self:
        """Add an ``n_components``-dimensional UMAP embedding of the features, as
        ``output_cols`` (default ``meta_notebook_umap_1 .. meta_notebook_umap_<n>``).

        ``metric`` is any `fisseqborn.metrics` metric (a similarity ``s`` embeds on
        ``1 - s``), or a `MetricMatrix` from `distances` to reuse. Squared metrics and
        matrices go to UMAP as a full precomputed distance matrix (n² memory).
        Needs ``fisseqborn[umap]``.

        Parameters
        ----------
        n_components : int, default 2
            Embedding dimensions.
        n_neighbors : int, default 30
            UMAP neighborhood size.
        min_dist : float, default 0.1
            UMAP minimum distance between embedded points.
        metric : str | Metric | MetricMatrix, default "cosine_distance"
            Metric name or instance, or a precomputed `MetricMatrix`.
        seed : int, default 42
            Random state for UMAP.
        output_cols : Sequence[str] | None, default None
            Names of the coordinate columns; ``None`` uses ``meta_notebook_umap_<i>``.
        **umap_kw
            Extra arguments for ``umap.UMAP``.

        Raises
        ------
        ValueError
            If ``output_cols`` does not have ``n_components`` names, or the distances
            contain NaN.
        ImportError
            If ``fisseqborn[umap]`` is not installed.
        """
        if output_cols is None:
            output_cols = [f"meta_notebook_umap_{i + 1}" for i in range(n_components)]
        elif len(output_cols) != n_components:
            raise ValueError(
                f"output_cols has {len(output_cols)} names but n_components={n_components}"
            )
        umap = _transforms.require_extra("umap", "umap")
        df, inputs, name = self._metric_inputs(metric)
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=name,
            random_state=seed,
            **umap_kw,
        )
        coords = reducer.fit_transform(inputs)
        return self._replace(
            df.with_columns(
                pl.Series(name, coords[:, i]) for i, name in enumerate(output_cols)
            )
        )

    def cluster(
        self,
        method: Literal["leiden", "kmeans"] = "leiden",
        *,
        n_neighbors: int = 15,
        resolution: float = 1.0,
        n_clusters: int | None = None,
        seed: int = 0,
        metric: str | Metric | MetricMatrix = "euclidean",
        output_col: str = "meta_cluster_idx",
    ) -> Self:
        """Cluster the profiles and add the cluster ids as strings (``"0"``, ``"1"``, ...).

        ``"leiden"`` runs Leiden community detection on the ``n_neighbors``-nearest
        neighbor graph under ``metric`` (any `fisseqborn.metrics` metric, or a
        `MetricMatrix` from `distances` to reuse) at the given ``resolution`` and needs
        ``fisseqborn[cluster]``. ``"kmeans"`` needs ``n_clusters`` and is Euclidean only.

        Parameters
        ----------
        method : {"leiden", "kmeans"}, default "leiden"
            Clustering algorithm.
        n_neighbors : int, default 15
            Neighbor-graph size for ``"leiden"``.
        resolution : float, default 1.0
            Leiden resolution; higher gives more clusters.
        n_clusters : int | None, default None
            Number of clusters, required for ``"kmeans"``.
        seed : int, default 0
            Random seed.
        metric : str | Metric | MetricMatrix, default "euclidean"
            Metric name or instance, or a precomputed `MetricMatrix`.
        output_col : str, default "meta_cluster_idx"
            Name of the cluster-id column.
        """
        if isinstance(metric, MetricMatrix):
            df, x = self.df, None
            metric = metric.for_rows(df)
        else:
            metric = Metric.get(metric)
            df, x = self._matrix()
        labels = _transforms.cluster_labels(
            x,
            method=method,
            n_neighbors=n_neighbors,
            resolution=resolution,
            n_clusters=n_clusters,
            seed=seed,
            metric=metric,
            data=df,
        )
        return self._replace(
            df.with_columns(pl.Series(output_col, labels.astype(str), dtype=pl.String))
        )

    def distinguishability(
        self,
        ovwt: "OvwtScores",
        *,
        score: str = "auroc_median_fold",
        reference: Literal["synonymous", "all"] | None = "synonymous",
        rescale: bool = True,
        output_col: str = "meta_distinguishability_score",
    ) -> Self:
        """Join a per-variant distinguishability score from OvWT results.

        Per-batch results (`OvwtScores.from_pipeline`) are batch-corrected against
        ``reference`` (see `OvwtScores.correct`; ``None`` skips the correction, and
        ``rescale=False`` uses a plain z-score, as the old global stage did) and then
        take the median across batches. Results that are already per variant (after
        `OvwtScores.per_variant`, or the ``global_scores.parquet`` that
        ``fisseqborn-global`` writes, e.g. ``score="meta_median_auroc_median_fold"``) are
        joined as they are, reading ``score``.

        Parameters
        ----------
        ovwt : OvwtScores
            Per-batch or per-variant OvWT scores.
        score : str, default "auroc_median_fold"
            Score column to read.
        reference : {"synonymous", "all"} | None, default "synonymous"
            Reference for the batch correction; ``None`` skips it.
        rescale : bool, default True
            As in `OvwtScores.correct`; ``False`` gives a plain z-score.
        output_col : str, default "meta_distinguishability_score"
            Name of the joined column.

        Raises
        ------
        ValueError
            If ``score`` is missing from legacy results (``test_auroc``) or the required
            columns are absent.
        """
        if score not in ovwt.columns and "test_auroc" in ovwt.columns:
            raise ValueError(
                f"Score column {score!r} not found; these look like legacy OvWT results, "
                "pass score='test_auroc'"
            )
        per_variant = ovwt
        if ovwt.batch_col in ovwt.columns:
            if reference is not None:
                per_variant = per_variant.correct(
                    score, reference=reference, rescale=rescale
                )
                score = f"{score}_corrected"
            per_variant = per_variant.per_variant(score)
        per_variant._require(per_variant.variant_col, score)
        right = per_variant.lazy().select(
            pl.col(per_variant.variant_col).alias(self.variant_col),
            pl.col(score).alias(output_col),
        )
        return self._replace(
            self._lf.drop(output_col, strict=False).join(
                right, on=self.variant_col, how="left", maintain_order="left"
            )
        )

    def feature_info(self) -> pl.DataFrame:
        """One row per feature column, parsed from its CellProfiler-style name.

        Columns: ``feature`` (the column name), ``base`` (without the statistic suffix),
        ``statistic`` (e.g. ``"median"``, null if unrecognized), ``compartment`` (e.g.
        ``"Nuclei"``, ``"Cytoplasm"``, null for whole-cell features), ``category`` (the
        first of `CATEGORIES` in the name) and ``channels`` (e.g. ``"CH1+CH3"``).

        Returns
        -------
        pl.DataFrame
            One row per feature column, all string columns.
        """
        return feature_info(self.features)


def feature_info(columns: Iterable[str]) -> pl.DataFrame:
    """Parse feature column names; see `Profiles.feature_info`.

    Parameters
    ----------
    columns : Iterable[str]
        Feature column names.
    """
    rows = []
    for col in columns:
        base, _, last = col.rpartition("_")
        statistic = last if base and last in STATISTICS else None
        base = base if statistic else col
        tokens = base.split("_")
        compartment = (
            tokens[1]
            if len(tokens) > 2 and tokens[0] in _COMPARTMENT_PREFIXES
            else None
        )
        category = next((c for c in CATEGORIES if c in base), None)
        channels = sorted(set(_CHANNEL_RE.findall(base)), key=lambda c: int(c[2:]))
        rows.append(
            {
                "feature": col,
                "base": base,
                "statistic": statistic,
                "compartment": compartment,
                "category": category,
                "channels": "+".join(channels) or None,
            }
        )
    schema = {
        k: pl.String
        for k in ("feature", "base", "statistic", "compartment", "category", "channels")
    }
    return pl.DataFrame(rows, schema=schema)


def batch_aggregates(
    src: "_pipeline.Source",
    batches: Sequence[str],
    types: Sequence[str] | None,
    passthrough: Sequence[str] = (),
    variant_col: str = "meta_aa_changes",
    *,
    metadata: bool = False,
) -> tuple[dict[str, pl.LazyFrame], dict[str, pathlib.Path]]:
    """Each batch's per-variant aggregates: ``variant_col`` and the feature columns of
    ``types`` and ``passthrough``, joined on the variant (inner).

    ``types=None`` takes every method the run aggregated: every
    ``aggregates/<type>.parquet`` of the batch (listed with one call). With ``metadata``,
    also returns each batch's local ``output.parquet``, which holds its per-variant ``meta_``
    counts; otherwise that dict is empty.

    Parameters
    ----------
    src : Source
        Pipeline source (local or remote) to read from.
    batches : Sequence[str]
        Batch names.
    types : Sequence[str] | None
        Aggregate types to read; ``None`` reads every one found.
    passthrough : Sequence[str], default ()
        Passthrough aggregate types.
    variant_col : str, default "meta_aa_changes"
        Variant label column to join on.
    metadata : bool, default False
        Also return each batch's ``output.parquet`` path.

    Returns
    -------
    frames : dict[str, pl.LazyFrame]
        Per batch, the joined aggregates.
    meta_paths : dict[str, pathlib.Path]
        Per batch, the local ``output.parquet``; empty without ``metadata``.

    Raises
    ------
    FileNotFoundError
        If ``types=None`` finds no aggregates for a batch and there is no passthrough.
    ValueError
        If the layout writes no passthrough aggregates or ``output.parquet``.
    """
    lay = src.layout
    if types is None:
        per_method_types: dict[str, list[str]] = {}
        patterns = [lay.aggregate(b, "*") for b in batches]
        found = src.glob(patterns)
        for b, pattern in zip(batches, patterns):
            directory = posixpath.dirname(pattern)
            per_method_types[b] = sorted(
                pathlib.PurePosixPath(r).stem
                for r in found
                if posixpath.dirname(r) == directory
            )
            if not per_method_types[b] and not passthrough:
                raise FileNotFoundError(f"No aggregates in {src}/{directory}")
    else:
        per_method_types = {b: list(types) for b in batches}
    reads: dict[str, list[str]] = {}
    meta_file: dict[str, str] = {}
    for b in batches:
        parts = [lay.aggregate(b, t) for t in per_method_types[b]]
        for t in passthrough:
            rel = lay.passthrough_aggregate(b, t)
            if rel is None:
                raise ValueError(f"{lay!r} writes no passthrough aggregates")
            parts.append(rel)
        reads[b] = parts
        if metadata:
            selected = lay.selected(b)
            if selected is None:
                raise ValueError(
                    f"{lay!r} writes no output.parquet, so no per-variant metadata"
                )
            meta_file[b] = selected
    rels = sorted(
        {rel for parts in reads.values() for rel in parts} | set(meta_file.values())
    )
    local = dict(zip(rels, src.files(rels)))
    frames: dict[str, pl.LazyFrame] = {}
    for b in batches:
        parts = [
            _pipeline.scan(local[rel]).select(variant_col, ~cs.starts_with("meta_"))
            for rel in reads[b]
        ]
        batch_lf = parts[0]
        for part in parts[1:]:
            batch_lf = batch_lf.join(part, on=variant_col)
        frames[b] = batch_lf
    meta_paths = {b: local[meta_file[b]] for b in batches} if metadata else {}
    return frames, meta_paths


def _output_metadata(
    path: pathlib.Path, metadata: bool | Sequence[str], variant_col: str
) -> pl.LazyFrame:
    """The per-variant ``meta_`` columns of a batch's ``output.parquet``."""
    lf = _pipeline.scan(path)
    if metadata is True:
        columns = [c for c in lf.collect_schema().names() if c.startswith("meta_")]
        columns = [c for c in columns if c != variant_col]
    else:
        columns = [metadata] if isinstance(metadata, str) else list(metadata)
        _data.require_columns(
            pl.DataFrame(schema=lf.collect_schema()), variant_col, *columns
        )
    return lf.select(variant_col, *columns).unique(
        variant_col, keep="first", maintain_order=True
    )


def _fit_pca(x: np.ndarray, *, whiten: bool = False) -> tuple[Any, np.ndarray]:
    """Every principal component of ``x``: the fitted model and the scores."""
    from sklearn.decomposition import PCA

    model = PCA(n_components=None, whiten=whiten)
    return model, model.fit_transform(x)


def _n_components(ratios: np.ndarray, variance: float) -> int:
    """The fewest components that together explain ``variance`` of the total."""
    if not 0 < variance <= 1:
        raise ValueError(f"variance must be in (0, 1], got {variance}")
    k = int(np.searchsorted(np.cumsum(ratios), variance - 1e-12)) + 1
    return max(1, min(k, len(ratios)))


def _explained_variance(
    ratios: np.ndarray, k: int, prefix: str, *, start: int = 0
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "component": [f"{prefix}{i + start}" for i in range(len(ratios))],
            "explained_variance_ratio": ratios,
            "cumulative_explained_variance": np.cumsum(ratios),
            "retained": np.arange(len(ratios)) < k,
        }
    )


def _loadings(
    model: Any, names: list[str], features: list[str], k: int | None = None
) -> pl.DataFrame:
    k = len(names) if k is None else k
    return pl.DataFrame(
        {
            "component": names,
            "explained_variance_ratio": model.explained_variance_ratio_[:k],
            **{f: model.components_[:k, j] for j, f in enumerate(features)},
        }
    )
