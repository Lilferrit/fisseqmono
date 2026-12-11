"""Batch-vs-batch correlation matrices computed from long-form scores."""

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from . import _data
from ._base import FigurePlot, config
from .heatmap import Heatmap, with_cbar_label
from .metrics import Metric, MetricMatrix, Precomputed

CorrelationValue = Literal["metric", "p", "-log10p"]

_FMT = {"metric": ".2f", "p": ".3f", "-log10p": ".1f"}

#: ``(upper bound, stars)`` from the strictest; above 0.05 is ``"NS"``
_STAR_LEVELS = ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (5e-2, "*"))


def _stars(p: float) -> str:
    """Significance stars of a p-value: ``*`` to ``****`` at 0.05, 0.01, 0.001 and
    0.0001 (inclusive), ``"NS"`` above 0.05, ``""`` for NaN.
    """
    if not np.isfinite(p):
        return ""
    for bound, stars in _STAR_LEVELS:
        if p <= bound:
            return stars
    return "NS"


def _star_p(
    stars: bool,
    p: np.ndarray | None,
    value: str,
    what: str,
    rows: Sequence[Any] | None,
    cols: Sequence[Any] | None,
) -> pd.DataFrame | None:
    """The p-values to star, labelled by batch, or ``None`` when ``stars`` is off or
    can't apply (with a warning: ``what`` has no p-value, or the cells already show p).
    """
    if not stars:
        return None
    if p is None:
        warnings.warn(f"stars=True ignored: {what} has no p-value", stacklevel=3)
        return None
    if value in ("p", "-log10p"):
        warnings.warn("stars=True ignored: the cells already show p", stacklevel=3)
        return None
    return pd.DataFrame(p, index=rows, columns=cols)


def _star_annot(mat: pd.DataFrame, p: pd.DataFrame, fmt: str) -> np.ndarray:
    """Cell texts of ``mat``: each value over its stars (``p`` aligned by label), empty
    where the value is NaN.
    """
    p = p.reindex(index=mat.index, columns=mat.columns)
    out = np.full(mat.shape, "", dtype=object)
    for (i, j), v in np.ndenumerate(mat.to_numpy(dtype=float)):
        if np.isfinite(v):
            stars = _stars(float(p.iat[i, j]))
            out[i, j] = f"{v:{fmt}}\n{stars}" if stars else f"{v:{fmt}}"
    return out


def _draw_starred(plot: Heatmap, ax: Axes, star_p: pd.DataFrame | None) -> None:
    """`Heatmap._draw`, with ``star_p``'s stars under each annotated value."""
    if star_p is None or plot.heatmap_kw.get("annot") is not True:
        Heatmap._draw(plot, ax)
        return
    if plot.nan_color is not None:
        ax.set_facecolor(plot.nan_color)
    mat = plot.matrix()
    kw = {
        **plot.heatmap_kw,
        "annot": _star_annot(mat, star_p, plot.heatmap_kw.get("fmt", ".2f")),
        "fmt": "",
    }
    sns.heatmap(mat, ax=ax, **kw)


def _scale(
    metric: Metric, matrix: MetricMatrix, vmin: float | None, vmax: float | None
) -> tuple[float, float]:
    """Color limits: 0 to 1 for a similarity, 0 to the largest value for a distance,
    unless given.
    """
    if metric.kind == "similarity":
        return (0.0 if vmin is None else vmin, 1.0 if vmax is None else vmax)
    finite = matrix.values[np.isfinite(matrix.values)]
    top = float(finite.max()) if finite.size else 1.0
    return (0.0 if vmin is None else vmin, top if vmax is None else vmax)


def check_unique(
    data: pl.DataFrame, batch: str, label: str, aggregate: str | None
) -> None:
    """Raise if ``(batch, label)`` repeats and no ``aggregate`` is given."""
    if aggregate is None and data.select(batch, label).is_duplicated().any():
        raise ValueError(
            f"Duplicate ({batch!r}, {label!r}) rows; pass aggregate='mean' (or similar)"
        )


def pivot_by_batch(
    data: pl.DataFrame, batch: str, label: str, col: str, aggregate: str | None
) -> pl.DataFrame:
    """``col`` with one column per batch (as strings) and one row per ``label``; null
    where a batch lacks the label.
    """
    return data.select(
        pl.col(batch).cast(pl.String), label, pl.col(col).cast(pl.Float64)
    ).pivot(on=batch, index=label, values=col, aggregate_function=aggregate)  # type: ignore[arg-type]


class _BatchScores:
    """The long-form scores pivoted to one column per batch, and the metric between
    every pair of batches; shared by `BatchCorrelationHeatmap` and `BatchCorrelationGrid`.
    """

    def __init__(
        self,
        data: pl.DataFrame,
        *,
        batch: str,
        label: str,
        score: str,
        y_score: str | None,
        metric: Metric,
        min_shared: int,
        aggregate: str | None,
    ) -> None:
        _data.require_columns(data, batch, label, score, y_score)
        check_unique(data, batch, label, aggregate)
        self.y_score = None if y_score == score else y_score
        self.metric, self.min_shared = metric, min_shared

        def by_batch(col: str) -> pl.DataFrame:
            return pivot_by_batch(data, batch, label, col, aggregate)

        #: one column per batch, one row per label; null where a batch lacks the label
        scores = by_batch(score)
        #: the label of each row of `scores`
        self.labels = scores.get_column(label)
        self.scores = scores.drop(label)
        self.y_scores = (
            by_batch(self.y_score).drop(label) if self.y_score else self.scores
        )
        self.batches: list[str] = self.scores.columns
        #: ``(n_batches, n_batches)`` in `batches` order: cell ``(a, b)`` compares batch
        #: a's ``y_score`` with batch b's ``score``
        self.matrix = (
            metric.pairwise(self.scores, min_shared=min_shared)
            if self.y_score is None
            else metric.cross(self.y_scores, self.scores, min_shared=min_shared)
        )
        #: p-value of each cell of `matrix`, or ``None`` if the metric has none; NaN on
        #: the diagonal without ``y_score`` (a batch with itself isn't a test)
        self.p: np.ndarray | None = None
        if metric.has_p_value:
            assert self.matrix.n_shared is not None
            self.p = metric.p_values(self.matrix.values, self.matrix.n_shared)
            if self.y_score is None:
                np.fill_diagonal(self.p, np.nan)

    def drawn(self, value: CorrelationValue) -> MetricMatrix:
        """``value`` as a `MetricMatrix`: the metric's `matrix`, its p-values or their
        ``-log10``.
        """
        if value == "metric":
            return self.matrix
        if value not in ("p", "-log10p"):
            raise ValueError(f"value must be 'metric', 'p' or '-log10p', got {value!r}")
        if self.p is None:
            raise ValueError(
                f"value={value!r} needs a p-value; {self.metric.label} has none "
                "(only Pearson and Spearman do)"
            )
        if value == "p":
            values = self.p
            metric = Precomputed(kind="similarity", name="p", label="p", symbol="p")
        else:
            with np.errstate(divide="ignore"):
                values = -np.log10(self.p)
            metric = Precomputed(
                kind="distance", name="neglog10_p", label="−log₁₀ p", symbol="−log₁₀ p"
            )
        return MetricMatrix(
            values,
            metric,
            self.matrix.row_labels,
            self.matrix.col_labels,
            n_shared=self.matrix.n_shared,
            symmetric=self.matrix.symmetric,
        )

    @property
    def pairs(self) -> pl.DataFrame:
        pairs = self.matrix.pairs("batch_a", "batch_b")
        if self.p is None:
            return pairs
        p = self.drawn("p").pairs("batch_a", "batch_b").get_column("value")
        return pairs.with_columns(p.alias("p"))


class BatchCorrelationHeatmap(Heatmap):
    """Heatmap of a metric (by default the Spearman correlation) of ``score`` between every
    pair of batches, with one point per ``label`` the two batches share (e.g.
    replicate-vs-replicate OVWT AUROCs, one point per variant).

    Pairs of batches with fewer than ``min_shared`` shared labels, such as replicates from
    different tiles, are left missing and drawn in ``nan_color`` (black by default).

    With ``y_score``, the rows (y axis) correlate ``y_score`` and the columns (x axis)
    ``score``: cell ``(a, b)`` is the correlation of batch a's ``y_score`` with batch b's
    ``score`` (e.g. OVWT AUROC against a single-missense score). The matrix is then not
    symmetric, and its diagonal is each batch's within-batch correlation of the two scores
    rather than 1.

    See `BatchCorrelationGrid` for the same layout with each pair's scatter plot.

    Parameters
    ----------
    data : pl.DataFrame
        Long form: one row per ``(batch, label)``.
    batch : str
        Column whose values become the matrix rows and columns.
    label : str
        Column matched between batches, e.g. the variant.
    score : str
        Numeric column that is correlated (on both axes, or the x axis with ``y_score``).
    y_score : str | None
        Numeric column for the rows (y axis). ``None`` (or ``score``) correlates ``score``
        with itself.
    metric : str | Metric
        Any `fisseqborn.metrics` metric, e.g. ``"spearman"``, ``"pearson_squared"``,
        ``"cosine"`` (of the uncentred scores) or ``"euclidean"``.
    min_shared : int
        Minimum number of shared labels (with finite scores in both batches) for a pair to
        get a value.
    aggregate : {"mean", "median", "first", ...} | None
        polars aggregation for duplicate ``(batch, label)`` rows, which are otherwise an error.
    value : {"metric", "p", "-log10p"}
        What the cells show: the metric, its two-sided p-value against no correlation
        (``Blues`` from 0 to 1) or the p-value's ``-log10`` (``Blues_r`` from 0). Only
        Pearson and Spearman (and their squares) have a p-value, from the t-test of
        `scipy.stats.pearsonr` / `spearmanr` over each pair's shared labels, uncorrected
        for the number of pairs. Without ``y_score`` the diagonal has no p-value.
    stars : bool
        Write the significance stars of each cell's p-value under its value: ``*`` to
        ``****`` at p ≤ 0.05, 0.01, 0.001 and 0.0001, ``NS`` above 0.05. Ignored, with a
        warning, when the metric has no p-value or ``value`` already shows it.
    order : Sequence | None
        Batch order for both rows and columns. Default: natural sort.
    figsize : tuple[float, float] | None
        Figure size in inches; by default it grows with the number of batches.
    **kw
        Passed to `Heatmap`. Defaults: ``annot=True, nan_color="black", linewidths=0.5,
        linecolor="black"``, ``fmt`` by ``value`` (``".2f"``, ``".3f"``, ``".1f"``);
        ``cmap="Blues", vmin=0, vmax=1`` for a similarity (or p), or ``cmap="Blues_r"``
        from 0 to the largest value for a distance (or ``-log10`` p); and a colorbar
        labeled with the value, e.g. ``"Spearman ρ"``. With ``y_score`` the axes are
        labeled ``score`` and ``y_score``; override with ``.set(xlabel=..., ylabel=...)``.

    Raises
    ------
    ValueError
        If a column is missing from ``data``, ``(batch, label)`` repeats without an
        ``aggregate``, ``metric`` is unknown, or ``value`` is unknown or needs a p-value
        the metric doesn't have.
    """

    def __init__(
        self,
        data: pl.DataFrame,
        *,
        batch: str,
        label: str,
        score: str,
        y_score: str | None = None,
        metric: str | Metric = "spearman",
        min_shared: int = 10,
        aggregate: str | None = None,
        value: CorrelationValue = "metric",
        stars: bool = False,
        order: Sequence[Any] | None = None,
        figsize: tuple[float, float] | None = None,
        **kw: Any,
    ) -> None:
        data = _data.as_frame(data)
        self.metric = Metric.get(metric)
        self._batch_scores = _BatchScores(
            data,
            batch=batch,
            label=label,
            score=score,
            y_score=y_score,
            metric=self.metric,
            min_shared=min_shared,
            aggregate=aggregate,
        )
        self.batch, self.label, self.score = batch, label, score
        self.y_score = self._batch_scores.y_score
        self.min_shared = min_shared
        self.batch_aggregate = aggregate
        self.value = value

        batches = self._batch_scores.batches
        #: The batch-by-batch `MetricMatrix` drawn (the metric, or its p-values).
        self.metric_matrix = self._batch_scores.drawn(value)
        self._star_p = _star_p(
            stars,
            self._batch_scores.p,
            value,
            self.metric.label,
            self.metric_matrix.row_labels,
            self.metric_matrix.col_labels,
        )
        drawn = self.metric_matrix.metric
        matrix = self.metric_matrix.to_frame("batch")
        vmin, vmax = _scale(
            drawn, self.metric_matrix, kw.pop("vmin", None), kw.pop("vmax", None)
        )

        if figsize is None:
            n = len(batches)
            figsize = (max(6.0, 0.65 * n + 1.0), max(5.0, 0.6 * n + 0.6))
        kw = with_cbar_label(
            {
                "cmap": "Blues" if drawn.kind == "similarity" else "Blues_r",
                "vmin": vmin,
                "vmax": vmax,
                "annot": True,
                "fmt": _FMT[value],
                "nan_color": "black",
                "linewidths": 0.5,
                "linecolor": "black",
                "row_order": order,
                "col_order": order,
                **kw,
            },
            drawn.label,
        )
        super().__init__(
            matrix, index="batch", columns=list(batches), figsize=figsize, **kw
        )

    def pairs(self) -> pl.DataFrame:
        """One row per unordered batch pair (including each batch with itself):
        ``batch_a, batch_b, value, n_shared``, plus ``p`` when the metric has a p-value.
        ``value`` is always the metric, whatever the plot's ``value``. With ``y_score``,
        one row per ordered pair: ``batch_a`` is the row batch (``y_score``),
        ``batch_b`` the column batch (``score``).

        Returns
        -------
        pl.DataFrame
            Columns ``batch_a``, ``batch_b``, ``value``, ``n_shared`` and maybe ``p``.
        """
        return self._batch_scores.pairs

    def _draw(self, ax: Axes) -> None:
        _draw_starred(self, ax, self._star_p)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        if self.y_score is None:
            ax.set(xlabel="", ylabel="")
        else:
            ax.set(xlabel=self.score, ylabel=self.y_score)


class BatchCorrelationGrid(FigurePlot):
    """`BatchCorrelationHeatmap` with each cell replaced by the scatter plot behind its
    value: panel ``(a, b)`` has batch b's ``score`` on x and batch a's ``score`` (or
    ``y_score``) on y, one point per shared ``label``.

    Without ``y_score`` the diagonal panels are histograms of each batch's scores (one per
    ``hue`` level, overlaid, when ``hue`` is given). Pairs with fewer than ``min_shared``
    shared labels get no points and a ``nan_color`` background.
    Columns share x limits and rows share y limits, so each batch has one scale; every
    panel has x tick labels, the left column y tick labels.

    `plot` returns ``(fig, axes)``, ``axes`` a 2-D array; layers are applied to the
    top-left panel.

    Parameters
    ----------
    data, batch, label, score, y_score, metric, min_shared, aggregate, value, stars, order
        As for `BatchCorrelationHeatmap`. ``value`` sets what the tint, colorbar and
        annotations show; the scatter panels are the same whatever it is.
    hue : str | None
        Column to color points (and split the diagonal histograms) by. It describes the label,
        e.g. the variant type, so it must have one value per ``label`` across batches. The
        correlations still use every shared label, including those whose hue level isn't
        drawn.
    hue_order, palette
        Level order and colors; by default the fisseq order and palette for known levels
        (e.g. variant types), otherwise natural order. The first level is drawn on top. A
        legend goes below the grid.
    tint : bool
        Color each panel's background by its value on ``cmap``/``vmin``/``vmax``, with
        a shared colorbar.
    annot : bool
        Write the value (its stars under it, with ``stars``) and the number of shared
        labels in each panel's corner.
    cmap, vmin, vmax
        Background color scale for ``tint``. Default as the heatmap: ``"Blues"`` from 0
        to 1 for a similarity, ``"Blues_r"`` from 0 to the largest value for a distance.
    tint_alpha : float
        Opacity of the tint (and the colorbar), so points stay visible on dark panels.
    nan_color : color
        Background of panels without a correlation.
    identity : bool
        Draw the dashed ``y = x`` line in the scatter panels.
    lims : tuple[float, float] | None
        Limits applied to both axes of every panel (and the histograms' range), e.g.
        ``(0, 1)`` for AUROCs. Default: each batch's data range.
    label_rotation : float
        Angle of the batch names above the columns, in degrees; the row names on the left
        turn by ``90 - label_rotation``, so ``45`` slants both and ``90`` makes the column
        names vertical and the row names horizontal. For long batch names.
    marginals : {"hist", "kde"} | None
        Draw the distribution of each scatter panel's shared points in strips along its top
        (x) and right (y) edges: histograms on the same bins as the batch's diagonal
        histogram, or KDEs scaled by each hue level's share of the points. Split by ``hue``.
    marginal_size : float
        Depth of the marginal strips as a fraction of the panel.
    height : float
        Size of each panel in inches; the figure size follows from it.
    scatter_kws, hist_kws : mapping | None
        Passed to ``ax.scatter`` (defaults ``s=8, alpha=0.7, linewidths=0, color="black"``)
        and ``ax.hist`` (defaults ``bins=20, color="gray"``; with ``hue``, overlaid
        ``histtype="stepfilled", alpha=0.4`` histograms on shared bins), for the diagonal
        and the marginal histograms.
    title, dpi
        See `Plot`.

    Raises
    ------
    ValueError
        If ``order`` names unknown batches, ``hue`` is not constant per ``label``,
        ``marginals`` is not an allowed value, plus the errors of `BatchCorrelationHeatmap`.
    """

    def __init__(
        self,
        data: pl.DataFrame,
        *,
        batch: str,
        label: str,
        score: str,
        y_score: str | None = None,
        metric: str | Metric = "spearman",
        min_shared: int = 10,
        aggregate: str | None = None,
        value: CorrelationValue = "metric",
        stars: bool = False,
        order: Sequence[Any] | None = None,
        hue: str | None = None,
        hue_order: Sequence[Any] | None = None,
        palette: Mapping[Any, Any] | str | Sequence[Any] | None = None,
        tint: bool = True,
        annot: bool = True,
        cmap: str | mpl.colors.Colormap | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        tint_alpha: float = 0.6,
        nan_color: Any = "black",
        identity: bool = False,
        lims: tuple[float, float] | None = None,
        label_rotation: float = 0.0,
        marginals: Literal["hist", "kde"] | None = None,
        marginal_size: float = 0.25,
        height: float = 1.6,
        scatter_kws: Mapping[str, Any] | None = None,
        hist_kws: Mapping[str, Any] | None = None,
        title: str | None = None,
        dpi: int | None = None,
    ) -> None:
        data = _data.as_frame(data)
        super().__init__(data, title=title, dpi=dpi)
        self.metric = Metric.get(metric)
        self._batch_scores = _BatchScores(
            data,
            batch=batch,
            label=label,
            score=score,
            y_score=y_score,
            metric=self.metric,
            min_shared=min_shared,
            aggregate=aggregate,
        )
        self.batch, self.label, self.score = batch, label, score
        self.y_score = self._batch_scores.y_score
        self.min_shared = min_shared
        self.value = value
        #: The batch-by-batch `MetricMatrix` behind the tint and annotations (the
        #: metric, or its p-values).
        self.metric_matrix = self._batch_scores.drawn(value)
        self._star_p = _star_p(
            stars,
            self._batch_scores.p,
            value,
            self.metric.label,
            self.metric_matrix.row_labels,
            self.metric_matrix.col_labels,
        )
        batches = self._batch_scores.batches
        if order is None:
            self.order = sorted(batches, key=_data._natural_key)
        else:
            self.order = [str(b) for b in order]
            unknown = set(self.order) - set(batches)
            if unknown:
                raise ValueError(f"order has unknown batches: {sorted(unknown)}")
        _data.require_columns(data, hue)
        self.hue = hue
        self.hue_order: list[Any] | None = None
        self.palette: dict[Any, Any] | None = None
        self._hue: np.ndarray | None = None
        if hue is not None:
            per_label = data.select(label, hue).unique()
            if per_label.get_column(label).is_duplicated().any():
                raise ValueError(
                    f"hue {hue!r} must have one value per {label!r}; it differs between "
                    "batches for some labels"
                )
            self.hue_order = _data.resolve_order(data, hue, hue_order)
            self.palette = _data.resolve_palette(self.hue_order, palette)
            mapping = dict(per_label.iter_rows())
            self._hue = np.array(
                [mapping.get(v) for v in self._batch_scores.labels], dtype=object
            )
        self.tint, self.annot, self.identity = tint, annot, identity
        drawn = self.metric_matrix.metric
        if cmap is None:
            cmap = "Blues" if drawn.kind == "similarity" else "Blues_r"
        self.cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
        self.norm = Normalize(*_scale(drawn, self.metric_matrix, vmin, vmax))
        self.tint_alpha = tint_alpha
        self.nan_color, self.height = nan_color, height
        self.lims, self.label_rotation = lims, label_rotation
        if marginals not in (None, "hist", "kde"):
            raise ValueError(
                f"marginals must be 'hist', 'kde' or None, got {marginals!r}"
            )
        self.marginals, self.marginal_size = marginals, marginal_size
        self.scatter_kws = {
            "s": 8,
            "alpha": 0.7,
            "linewidths": 0,
            "color": "black",
            **(scatter_kws or {}),
        }
        self.hist_kws = {"bins": 20, **(hist_kws or {})}

    def pairs(self) -> pl.DataFrame:
        """The numbers behind the panels.

        Returns
        -------
        pl.DataFrame
            As `BatchCorrelationHeatmap.pairs`.
        """
        return self._batch_scores.pairs

    def _draw_figure(self) -> tuple[Figure, np.ndarray]:
        bs = self._batch_scores
        n = len(self.order)
        pos = {b: i for i, b in enumerate(bs.batches)}
        mat = self.metric_matrix.values
        n_shared = bs.matrix.n_shared
        assert n_shared is not None
        star_p = None if self._star_p is None else self._star_p.to_numpy()
        x_all = bs.scores.fill_null(np.nan).to_numpy()
        y_all = bs.y_scores.fill_null(np.nan).to_numpy()
        symbol = self.metric_matrix.metric.symbol
        fmt = _FMT[self.value]
        #: (panel, x column, y row, shared-point mask) of every scatter panel
        scattered: list[tuple[Axes, int, int, np.ndarray]] = []

        # each cell holds a panel plus, with marginals, its strips
        cell = self.height * (1 + (self.marginal_size if self.marginals else 0))
        fig, axes = plt.subplots(
            n,
            n,
            figsize=(cell * n + (1.0 if self.tint else 0.2), cell * n),
            dpi=self.dpi or config.dpi,
            sharex="col",
            sharey="row",
            squeeze=False,
        )
        for i, a in enumerate(self.order):
            for j, b in enumerate(self.order):
                ax = axes[i, j]
                ia, jb = pos[a], pos[b]
                r = mat[ia, jb]
                if i == j and self.y_score is None:
                    # the histogram goes on a twin so the panel keeps its row's y scale
                    xs = x_all[:, jb]
                    xs = xs[np.isfinite(xs)]
                    ax.update_datalim(np.column_stack([xs, xs]))
                    hist_ax = ax.twinx()
                    self._hist(hist_ax, x_all[:, jb], self._edges(x_all[:, jb]))
                    hist_ax.set_yticks([])
                    continue
                if n_shared[ia, jb] < self.min_shared:
                    ax.set_facecolor(self.nan_color)
                else:
                    xs, ys = x_all[:, jb], y_all[:, ia]
                    ok = np.isfinite(xs) & np.isfinite(ys)
                    self._scatter(ax, xs, ys, ok)
                    scattered.append((ax, jb, ia, ok))
                    if self.tint and np.isfinite(r):
                        ax.set_facecolor(self.cmap(self.norm(r), alpha=self.tint_alpha))
                    if self.identity:
                        ax.axline(
                            (0, 0), slope=1, linestyle="--", color="black", linewidth=1
                        )
                    if self.annot:
                        lines = [
                            f"{symbol} = {r:{fmt}}"
                            if np.isfinite(r)
                            else f"{symbol} = NA"
                        ]
                        if star_p is not None and np.isfinite(r):
                            lines.append(_stars(star_p[ia, jb]))
                        lines.append(f"n = {n_shared[ia, jb]}")
                        ax.text(
                            0.95,
                            0.05,
                            "\n".join(line for line in lines if line),
                            transform=ax.transAxes,
                            ha="right",
                            va="bottom",
                            fontsize=7,
                            bbox={
                                "boxstyle": "round,pad=0.2",
                                "facecolor": "white",
                                "alpha": 0.8,
                                "edgecolor": "none",
                            },
                            zorder=10,
                        )
        for (i, j), ax in np.ndenumerate(axes):
            ax.autoscale_view()
            ax.tick_params(labelsize=7, labelbottom=True, labelleft=j == 0)
        if self.lims is not None:
            for k in range(n):  # rows and columns share their limits
                axes[0, k].set_xlim(self.lims)
                axes[k, 0].set_ylim(self.lims)
        if self.marginals is not None:
            for ax in axes.flat:  # freeze, so the strips' artists don't rescale panels
                ax.set(xlim=ax.get_xlim(), ylim=ax.get_ylim())
            for ax, jb, ia, ok in scattered:
                self._draw_marginals(ax, x_all[:, jb], y_all[:, ia], ok)
        rot = self.label_rotation
        title_pad = 4.0
        if self.marginals is not None:
            title_pad += self.marginal_size * self.height * 72
        for j, b in enumerate(self.order):
            axes[0, j].set_title(
                b,
                fontsize=9,
                pad=title_pad,
                rotation=rot,
                ha="left" if rot else "center",
                rotation_mode="anchor",
            )
        for i, a in enumerate(self.order):
            axes[i, 0].set_ylabel(
                a,
                fontsize=9,
                rotation=90 - rot,
                ha="right" if rot else "center",
                va="center" if rot else "bottom",
                rotation_mode="anchor",
            )
        x_label = self.score
        y_label = self.y_score or self.score
        fig.supxlabel(x_label, fontsize=10)
        fig.supylabel(y_label, fontsize=10)
        fig.tight_layout(rect=(0, 0, 0.88, 1) if self.tint else None)
        if self.tint:
            sm = mpl.cm.ScalarMappable(norm=self.norm, cmap=self.cmap)
            cbar = fig.colorbar(
                sm,
                ax=axes.ravel().tolist(),
                fraction=0.04,
                # clear the last column's right-hand marginal strips
                pad=0.02 + (self.marginal_size / n if self.marginals else 0),
                label=self.metric_matrix.metric.label,
            )
            cbar.solids.set_alpha(self.tint_alpha)
        if self.hue_order:
            assert self.palette is not None
            handles = [
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="",
                    color=self.palette[level],
                    label=str(level),
                )
                for level in self.hue_order
            ]
            fig.legend(
                handles=handles,
                title=self.hue,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=min(len(handles), 5),
                frameon=False,
            )
        return fig, axes

    def _levels(self, ok: np.ndarray) -> list[tuple[Any, np.ndarray]]:
        """``(color, mask)`` per hue level in drawing order (one uncolored entry without
        ``hue``).
        """
        if self._hue is None or self.hue_order is None or self.palette is None:
            return [(None, ok)]
        # reversed: the first level is drawn last, on top
        return [
            (self.palette[level], ok & (self._hue == level))
            for level in reversed(self.hue_order)
        ]

    def _scatter(
        self, ax: Axes, xs: np.ndarray, ys: np.ndarray, ok: np.ndarray
    ) -> None:
        for color, mask in self._levels(ok):
            kws = (
                self.scatter_kws
                if color is None
                else {**self.scatter_kws, "color": color}
            )
            ax.scatter(xs[mask], ys[mask], **kws)

    def _edges(self, xs: np.ndarray) -> np.ndarray:
        """Histogram bin edges of one batch's scores, shared by its diagonal and marginals."""
        ok = np.isfinite(xs)
        return np.histogram_bin_edges(
            xs[ok],
            bins=self.hist_kws["bins"],
            range=self.hist_kws.get("range", self.lims),
        )

    def _hist(
        self,
        ax: Axes,
        xs: np.ndarray,
        edges: np.ndarray,
        ok: np.ndarray | None = None,
        orientation: str = "vertical",
    ) -> None:
        ok = np.isfinite(xs) if ok is None else ok
        hist_kws = {
            **self.hist_kws,
            "range": None,
            "bins": edges,
            "orientation": orientation,
        }
        if self._hue is None:
            ax.hist(xs[ok], **{"color": "gray", **hist_kws})
            return
        for color, mask in self._levels(ok):
            ax.hist(
                xs[mask],
                **{"histtype": "stepfilled", "alpha": 0.4, **hist_kws, "color": color},
            )

    def _kde(
        self, ax: Axes, xs: np.ndarray, ok: np.ndarray, grid: np.ndarray, vertical: bool
    ) -> None:
        total = ok.sum()
        for color, mask in self._levels(ok):
            values = xs[mask]
            if len(values) < 2 or np.ptp(values) == 0:
                continue
            density = gaussian_kde(values)(grid) * len(values) / total
            color = "gray" if color is None else color
            if vertical:
                ax.plot(grid, density, color=color, linewidth=1)
                ax.fill_between(grid, density, color=color, alpha=0.25, linewidth=0)
            else:
                ax.plot(density, grid, color=color, linewidth=1)
                ax.fill_betweenx(grid, density, color=color, alpha=0.25, linewidth=0)

    def _draw_marginals(
        self, ax: Axes, xs: np.ndarray, ys: np.ndarray, ok: np.ndarray
    ) -> None:
        """Distribution strips of a scatter panel's shared points above (x) and to the
        right (y) of it.
        """
        size = self.marginal_size
        top = ax.inset_axes((0, 1, 1, size), sharex=ax)
        right = ax.inset_axes((1, 0, size, 1), sharey=ax)
        for strip, values, vertical in ((top, xs, True), (right, ys, False)):
            if self.marginals == "hist":
                self._hist(
                    strip,
                    values,
                    self._edges(values),
                    ok,
                    "vertical" if vertical else "horizontal",
                )
            else:
                lim = ax.get_xlim() if vertical else ax.get_ylim()
                self._kde(strip, values, ok, np.linspace(*lim, 200), vertical)
            strip.patch.set_visible(False)
            strip.tick_params(
                left=False, bottom=False, labelleft=False, labelbottom=False
            )
            for name, spine in strip.spines.items():
                spine.set_visible(name == ("bottom" if vertical else "left"))
            if vertical:
                strip.set_ylim(bottom=0)
            else:
                strip.set_xlim(left=0)

    def _main_ax(self, handle: np.ndarray) -> Axes:
        return handle[0, 0]
