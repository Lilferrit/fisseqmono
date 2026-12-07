"""Cumulative explained variance and scree plots of a PCA fit."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import polars as pl
from matplotlib.axes import Axes

from . import _data
from ._base import Plot


def _ratios(data: Any) -> pl.DataFrame:
    if hasattr(data, "pca_explained_variance"):
        if data.pca_explained_variance is None:
            raise ValueError("No PCA fitted; chain .pca_reduce() first")
        data = data.pca_explained_variance
    data = _data.as_frame(data)
    _data.require_columns(data, "explained_variance_ratio")
    return data


class ExplainedVariancePlot(Plot):
    """Cumulative explained variance (and / or a scree plot) of every principal component,
    with the components kept at chosen thresholds marked. Several datasets give one curve
    each.

    >>> reduced = profiles.pca_reduce(variance=0.9)
    >>> fb.ExplainedVariancePlot(reduced, thresholds=[0.7, 0.8, 0.9]).save("vis/pca.png")
    >>> fb.ExplainedVariancePlot(
    ...     {"Corrected": corrected, "Uncorrected": raw}, x="fraction", thresholds=[0.9]
    ... )

    Parameters
    ----------
    data : pl.DataFrame | Profiles | Mapping[str, pl.DataFrame | Profiles]
        One row per component, in order, with an ``explained_variance_ratio`` column, such
        as `Profiles.pca_explained_variance`. A `Profiles` after `Profiles.pca_reduce` is
        also accepted: its ``pca_explained_variance`` is used. A mapping of names to
        either draws one curve per dataset, labelled with its name.
    kind : {"cumulative", "scree", "both"}
        ``"both"`` draws the scree on a second y axis behind the cumulative curve. With
        several datasets the scree is drawn as lines rather than bars.
    x : {"components", "fraction"}
        Put the number of components on the x axis, or the fraction of all components
        (each dataset's own; handy to compare datasets with different feature counts).
    thresholds : Sequence[float]
        Cumulative-variance ratios to mark: a dashed horizontal line at the ratio and a
        vertical line at the fewest components reaching it (as `Profiles.pca_reduce`
        chooses), labelled e.g. ``"0.9: 37 PCs"`` (one per dataset with several).
    order : Sequence[str] | None
        Order of the datasets (default: the mapping's order).
    palette : mapping | str | list | None
        Colors of the threshold lines, keyed by threshold; with several datasets, colors
        of the datasets, keyed by name.
    title, figsize, dpi
        See `Plot`.

    Raises
    ------
    ValueError
        If no dataset is given, ``order`` names an unknown dataset, ``kind`` or ``x`` is
        not an allowed value, no PCA was fitted on a `Profiles`, or
        ``explained_variance_ratio`` is missing.
    """

    def __init__(
        self,
        data: Any,
        *,
        kind: Literal["cumulative", "scree", "both"] = "cumulative",
        x: Literal["components", "fraction"] = "components",
        thresholds: Sequence[float] = (),
        order: Sequence[str] | None = None,
        palette: Any = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        dpi: int | None = None,
    ) -> None:
        if isinstance(data, Mapping):
            if not data:
                raise ValueError("Pass at least one dataset")
            frames = {name: _ratios(d) for name, d in data.items()}
            names = list(frames) if order is None else list(order)
            missing = set(names) - set(frames)
            if missing:
                raise ValueError(f"order names unknown datasets: {sorted(missing)}")
            self.multi = True
        else:
            frames = {None: _ratios(data)}
            names = [None]
            self.multi = False
        super().__init__(frames[names[0]], title=title, figsize=figsize, dpi=dpi)
        if kind not in ("cumulative", "scree", "both"):
            raise ValueError(
                f"kind must be 'cumulative', 'scree' or 'both', got {kind!r}"
            )
        if x not in ("components", "fraction"):
            raise ValueError(f"x must be 'components' or 'fraction', got {x!r}")
        self.kind, self.x = kind, x
        self.ratios: dict[Any, np.ndarray] = {
            n: frames[n]
            .get_column("explained_variance_ratio")
            .cast(pl.Float64)
            .to_numpy()
            for n in names
        }
        self.thresholds = list(thresholds)
        self.palette = _data.resolve_palette(
            names if self.multi else self.thresholds, palette
        )

    def _ratios_of(self, name: str | None) -> np.ndarray:
        if name is None:
            if self.multi:
                raise ValueError("Several datasets: pass the dataset's name")
            return next(iter(self.ratios.values()))
        if name not in self.ratios:
            raise ValueError(f"No dataset named {name!r}")
        return self.ratios[name]

    def n_components(self, threshold: float, name: str | None = None) -> int:
        """The fewest components whose cumulative explained variance reaches ``threshold``.

        Parameters
        ----------
        threshold : float
            Cumulative explained-variance ratio, 0 to 1.
        name : str, optional
            Dataset to use; required when several were given.

        Returns
        -------
        int
            At most the dataset's number of components.

        Raises
        ------
        ValueError
            If ``name`` is missing for several datasets or unknown.
        """
        ratios = self._ratios_of(name)
        k = int(np.searchsorted(np.cumsum(ratios), threshold - 1e-12)) + 1
        return min(k, len(ratios))

    def _positions(self, ratios: np.ndarray) -> np.ndarray:
        n = np.arange(1, len(ratios) + 1)
        return n / len(n) if self.x == "fraction" else n

    def _xpos(self, k: int, ratios: np.ndarray) -> float:
        return k / len(ratios) if self.x == "fraction" else k

    def _draw(self, ax: Axes) -> None:
        xlabel = (
            "Fraction of components" if self.x == "fraction" else "Number of components"
        )
        longest = max(len(r) for r in self.ratios.values())
        xmax = 1.0 if self.x == "fraction" else longest + 0.5
        if self.multi:
            self._draw_multi(ax)
        else:
            self._draw_single(ax)
        ax.set(xlim=(0, xmax), xlabel=xlabel)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right" if self.kind != "scree" else "upper right")

    def _scree_ax(self, ax: Axes) -> Axes:
        scree_ax = ax.twinx()
        scree_ax.set_ylabel("Explained variance ratio")
        ax.set_zorder(scree_ax.get_zorder() + 1)
        ax.patch.set_visible(False)
        return scree_ax

    def _draw_single(self, ax: Axes) -> None:
        ratios = self._ratios_of(None)
        pos = self._positions(ratios)
        width = (pos[1] - pos[0]) * 0.8 if len(pos) > 1 else 0.8
        if self.kind == "scree":
            ax.bar(pos, ratios, width=width, color="grey")
            ax.set(ylabel="Explained variance ratio")
            return
        if self.kind == "both":
            self._scree_ax(ax).bar(
                pos, ratios, width=width, color="lightgrey", zorder=0
            )
        ax.plot(pos, np.cumsum(ratios), color="black", linewidth=1.5)
        for t in self.thresholds:
            k = self.n_components(t)
            color = self.palette[t]
            ax.axhline(t, linestyle="--", color=color, linewidth=1)
            ax.axvline(
                self._xpos(k, ratios),
                linestyle="--",
                color=color,
                linewidth=1,
                label=f"{t:g}: {k} PCs",
            )
        ax.set(ylim=(0, 1.01), ylabel="Cumulative explained variance")

    def _draw_multi(self, ax: Axes) -> None:
        if self.kind == "scree":
            for name, ratios in self.ratios.items():
                ax.plot(
                    self._positions(ratios),
                    ratios,
                    color=self.palette[name],
                    marker=".",
                    linewidth=1,
                    label=str(name),
                )
            ax.set(ylabel="Explained variance ratio")
            return
        scree_ax = self._scree_ax(ax) if self.kind == "both" else None
        for name, ratios in self.ratios.items():
            pos, color = self._positions(ratios), self.palette[name]
            if scree_ax is not None:
                scree_ax.plot(pos, ratios, color=color, linewidth=0.8, alpha=0.4)
            ax.plot(pos, np.cumsum(ratios), color=color, linewidth=1.5, label=str(name))
        for t in self.thresholds:
            ax.axhline(t, linestyle="--", color="grey", linewidth=1)
            for name, ratios in self.ratios.items():
                k = self.n_components(t, name)
                ax.axvline(
                    self._xpos(k, ratios),
                    linestyle="--",
                    color=self.palette[name],
                    linewidth=1,
                    label=f"{name} {t:g}: {k} PCs",
                )
        ax.set(ylim=(0, 1.01), ylabel="Cumulative explained variance")
