"""Base classes shared by every plot.

A plot is configured once in ``__init__`` (data + column names + drawing options), then
optionally extended with chained *layers* (reference lines, stat annotations, highlighted
points, ``ax.set`` calls). Each chained method returns a new plot, so a base plot can be
reused, e.g. inside a loop, without accumulating layers. Nothing is drawn until
`Plot.plot` or `Plot.save` is called.
"""

import copy
import dataclasses
import pathlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from os import PathLike
from typing import Any, Self

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from . import _data


@dataclasses.dataclass
class Config:
    """Package-wide defaults; modify ``fisseqborn.config`` to change them.

    Attributes
    ----------
    dpi : int
        Figure resolution, used when a plot has no ``dpi`` of its own.
    figsize : tuple of float
        ``(width, height)`` in inches, used when a plot has neither a ``figsize`` nor a
        `Plot.default_figsize`.
    """

    dpi: int = 150
    figsize: tuple[float, float] = (5.0, 5.0)


config = Config()

Layer = Callable[[Any, Axes], None]


class Plot(ABC):
    """An axes-level plot: draws onto a single `Axes`.

    Parameters
    ----------
    data : pl.DataFrame or Dataset
        The data to plot; a `Dataset` is collected.
    title : str, optional
        Axes title.
    figsize : tuple of float, optional
        ``(width, height)`` in inches of a figure created by `plot`; defaults to
        `default_figsize`, then ``config.figsize``.
    dpi : int, optional
        Resolution of a figure created by `plot`; defaults to ``config.dpi``.

    Raises
    ------
    TypeError
        If ``data`` is neither a polars DataFrame nor a `Dataset`.
    """

    #: Figure size used when the subclass has a better default than ``config.figsize``.
    default_figsize: tuple[float, float] | None = None

    def __init__(
        self,
        data: pl.DataFrame,
        *,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        dpi: int | None = None,
    ) -> None:
        self.data = _data.as_frame(data)
        self.title = title
        self.figsize = figsize
        self.dpi = dpi
        self._layers: list[Layer] = []
        self._figure: Figure | None = None

    def _with_layer(self, layer: Layer) -> Self:
        new = copy.copy(self)
        new._layers = [*self._layers, layer]
        new._figure = None
        return new

    def refline(
        self,
        *,
        x: float | None = None,
        y: float | None = None,
        diagonal: bool = False,
        **line_kw: Any,
    ) -> Self:
        """Add dashed black reference lines.

        Parameters
        ----------
        x : float, optional
            Draw a vertical line at this x.
        y : float, optional
            Draw a horizontal line at this y.
        diagonal : bool
            Draw the ``y = x`` diagonal.
        **line_kw
            Matplotlib line properties overriding the dashed black default.

        Returns
        -------
        Self
            A new plot with the lines added.
        """
        kw = {"linestyle": "--", "color": "black", "linewidth": 1, **line_kw}

        def layer(_plot: Plot, ax: Axes) -> None:
            if x is not None:
                ax.axvline(x, **kw)
            if y is not None:
                ax.axhline(y, **kw)
            if diagonal:
                ax.axline((0, 0), slope=1, **kw)

        return self._with_layer(layer)

    def set(self, **ax_kwargs: Any) -> Self:
        """Apply ``ax.set(**ax_kwargs)`` after drawing, e.g. ``.set(ylim=(0, 1), xlabel="...")``.

        Parameters
        ----------
        **ax_kwargs
            Properties passed to `Axes.set`.

        Returns
        -------
        Self
            A new plot with the call added.
        """
        return self._with_layer(lambda _plot, ax: ax.set(**ax_kwargs))

    def legend(self, *, outside: bool = False, **legend_kw: Any) -> Self:
        """Restyle the legend; has no effect on an axes without one.

        Parameters
        ----------
        outside : bool
            Place the legend to the right of the axes, outside the plot area.
        **legend_kw
            Arguments for `Axes.legend`; they override the ``outside`` placement.

        Returns
        -------
        Self
            A new plot with the restyling added.
        """
        if outside:
            legend_kw = {
                "loc": "center left",
                "bbox_to_anchor": (1.0, 0.5),
                **legend_kw,
            }

        def layer(_plot: Plot, ax: Axes) -> None:
            if ax.get_legend() is not None:
                ax.legend(**legend_kw)

        return self._with_layer(layer)

    @abstractmethod
    def _draw(self, ax: Axes) -> None:
        """Draw the plot's main content onto ``ax``."""

    def plot(self, ax: Axes | None = None) -> tuple[Figure, Axes]:
        """Draw the plot and all its layers.

        Parameters
        ----------
        ax : Axes, optional
            Axes to draw onto; a new figure is created (and tight-laid-out) when omitted.

        Returns
        -------
        tuple of Figure and Axes
            The figure and the axes drawn on.
        """
        created = ax is None
        if ax is None:
            fig, ax = plt.subplots(
                figsize=self.figsize or self.default_figsize or config.figsize,
                dpi=self.dpi or config.dpi,
            )
        else:
            fig = ax.get_figure()
        self._draw(ax)
        for layer in self._layers:
            layer(self, ax)
        if self.title is not None:
            ax.set_title(self.title)
        if created:
            fig.tight_layout()
        self._figure = fig
        return fig, ax

    def save(self, path: str | PathLike, **savefig_kw: Any) -> Self:
        """Save the figure (drawing it first if needed), creating parent directories.

        Parameters
        ----------
        path : str or PathLike
            Output file; the format follows its extension.
        **savefig_kw
            Arguments for `Figure.savefig`; ``bbox_inches="tight"`` unless overridden.

        Returns
        -------
        Self
            This plot, so calls can be chained.
        """
        if self._figure is None:
            self.plot()
        assert self._figure is not None
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._figure.savefig(path, **{"bbox_inches": "tight", **savefig_kw})
        return self

    def show(self) -> None:
        """Draw (if needed) and display the figure."""
        if self._figure is None:
            self.plot()
        plt.show()


class FigurePlot(Plot):
    """A figure-level plot (e.g. a seaborn ``ClusterGrid``) that owns its whole figure.

    Layers are applied to the axes returned by `_main_ax`. `plot` cannot draw onto an
    existing `Axes` and returns the figure with the plot's handle object (not an `Axes`).
    """

    @abstractmethod
    def _draw_figure(self) -> tuple[Figure, Any]:
        """Create and draw the figure; return it and the plot's grid/handle object."""

    @abstractmethod
    def _main_ax(self, handle: Any) -> Axes:
        """The axes that layers are applied to."""

    def _draw(
        self, ax: Axes
    ) -> None:  # pragma: no cover - figure-level plots don't use it
        raise NotImplementedError

    def plot(self, ax: Axes | None = None) -> tuple[Figure, Any]:  # type: ignore[override]
        if ax is not None:
            raise TypeError(
                f"{type(self).__name__} is figure-level and cannot draw onto an existing Axes"
            )
        fig, handle = self._draw_figure()
        main_ax = self._main_ax(handle)
        for layer in self._layers:
            layer(self, main_ax)
        if self.title is not None:
            fig.suptitle(self.title, y=1.02)
        self._figure = fig
        return fig, handle
