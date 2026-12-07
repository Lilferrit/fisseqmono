"""Chainable wrappers around polars frames of fisseq pipeline outputs.

A dataset wraps a `polars.LazyFrame`. Like a plot's layers, every chained method returns
a **new** dataset and leaves the original alone, so a base dataset can be branched
freely. Chaining only builds a query; it runs when the data is needed (`Dataset.df`,
`Dataset.save`, or passing the dataset to a plot, which accepts it in place of a
DataFrame).
"""

import copy
import logging
import pathlib
from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self

import polars as pl

from . import _cache, _data, _remote, _variants, fisseq, genes

if TYPE_CHECKING:
    from .calibration import Calibration
    from .summary import ClusterSummary

_META = "meta_"

# ClinVar calls made only of "Pathogenic" and "Likely pathogenic", e.g.
# "Pathogenic/Likely pathogenic" (not "Conflicting classifications of pathogenicity").
_PATHOGENIC_CALL = r"(?i)^(likely )?pathogenic(/(likely )?pathogenic)*$"
_CALL = "__clinvar_call"
_RANK = "__clinvar_rank"
_KEY = "__variant_key"
_GNOMAD = "meta_gnomad_"

logger = logging.getLogger(__name__)


def _gene_name(gene: "genes.Gene | str | None") -> str | None:
    return gene.name if isinstance(gene, genes.Gene) else gene


def _need_gene(gene: "genes.Gene | str | None", what: str) -> "genes.Gene":
    if gene is None:
        raise ValueError(f"pass a gene (or {what}=...)")
    return genes.resolve(gene)


class Dataset:
    """A lazily evaluated polars frame with chainable transforms and variant annotations.

    Attributes
    ----------
    variant_col : str
        Column of variant labels the annotation methods read.
    calibration : Calibration | None
        The `Calibration` set by `excalibr` or `apply_calibration`; carried along by
        chained calls.
    annotations : Mapping[str, Mapping[str, Any]]
        Settings of the `gnomad`, `clinvar` and `alphamissense` calls so far, by method name.

    Raises
    ------
    TypeError
        If ``data`` is not a DataFrame, LazyFrame or `Dataset`.

    Examples
    --------
    >>> ds = (fb.Dataset.read("profiles.parquet")
    ...         .variant_type()
    ...         .domain()
    ...         .filter(pl.col("meta_variant_type") != "WT"))
    >>> fb.BoxPlot(ds, x="meta_domain", y="meta_impact_score").save("vis/domain.png")

    Parameters
    ----------
    data : pl.DataFrame | pl.LazyFrame | Dataset
        The rows. Columns prefixed ``meta_`` are metadata; every other column is a feature.
    variant_col : str, default "meta_aa_changes"
        Column holding variant labels such as ``"A12V"``, used by the annotation methods.
    """

    calibration: "Calibration | None" = None
    annotations: Mapping[str, Mapping[str, Any]] = MappingProxyType({})

    def __init__(
        self,
        data: "pl.DataFrame | pl.LazyFrame | Dataset",
        *,
        variant_col: str = "meta_aa_changes",
    ) -> None:
        if isinstance(data, Dataset):
            data = data.lazy()
        if isinstance(data, pl.DataFrame):
            data = data.lazy()
        if not isinstance(data, pl.LazyFrame):
            raise TypeError(
                f"data must be a polars DataFrame or LazyFrame, got {type(data).__name__}"
            )
        self._lf = data
        self._df: pl.DataFrame | None = None
        self.variant_col = variant_col

    @classmethod
    def read(
        cls,
        path: str | PathLike,
        *,
        cache: _cache.Cache = False,
        refresh: bool = False,
        **kw: Any,
    ) -> Self:
        """Lazily read a parquet file (or glob).

        ``path`` can also be a single remote file, ``"user@host:/path/file.parquet"``. It is
        copied with scp into ``cache`` (``<cache>/remote/<host>/<path>``; ``True`` for the
        user cache directory; default: a temporary directory kept for the session) unless
        it is already there and ``refresh`` is false.

        Parameters
        ----------
        path : str | PathLike
            Local parquet file or glob, or one remote file as ``"[user@]host:path"``.
        cache : bool | str | PathLike
            Where remote files are kept; only valid for a remote ``path``.
        refresh : bool
            Copy a remote file again even if it is already in ``cache``.
        **kw
            Constructor arguments, e.g. ``variant_col``.

        Returns
        -------
        Dataset
            Nothing is read until the data is needed.

        Raises
        ------
        ValueError
            If ``cache`` is given for a local ``path``, or a remote ``path`` is a glob.
        """
        spec = _remote.parse(path)
        if spec is None:
            if cache is not False:
                raise ValueError(
                    f"cache is only used for remote files, but {path} is local"
                )
            return cls(pl.scan_parquet(path), **kw)
        host, remote_path = spec
        if any(ch in remote_path for ch in "*?["):
            raise ValueError("Remote paths can't be globs; pass a single file")
        remote_file = pathlib.PurePosixPath(remote_path)
        root = str(remote_file.parent)
        local = _remote.local_dir(host, root, cache)
        [file] = _remote.Remote(host, root, local, refresh=refresh).fetch(
            [remote_file.name]
        )
        return cls(pl.scan_parquet(file), **kw)

    def _replace(self, data: pl.LazyFrame | pl.DataFrame) -> Self:
        new = copy.copy(self)
        new._lf = data.lazy()
        new._df = data if isinstance(data, pl.DataFrame) else None
        return new

    def _require(self, *columns: str | None) -> None:
        _data.require_columns(pl.DataFrame(schema=self.schema), *columns)

    def pipe(
        self,
        function: Callable[..., pl.LazyFrame | pl.DataFrame],
        *args: Any,
        **kw: Any,
    ) -> Self:
        """Apply ``function(lazyframe, *args, **kw)`` and wrap the frame it returns.

        Parameters
        ----------
        function : Callable
            Takes the underlying `polars.LazyFrame` first and returns a LazyFrame or DataFrame.
        *args, **kw
            Further arguments for ``function``.

        Returns
        -------
        Dataset
            A new dataset; this one is unchanged.
        """
        return self._replace(function(self._lf, *args, **kw))

    def filter(self, *predicates: Any, **constraints: Any) -> Self:
        """Keep the rows matching ``predicates`` (see `polars.LazyFrame.filter`).

        Parameters
        ----------
        *predicates
            Boolean expressions or masks; rows must satisfy all of them.
        **constraints
            ``column=value`` equality constraints.

        Returns
        -------
        Dataset
            A new dataset.
        """
        return self._replace(self._lf.filter(*predicates, **constraints))

    def with_columns(self, *exprs: Any, **named_exprs: Any) -> Self:
        """Add or replace columns (see `polars.LazyFrame.with_columns`).

        Parameters
        ----------
        *exprs
            Expressions (or lists of them) giving the new columns.
        **named_exprs
            Expressions named by the column they produce.

        Returns
        -------
        Dataset
            A new dataset.
        """
        return self._replace(self._lf.with_columns(*exprs, **named_exprs))

    def select(self, *exprs: Any, **named_exprs: Any) -> Self:
        """Keep only the given columns or expressions (see `polars.LazyFrame.select`).

        Parameters
        ----------
        *exprs
            Column names or expressions to keep.
        **named_exprs
            Expressions named by the column they produce.

        Returns
        -------
        Dataset
            A new dataset.
        """
        return self._replace(self._lf.select(*exprs, **named_exprs))

    def drop(self, *columns: Any, strict: bool = True) -> Self:
        """Remove columns (see `polars.LazyFrame.drop`).

        Parameters
        ----------
        *columns
            Column names or selectors to remove.
        strict : bool
            Raise if a named column is missing; otherwise ignore it.

        Returns
        -------
        Dataset
            A new dataset.
        """
        return self._replace(self._lf.drop(*columns, strict=strict))

    def rename(self, mapping: Mapping[str, str]) -> Self:
        """Rename columns (see `polars.LazyFrame.rename`).

        Parameters
        ----------
        mapping : Mapping[str, str]
            Old column name to new name.

        Returns
        -------
        Dataset
            A new dataset.
        """
        return self._replace(self._lf.rename(dict(mapping)))

    def sort(self, by: Any, *more_by: Any, **kw: Any) -> Self:
        """Sort rows (see `polars.LazyFrame.sort`).

        Parameters
        ----------
        by : Any
            Column name or expression to sort by.
        *more_by
            Further sort keys.
        **kw
            Other `polars.LazyFrame.sort` arguments, e.g. ``descending``.

        Returns
        -------
        Dataset
            A new dataset.
        """
        return self._replace(self._lf.sort(by, *more_by, **kw))

    def join(self, other: "Dataset | pl.DataFrame | pl.LazyFrame", **kw: Any) -> Self:
        """Join another dataset or frame (see `polars.LazyFrame.join`).

        Parameters
        ----------
        other : Dataset | pl.DataFrame | pl.LazyFrame
            The right-hand side.
        **kw
            `polars.LazyFrame.join` arguments, e.g. ``how``. ``on`` defaults to
            ``variant_col`` when none of ``on`` / ``left_on`` / ``right_on`` is given.

        Returns
        -------
        Dataset
            A new dataset.
        """
        if not any(k in kw for k in ("on", "left_on", "right_on")):
            kw["on"] = self.variant_col
        return self._replace(self._lf.join(other.lazy(), **kw))

    def concat(
        self,
        *others: "Dataset | pl.DataFrame | pl.LazyFrame",
        how: str = "diagonal_relaxed",
    ) -> Self:
        """Stack the rows of ``others`` below this dataset (see `polars.concat`).

        The result is the same class as this dataset, with its settings (``variant_col``,
        ``batch_col``, ...). With the default ``how``, a column missing from an input is
        null in its rows and dtypes are widened to a common one. ``calibration`` is kept
        only when every dataset carries the same one, and ``annotations`` only the entries
        every dataset recorded with the same settings (plain frames don't count).

        Parameters
        ----------
        *others : Dataset | pl.DataFrame | pl.LazyFrame
            Inputs to append, in order.
        how : str
            `polars.concat` strategy.

        Returns
        -------
        Dataset
            A new dataset; a copy of this one when ``others`` is empty.

        Raises
        ------
        ValueError
            If a `Dataset` in ``others`` has a different ``variant_col``.
        TypeError
            If an input is not a dataset or a polars frame.
        """
        datasets = [self]
        for other in others:
            if isinstance(other, Dataset):
                if other.variant_col != self.variant_col:
                    raise ValueError(
                        f"variant_col differs: {self.variant_col!r} and "
                        f"{other.variant_col!r}; rename one first"
                    )
                datasets.append(other)
            elif not isinstance(other, (pl.DataFrame, pl.LazyFrame)):
                raise TypeError(
                    "concat takes datasets or polars DataFrames/LazyFrames, got "
                    f"{type(other).__name__}"
                )
        if not others:
            return self._replace(self.lazy())
        new = self._replace(
            pl.concat([self.lazy(), *(o.lazy() for o in others)], how=how)
        )
        if any(d.calibration is not self.calibration for d in datasets):
            new.calibration = None
        new.annotations = {
            name: settings
            for name, settings in self.annotations.items()
            if all(d.annotations.get(name) == settings for d in datasets)
        }
        return new

    def variant_type(
        self,
        *,
        output_col: str = "meta_variant_type",
        control_col: str | None = "meta_is_control",
    ) -> Self:
        """Classify each variant label and flag the controls.

        ``output_col`` gets one of "Synonymous", "Single Missense", "Frameshift",
        "Nonsense", "3nt Deletion", "WT" or "Other". ``control_col`` (skipped when
        ``None``) is ``True`` for synonymous variants without a ``:<tag>`` suffix, the
        pipeline's definition of a control.

        Parameters
        ----------
        output_col : str
            Name of the variant-type column.
        control_col : str | None
            Name of the boolean control column; ``None`` to skip it.

        Returns
        -------
        Dataset
            A new dataset with the added columns.
        """
        self._require(self.variant_col)
        variant_type = _variants.variant_type_expr(self.variant_col)
        exprs = [variant_type.alias(output_col)]
        if control_col is not None:
            exprs.append(
                _variants.control_expr(variant_type, self.variant_col).alias(
                    control_col
                )
            )
        return self.with_columns(exprs)

    def position(
        self, *, strict: bool = False, output_col: str = "meta_position"
    ) -> Self:
        """Add the amino-acid position of each variant.

        By default the leading position of the first codon is used, so frameshifts,
        deletions and nonsense variants get one too. ``strict=True`` only accepts single
        substitutions such as ``"A12V"``; every other label gets null.

        Parameters
        ----------
        strict : bool
            Accept only single substitutions.
        output_col : str
            Name of the (integer) position column.

        Returns
        -------
        Dataset
            A new dataset with the added column.
        """
        self._require(self.variant_col)
        return self.with_columns(
            _variants.position_expr(self.variant_col, strict=strict).alias(output_col)
        )

    def domain(
        self,
        gene: "genes.Gene | str | None" = None,
        *,
        regions: Mapping[str, tuple[int, int]] | None = None,
        output_col: str = "meta_domain",
    ) -> Self:
        """Name the protein region each single substitution falls in.

        ``regions`` maps a name to an inclusive ``(first, last)`` position range; by
        default it is the ``domains`` of ``gene`` (a `genes.Gene` or the name of a
        built-in one). One of the two is required. When ranges overlap, the first one
        listed wins. Labels other than single substitutions, and positions outside every
        range, get null.

        Parameters
        ----------
        gene : Gene | str | None
            Gene (or built-in gene name) whose ``domains`` are used when ``regions`` is
            not given.
        regions : Mapping[str, tuple[int, int]] | None
            Region name to inclusive ``(first, last)`` amino-acid positions.
        output_col : str
            Name of the region column.

        Returns
        -------
        Dataset
            A new dataset with the added column.

        Raises
        ------
        ValueError
            If neither ``gene`` nor ``regions`` is given, or the gene has no domains.
        """
        self._require(self.variant_col)
        position = _variants.position_expr(self.variant_col, strict=True)
        if regions is None:
            regions = _need_gene(gene, "regions").require("domains")
        return self.with_columns(
            _variants.region_expr(position, regions).alias(output_col)
        )

    def tile(
        self,
        gene: "genes.Gene | str | None" = None,
        *,
        tiles: Sequence[tuple[str, int, int]] | None = None,
        allow_multiple: bool = False,
        output_col: str = "meta_tile",
    ) -> Self:
        """Name the tile each variant's position falls in.

        ``tiles`` is a list of ``(name, first, last)`` inclusive ranges; by default it is
        the ``tiles`` of ``gene`` (a `genes.Gene` or the name of a built-in one). One of
        the two is required. A position in the overlap between two tiles gets the first
        one, or both joined by ``","`` with ``allow_multiple=True``. Split the result by
        tile with ``ds.df.partition_by("meta_tile", as_dict=True)``.

        Parameters
        ----------
        gene : Gene | str | None
            Gene (or built-in gene name) whose ``tiles`` are used when ``tiles`` is not
            given.
        tiles : Sequence[tuple[str, int, int]] | None
            ``(name, first, last)`` inclusive amino-acid position ranges.
        allow_multiple : bool
            Join the names of every covering tile with ``","`` instead of taking the first.
        output_col : str
            Name of the tile column.

        Returns
        -------
        Dataset
            A new dataset with the added column; positions outside every tile are null.

        Raises
        ------
        ValueError
            If neither ``gene`` nor ``tiles`` is given, or the gene has no tiles.
        """
        self._require(self.variant_col)
        position = _variants.position_expr(self.variant_col)
        if tiles is None:
            tiles = _need_gene(gene, "tiles").require("tiles")
        return self.with_columns(
            _variants.tile_expr(position, tiles, allow_multiple=allow_multiple).alias(
                output_col
            )
        )

    def _join_on_key(self, table: pl.LazyFrame, columns: Sequence[str]) -> pl.LazyFrame:
        """Left-join ``table`` (a ``key`` column plus ``columns``) on the key of
        `variant_col`, replacing any ``columns`` already there.
        """
        from .calibration import _inputs

        return (
            self._lf.drop(columns, strict=False)
            .with_columns(_inputs.dataset_key_expr(self.variant_col).alias(_KEY))
            .join(
                table.select("key", *columns),
                left_on=_KEY,
                right_on="key",
                how="left",
                maintain_order="left",
            )
            .drop(_KEY)
        )

    def _annotated(
        self, data: pl.LazyFrame, name: str, settings: dict[str, Any]
    ) -> Self:
        new = self._replace(data)
        new.annotations = {**self.annotations, name: settings}
        return new

    def gnomad(
        self,
        source: "str | PathLike | pl.DataFrame | None" = None,
        *,
        gene: "genes.Gene | str | None" = None,
        dataset: str = "gnomad_r4",
        splice_max: float | None = None,
        cache: _cache.Cache = False,
        refresh: bool = False,
    ) -> Self:
        """Add gnomAD population data for each single substitution, the gnomAD columns
        `excalibr` needs.

        Without a ``source``, the gene's variants are downloaded from the gnomAD API (one
        request).

        gnomAD's nucleotide variants are matched by their protein change on the canonical
        transcript (``p.Arg123Trp`` → ``R123W``) and collapsed per amino-acid change. A
        nucleotide variant counts when it passes gnomAD's joint filters and, with
        ``splice_max``, has ``spliceai_ds_max`` at most ``splice_max`` (0.2 in Zeiberg et
        al. v2, for assays blind to splicing) or missing. Columns, null for labels gnomAD
        has no record of and for multi-codon or ``:<tag>`` labels:

        - ``meta_gnomad_in``: at least one nucleotide variant counts (the gnomAD
          control group of `excalibr`).
        - ``meta_gnomad_allele_count`` / ``_allele_number`` / ``_allele_frequency``:
          summed allele count over the counted variants / their largest allele number.
        - ``meta_gnomad_spliceai_ds_max``: the largest SpliceAI delta score.
        - ``meta_gnomad_clinvar_class``: ``"pathogenic"`` / ``"benign"`` from the browser
          export's ClinVar column (CSV only), used by `excalibr` without `clinvar`.

        Parameters
        ----------
        source : str | PathLike | pl.DataFrame | None
            The gnomAD browser's "Export variants to CSV" for the gene, as a path or a
            frame; ``None`` downloads the variants instead.
        gene : Gene | str | None
            `genes.Gene` or HGNC symbol; required for a download.
        dataset : str
            gnomAD dataset id to download from.
        splice_max : float | None
            Largest ``spliceai_ds_max`` a counted nucleotide variant may have; ``None``
            applies no SpliceAI filter.
        cache : bool | str | PathLike
            Where downloads are kept (``True``: the user cache directory; ``False``: every
            call downloads again).
        refresh : bool
            Download again even if cached.

        Returns
        -------
        Dataset
            A new dataset with the gnomAD columns; ``annotations["gnomad"]`` records the
            source and ``splice_max``.
        """
        from .calibration import _inputs

        self._require(self.variant_col)
        rows, origin = _inputs.gnomad_rows(
            source,
            gene=_gene_name(gene),
            dataset=dataset,
            splice_max=splice_max,
            cache=cache,
            refresh=refresh,
        )
        table = _inputs.gnomad_table(rows, splice_max=splice_max).rename(
            lambda c: c if c == "key" else f"{_GNOMAD}{c}"
        )
        table = table.rename({f"{_GNOMAD}in_gnomad": f"{_GNOMAD}in"})
        columns = [c for c in table.columns if c != "key"]
        settings = {"source": origin, "splice_max": splice_max}
        return self._annotated(
            self._join_on_key(table.lazy(), columns), "gnomad", settings
        )

    def clinvar(
        self,
        source: "str | PathLike | pl.DataFrame | pl.LazyFrame | None" = None,
        *,
        gene: "genes.Gene | str | None" = None,
        protein_col: str = "mapped_hgvs_p",
        release: str | None = None,
        min_stars: int | None = 1,
        conditions: bool = True,
        cache: _cache.Cache = False,
        refresh: bool = False,
        variant_type_col: str = "meta_variant_type",
        output_col: str = "meta_clinvar_annotation",
    ) -> Self:
        """Join ClinVar calls and conditions, and build a combined annotation column.

        Without a ``source``, the gene's ClinVar variants are downloaded from the gnomAD
        API (the ClinVar release gnomAD currently mirrors).

        Records with fewer than ``min_stars`` review stars (``clinvar_stars``, else mapped
        from ``review_status``) are ignored entirely; ``None`` keeps every record. The
        rest are matched to single substitutions by protein change, one record per
        variant: the most severe one (pathogenic or likely
        pathogenic, then uncertain significance, then any other call), the first in the
        table among equals. Its fields are joined in as ``meta_clinvar_*``
        (``clinical_significance``, ``review_status``, ``stars``, ``variation_id``,
        ``release``, ...). With ``conditions``, ``meta_clinvar_conditions`` lists the
        diseases of its germline classification, fetched from NCBI E-utilities by
        variation ID (NCBI's current ClinVar, cached under ``cache`` too).

        ``meta_clinvar_class`` is the ExCALIBR control class `excalibr` reads:
        ``"pathogenic"`` or ``"benign"`` over every kept record of the variant, null for
        anything else, including variants with both pathogenic and benign calls.

        ``output_col`` is `fisseq.PATHOGENIC` for pathogenic and likely pathogenic calls,
        `fisseq.UNCERTAIN` for uncertain significance, and the variant type otherwise
        (including conflicting, benign and missing calls). Run `variant_type` first.

        When the variant-annotation table has AlphaMissense columns, they are joined to
        every single substitution as ``meta_alphamissense_pathogenicity`` and
        ``meta_alphamissense_class``, whatever its ClinVar records and ``min_stars``. A
        variant whose nucleotide variants have different scores keeps the highest score
        and its class.

        Parameters
        ----------
        source : str | PathLike | pl.DataFrame | pl.LazyFrame | None
            Output of bbi-lab/variant-annotation (https://github.com/bbi-lab/variant-annotation)
            after its ClinVar step: a TSV (or CSV / parquet) path or a frame with
            ``clinvar.<YYYYMM>.<field>`` columns. ``None`` downloads instead.
        gene : Gene | str | None
            `genes.Gene` or HGNC symbol; required for a download.
        protein_col : str
            Column of ``source`` with the HGVS protein change (``NP_000268.1:p.Arg406Gln``).
        release : str | None
            ``"YYYYMM"`` ClinVar release in ``source``; the latest by default.
        min_stars : int | None
            Minimum review stars of a record to use; ``None`` keeps every record.
        conditions : bool
            Add ``meta_clinvar_conditions`` from NCBI E-utilities.
        cache : bool | str | PathLike
            Where downloads (the gnomAD ClinVar variants and the conditions) are kept
            (``True``: the user cache directory).
        refresh : bool
            Download again even if cached.
        variant_type_col : str
            Variant-type column (see `variant_type`) used for variants without a
            pathogenic or uncertain call.
        output_col : str
            Name of the combined annotation column.

        Returns
        -------
        Dataset
            A new dataset with the ClinVar columns; ``annotations["clinvar"]`` records the
            source, release and ``min_stars``.

        Raises
        ------
        ValueError
            If ``variant_col`` or ``variant_type_col`` is missing, or a download has no
            ``gene``.
        """
        from . import _clinvar_api
        from .calibration import _inputs

        self._require(self.variant_col, variant_type_col)
        notes: list[str] = []
        table = None if source is None else _inputs._read_table(source)
        alphamissense = None
        if table is not None:
            alphamissense = _inputs.variant_annotation_alphamissense(
                table, protein_col=protein_col, notes=notes
            )
        records, origin = _inputs.clinvar_records(
            table,
            gene=_gene_name(gene),
            protein_col=protein_col,
            release=release,
            cache=cache,
            refresh=refresh,
        )
        if source is not None:
            origin = _inputs.source_name(source)
        records = records.filter(pl.col("key").is_not_null())
        release_name = next(iter(records["clinvar_release"].drop_nulls()), None)
        records = _inputs.filter_min_stars(records, min_stars, notes)
        classes = _inputs.clinvar_classes(records, min_stars=None, notes=notes)
        for note in notes:
            logger.warning(note)
        significance = pl.col("clinvar_clinical_significance")
        call = (
            pl.when(significance.str.contains(_PATHOGENIC_CALL))
            .then(pl.lit(fisseq.PATHOGENIC))
            .when(significance.str.starts_with(fisseq.UNCERTAIN))
            .then(pl.lit(fisseq.UNCERTAIN))
        )
        rank = (
            pl.when(call == fisseq.PATHOGENIC)
            .then(0)
            .when(call == fisseq.UNCERTAIN)
            .then(1)
            .otherwise(2)
        )
        chosen = (
            records.with_columns(call.alias(_CALL), rank.alias(_RANK))
            .sort(_RANK, maintain_order=True)
            .unique(subset=["key"], keep="first", maintain_order=True)
            .drop(_RANK)
        )
        if conditions:
            found = _clinvar_api.fetch_conditions(
                chosen["clinvar_variation_id"], cache=cache, refresh=refresh
            )
            chosen = chosen.join(
                found, on="clinvar_variation_id", how="left", maintain_order="left"
            )
        table = chosen.join(
            classes, on="key", how="left", maintain_order="left"
        ).rename(lambda c: c if c in ("key", _CALL) else f"{_META}{c}")
        columns = [c for c in table.columns if c != "key"]
        settings = {
            "source": origin,
            "release": release_name,
            "min_stars": min_stars,
        }
        data = (
            self._join_on_key(table.lazy(), columns)
            .with_columns(
                pl.coalesce(_CALL, pl.col(variant_type_col)).alias(output_col)
            )
            .drop(_CALL)
        )
        if alphamissense is not None:
            scores = alphamissense.rename(lambda c: c if c == "key" else f"{_META}{c}")
            data = self._replace(data)._join_on_key(
                scores.lazy(), [c for c in scores.columns if c != "key"]
            )
        return self._annotated(data, "clinvar", settings)

    def alphamissense(
        self, source: "str | PathLike | pl.DataFrame | pl.LazyFrame"
    ) -> Self:
        """Add AlphaMissense (and REVEL) scores for each single substitution.

        ``source`` is the TSV the AlphaMissense web search exports for a protein
        (``AlphaMissense-Search-<UniProt>.tsv``), as a path or a frame of its columns.
        Variants are matched by ``protein variant`` (``p.Glu2Ala`` → ``E2A``); a variant
        listed more than once keeps its highest score. Columns, null for labels the export
        has no row for and for multi-codon or ``:<tag>`` labels:

        - ``meta_alphamissense_pathogenicity`` / ``_class``: the score (0 to 1) and
          ``"likely_benign"``, ``"ambiguous"`` or ``"likely_pathogenic"``, the same columns
          `clinvar` takes from a variant-annotation table (this replaces them).
        - ``meta_alphamissense_is_snv``: reachable by a single nucleotide substitution.
        - ``meta_revel_score`` / ``meta_revel_class``: REVEL, where the export has it.

        The UniProt accession, gene and transcript of the export are recorded in
        ``annotations["alphamissense"]``.

        Parameters
        ----------
        source : str | PathLike | pl.DataFrame | pl.LazyFrame
            The AlphaMissense web search TSV export, as a path or a frame.

        Returns
        -------
        Dataset
            A new dataset with the AlphaMissense (and REVEL) columns.
        """
        from .calibration import _inputs

        self._require(self.variant_col)
        notes: list[str] = []
        table, provenance = _inputs.alphamissense_table(source, notes=notes)
        for note in notes:
            logger.warning(note)
        table = table.rename(lambda c: c if c == "key" else f"{_META}{c}")
        columns = [c for c in table.columns if c != "key"]
        settings = {"source": _inputs.source_name(source), **provenance}
        return self._annotated(
            self._join_on_key(table.lazy(), columns), "alphamissense", settings
        )

    def excalibr(
        self,
        score: str,
        *,
        direction: str = "auto",
        benign_method: str = "avg",
        n_components: int | str = "auto",
        n_bootstrap: int = 1000,
        n_restarts: int = 8,
        prior: float | None = None,
        strict_constraint: bool = False,
        out_of_bag: bool = True,
        seed: int = 0,
        n_jobs: int | None = -1,
        prefix: str = "meta_excalibr",
    ) -> Self:
        """Calibrate a score into ACMG/AMP evidence points with ExCALIBR.

        Fits the score distributions of pathogenic (P/LP), benign (B/LB), gnomAD and
        synonymous variants as skew-normal mixtures over bootstrap resamples, estimates
        the prior probability of pathogenicity from gnomAD, and turns the local
        likelihood ratio into points from -8 (benign) to +8 (pathogenic). See the
        calibration guide in the docs for the method and its limits.

        The control groups come from columns added earlier in the chain: gnomAD from
        `gnomad` (``meta_gnomad_in``, required: it is the population sample the prior
        comes from), P/LP and B/LB from `clinvar` (``meta_clinvar_class``, with its
        ``min_stars`` review filter), or without it from the gnomAD browser export's
        ClinVar column, which only covers variants gnomAD observed and has no review-star
        filter. Their settings are recorded in ``calibration.settings``:

        >>> ds.variant_type().gnomad(cache=True).clinvar("annotated.tsv").excalibr("score")

        Unlike the rest of the chain this is **eager**: it collects the data once, fits,
        and returns a dataset wrapping the result. The fitted `Calibration` is on the
        returned dataset's ``calibration`` attribute (carried along by later chained
        calls) and the variants get these columns:

        - ``<prefix>_group``: the control group a variant is in (``"P/LP"``,
          ``"B/LB"``, ``"Synonymous"``, ``"gnomAD"``, first match in that order), else
          null. ``<prefix>_groups`` lists every group it is in.
        - ``<prefix>_lr`` and ``<prefix>_posterior``: median bootstrap local likelihood
          ratio and the posterior at the calibration's prior.
        - ``<prefix>_points``: evidence points. Control variants get out-of-bag points
          (only bootstrap fits that held them out) when ``out_of_bag`` and
          ``<prefix>_oob`` is true; every other variant gets points from the thresholds.

        Parameters
        ----------
        score : str
            Numeric score column, e.g. ``"auroc_median_fold_corrected"`` after
            `OvwtScores.per_variant`, or ``"meta_distinguishability_score"``.
        direction : {"auto", "lower_pathogenic", "higher_pathogenic", "both"}
            Which end of the score is pathogenic. ``"auto"`` compares the control means
            and detects bidirectional (both ends pathogenic) assays.
        benign_method : {"avg", "benign", "synonymous"}
            Benign reference: B/LB, synonymous, or the average of their mixture weights
            (the default; more stable when B/LB is small).
        n_components : {"auto", 2, 3}
            Skew-normal components. ``"auto"`` fits both and keeps 3 only if it wins on
            held-out likelihood in at least 95% of bootstraps (doubles the run time).
        n_bootstrap, n_restarts : int
            Bootstrap iterations (the published method uses 1000) and EM restarts per
            iteration. Run time scales with both; use ``n_bootstrap=100`` for a first
            look and 1000 for anything reported.
        prior : float | None
            Use this prior probability of pathogenicity instead of estimating it.
        strict_constraint : bool
            Enforce the mixture density constraint over the whole score range, not just
            where the densities are non-negligible.
        out_of_bag : bool
            Give control variants out-of-bag points. Keep this on whenever the score was
            tuned or thresholded against ClinVar labels.
        seed : int
            Seeds every bootstrap; results do not depend on ``n_jobs``.
        n_jobs : int | None
            Parallel workers (joblib; -1 is every core).
        prefix : str
            Prefix of the added columns.

        Raises
        ------
        ValueError
            If `gnomad` (or both `clinvar` and a gnomAD CSV's ClinVar column) was not
            run, if a variant appears more than once (pool first with
            `OvwtScores.per_variant` or `Profiles.median_across_batches`), if gnomAD has
            fewer than 5 scored variants, or if no control group has at least 5. Smaller
            control groups (5 to 9) log a warning and give ``calibration.reliable ==
            False``.
        """
        from .calibration._dataset import excalibr

        return excalibr(
            self,
            score,
            direction=direction,
            benign_method=benign_method,
            n_components=n_components,
            n_bootstrap=n_bootstrap,
            n_restarts=n_restarts,
            prior=prior,
            strict_constraint=strict_constraint,
            out_of_bag=out_of_bag,
            seed=seed,
            n_jobs=n_jobs,
            prefix=prefix,
        )

    def apply_calibration(
        self,
        calibration: "Calibration | str | PathLike",
        score: str | None = None,
        *,
        prefix: str = "meta_excalibr",
    ) -> Self:
        """Score ``score`` with a fitted `Calibration` without refitting.

        Adds ``<prefix>_lr``, ``<prefix>_posterior`` and ``<prefix>_points``. Eager, like
        `excalibr`.

        Parameters
        ----------
        calibration : Calibration | str | PathLike
            A fitted calibration, or a path to one saved with `Calibration.to_json`.
        score : str | None
            Numeric score column; defaults to the column the calibration was fit on.
        prefix : str
            Prefix of the added columns.

        Returns
        -------
        Dataset
            A new, collected dataset with ``calibration`` set.
        """
        from .calibration._dataset import apply_calibration

        return apply_calibration(self, calibration, score, prefix=prefix)

    def cluster_summary(
        self,
        by: str = "meta_cluster_idx",
        *,
        medians: Sequence[str] | Mapping[str, str] = (),
        zscore: bool | Sequence[str] = False,
        shares: "Mapping[str, str | Mapping[str, pl.Expr]] | None" = None,
        levels: Mapping[str, Sequence[Any]] | None = None,
        control_col: str = "meta_is_control",
        count_col: str = "n",
        label_col: str = "label",
    ) -> "ClusterSummary":
        """Summarize the rows (one per variant) per cluster, for a `ClusterMap`.

        >>> summary = spatial.cluster_summary(
        ...     medians=[*landmark_cols, "meta_distinguishability_score"],
        ...     zscore=landmark_cols,
        ...     shares={
        ...         "class": {fisseq.PATHOGENIC: is_pathogenic, "Synonymous": is_synonymous},
        ...         "domain": "meta_domain",
        ...     },
        ... )
        >>> summary.group("domain", "Share of domain", palette="tab10")  # a FeatureGroup

        Parameters
        ----------
        by : str, default "meta_cluster_idx"
            Cluster id column. Rows come out in natural order of it (``"2"`` before
            ``"10"``).
        medians : Sequence[str] | Mapping[str, str]
            Columns to take the per-cluster median of. A mapping renames them
            (column -> output name).
        zscore : bool | Sequence[str]
            Z-score these ``medians`` columns (``True``: all of them) against the control
            rows (``control_col``, see `variant_type`) over every row before taking the
            medians.
        shares : Mapping[str, str | Mapping[str, pl.Expr]] | None
            Share blocks by name. A column name gives one share per level of that column
            (null ignored; levels in the fisseq order, e.g. domains N- to C-terminal, else
            natural order). A mapping of level name -> boolean expression gives one share
            per expression, e.g. variant classes. Each share is the fraction of that
            level's variants that fall in the cluster, so every level column sums to 1
            (normalized per level, not per cluster). The level names become the columns.
        levels : Mapping[str, Sequence] | None
            For column share blocks, fix the levels (and their order) instead of reading
            them from the data; levels with no variants are kept (their share is NaN).
        control_col : str, default "meta_is_control"
            Boolean column flagging the control rows used as the z-score reference.
        count_col : str, default "n"
            Number of rows per cluster.
        label_col : str, default "label"
            ``"<id> (n=<count>)"``, for ``ClusterMap(row_labels=...)``.

        Returns
        -------
        ClusterSummary
            Lazy like any dataset (only the levels of column share blocks are read up
            front, unless ``levels`` gives them). Its ``totals`` give each level's variant
            count and ``group(key, ...)`` builds a `FeatureGroup` labelled with them.
        """
        from .summary import cluster_summary

        return cluster_summary(
            self,
            by,
            medians=medians,
            zscore=zscore,
            shares=shares,
            levels=levels,
            control_col=control_col,
            count_col=count_col,
            label_col=label_col,
        )

    @property
    def df(self) -> pl.DataFrame:
        """The collected DataFrame (computed once per dataset, then reused)."""
        if self._df is None:
            self._df = self._lf.collect()
        return self._df

    def collect(self) -> pl.DataFrame:
        """The collected DataFrame; same as `df`."""
        return self.df

    def lazy(self) -> pl.LazyFrame:
        """The underlying query as a `polars.LazyFrame`."""
        return self._df.lazy() if self._df is not None else self._lf

    @property
    def schema(self) -> pl.Schema:
        """The column names and dtypes, without collecting the data."""
        return self._lf.collect_schema()

    @property
    def columns(self) -> list[str]:
        """The column names, without collecting the data."""
        return self.schema.names()

    @property
    def features(self) -> list[str]:
        """Feature columns: every column not prefixed ``meta_``."""
        return [c for c in self.columns if not c.startswith(_META)]

    @property
    def meta(self) -> list[str]:
        """Metadata columns: every column prefixed ``meta_``."""
        return [c for c in self.columns if c.startswith(_META)]

    def save(self, path: str | PathLike, **write_kw: Any) -> Self:
        """Write the data to a parquet file, creating parent directories.

        Parameters
        ----------
        path : str | PathLike
            Output file.
        **write_kw
            Arguments for `polars.DataFrame.write_parquet`.

        Returns
        -------
        Dataset
            This dataset, so calls can be chained.
        """
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.df.write_parquet(path, **write_kw)
        return self

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({len(self.meta)} meta columns, "
            f"{len(self.features)} feature columns)"
        )
