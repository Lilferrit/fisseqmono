"""Batch-vs-batch PERMANOVA (profiles) and ANOVA (one score) over shared variants.

Each pair of batches A and B is tested on the variants both measured: 2n observations,
experiment the factor and the variant a block (each variant is measured once in each
batch). With ``SS_T`` the total sum of squares, ``SS_V`` the variants' and ``SS_E`` the
experiments', the residual is ``SS_R = SS_T - SS_V - SS_E`` and

    F = SS_E / (SS_R / (n - 1))

A large F means the two batches differ by more than their replicate noise. PERMANOVA
computes the sums of squares from a distance matrix (any `fisseqborn.metrics` metric) and
gets its p-value by swapping A and B within random variants; the ANOVA on one score is the
same F with Euclidean distances (the paired t², on 1 and n - 1 degrees of freedom), with
its parametric p-value.

`BatchTest` is the one-way test across every level of a column at once (``batch``, by
default ``meta_experiment``, but any grouping such as ``meta_variant_type``): each row is one
observation, ``SS_W`` sums the within-level squares and

    F = (SS_A / (a - 1)) / (SS_W / (N - a)),   SS_A = SS_T - SS_W

for N rows in a levels. PERMANOVA (Anderson 2001) permutes the levels' labels, within each
``strata`` level if one is given; the ANOVA takes the F distribution's p-value.
"""

import dataclasses
import json
import pathlib
from collections.abc import Sequence
from itertools import combinations, combinations_with_replacement
from os import PathLike
from typing import Any, Literal, Self

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from matplotlib.axes import Axes
from scipy import stats

from . import _data
from .batch_correlation import _draw_starred, _star_p, check_unique, pivot_by_batch
from .heatmap import Heatmap, with_cbar_label
from .metrics import Euclidean, Metric, MetricMatrix, Precomputed, _Normalized

Test = Literal["permanova", "anova"]
Value = Literal["f", "p", "-log10p", "partial_r2"]

_METADATA_KEY = b"fisseqborn.batch_test"
_OMNIBUS_METADATA_KEY = b"fisseqborn.batch_omnibus_test"
#: Permutations evaluated per matrix product (bounds memory to chunk × n floats).
_CHUNK = 256


def _blocked_f(ss_e: np.ndarray, ss_t: float, ss_v: float, n: int) -> np.ndarray:
    """F of the experiment factor in the variant-blocked design, for each ``ss_e``."""
    ss_r = ss_t - ss_v - ss_e
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ss_r > 0, ss_e / (ss_r / (n - 1)), np.nan)


def _permanova_pair(
    d: np.ndarray, n: int, permutations: int, rng: np.random.Generator
) -> tuple[float, float]:
    """``(F, p)`` for a ``(2n, 2n)`` distance matrix whose rows are batch A's variants
    then batch B's, in the same variant order.

    With ``D²`` the squared distances and ``c`` the ±1 experiment contrast,
    ``SS_E = -cᵀD²c / 4n`` (``c`` sums to 0, so ``D²`` needn't be centred). Swapping A and
    B for the variants where ``s = -1`` turns ``c`` into ``[s, -s]``, so
    ``SS_E(s) = -sᵀKs / 4n`` with ``K = AA + BB - AB - BA`` (the blocks of ``D²``);
    ``SS_T`` and ``SS_V`` don't change.
    """
    n_obs = 2 * n
    d2 = np.asarray(d, dtype=float) ** 2
    aa, bb, ab = d2[:n, :n], d2[n:, n:], d2[:n, n:]
    k = aa + bb - ab - ab.T
    ss_t = d2.sum() / (2 * n_obs)
    ss_v = ss_t - np.trace(ab) / 2
    ones = np.ones(n)
    f = float(
        _blocked_f(np.array([-(ones @ k @ ones) / (2 * n_obs)]), ss_t, ss_v, n)[0]
    )
    if not np.isfinite(f):
        return f, np.nan
    exceed = 0
    for start in range(0, permutations, _CHUNK):
        size = min(_CHUNK, permutations - start)
        s = rng.choice(np.array([-1.0, 1.0]), size=(size, n))
        ss_e = -((s @ k) * s).sum(axis=1) / (2 * n_obs)
        f_perm = _blocked_f(ss_e, ss_t, ss_v, n)
        exceed += int((f_perm >= f * (1 - 1e-12)).sum())
    return f, (1 + exceed) / (1 + permutations)


def _anova_pair(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """``(F, p)`` of the paired one-way ANOVA (the paired t²) of ``a`` against ``b``."""
    n = len(a)
    diff = np.asarray(a, float) - np.asarray(b, float)
    ss_e = n * diff.mean() ** 2 / 2
    ss_r = ((diff - diff.mean()) ** 2).sum() / 2
    if ss_r <= 0:
        return np.nan, np.nan
    f = ss_e / (ss_r / (n - 1))
    return float(f), float(stats.f.sf(f, 1, n - 1))


def _oneway_f(ss_w: np.ndarray, ss_t: float, n: int, a: int) -> np.ndarray:
    """F of the one-way design (N = ``n`` rows, ``a`` levels), for each ``ss_w``."""
    ss_w = np.asarray(ss_w, dtype=float)
    if a < 2 or n <= a:
        return np.full(ss_w.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ss_w > 0, ((ss_t - ss_w) / (a - 1)) / (ss_w / (n - a)), np.nan)


def _permute_labels(
    codes: np.ndarray,
    strata: np.ndarray | None,
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    """``(size, N)``: ``size`` shuffles of ``codes``, each within ``strata`` if given."""
    if strata is None:
        return rng.permuted(np.tile(codes, (size, 1)), axis=1)
    out = np.empty((size, len(codes)), dtype=codes.dtype)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[:, idx] = rng.permuted(np.tile(codes[idx], (size, 1)), axis=1)
    return out


def _ss_within_features(y: np.ndarray, labels: np.ndarray, counts: np.ndarray) -> float:
    """Within-level sum of squares of the rows ``y`` (Euclidean), level ``labels``."""
    from scipy import sparse

    z = sparse.csr_matrix(
        (np.ones(len(labels)), (labels, np.arange(len(labels)))),
        shape=(len(counts), len(labels)),
    )
    sums = np.asarray(z @ y)
    return float((y**2).sum() - ((sums**2).sum(axis=1) / counts).sum())


def _ss_within_distances(
    d2: np.ndarray, labels: np.ndarray, counts: np.ndarray
) -> float:
    """Within-level sum of squares from the squared distances ``d2``:
    ``Σ_g 1_gᵀD²1_g / 2n_g``.
    """
    z = np.zeros((len(labels), len(counts)))
    z[np.arange(len(labels)), labels] = 1.0
    return float(((z * (d2 @ z)).sum(axis=0) / (2 * counts)).sum())


_OMNIBUS_SCHEMA = {
    "batch": pl.String,
    "n": pl.Int64,
    "n_batches": pl.Int64,
    "df_between": pl.Int64,
    "df_within": pl.Int64,
    "ss_between": pl.Float64,
    "ss_within": pl.Float64,
    "ss_total": pl.Float64,
    "r2": pl.Float64,
    "f": pl.Float64,
    "p": pl.Float64,
}


def _omnibus_row(
    batch: str, n: int, a: int, ss_w: float, ss_t: float, f: float, p: float
) -> dict[str, Any]:
    ok = np.isfinite(f)
    return {
        "batch": batch,
        "n": n,
        "n_batches": a,
        "df_between": a - 1,
        "df_within": n - a,
        "ss_between": ss_t - ss_w if ok else np.nan,
        "ss_within": ss_w if ok else np.nan,
        "ss_total": ss_t,
        "r2": (ss_t - ss_w) / ss_t if ok else np.nan,
        "f": f,
        "p": p,
    }


@dataclasses.dataclass(frozen=True, eq=False)
class BatchTestMatrix:
    """F and p of a test between every pair of batches, from `permanova` or `anova` (or
    `load`). Computing PERMANOVA can take a while: `save` the result and `load` it later,
    or pass it to `BatchPermanovaHeatmap` / `BatchAnovaHeatmap` instead of the data.

    Attributes
    ----------
    batches : list[str]
        Row and column labels of the matrices, in natural order.
    f, p : np.ndarray
        ``(n_batches, n_batches)``, symmetric; NaN on the diagonal and for pairs with
        fewer than ``min_shared`` shared variants.
    n_shared : np.ndarray
        Shared variants per pair; on the diagonal, the batch's own variant count.
    partial_r2 : np.ndarray
        The batch's share of the variance left after the variant blocks,
        ``SS_E / (SS_E + SS_R) = F / (F + n - 1)``, from 0 to 1; NaN where F is.
    test : {"permanova", "anova"}
    params : dict
        How it was computed: ``batch``, ``label``, ``min_shared``, and ``metric``,
        ``sqrt``, ``permutations``, ``seed``, ``n_features`` (PERMANOVA) or ``score`` (ANOVA).
    """

    batches: list[str]
    f: np.ndarray
    p: np.ndarray
    n_shared: np.ndarray
    test: Test
    params: dict[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def permanova(
        cls,
        data: Any,
        *,
        batch: str | None = None,
        label: str | None = None,
        features: Sequence[str] | None = None,
        metric: str | Metric = "euclidean",
        sqrt: bool | None = None,
        min_shared: int = 10,
        permutations: int = 999,
        seed: int = 0,
        n_jobs: int = 1,
    ) -> Self:
        """PERMANOVA of the profiles between every pair of batches.

        ``data`` has one row per ``(batch, label)``: a `Profiles` (``batch``, ``label``
        and ``features`` then default to its ``batch_col``, ``variant_col`` and profile
        values) or a DataFrame (defaults ``"meta_experiment"``, ``"meta_aa_changes"`` and
        every numeric column not prefixed ``meta_``). Rows with a non-finite feature are
        left out, so chain ``.drop_nonfinite()`` (or read with
        ``features="intersection"``) first if batches have different features.

        For each pair, the distances between the 2n shared profiles come from
        ``metric`` (`Metric.between_rows`; a similarity ``s`` becomes ``1 - s``).
        ``sqrt`` takes their square root first. By default it does for cosine, Pearson and
        Spearman (and ``"cosine_distance"``): ``1 - s`` isn't a Euclidean distance, so the
        sums of squares can come out negative, but ``√(1 - s)`` is (the chord between the
        normalized profiles). The
        p-value is ``(1 + #{F* ≥ F}) / (1 + permutations)`` over ``permutations`` random
        swaps of A and B within variants; each pair draws from its own stream of
        ``seed``, so the result doesn't depend on ``n_jobs`` (pairs run in parallel with
        joblib).

        Parameters
        ----------
        data : Profiles | pl.DataFrame
            One row per ``(batch, label)`` with the profile features.
        batch : str | None
            Batch column; defaults as described above.
        label : str | None
            Column matched between batches (the variant); defaults as above.
        features : Sequence[str] | None
            Feature columns of the profile; defaults as above.
        metric : str | Metric
            Any `fisseqborn.metrics` metric.
        sqrt : bool | None
            Take the square root of the distances; ``None`` chooses as described above.
        min_shared : int
            Fewest shared variants for a pair to be tested.
        permutations : int
            Random swaps per pair; the smallest possible p-value is ``1 / (1 + permutations)``.
        seed : int
            Seed of the permutation streams.
        n_jobs : int
            Parallel workers (joblib; -1 is every core).

        Returns
        -------
        BatchTestMatrix
            With ``test="permanova"``.

        Raises
        ------
        ValueError
            If there are no feature columns, a column is missing from ``data``, or
            ``(batch, label)`` repeats.
        """
        from joblib import Parallel, delayed

        from .profiles import Profiles

        if isinstance(data, Profiles):
            batch = batch or data.batch_col
            label = label or data.variant_col
            if features is None:
                features = data.values
        batch = batch or "meta_experiment"
        label = label or "meta_aa_changes"
        df = _data.as_frame(data)
        if features is None:
            features = [
                c
                for c, dtype in df.schema.items()
                if c not in (batch, label)
                and not c.startswith("meta_")
                and dtype.is_numeric()
            ]
        features = list(features)
        if not features:
            raise ValueError("No feature columns to compare")
        _data.require_columns(df, batch, label, *features)
        check_unique(df, batch, label, None)
        resolved = Metric.get(metric)
        if sqrt is None:
            sqrt = isinstance(resolved, _Normalized) and not resolved.squared

        x_all = (
            df.select(pl.col(features).cast(pl.Float64)).fill_null(np.nan).to_numpy()
        )
        finite = np.isfinite(x_all).all(axis=1)
        batch_of = df.get_column(batch).cast(pl.String).to_numpy()
        label_of = df.get_column(label).to_list()
        batches = sorted(set(batch_of[finite]), key=_data._natural_key)
        rows: dict[str, dict[Any, int]] = {b: {} for b in batches}
        for i in np.flatnonzero(finite):
            rows[batch_of[i]][label_of[i]] = i

        n_b = len(batches)
        n_shared = np.zeros((n_b, n_b), dtype=int)
        jobs = []
        for i, j in combinations_with_replacement(range(n_b), 2):
            a, b = rows[batches[i]], rows[batches[j]]
            shared = [lab for lab in a if lab in b]
            n_shared[i, j] = n_shared[j, i] = len(shared)
            if i != j and len(shared) >= min_shared:
                idx = [a[lab] for lab in shared] + [b[lab] for lab in shared]
                jobs.append((i, j, x_all[idx]))
        streams = np.random.SeedSequence(seed).spawn(len(jobs))

        def run(x: np.ndarray, stream: np.random.SeedSequence) -> tuple[float, float]:
            d = resolved.between_rows(x).to_distance().values
            if sqrt:
                d = np.sqrt(np.clip(d, 0, None))
            if not np.isfinite(d).all():
                return np.nan, np.nan
            return _permanova_pair(
                d, len(x) // 2, permutations, np.random.default_rng(stream)
            )

        results = Parallel(n_jobs=n_jobs)(
            delayed(run)(x, s) for (_, _, x), s in zip(jobs, streams, strict=True)
        )
        f, p = np.full((n_b, n_b), np.nan), np.full((n_b, n_b), np.nan)
        for (i, j, _), (fv, pv) in zip(jobs, results, strict=True):
            f[i, j] = f[j, i] = fv
            p[i, j] = p[j, i] = pv
        params = {
            "batch": batch,
            "label": label,
            "metric": resolved.name,
            "sqrt": sqrt,
            "n_features": len(features),
            "min_shared": min_shared,
            "permutations": permutations,
            "seed": seed,
        }
        return cls(batches, f, p, n_shared, "permanova", params)

    @classmethod
    def anova(
        cls,
        data: Any,
        *,
        batch: str,
        label: str,
        score: str,
        min_shared: int = 10,
        aggregate: str | None = None,
    ) -> Self:
        """Paired ANOVA of ``score`` between every pair of batches, on long-form data
        (one row per ``(batch, label)``, as `BatchCorrelationHeatmap`). Each pair uses the
        labels where both batches' scores are finite; F is the paired t², and p comes
        from the F distribution on 1 and n - 1 degrees of freedom. Duplicate
        ``(batch, label)`` rows are an error unless ``aggregate`` is given.

        Parameters
        ----------
        data : pl.DataFrame
            Long form, one row per ``(batch, label)``.
        batch : str
            Batch column.
        label : str
            Column matched between batches (the variant).
        score : str
            Numeric column to compare.
        min_shared : int
            Fewest shared labels for a pair to be tested.
        aggregate : str | None
            polars aggregation for duplicate ``(batch, label)`` rows.

        Returns
        -------
        BatchTestMatrix
            With ``test="anova"``.

        Raises
        ------
        ValueError
            If a column is missing, or ``(batch, label)`` repeats without ``aggregate``.
        """
        df = _data.as_frame(data)
        _data.require_columns(df, batch, label, score)
        check_unique(df, batch, label, aggregate)
        wide = pivot_by_batch(df, batch, label, score, aggregate).drop(label)
        batches = sorted(wide.columns, key=_data._natural_key)
        x = wide.select(batches).fill_null(np.nan).to_numpy()
        ok = np.isfinite(x)
        n_shared = ok.T.astype(int) @ ok.astype(int)
        n_b = len(batches)
        f, p = np.full((n_b, n_b), np.nan), np.full((n_b, n_b), np.nan)
        for i, j in combinations(range(n_b), 2):
            if n_shared[i, j] >= min_shared:
                both = ok[:, i] & ok[:, j]
                f[i, j], p[i, j] = _anova_pair(x[both, i], x[both, j])
                f[j, i], p[j, i] = f[i, j], p[i, j]
        params = {
            "batch": batch,
            "label": label,
            "score": score,
            "min_shared": min_shared,
        }
        return cls(batches, f, p, n_shared, "anova", params)

    @property
    def partial_r2(self) -> np.ndarray:
        """``F / (F + n - 1)`` per pair: the batch's share of the variance after the
        variant blocks (see the class docs).
        """
        return self.f / (self.f + self.n_shared - 1)

    def matrix(self, value: Value = "f") -> MetricMatrix:
        """``value`` (``"f"``, ``"p"``, ``"-log10p"`` or ``"partial_r2"``) as a symmetric
        `MetricMatrix` over the batches, with ``n_shared``; draw it with
        `Heatmap.from_matrix`.

        Parameters
        ----------
        value : {"f", "p", "-log10p", "partial_r2"}
            Which statistic to return; ``"-log10p"`` is infinite where ``p`` is 0, and
            ``"partial_r2"`` is `partial_r2` in percent.

        Returns
        -------
        MetricMatrix
            Rows and columns are `batches`.

        Raises
        ------
        ValueError
            If ``value`` is not allowed.
        """
        stat = "pseudo-F" if self.test == "permanova" else "F"
        if value == "f":
            values = self.f
            metric = Precomputed(kind="distance", name="f", label=stat, symbol="F")
        elif value == "p":
            values = self.p
            metric = Precomputed(kind="similarity", name="p", label="p", symbol="p")
        elif value == "-log10p":
            with np.errstate(divide="ignore"):
                values = -np.log10(self.p)
            metric = Precomputed(
                kind="distance", name="neglog10_p", label="−log₁₀ p", symbol="−log₁₀ p"
            )
        elif value == "partial_r2":
            values = 100 * self.partial_r2
            metric = Precomputed(
                kind="distance",
                name="partial_r2",
                label="% variance explained by batch (partial R²)",
                symbol="R²ₚ %",
            )
        else:
            raise ValueError(
                f"value must be 'f', 'p', '-log10p' or 'partial_r2', got {value!r}"
            )
        return MetricMatrix(
            values,
            metric,
            list(self.batches),
            list(self.batches),
            n_shared=self.n_shared,
            key=self.params.get("batch"),
            symmetric=True,
        )

    def pairs(self) -> pl.DataFrame:
        """One row per unordered batch pair (including each batch with itself):
        ``batch_a, batch_b, f, p, n_shared``.

        Returns
        -------
        pl.DataFrame
            Pairs in `batches` order, ``batch_a`` first.
        """
        cells = list(combinations_with_replacement(range(len(self.batches)), 2))
        return pl.DataFrame(
            {
                "batch_a": [self.batches[i] for i, _ in cells],
                "batch_b": [self.batches[j] for _, j in cells],
                "f": [float(self.f[i, j]) for i, j in cells],
                "p": [float(self.p[i, j]) for i, j in cells],
                "n_shared": [int(self.n_shared[i, j]) for i, j in cells],
            },
            schema={
                "batch_a": pl.String,
                "batch_b": pl.String,
                "f": pl.Float64,
                "p": pl.Float64,
                "n_shared": pl.Int64,
            },
        )

    def save(self, path: str | PathLike) -> Self:
        """Write `pairs` to parquet, with the test and its parameters in the file's
        metadata so `load` restores the whole result.

        Parameters
        ----------
        path : str | PathLike
            Output file; parent directories are created.

        Returns
        -------
        BatchTestMatrix
            This result.
        """
        table = self.pairs().to_arrow()
        meta = {"test": self.test, "batches": self.batches, "params": self.params}
        table = table.replace_schema_metadata(
            {**(table.schema.metadata or {}), _METADATA_KEY: json.dumps(meta)}
        )
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        return self

    @classmethod
    def load(cls, path: str | PathLike) -> Self:
        """Read a result written by `save`.

        Parameters
        ----------
        path : str | PathLike
            Parquet file written by `save`.

        Returns
        -------
        BatchTestMatrix

        Raises
        ------
        ValueError
            If the file was not written by `save`.
        """
        table = pq.read_table(path)
        raw = (table.schema.metadata or {}).get(_METADATA_KEY)
        if raw is None:
            raise ValueError(f"{path} wasn't written by BatchTestMatrix.save")
        meta = json.loads(raw)
        batches: list[str] = meta["batches"]
        pos = {b: i for i, b in enumerate(batches)}
        n_b = len(batches)
        f, p = np.full((n_b, n_b), np.nan), np.full((n_b, n_b), np.nan)
        n_shared = np.zeros((n_b, n_b), dtype=int)
        df = pl.from_arrow(table)
        assert isinstance(df, pl.DataFrame)
        for a, b, fv, pv, ns in df.iter_rows():
            i, j = pos[a], pos[b]
            f[i, j] = f[j, i] = np.nan if fv is None else fv
            p[i, j] = p[j, i] = np.nan if pv is None else pv
            n_shared[i, j] = n_shared[j, i] = ns
        return cls(batches, f, p, n_shared, meta["test"], meta["params"])


@dataclasses.dataclass(frozen=True, eq=False)
class BatchTest:
    """One-way PERMANOVA (profiles) or ANOVA (scores) across every level of ``batch`` at
    once, from `permanova` or `anova` (or `load`); the omnibus counterpart of the pairwise
    `BatchTestMatrix`. ``batch`` defaults to ``meta_experiment`` but can be any grouping
    column (``meta_variant_type``, a gene column, ...).

    Attributes
    ----------
    table : pl.DataFrame
        One row per test: ``batch`` (the tested column), ``n`` rows, ``n_batches`` levels,
        ``df_between``, ``df_within``, ``ss_between``, ``ss_within``, ``ss_total``, ``r2``
        (``ss_between / ss_total``), ``f`` and ``p``. An ANOVA adds ``score`` first (one row
        per score) and the Benjamini-Hochberg ``q`` across scores last. F and p are NaN with
        fewer than two levels, no more rows than levels, or no within-level variation.
    test : {"permanova", "anova"}
    params : dict
        How it was computed: ``batch``, and ``strata``, ``metric``, ``sqrt``,
        ``n_features``, ``permutations``, ``seed`` (PERMANOVA) or ``scores`` (ANOVA).
    """

    table: pl.DataFrame
    test: Test
    params: dict[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def permanova(
        cls,
        data: Any,
        *,
        batch: str | None = None,
        features: Sequence[str] | None = None,
        metric: str | Metric = "euclidean",
        sqrt: bool | None = None,
        strata: str | None = None,
        permutations: int = 999,
        seed: int = 0,
        n_jobs: int = 1,
    ) -> Self:
        """One-way PERMANOVA of the profiles across the levels of ``batch``.

        ``data`` is a `Profiles` (``batch`` and ``features`` then default to its
        ``batch_col`` and profile values) or a DataFrame (defaults ``"meta_experiment"``
        and every numeric column not prefixed ``meta_``). Each row is one observation;
        rows with a non-finite feature or a null ``batch`` / ``strata`` are left out.

        Distances come from ``metric`` and ``sqrt`` as in `BatchTestMatrix.permanova`
        (a profile on which the metric is undefined, e.g. a zero vector for cosine, makes
        the result NaN). The p-value is ``(1 + #{F* ≥ F}) / (1 + permutations)`` over
        random shuffles of the ``batch`` labels, within each level of ``strata`` if given
        (e.g. ``batch="meta_variant_type", strata="meta_experiment"``). Euclidean
        distances, and the square-rooted cosine / Pearson / Spearman ones, are computed
        from the profiles directly; any other metric needs the N × N distance matrix in
        memory. Permutations run in chunks, each with its own stream of ``seed``, so the
        result doesn't depend on ``n_jobs``.

        Parameters
        ----------
        data : Profiles | pl.DataFrame
            One row per observation with the profile features.
        batch : str | None
            Grouping column; defaults as described above.
        features : Sequence[str] | None
            Feature columns of the profile; defaults as above.
        metric : str | Metric
            Any `fisseqborn.metrics` metric.
        sqrt : bool | None
            Take the square root of the distances; ``None`` chooses as in
            `BatchTestMatrix.permanova`.
        strata : str | None
            Column whose levels restrict the label shuffles.
        permutations : int
            Number of label shuffles.
        seed : int
            Seed of the permutation streams.
        n_jobs : int
            Parallel workers (joblib; -1 is every core).

        Returns
        -------
        BatchTest
            With ``test="permanova"`` and a one-row `table`.

        Raises
        ------
        ValueError
            If there are no feature columns or a column is missing from ``data``.
        """
        from joblib import Parallel, delayed

        from .profiles import Profiles

        if isinstance(data, Profiles):
            batch = batch or data.batch_col
            if features is None:
                features = data.values
        batch = batch or "meta_experiment"
        df = _data.as_frame(data)
        if features is None:
            features = [
                c
                for c, dtype in df.schema.items()
                if c not in (batch, strata)
                and not c.startswith("meta_")
                and dtype.is_numeric()
            ]
        features = list(features)
        if not features:
            raise ValueError("No feature columns to compare")
        _data.require_columns(df, batch, strata, *features)
        resolved = Metric.get(metric)
        if sqrt is None:
            sqrt = isinstance(resolved, _Normalized) and not resolved.squared

        x = df.select(pl.col(features).cast(pl.Float64)).fill_null(np.nan).to_numpy()
        keep = (
            np.isfinite(x).all(axis=1) & df.get_column(batch).is_not_null().to_numpy()
        )
        if strata is not None:
            keep &= df.get_column(strata).is_not_null().to_numpy()
        x = x[keep]
        labels = _codes(df.get_column(batch).filter(keep))
        strata_codes = (
            None if strata is None else _codes(df.get_column(strata).filter(keep))
        )
        n = len(x)
        counts = np.bincount(labels).astype(float) if n else np.zeros(0)
        a = len(counts)

        euclidean = isinstance(resolved, Euclidean) or (
            sqrt and isinstance(resolved, _Normalized) and not resolved.squared
        )
        if euclidean:
            y = (
                x
                if isinstance(resolved, Euclidean)
                else resolved._prepare(x) / np.sqrt(2)
            )
            ok = bool(np.isfinite(y).all())

            def ss_within(lab: np.ndarray) -> float:
                return _ss_within_features(y, lab, counts)

            ss_t = float(((y - y.mean(axis=0)) ** 2).sum()) if ok and n else np.nan
        else:
            d = resolved.between_rows(x).to_distance().values if n else np.zeros((0, 0))
            if sqrt:
                d = np.sqrt(np.clip(d, 0, None))
            ok = bool(np.isfinite(d).all())
            d2 = d**2

            def ss_within(lab: np.ndarray) -> float:
                return _ss_within_distances(d2, lab, counts)

            ss_t = float(d2.sum() / (2 * n)) if ok and n else np.nan

        ss_w = ss_within(labels) if ok and n else np.nan
        f = float(_oneway_f(np.array([ss_w]), ss_t, n, a)[0])
        p = np.nan
        if np.isfinite(f):
            sizes = [
                min(_CHUNK, permutations - s) for s in range(0, permutations, _CHUNK)
            ]
            streams = np.random.SeedSequence(seed).spawn(len(sizes))

            def run(size: int, stream: np.random.SeedSequence) -> int:
                perms = _permute_labels(
                    labels, strata_codes, np.random.default_rng(stream), size
                )
                f_perm = _oneway_f(
                    np.array([ss_within(lab) for lab in perms]), ss_t, n, a
                )
                return int((f_perm >= f * (1 - 1e-12)).sum())

            exceed = Parallel(n_jobs=n_jobs)(
                delayed(run)(size, s) for size, s in zip(sizes, streams, strict=True)
            )
            p = (1 + sum(exceed)) / (1 + permutations)
        table = pl.DataFrame(
            [_omnibus_row(batch, n, a, ss_w, ss_t, f, p)], schema=_OMNIBUS_SCHEMA
        )
        params = {
            "batch": batch,
            "strata": strata,
            "metric": resolved.name,
            "sqrt": sqrt,
            "n_features": len(features),
            "permutations": permutations,
            "seed": seed,
        }
        return cls(table, "permanova", params)

    @classmethod
    def anova(
        cls,
        data: Any,
        *,
        batch: str = "meta_experiment",
        score: str | Sequence[str],
    ) -> Self:
        """One-way ANOVA of each ``score`` across the levels of ``batch``, one table row
        per score. Each score uses the rows where it is finite and ``batch`` isn't null;
        p comes from the F distribution on a - 1 and N - a degrees of freedom (as
        `scipy.stats.f_oneway`), and ``q`` is the Benjamini-Hochberg adjustment across
        the scores.

        Parameters
        ----------
        data : pl.DataFrame
            One row per observation.
        batch : str
            Grouping column.
        score : str | Sequence[str]
            Numeric column(s) to test.

        Returns
        -------
        BatchTest
            With ``test="anova"``; `table` has one row per score.

        Raises
        ------
        ValueError
            If no score is given or a column is missing.
        """
        scores = [score] if isinstance(score, str) else list(score)
        if not scores:
            raise ValueError("No score columns to test")
        df = _data.as_frame(data)
        _data.require_columns(df, batch, *scores)
        has_batch = df.get_column(batch).is_not_null().to_numpy()
        rows = []
        for col in scores:
            x = df.get_column(col).cast(pl.Float64).fill_null(np.nan).to_numpy()
            keep = has_batch & np.isfinite(x)
            x = x[keep]
            labels = _codes(df.get_column(batch).filter(keep))
            n = len(x)
            counts = np.bincount(labels) if n else np.zeros(0, dtype=int)
            a = len(counts)
            ss_t = float(((x - x.mean()) ** 2).sum()) if n else np.nan
            ss_w = np.nan
            if n:
                means = np.bincount(labels, weights=x) / counts
                ss_w = float(((x - means[labels]) ** 2).sum())
            f = float(_oneway_f(np.array([ss_w]), ss_t, n, a)[0])
            p = float(stats.f.sf(f, a - 1, n - a)) if np.isfinite(f) else np.nan
            rows.append({"score": col, **_omnibus_row(batch, n, a, ss_w, ss_t, f, p)})
        table = pl.DataFrame(rows, schema={"score": pl.String, **_OMNIBUS_SCHEMA})
        pvals = table.get_column("p").to_numpy()
        q = np.full(len(pvals), np.nan)
        finite = np.isfinite(pvals)
        if finite.any():
            q[finite] = stats.false_discovery_control(pvals[finite])
        table = table.with_columns(pl.Series("q", q, dtype=pl.Float64))
        return cls(table, "anova", {"batch": batch, "scores": scores})

    def save(self, path: str | PathLike) -> Self:
        """Write `table` to parquet, with the test and its parameters in the file's
        metadata so `load` restores the whole result.

        Parameters
        ----------
        path : str | PathLike
            Output file; parent directories are created.

        Returns
        -------
        BatchTest
            This result.
        """
        table = self.table.to_arrow()
        meta = {"test": self.test, "params": self.params}
        table = table.replace_schema_metadata(
            {**(table.schema.metadata or {}), _OMNIBUS_METADATA_KEY: json.dumps(meta)}
        )
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        return self

    @classmethod
    def load(cls, path: str | PathLike) -> Self:
        """Read a result written by `save`.

        Parameters
        ----------
        path : str | PathLike
            Parquet file written by `save`.

        Returns
        -------
        BatchTest

        Raises
        ------
        ValueError
            If the file was not written by `save`.
        """
        table = pq.read_table(path)
        raw = (table.schema.metadata or {}).get(_OMNIBUS_METADATA_KEY)
        if raw is None:
            raise ValueError(f"{path} wasn't written by BatchTest.save")
        meta = json.loads(raw)
        df = pl.from_arrow(table.replace_schema_metadata(None))
        assert isinstance(df, pl.DataFrame)
        return cls(df, meta["test"], meta["params"])


def _codes(values: pl.Series) -> np.ndarray:
    """Integer level codes ``0..a-1`` of ``values`` (no nulls), levels in natural order."""
    as_str = values.cast(pl.String).to_list()
    levels = sorted(set(as_str), key=_data._natural_key)
    pos = {v: i for i, v in enumerate(levels)}
    return np.array([pos[v] for v in as_str], dtype=np.intp)


_FMT = {"f": ".2f", "p": ".3f", "-log10p": ".1f", "partial_r2": ".1f"}


class _BatchTestHeatmap(Heatmap):
    """Heatmap of one `BatchTestMatrix` value, styled as `BatchCorrelationHeatmap`."""

    _test: Test

    def _init_result(
        self,
        result: BatchTestMatrix,
        value: Value,
        stars: bool,
        order: Sequence[Any] | None,
        figsize: tuple[float, float] | None,
        kw: dict[str, Any],
    ) -> None:
        if result.test != self._test:
            raise ValueError(
                f"{type(self).__name__} draws a {self._test} result, got {result.test}"
            )
        #: The `BatchTestMatrix` drawn; `BatchTestMatrix.save` it to reuse it.
        self.result = result
        self.value = value
        #: The drawn value as a `MetricMatrix`.
        self.metric_matrix = result.matrix(value)
        batches = list(result.batches)
        self._star_p = _star_p(stars, result.p, value, result.test, batches, batches)
        values = self.metric_matrix.values
        finite = values[np.isfinite(values)]
        top = float(finite.max()) if finite.size else 1.0
        n = len(result.batches)
        if figsize is None:
            figsize = (max(6.0, 0.65 * n + 1.0), max(5.0, 0.6 * n + 0.6))
        kw = with_cbar_label(
            {
                "cmap": "Blues" if value == "p" else "Blues_r",
                "vmin": 0,
                "vmax": 1 if value == "p" else top,
                "annot": True,
                "fmt": _FMT[value],
                "nan_color": "black",
                "linewidths": 0.5,
                "linecolor": "black",
                "row_order": order,
                "col_order": order,
                **kw,
            },
            self.metric_matrix.metric.label,
        )
        super().__init__(
            self.metric_matrix.to_frame("batch"),
            index="batch",
            columns=list(result.batches),
            figsize=figsize,
            **kw,
        )

    def pairs(self) -> pl.DataFrame:
        """The numbers behind the plot.

        Returns
        -------
        pl.DataFrame
            As `BatchTestMatrix.pairs`.
        """
        return self.result.pairs()

    def _draw(self, ax: Axes) -> None:
        _draw_starred(self, ax, self._star_p)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        ax.set(xlabel="", ylabel="")


class BatchPermanovaHeatmap(_BatchTestHeatmap):
    """Heatmap of a PERMANOVA between every pair of batches, over the variants they share
    (see `BatchTestMatrix.permanova` and the module docs for the design).

    Cell ``(a, b)`` tests whether batches a and b give different profiles to the same
    variants, beyond the replicate noise. The diagonal and pairs with fewer than
    ``min_shared`` shared variants are missing, drawn in ``nan_color`` (black).

    Parameters
    ----------
    data : Profiles | pl.DataFrame | BatchTestMatrix
        One row per ``(batch, label)`` with the profile features, or an earlier result
        (e.g. `BatchTestMatrix.load`), which is drawn without computing anything.
    batch, label, features, metric, sqrt, min_shared, permutations, seed, n_jobs
        Passed to `BatchTestMatrix.permanova`; ignored for a result.
    value : {"f", "p", "-log10p", "partial_r2"}
        What the cells show: the pseudo-F (``Blues_r`` from 0, so batches that agree are
        dark), the permutation p-value (``Blues`` from 0 to 1), its ``-log10``, or the
        percentage of the variance explained by batch once the variant blocks are removed
        (partial R², ``100 F / (F + n - 1)``; ``Blues_r`` from 0).
    stars : bool
        Write the significance stars of each cell's p-value under its value: ``*`` to
        ``****`` at p ≤ 0.05, 0.01, 0.001 and 0.0001, ``NS`` above 0.05. Ignored, with a
        warning, when ``value`` already shows p.
    order : Sequence | None
        Batch order for both rows and columns. Default: natural sort.
    figsize : tuple[float, float] | None
        Figure size in inches; by default it grows with the number of batches.
    **kw
        Passed to `Heatmap`. Defaults: ``annot=True, nan_color="black", linewidths=0.5,
        linecolor="black"`` and a colorbar labeled with the value.
    """

    _test = "permanova"

    def __init__(
        self,
        data: Any,
        *,
        batch: str | None = None,
        label: str | None = None,
        features: Sequence[str] | None = None,
        metric: str | Metric = "euclidean",
        sqrt: bool | None = None,
        min_shared: int = 10,
        permutations: int = 999,
        seed: int = 0,
        n_jobs: int = 1,
        value: Value = "f",
        stars: bool = False,
        order: Sequence[Any] | None = None,
        figsize: tuple[float, float] | None = None,
        **kw: Any,
    ) -> None:
        result = (
            data
            if isinstance(data, BatchTestMatrix)
            else BatchTestMatrix.permanova(
                data,
                batch=batch,
                label=label,
                features=features,
                metric=metric,
                sqrt=sqrt,
                min_shared=min_shared,
                permutations=permutations,
                seed=seed,
                n_jobs=n_jobs,
            )
        )
        self._init_result(result, value, stars, order, figsize, kw)


class BatchAnovaHeatmap(_BatchTestHeatmap):
    """Heatmap of a paired ANOVA of one score between every pair of batches, over the
    labels they share (see `BatchTestMatrix.anova`): cell ``(a, b)`` tests whether batch
    a's ``score`` differs from batch b's for the same labels (F is the paired t²).

    Parameters
    ----------
    data : pl.DataFrame | BatchTestMatrix
        Long form, one row per ``(batch, label)`` (as `BatchCorrelationHeatmap`), or an
        earlier result, which is drawn as it is.
    batch, label, score, min_shared, aggregate
        Passed to `BatchTestMatrix.anova`; required unless ``data`` is a result.
    value, stars, order, figsize, **kw
        As `BatchPermanovaHeatmap`; ``value="p"`` is the F-test p-value.

    Raises
    ------
    ValueError
        If ``data`` is not a result and ``batch``, ``label`` or ``score`` is missing.
    """

    _test = "anova"

    def __init__(
        self,
        data: Any,
        *,
        batch: str | None = None,
        label: str | None = None,
        score: str | None = None,
        min_shared: int = 10,
        aggregate: str | None = None,
        value: Value = "f",
        stars: bool = False,
        order: Sequence[Any] | None = None,
        figsize: tuple[float, float] | None = None,
        **kw: Any,
    ) -> None:
        if isinstance(data, BatchTestMatrix):
            result = data
        else:
            if batch is None or label is None or score is None:
                raise ValueError(
                    "batch, label and score are needed to compute the ANOVA"
                )
            result = BatchTestMatrix.anova(
                data,
                batch=batch,
                label=label,
                score=score,
                min_shared=min_shared,
                aggregate=aggregate,
            )
        self._init_result(result, value, stars, order, figsize, kw)
