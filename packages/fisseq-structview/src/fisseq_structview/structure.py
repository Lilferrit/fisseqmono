"""Read a protein structure (PDB or mmCIF, optionally gzipped) with gemmi.

`load_structure` returns the file's text (for the viewer) together with the amino-acid residues
of the chains the scores are painted on (by default every copy of the first protein chain, so
a homo-oligomer is painted whole), keyed by author residue number (the numbering the file
prints, which is what scores map onto), and each residue's B-factor. AlphaFold models store pLDDT in the B-factor column;
`Structure.has_plddt` says whether this file looks like one.
"""

import gzip
import logging
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from os import PathLike

import gemmi

logger = logging.getLogger(__name__)

#: File suffixes read as PDB and as mmCIF (a trailing ``.gz`` is allowed on either).
PDB_SUFFIXES = (".pdb", ".ent")
CIF_SUFFIXES = (".cif", ".mmcif")


class StructureError(ValueError):
    """A structure file that can't be read or has no usable protein chain."""


@dataclass(frozen=True)
class Structure:
    """A structure file, ready for the viewer, with the chains the scores are painted on.

    Attributes
    ----------
    path : pathlib.Path
        The file read.
    text : str
        Its (decompressed) contents, passed to the viewer as is.
    fmt : {"pdb", "cif"}
        Its format.
    chain : str
        The primary painted chain (the first of ``painted``).
    chains : tuple[str, ...]
        Every chain with amino-acid residues, in file order.
    residues : dict[int, str]
        The painted chains' amino-acid residues, merged: author residue number -> one-letter
        code (``"X"`` for a modified residue without a standard parent); where chains
        overlap, the first painted chain's.
    bfactors : dict[int, float]
        Mean B-factor of each residue's atoms, merged like ``residues``.
    alphafold : bool
        Whether the file says it is an AlphaFold model.
    painted : tuple[str, ...]
        The chains the scores are painted on, in file order but ``chain`` first.
    matching : tuple[str, ...]
        The chains that can be painted: copies of the same protein (homo-oligomers), in file
        order. Includes every chain of ``painted``.
    chain_residues : dict[str, dict[int, str]]
        Each protein chain's residues, like ``residues``.
    chain_bfactors : dict[str, dict[int, float]]
        Each protein chain's B-factors, like ``bfactors``.
    """

    path: pathlib.Path
    text: str
    fmt: str
    chain: str
    chains: tuple[str, ...]
    residues: dict[int, str]
    bfactors: dict[int, float] = field(repr=False)
    alphafold: bool = False
    painted: tuple[str, ...] = ()
    matching: tuple[str, ...] = ()
    chain_residues: dict[str, dict[int, str]] = field(default_factory=dict, repr=False)
    chain_bfactors: dict[str, dict[int, float]] = field(
        default_factory=dict, repr=False
    )
    #: The chains painted when a selection is empty: what `load_structure` chose.
    default_painted: tuple[str, ...] = ()

    @property
    def has_plddt(self) -> bool:
        """Whether the B-factor column holds pLDDT.

        True for files that say they are AlphaFold models, and for files whose B-factors
        are all within [0, 100], the same for every atom of a residue and not the same for
        every residue (how AlphaFold, ColabFold and ESMFold write pLDDT; a crystal
        structure's B-factors vary by atom, and NMR models often have none, all 0).
        """
        if self.alphafold:
            return True
        values = [b for chain in self.chain_bfactors.values() for b in chain.values()]
        return (
            self._per_residue_bfactors
            and bool(values)
            and max(values) - min(values) > 1e-3
        )

    # Set in load_structure: whether each residue's atoms share one B-factor in [0, 100].
    _per_residue_bfactors: bool = field(default=False, repr=False)

    def with_chains(self, chains: Sequence[str] | None) -> "Structure":
        """Return this structure painted on ``chains`` (those of `matching`; others are dropped).

        ``None`` or no matching chain paints `default_painted`.
        """
        keep = [c for c in self.matching if c in set(chains or ())]
        if not keep:
            keep = list(self.default_painted)
        if tuple(keep) == self.painted:
            return self
        residues, bfactors = _merged(keep, self.chain_residues, self.chain_bfactors)
        return replace(
            self,
            chain=keep[0],
            painted=tuple(keep),
            residues=residues,
            bfactors=bfactors,
        )


def _merged(
    chains: Sequence[str],
    chain_residues: Mapping[str, Mapping[int, str]],
    chain_bfactors: Mapping[str, Mapping[int, float]],
) -> tuple[dict[int, str], dict[int, float]]:
    """``chains``' residues and B-factors in one numbering; the first chain wins overlaps."""
    residues: dict[int, str] = {}
    bfactors: dict[int, float] = {}
    for chain in chains:
        for number, code in chain_residues[chain].items():
            if number not in residues:
                residues[number] = code
                bfactors[number] = chain_bfactors[chain][number]
    order = sorted(residues)
    return {n: residues[n] for n in order}, {n: bfactors[n] for n in order}


#: Two chains are copies of one protein when at least this fraction of the residue numbers
#: they share have the same amino acid ...
MATCH_IDENTITY = 0.9
#: ... and they share at least this many residue numbers (or half the shorter chain's).
MATCH_MIN_SHARED = 10


def same_protein(a: Mapping[int, str], b: Mapping[int, str]) -> bool:
    """Whether two chains' residues (number -> code) are copies of the same protein in the
    same numbering.
    """
    shared = a.keys() & b.keys()
    if not shared or len(shared) < min(MATCH_MIN_SHARED, min(len(a), len(b)) / 2):
        return False
    same = sum(a[n] == b[n] for n in shared)
    return same >= MATCH_IDENTITY * len(shared)


def _format(path: pathlib.Path) -> tuple[str, bool]:
    """``("pdb" | "cif", gzipped)`` from the file name."""
    suffixes = [s.lower() for s in path.suffixes]
    gz = bool(suffixes) and suffixes[-1] == ".gz"
    if gz:
        suffixes = suffixes[:-1]
    suffix = suffixes[-1] if suffixes else ""
    if suffix in PDB_SUFFIXES:
        return "pdb", gz
    if suffix in CIF_SUFFIXES:
        return "cif", gz
    raise StructureError(
        f"Can't tell the format of {path}: expected a name ending in "
        f"{', '.join(PDB_SUFFIXES + CIF_SUFFIXES)} (optionally .gz)"
    )


def _read_text(path: pathlib.Path, gz: bool) -> str:
    try:
        if gz:
            with gzip.open(path, "rt") as f:
                return f.read()
        return path.read_text()
    except FileNotFoundError:
        raise StructureError(f"Structure file not found: {path}") from None
    except (OSError, UnicodeDecodeError) as err:
        raise StructureError(f"Can't read structure file {path}: {err}") from None


def _is_alphafold(text: str, fmt: str) -> bool:
    """AlphaFold DB files carry ``_ma_qa_metric_local`` (mmCIF) or an ALPHAFOLD title line."""
    if fmt == "cif":
        return "_ma_qa_metric_local" in text
    head = "\n".join(text.splitlines()[:50]).upper()
    return "ALPHAFOLD" in head


def _one_letter(name: str) -> str | None:
    """One-letter code of an amino-acid residue name; ``None`` for anything else."""
    info = gemmi.find_tabulated_residue(name)
    if info is None or not info.is_amino_acid():
        return None
    code = info.one_letter_code.upper()
    return code if code.isalpha() and code != " " else "X"


def load_structure(
    path: str | PathLike, chain: str | Sequence[str] | None = None
) -> Structure:
    """Read a structure and pick the chains to paint.

    Parameters
    ----------
    path : str | PathLike
        A ``.pdb``/``.ent`` or ``.cif``/``.mmcif`` file, optionally gzipped.
    chain : str | Sequence[str] | None
        Author chain name(s) to paint, the first one primary. By default, the first chain
        with amino-acid residues and every other copy of that protein (`same_protein`).

    Returns
    -------
    Structure

    Raises
    ------
    StructureError
        If the file is missing, unreadable, not parseable as its format, has no amino-acid
        residues, or has no chain named as in ``chain``.
    """
    path = pathlib.Path(path)
    fmt, gz = _format(path)
    text = _read_text(path, gz)
    try:
        if fmt == "pdb":
            st = gemmi.read_pdb_string(text)
        else:
            st = gemmi.make_structure_from_block(
                gemmi.cif.read_string(text).sole_block()
            )
    except (RuntimeError, ValueError) as err:
        raise StructureError(f"Can't parse {path} as {fmt.upper()}: {err}") from None
    if len(st) == 0:
        raise StructureError(f"{path} has no models (is it a {fmt.upper()} file?)")

    model = st[0]
    chains: dict[str, gemmi.Chain] = {}
    for ch in model:
        if any(_one_letter(res.name) for res in ch) and ch.name not in chains:
            chains[ch.name] = ch
    if not chains:
        raise StructureError(f"{path} has no amino-acid residues")
    requested = [chain] if isinstance(chain, str) else list(chain or ())
    missing = [c for c in requested if c not in chains]
    if missing:
        raise StructureError(
            f"{path} has no protein chain {missing[0]!r}; its chains are {sorted(chains)}"
        )

    chain_residues: dict[str, dict[int, str]] = {}
    chain_bfactors: dict[str, dict[int, float]] = {}
    per_residue = True
    for name, ch in chains.items():
        residues: dict[int, str] = {}
        bfactors: dict[int, float] = {}
        skipped_icodes = 0
        for res in ch:
            code = _one_letter(res.name)
            if code is None:
                continue
            number = res.seqid.num
            if res.seqid.icode.strip() or number in residues:
                skipped_icodes += 1
                continue
            b = [atom.b_iso for atom in res]
            if not b:
                continue
            residues[number] = code
            bfactors[number] = sum(b) / len(b)
            if max(b) - min(b) > 1e-3 or not 0 <= b[0] <= 100:
                per_residue = False
        if skipped_icodes:
            logger.warning(
                "Chain %s of %s: skipped %d residues with insertion codes or repeated "
                "numbers",
                name,
                path,
                skipped_icodes,
            )
        chain_residues[name] = residues
        chain_bfactors[name] = bfactors

    primary = requested[0] if requested else next(iter(chains))
    matching = [
        c
        for c in chains
        if c == primary
        or c in requested
        or same_protein(chain_residues[primary], chain_residues[c])
    ]
    painted = requested or matching
    painted = [primary] + [c for c in matching if c in painted and c != primary]
    residues, bfactors = _merged(painted, chain_residues, chain_bfactors)
    return Structure(
        path=path,
        text=text,
        fmt=fmt,
        chain=primary,
        chains=tuple(chains),
        residues=residues,
        bfactors=bfactors,
        alphafold=_is_alphafold(text, fmt),
        painted=tuple(painted),
        matching=tuple(matching),
        chain_residues=chain_residues,
        chain_bfactors=chain_bfactors,
        default_painted=tuple(painted),
        _per_residue_bfactors=per_residue,
    )
