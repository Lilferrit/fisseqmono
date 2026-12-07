"""The dash-molstar ``data``, ``selection`` and ``focus`` values for a colored structure.

dash-molstar has no color-by-value option. Each color is its own *component* instead: a
uniform-colored cartoon over the residues of that color in every painted chain, faded
(cartoon ``alpha``) for low-confidence residues. Colors are quantized (`colors.N_BINS`), so a
structure needs at most ``2 * (N_BINS + 1)`` components plus one per partner chain.
"""

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from dash_molstar.helpers import (
    create_component,
    get_focus,
    get_selection,
    get_targets,
    parse_molecule,
)
from dash_molstar.utils import Representation, Target

from .colors import MISSING_GRAY, PARTNER_COLORS
from .structure import Structure

#: Cartoon opacity of faded (low-pLDDT) residues.
FADED_ALPHA = 0.2
#: Cartoon opacity of partner chains drawn ``"faint"``.
PARTNER_ALPHA = 0.25
#: How chains the scores aren't painted on are drawn: each in its own `PARTNER_COLORS`
#: tone, all `MISSING_GRAY`, their tone at `PARTNER_ALPHA`, or not at all.
PARTNER_STYLES = ("colored", "gray", "faint", "hidden")


def _cartoon(color: str, alpha: float | None) -> Representation:
    rep = Representation("cartoon", "uniform")
    rep.set_color_params({"value": int(color.lstrip("#"), 16)})
    if alpha is not None:
        rep.set_type_params({"alpha": alpha})
    return rep


def _sticks(color: str) -> Representation:
    rep = Representation("ball-and-stick", "uniform")
    rep.set_color_params({"value": int(color.lstrip("#"), 16)})
    return rep


def partner_colors(structure: Structure) -> dict[str, str]:
    """Each chain the scores aren't painted on -> its `PARTNER_COLORS` tone (by position
    among `Structure.chains`, so a chain keeps its tone whatever is painted).
    """
    return {
        chain: PARTNER_COLORS[i % len(PARTNER_COLORS)]
        for i, chain in enumerate(structure.chains)
        if chain not in structure.painted
    }


def _painted_targets(structure: Structure, residues: Collection[int]) -> list[Target]:
    """``residues`` in every painted chain that has them (one target per chain)."""
    targets = []
    for chain in structure.painted:
        present = sorted(set(residues) & structure.chain_residues[chain].keys())
        if present:
            targets.append(get_targets(chain, present, auth=True))
    return targets


def viewer_data(
    structure: Structure,
    colors: Mapping[int, str],
    faded: Collection[tuple[str, int]] = (),
    *,
    fade_alpha: float = FADED_ALPHA,
    partners: str = "colored",
    markers: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """The viewer's ``data``: ``structure`` as cartoon, the painted chains colored by
    ``colors``.

    Parameters
    ----------
    structure : Structure
    colors : Mapping[int, str]
        Residue number -> hex color, applied to every painted chain; residues not in it
        are `colors.MISSING_GRAY`.
    faded : Collection[tuple[str, int]]
        ``(chain, residue)`` pairs drawn at ``fade_alpha`` opacity.
    partners : str
        How the other chains are drawn: one of `PARTNER_STYLES`.
    markers : Mapping[int, str] | None
        Residue -> hex color of residues also drawn as ball-and-stick (ClinVar sites), on
        every painted chain.
    """
    if partners not in PARTNER_STYLES:
        raise ValueError(f"partners must be one of {PARTNER_STYLES}, not {partners!r}")
    faded = set(faded)
    # (color, faded) -> chain -> residues
    groups: dict[tuple[str, bool], dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for chain in structure.painted:
        for residue in structure.chain_residues[chain]:
            key = (colors.get(residue, MISSING_GRAY), (chain, residue) in faded)
            groups[key][chain].append(residue)
    components = [
        create_component(
            f"{'faded ' if fade else ''}{color}",
            [
                get_targets(chain, residues, auth=True)
                for chain, residues in by_chain.items()
            ],
            _cartoon(color, fade_alpha if fade else None),
        )
        for (color, fade), by_chain in sorted(groups.items())
    ]
    if partners != "hidden":
        components += [
            create_component(
                f"chain {chain}",
                get_targets(chain, auth=True),
                _cartoon(
                    MISSING_GRAY if partners == "gray" else color,
                    PARTNER_ALPHA if partners == "faint" else None,
                ),
            )
            for chain, color in partner_colors(structure).items()
        ]
    by_color: dict[str, list[int]] = defaultdict(list)
    for residue, color in (markers or {}).items():
        if residue in structure.residues:
            by_color[color].append(residue)
    components += [
        create_component(
            f"sites {color}",
            _painted_targets(structure, residues),
            _sticks(color),
        )
        for color, residues in sorted(by_color.items())
    ]
    return parse_molecule(
        structure.text,
        fmt=structure.fmt,
        component=components,
        preset={"kind": "empty"},
    )


def residue_target(structure: Structure, residue: int) -> list[Target]:
    """``residue`` in every painted chain that has it."""
    return _painted_targets(structure, [residue])


def selection(structure: Structure, residue: int | None) -> dict[str, Any]:
    """The viewer's ``selection`` (or ``hover``) value for one residue, in every painted
    chain; ``None`` clears it.
    """
    targets = None if residue is None else residue_target(structure, residue)
    return get_selection(targets or None)


def focus(structure: Structure, residue: int) -> dict[str, Any]:
    """The viewer's ``focus`` value: center the camera on ``residue`` in every painted chain
    (no interaction analysis, so the viewer doesn't write the focus back).
    """
    return get_focus(residue_target(structure, residue), analyse=False)


def frame_painted(structure: Structure) -> dict[str, Any]:
    """The viewer's ``focus`` value that frames every painted chain."""
    return get_focus(
        [get_targets(chain, auth=True) for chain in structure.painted], analyse=False
    )


def focused_residue(
    focus_data: Mapping[str, Any] | None, chains: Sequence[str]
) -> int | None:
    """The residue number of the viewer's ``focus`` (what the user clicked) on one of
    ``chains``, or ``None`` if it is elsewhere or empty.
    """
    if not focus_data:
        return None
    target = Target(dict(focus_data))
    for ch in target.chains:
        if not {ch.auth_name, ch.name} & set(chains):
            continue
        for residue in ch.residues:
            if residue.number is not None:
                return int(residue.number)
    return None
