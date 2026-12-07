"""Validation and per-experiment field routing for ``params.yaml``.

The workflow's first task (``PLAN_EXPERIMENTS``, ``modules/local/
plan_experiments``) runs this module's :func:`main` over the run's params,
serialized to JSON, and gets back one plan per experiment: its wells and
BUILD_CELL_TABLE's Hydra override string, already rendered. Keeping
validation and routing here rather than in Groovy keeps it unit-testable, and running it as
a task (not at workflow parse time) runs it inside the pipeline image.

An experiment is a ``batch_stem`` and its ``wells:``, each well a
``celltable`` (starcall's ``cells_full.csv`` for it) and a ``celldataset``
(the directory of its WebDataset shards, ``cell_dataset.py``). Every other
field of an entry (:data:`CELL_TABLE_FIELDS`, plus ``cp_features``) routes to
BUILD_CELL_TABLE, the only stage that reads the cell tables. A field this
module doesn't know is an error; a field of the removed starcall run
(:data:`REMOVED_EXPERIMENT_FIELDS`) is warned about and ignored.
"""

import argparse
import json
import logging
import re
import shlex
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

#: An entry's optional fields routed to BUILD_CELL_TABLE: the cell tables'
#: feature regex, genotype column names and wildtype label.
CELL_TABLE_FIELDS = frozenset(
    {
        "feature_pattern",
        "barcode_col_name",
        "aa_changes_col_name",
        "edit_distance_col_name",
        "wt_label",
    }
)

#: Every field an ``experiments:`` entry may set.
EXPERIMENT_FIELDS = (
    frozenset({"batch_stem", "wells", "cp_features"}) | CELL_TABLE_FIELDS
)

#: The two fields of a ``wells:`` entry.
WELL_FIELDS = ("celltable", "celldataset")

_WELLS_EXAMPLE = (
    "wells:\n"
    "  - celltable: /data/output/well1_grid.cellprofiler_X.cells_full.csv\n"
    "    celldataset: /data/output/well1_cell_crops_X_224/"
)

_STARCALL_RUN_REMOVED = (
    "the pipeline no longer runs starcall-workflow; it reads each well's cell "
    "table and cell dataset from the experiment's wells: list"
)

#: Per-experiment fields that no longer do anything, and why. Each is
#: warned about and routed nowhere.
REMOVED_EXPERIMENT_FIELDS = {
    **dict.fromkeys(
        (
            "starcall_workflow_dir",
            "phenotyping_dir",
            "segmentation_dir",
            "sequencing_dir",
            "segmentation_type",
            "use_corrected",
            "sequencing_reads_params",
            "cellprofiler_pipeline",
            "cellprofiler_cycle",
            "grid_size",
        ),
        _STARCALL_RUN_REMOVED,
    ),
    "window": (
        "the crop size is the cell dataset's own (starcall's crop_size); "
        "cell_dino_crop_size must match it"
    ),
    "shard_max_size": "starcall-workflow shards the cell dataset",
    "shard_size": "starcall-workflow shards the cell dataset",
}

_MIN_CORRELATION_REMOVED = (
    "the pipeline reports each feature's median_r and applies no threshold; pass "
    "--min-correlation to fisseqborn-global (or Blocklists.rethreshold)"
)

#: Global parameters that no longer do anything, and why. Each is warned about when set.
REMOVED_PARAMS = {
    **dict.fromkeys(
        (
            "snakemake_cores",
            "starcall_retries",
            "build_cell_images_max_forks",
            "starcall_profile",
            "starcall_job_image",
            "starcall_container_bin",
            "starcall_job_binds",
            "snakemake_cache_dir",
            "starcall_gpu",
            "cellprofiler_pipeline",
            "cellprofiler_cycle",
        ),
        _STARCALL_RUN_REMOVED,
    ),
    "window": REMOVED_EXPERIMENT_FIELDS["window"],
    "shard_max_size": REMOVED_EXPERIMENT_FIELDS["shard_max_size"],
    "shard_size": REMOVED_EXPERIMENT_FIELDS["shard_size"],
    "feature_select_min_correlation": _MIN_CORRELATION_REMOVED,
    "reproducibility_min_correlation": _MIN_CORRELATION_REMOVED,
}


def validate_config(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """
    Validate a loaded ``params.yaml`` and return its ``experiments`` list.

    Fails fast with a specific message for each required param with no default, instead
    of a missing-key error deep inside a task. Removed and renamed params only log a
    warning.

    Parameters
    ----------
    config : Mapping[str, Any]
        The run's params (``params.yaml`` plus any command-line overrides).

    Returns
    -------
    list[dict]
        The validated ``experiments`` list, unchanged.

    Raises
    ------
    ValueError
        If ``pipeline_dir`` or ``cell_dino_checkpoint`` is unset, if
        ``experiments`` is missing/empty/not a list, if any entry is not a
        mapping, if any entry lacks a non-blank string ``batch_stem``, has
        a field this module doesn't know or ``wells`` that
        :func:`_validate_wells` rejects, if any entry's ``cp_features`` is
        not a boolean, if two entries
        share a ``batch_stem``, if ``feature_select_types`` /
        ``feature_select_passthrough_types`` name an unknown aggregator or
        overlap each other, if ``feature_select_bootstrap_reps`` is
        below 2, if ``ovwt_cv_mode`` / ``ovwt_n_folds`` are invalid, or if
        ``publish_mode`` is not ``link`` or ``copy``.
    """
    if config.get("pipeline_dir") is None:
        raise ValueError("pipeline_dir is required (--pipeline_dir ...).")
    if config.get("cell_dino_checkpoint") is None:
        raise ValueError(
            "cell_dino_checkpoint is required (path to a Cell-DINO .pth checkpoint)."
        )

    experiments = config.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError(
            "experiments must be a non-empty list of experiment maps (see params.yaml)."
        )

    for i, entry in enumerate(experiments):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"experiments[{i}] must be a map, got {type(entry).__name__}."
            )
        batch_stem = entry.get("batch_stem")
        if not isinstance(batch_stem, str) or not batch_stem.strip():
            raise ValueError(
                f"experiments[{i}] is missing a required, non-empty 'batch_stem' field."
            )
        if "cp_features" in entry and not isinstance(entry["cp_features"], bool):
            raise ValueError(
                f"experiments[{i}].cp_features must be a boolean (true/false), "
                f"got {type(entry['cp_features']).__name__}."
            )
        _warn_removed_experiment_fields(i, entry)
        unknown = sorted(
            set(entry) - EXPERIMENT_FIELDS - REMOVED_EXPERIMENT_FIELDS.keys()
        )
        if unknown:
            raise ValueError(
                f"experiments[{i}] has unknown field(s): {', '.join(unknown)}. "
                f"Allowed: {', '.join(sorted(EXPERIMENT_FIELDS))}."
            )
        for key in sorted(CELL_TABLE_FIELDS & set(entry)):
            value = entry[key]
            if key != "feature_pattern" or value is not None:
                if not isinstance(value, str) or not value:
                    raise ValueError(
                        f"experiments[{i}].{key} must be a non-empty string, "
                        f"got {value!r}."
                    )
        _validate_wells(i, entry.get("wells"))

    stems = [entry["batch_stem"] for entry in experiments]
    duplicates = sorted({s for s in stems if stems.count(s) > 1})
    if duplicates:
        raise ValueError(
            f"experiments has duplicate batch_stem value(s): {', '.join(duplicates)}. "
            "Every experiment's batch_stem must be unique."
        )

    _validate_aggregate_methods(config)
    _validate_reproducibility(config)
    _warn_removed_global_params(config)
    _warn_renamed_params(config)
    _warn_removed_params(config)
    _validate_ovwt(config)
    _validate_publish_mode(config)

    return [dict(entry) for entry in experiments]


def _validate_wells(i: int, wells: Any) -> None:
    """
    Check one entry's ``wells``: a non-empty list of maps, each with exactly
    :data:`WELL_FIELDS`, as non-blank strings, and no path given twice.
    """
    where = f"experiments[{i}].wells"
    if not isinstance(wells, list) or not wells:
        raise ValueError(
            f"{where} must be a non-empty list of wells, each with a celltable and "
            f"a celldataset, e.g.\n{_WELLS_EXAMPLE}"
        )
    seen: Dict[str, str] = {}
    for j, well in enumerate(wells):
        if not isinstance(well, Mapping):
            raise ValueError(
                f"{where}[{j}] must be a map of celltable and celldataset, got "
                f"{well!r}. wells no longer names starcall wells; it lists each "
                f"well's own files, e.g.\n{_WELLS_EXAMPLE}"
            )
        if set(well) != set(WELL_FIELDS):
            raise ValueError(
                f"{where}[{j}] must have exactly the fields "
                f"{' and '.join(WELL_FIELDS)}, got {', '.join(map(str, well)) or 'none'}."
            )
        for key in WELL_FIELDS:
            path = well[key]
            if not isinstance(path, str) or not path.strip():
                raise ValueError(
                    f"{where}[{j}].{key} must be a non-empty path, got {path!r}."
                )
            if path in seen:
                raise ValueError(
                    f"{where}[{j}].{key} {path!r} is already this experiment's "
                    f"{seen[path]}: each well has its own celltable and celldataset."
                )
            seen[path] = f"{where}[{j}].{key}"


def _validate_aggregate_methods(config: Mapping[str, Any]) -> None:
    """
    Check both aggregator lists name real aggregators and stay disjoint.

    The names are interpolated into task scripts and publish paths, so a bad entry would
    otherwise fail at the shell level deep in the fan-out, before any Python validation.
    """
    from fisseq_common.stages.aggregate import _AGGREGATORS

    known = sorted(_AGGREGATORS)
    lists = {
        "feature_select_types": config.get("feature_select_types") or [],
        "feature_select_types_cp_features": config.get(
            "feature_select_types_cp_features"
        )
        or [],
        "feature_select_passthrough_types": config.get(
            "feature_select_passthrough_types"
        )
        or [],
    }
    for key, value in lists.items():
        if not isinstance(value, list):
            raise ValueError(
                f"{key} must be a list of aggregator names, got {value!r}."
            )
        unknown = sorted(set(value) - set(known))
        if unknown:
            raise ValueError(
                f"{key} has unrecognized entry/entries: {', '.join(unknown)}. "
                f"Choose from: {', '.join(known)}."
            )
        duplicates = sorted({m for m in value if value.count(m) > 1})
        if duplicates:
            raise ValueError(
                f"{key} has duplicate entry/entries: {', '.join(duplicates)}."
            )

    if not lists["feature_select_types"]:
        raise ValueError("feature_select_types must name at least one aggregator.")

    overlap = sorted(
        set(lists["feature_select_types"])
        & set(lists["feature_select_passthrough_types"])
    )
    if overlap:
        raise ValueError(
            "feature_select_passthrough_types overlaps feature_select_types: "
            f"{', '.join(overlap)}. A method is either reproducibility-filtered "
            "or passed through, never both."
        )


def _validate_reproducibility(config: Mapping[str, Any]) -> None:
    """
    Check the reproducibility-filtering knobs.

    ``feature_select_bootstrap_reps`` must be at least 2: BLOCKLIST takes
    a median across replicates, and a median of one value is that value --
    a single replicate would make the whole verdict hostage to one random
    split.
    """
    reps = config.get("feature_select_bootstrap_reps")
    # A command-line override (--feature_select_bootstrap_reps 3) arrives as a string.
    if isinstance(reps, str) and reps.strip().isdigit():
        reps = int(reps)
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 2:
        raise ValueError(
            "feature_select_bootstrap_reps must be an integer >= 2 (got "
            f"{reps!r}); BLOCKLIST medians across replicates, so one "
            "replicate is not a reproducibility test."
        )


#: Parameters of the removed cross-experiment (global) stages, and the ``fisseqborn-global``
#: option that replaces each. Still accepted, with a warning.
REMOVED_GLOBAL_PARAMS = {
    "reproducibility_global_min_batches_ok": "--min-batches",
    "global_variant_embeddings_cumulative_variance_explained": "--cumulative-variance-explained",
    "global_variant_cp_features_cumulative_variance_explained": "--cumulative-variance-explained",
}


def _warn_removed_experiment_fields(i: int, entry: Mapping[str, Any]) -> None:
    """Warn about each set field of :data:`REMOVED_EXPERIMENT_FIELDS`."""
    for key, reason in REMOVED_EXPERIMENT_FIELDS.items():
        if key in entry:
            logging.warning("experiments[%d].%s is ignored: %s.", i, key, reason)


def _warn_removed_global_params(config: Mapping[str, Any]) -> None:
    """Warn about each set parameter of the removed global stages: the pipeline no longer
    aggregates across experiments; ``fisseqborn-global`` does.
    """
    for key, option in REMOVED_GLOBAL_PARAMS.items():
        if config.get(key) is not None:
            logging.warning(
                "%s is ignored: the pipeline no longer aggregates across experiments. Run "
                "`fisseqborn-global <pipeline_dir> --out <dir> %s ...` instead.",
                key,
                option,
            )


#: Parameters renamed to fisseq-data-pipeline's names, and their new names. Still accepted
#: (and ignored), with a warning: the run uses the new key's value.
RENAMED_PARAMS = {
    "aggregate_methods": "feature_select_types",
    "aggregate_methods_passthrough": "feature_select_passthrough_types",
    "aggregate_methods_cp_features": "feature_select_types_cp_features",
    "reproducibility_bootstrap_reps": "feature_select_bootstrap_reps",
}


def _warn_removed_params(config: Mapping[str, Any]) -> None:
    """Warn about each set parameter of :data:`REMOVED_PARAMS`."""
    for key, reason in REMOVED_PARAMS.items():
        if config.get(key) is not None:
            logging.warning("%s is ignored: %s.", key, reason)


def _warn_renamed_params(config: Mapping[str, Any]) -> None:
    """Warn about each set parameter that now has fisseq-data-pipeline's name."""
    for key, new in RENAMED_PARAMS.items():
        if config.get(key) is not None:
            logging.warning(
                "%s is ignored: it was renamed %s (set that instead).", key, new
            )


def _validate_ovwt(config: Mapping[str, Any]) -> None:
    """
    Check ``ovwt_cv_mode`` and ``ovwt_n_folds``, mirroring
    :func:`fisseq_common.stages.ovwt.ovwt_batchwise`'s own guards.

    Both OVWT tasks carry ``errorStrategy 'ignore'``, so a bad value caught only inside
    ``ovwt_batchwise`` would silently drop every experiment's scores; checking here fails
    the run before any task is submitted.

    ``ovwt_n_folds`` may arrive as a string from a command-line override
    (``--ovwt_n_folds null``), so ``"null"``/blank and digit strings are
    understood as well as real ``None``/integers.
    """
    from fisseq_common.stages.ovwt import CV_MODE_BARCODE_HOLDOUT, CV_MODES

    cv_mode = config.get("ovwt_cv_mode")
    if cv_mode not in CV_MODES:
        raise ValueError(
            f"ovwt_cv_mode must be one of {', '.join(CV_MODES)}, got {cv_mode!r}."
        )

    raw = config.get("ovwt_n_folds")
    if raw is None or (isinstance(raw, str) and raw.strip() in ("", "null")):
        n_folds = None
    elif isinstance(raw, int) and not isinstance(raw, bool):
        n_folds = raw
    elif isinstance(raw, str) and raw.strip().lstrip("-").isdigit():
        n_folds = int(raw)
    else:
        raise ValueError(f"ovwt_n_folds must be an integer or null, got {raw!r}.")

    if n_folds is None and cv_mode != CV_MODE_BARCODE_HOLDOUT:
        raise ValueError(
            "ovwt_n_folds = null (one fold per barcode) is only valid with "
            f"ovwt_cv_mode = {CV_MODE_BARCODE_HOLDOUT!r}, not {cv_mode!r}."
        )
    if n_folds is not None and n_folds < 2:
        raise ValueError(f"ovwt_n_folds must be at least 2, got {n_folds}.")


def _validate_publish_mode(config: Mapping[str, Any]) -> None:
    """``publish_mode`` is every publishDir's ``mode``. Unset, Nextflow would
    publish symlinks into ``work/``, which break once ``work/`` is cleaned.
    """
    mode = config.get("publish_mode")
    if mode not in ("link", "copy"):
        raise ValueError(f"publish_mode must be 'link' or 'copy', got {mode!r}.")


def cell_table_overrides(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """
    BUILD_CELL_TABLE's Hydra overrides for one experiment, beyond its wells
    (which the workflow stages and passes itself): ``cp_features`` and
    whichever :data:`CELL_TABLE_FIELDS` the entry sets.

    Parameters
    ----------
    entry : Mapping[str, Any]
        One validated ``experiments:`` entry.
    """
    overrides: Dict[str, Any] = {"cp_features": bool(entry.get("cp_features", False))}
    overrides.update({k: entry[k] for k in sorted(CELL_TABLE_FIELDS) if k in entry})
    return overrides


def _hydra_string(value: str) -> str:
    """``value`` as a single-quoted Hydra string. Hydra unescapes a run of
    backslashes only before a quote or at the end, so only those are
    doubled: a regex's ``\\d`` reaches the stage as written.
    """
    escaped = re.sub(
        r"(\\*)('|$)",
        lambda m: m.group(1) * 2 + ("\\'" if m.group(2) else ""),
        value,
    )
    return f"'{escaped}'"


def hydra_overrides(mapping: Mapping[str, Any]) -> str:
    """
    Render a mapping as a space-separated Hydra CLI override string, safe to
    paste into a shell command line.

    Strings are quoted for Hydra (:func:`_hydra_string`: a value such as
    ``null`` or ``1`` stays a string, and a regex keeps its characters) and
    then for the shell. Lists become Hydra's bracket syntax; booleans are
    lowercased to match YAML/Hydra spelling (Python's ``True`` is not a valid
    Hydra boolean), and ``None`` is ``null``.

    Parameters
    ----------
    mapping : Mapping[str, Any]
        Override names to values.

    Examples
    --------
    >>> hydra_overrides({"cp_features": True, "wt_label": "silent"})
    "cp_features=true 'wt_label='\"'\"'silent'\"'\"''"
    """
    parts = []
    for key, value in mapping.items():
        if isinstance(value, (list, tuple)):
            joined = ",".join(str(v) for v in value)
            token = f"{key}=[{joined}]"
        elif isinstance(value, bool):
            token = f"{key}={str(value).lower()}"
        elif value is None:
            token = f"{key}=null"
        elif isinstance(value, str):
            token = f"{key}={_hydra_string(value)}"
        else:
            token = f"{key}={value}"
        parts.append(shlex.quote(token))
    return " ".join(parts)


def plan_experiments(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """
    Validate ``config`` and render each experiment's plan.

    Parameters
    ----------
    config : Mapping[str, Any]
        The run's params, as for :func:`validate_config`.

    Raises
    ------
    ValueError
        Whatever :func:`validate_config` raises.

    Returns
    -------
    list[dict]
        One dict per experiment, in ``experiments:`` order: ``batch_stem``,
        ``cp_features`` (bool), ``wells`` (the entry's list of
        ``{celltable, celldataset}``) and ``cell_table_args``, the Hydra
        override string for BUILD_CELL_TABLE
        (:func:`cell_table_overrides`).
    """
    return [
        {
            "batch_stem": entry["batch_stem"],
            "cp_features": bool(entry.get("cp_features", False)),
            "wells": [
                {key: well[key] for key in WELL_FIELDS} for well in entry["wells"]
            ],
            "cell_table_args": hydra_overrides(cell_table_overrides(entry)),
        }
        for entry in validate_config(config)
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m fisseq_embeddings_pipeline.config.experiments PARAMS OUT``.

    Reads the run's params as JSON, writes the plan list (see
    :func:`plan_experiments`) as JSON. A validation failure prints just its
    message and exits 1, so it reads cleanly in the Nextflow task log.

    Parameters
    ----------
    argv : Sequence[str] or None
        Command-line arguments (``params_json``, ``output_json``); ``None`` reads
        ``sys.argv``.

    Returns
    -------
    int
        Exit code: ``0`` on success, ``1`` if validation failed.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("params_json", help="The run's params, as JSON.")
    parser.add_argument("output_json", help="Where to write the experiment plans.")
    args = parser.parse_args(argv)

    with open(args.params_json) as f:
        config = json.load(f)
    try:
        plans = plan_experiments(config)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    with open(args.output_json, "w") as f:
        json.dump(plans, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
