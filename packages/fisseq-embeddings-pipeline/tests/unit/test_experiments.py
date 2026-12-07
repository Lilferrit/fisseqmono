"""Tests for config/experiments.py -- params.yaml validation and the
per-experiment field routing.

The workflow runs this module as its first task (PLAN_EXPERIMENTS). These
tests pin each validation error and each routing set directly.
"""

from __future__ import annotations

import pytest

from fisseq_embeddings_pipeline.config.experiments import (
    REMOVED_EXPERIMENT_FIELDS,
    REMOVED_PARAMS,
    RENAMED_PARAMS,
    cell_table_overrides,
    hydra_overrides,
    main,
    plan_experiments,
    validate_config,
)


def _wells(stem: str, n: int = 1) -> list[dict]:
    return [
        {
            "celltable": f"/data/{stem}/well{i}_grid.cellprofiler_p.cells_full.csv",
            "celldataset": f"/data/{stem}/well{i}_cell_crops_p_224",
        }
        for i in range(1, n + 1)
    ]


def _entry(stem: str = "expt1", **fields) -> dict:
    return {"batch_stem": stem, "wells": _wells(stem), **fields}


def _config(**overrides):
    """A minimal valid config, with one single-key experiment.

    Carries the feature-selection keys too. They have defaults in
    params.yaml rather than being required-with-no-default like
    pipeline_dir, but validate_config still insists on them being present:
    a config without them is a config params.yaml was never loaded into,
    and every task in the reproducibility chain interpolates them straight
    into a shell command or an output path.
    """
    config = {
        "pipeline_dir": "/data/run1",
        "cell_dino_checkpoint": "/weights/ckpt.pth",
        "experiments": [_entry()],
        "feature_select_types": ["mean", "median", "MAD", "std", "KS", "QQ", "AUROC"],
        "feature_select_types_cp_features": ["median"],
        "feature_select_passthrough_types": [],
        "feature_select_bootstrap_reps": 10,
        "ovwt_cv_mode": "kfold",
        "ovwt_n_folds": 5,
        "publish_mode": "link",
    }
    config.update(overrides)
    return config


# ── validate_config ────────────────────────────────────────────────────────


def test_valid_config_returns_experiments():
    experiments = validate_config(_config())
    assert [e["batch_stem"] for e in experiments] == ["expt1"]


def test_returned_entries_are_copies():
    config = _config()
    returned = validate_config(config)
    returned[0]["batch_stem"] = "mutated"
    assert config["experiments"][0]["batch_stem"] == "expt1"


# ── validate_config: aggregation methods ───────────────────────────────────


def test_unknown_aggregate_method_raises():
    with pytest.raises(ValueError, match="feature_select_types has unrecognized"):
        validate_config(_config(feature_select_types=["median", "nonsense"]))


def test_unknown_passthrough_method_raises():
    with pytest.raises(
        ValueError, match="feature_select_passthrough_types has unrecognized"
    ):
        validate_config(_config(feature_select_passthrough_types=["nope"]))


def test_unknown_cp_features_method_raises():
    with pytest.raises(
        ValueError, match="feature_select_types_cp_features has unrecognized"
    ):
        validate_config(_config(feature_select_types_cp_features=["median", "nope"]))


def test_passthrough_overlapping_aggregate_methods_raises():
    """A method is either reproducibility-filtered or passed through. Both
    would mean blocklisting a column and then re-attaching an unfiltered
    copy of it under the same name."""
    with pytest.raises(ValueError, match="overlaps feature_select_types"):
        validate_config(
            _config(
                feature_select_types=["median", "KS"],
                feature_select_passthrough_types=["KS"],
            )
        )


def test_duplicate_aggregate_method_raises():
    with pytest.raises(ValueError, match="has duplicate entry"):
        validate_config(_config(feature_select_types=["median", "median"]))


def test_empty_aggregate_methods_raises():
    with pytest.raises(ValueError, match="at least one aggregator"):
        validate_config(_config(feature_select_types=[]))


def test_valid_passthrough_selection_is_accepted():
    validate_config(
        _config(
            feature_select_types=["median", "KS"],
            feature_select_passthrough_types=["KSnegLogP", "AUROCnegLogP"],
        )
    )


# ── validate_config: reproducibility knobs ─────────────────────────────────


@pytest.mark.parametrize("reps", [1, 0, -1, None, "ten", True])
def test_bootstrap_reps_below_two_raises(reps):
    """BLOCKLIST medians across replicates -- one replicate is not a
    reproducibility test, it is a single coin flip."""
    with pytest.raises(ValueError, match="feature_select_bootstrap_reps"):
        validate_config(_config(feature_select_bootstrap_reps=reps))


@pytest.mark.parametrize(
    "key", ["feature_select_min_correlation", "reproducibility_min_correlation"]
)
def test_min_correlation_is_ignored_with_a_warning(key, caplog):
    """BLOCKLIST reports median_r only; the threshold is fisseqborn's. Even an invalid
    value is just warned about."""
    with caplog.at_level("WARNING"):
        validate_config(_config(**{key: 1.5}))
    assert f"{key} is ignored" in caplog.text and "--min-correlation" in caplog.text


@pytest.mark.parametrize(
    "key",
    [
        "reproducibility_global_min_batches_ok",
        "global_variant_embeddings_cumulative_variance_explained",
        "global_variant_cp_features_cumulative_variance_explained",
    ],
)
def test_removed_global_params_warn(key, caplog):
    """The global stages moved to fisseqborn; their params are ignored with a warning."""
    with caplog.at_level("WARNING"):
        validate_config(_config(**{key: 2}))
    assert key in caplog.text and "fisseqborn-global" in caplog.text


def test_unset_removed_global_params_dont_warn(caplog):
    with caplog.at_level("WARNING"):
        validate_config(_config(reproducibility_global_min_batches_ok=None))
    assert "fisseqborn-global" not in caplog.text


@pytest.mark.parametrize("key", sorted(REMOVED_EXPERIMENT_FIELDS))
def test_removed_experiment_fields_warn_and_route_nowhere(key, caplog):
    """The starcall run's fields: an older params.yaml still runs, with a
    warning per field, which no stage sees."""
    config = _config(experiments=[_entry(**{key: "/x"})])
    with caplog.at_level("WARNING"):
        (plan,) = plan_experiments(config)
    assert f"experiments[0].{key} is ignored" in caplog.text
    assert key not in plan["cell_table_args"]


@pytest.mark.parametrize("key", sorted(REMOVED_PARAMS))
def test_removed_params_warn(key, caplog):
    with caplog.at_level("WARNING"):
        validate_config(_config(**{key: "x"}))
    assert f"{key} is ignored" in caplog.text


def test_unset_removed_params_dont_warn(caplog):
    with caplog.at_level("WARNING"):
        validate_config(_config(**dict.fromkeys(REMOVED_PARAMS)))
    assert "is ignored" not in caplog.text


def test_bootstrap_reps_from_cli_string_is_accepted():
    """A command-line override (--feature_select_bootstrap_reps 3) arrives as a string."""
    validate_config(_config(feature_select_bootstrap_reps="3"))
    with pytest.raises(ValueError, match="feature_select_bootstrap_reps"):
        validate_config(_config(feature_select_bootstrap_reps="1"))


# ── validate_config: renamed params ────────────────────────────────────────


def test_renamed_params_map_to_the_data_pipelines_names():
    assert RENAMED_PARAMS == {
        "aggregate_methods": "feature_select_types",
        "aggregate_methods_passthrough": "feature_select_passthrough_types",
        "aggregate_methods_cp_features": "feature_select_types_cp_features",
        "reproducibility_bootstrap_reps": "feature_select_bootstrap_reps",
    }


@pytest.mark.parametrize("old, new", sorted(RENAMED_PARAMS.items()))
def test_renamed_params_warn_and_name_the_new_key(old, new, caplog):
    with caplog.at_level("WARNING"):
        validate_config(_config(**{old: ["median"] if "methods" in old else 3}))
    assert f"{old} is ignored" in caplog.text and new in caplog.text


def test_renamed_params_are_ignored_not_validated(caplog):
    """The run uses the new key's value: an old key's invalid value is not an error,
    and an old key does not stand in for a missing new one."""
    with caplog.at_level("WARNING"):
        validate_config(
            _config(aggregate_methods=["nonsense"], reproducibility_bootstrap_reps=1)
        )
    config = _config(reproducibility_bootstrap_reps=10)
    del config["feature_select_bootstrap_reps"]
    with pytest.raises(ValueError, match="feature_select_bootstrap_reps"):
        validate_config(config)


def test_unset_renamed_params_dont_warn(caplog):
    with caplog.at_level("WARNING"):
        validate_config(_config(aggregate_methods=None))
    assert "is ignored" not in caplog.text


# ── validate_config: OVWT cross-validation ─────────────────────────────────


@pytest.mark.parametrize("mode", ["leave_one_barcode_out", "KFOLD", "", None])
def test_unknown_ovwt_cv_mode_raises(mode):
    """The pre-rename "leave_one_barcode_out" is rejected, not silently
    treated as k-fold."""
    with pytest.raises(ValueError, match="ovwt_cv_mode"):
        validate_config(_config(ovwt_cv_mode=mode))


@pytest.mark.parametrize("mode", ["kfold", "barcode_holdout"])
def test_ovwt_cv_modes_are_accepted(mode):
    validate_config(_config(ovwt_cv_mode=mode, ovwt_n_folds=3))


@pytest.mark.parametrize("n", [None, "null", ""])
def test_null_ovwt_n_folds_requires_barcode_holdout(n):
    """null means one fold per barcode -- k-fold has no barcode count to
    fall back on."""
    with pytest.raises(ValueError, match="only valid with ovwt_cv_mode"):
        validate_config(_config(ovwt_cv_mode="kfold", ovwt_n_folds=n))
    validate_config(_config(ovwt_cv_mode="barcode_holdout", ovwt_n_folds=n))


@pytest.mark.parametrize("n", [1, 0, -3, "1"])
def test_ovwt_n_folds_below_two_raises(n):
    for mode in ("kfold", "barcode_holdout"):
        with pytest.raises(ValueError, match="at least 2"):
            validate_config(_config(ovwt_cv_mode=mode, ovwt_n_folds=n))


@pytest.mark.parametrize("n", ["five", 2.5, True])
def test_non_integer_ovwt_n_folds_raises(n):
    with pytest.raises(ValueError, match="integer or null"):
        validate_config(_config(ovwt_n_folds=n))


def test_string_ovwt_n_folds_from_cli_is_accepted():
    """A command-line override arrives as a string."""
    validate_config(_config(ovwt_n_folds="4"))


def test_missing_pipeline_dir_raises():
    with pytest.raises(ValueError, match="pipeline_dir is required"):
        validate_config(_config(pipeline_dir=None))


def test_missing_checkpoint_raises():
    with pytest.raises(ValueError, match="cell_dino_checkpoint is required"):
        validate_config(_config(cell_dino_checkpoint=None))


@pytest.mark.parametrize("experiments", [[], None, {"batch_stem": "x"}])
def test_empty_or_non_list_experiments_raises(experiments):
    with pytest.raises(ValueError, match="must be a non-empty list"):
        validate_config(_config(experiments=experiments))


def test_non_map_entry_raises():
    with pytest.raises(ValueError, match=r"experiments\[0\] must be a map, got str"):
        validate_config(_config(experiments=["expt1"]))


@pytest.mark.parametrize("batch_stem", [None, "", "   ", 7])
def test_missing_or_blank_batch_stem_raises(batch_stem):
    entry = {} if batch_stem is None else {"batch_stem": batch_stem}
    with pytest.raises(ValueError, match="missing a required, non-empty 'batch_stem'"):
        validate_config(_config(experiments=[entry]))


def test_non_boolean_cp_features_raises():
    with pytest.raises(ValueError, match="cp_features must be a boolean"):
        validate_config(_config(experiments=[_entry(cp_features="yes")]))


def test_duplicate_batch_stems_raise():
    with pytest.raises(ValueError, match="duplicate batch_stem value\\(s\\): expt1"):
        validate_config(_config(experiments=[_entry(), _entry()]))


def test_unknown_entry_field_raises():
    with pytest.raises(
        ValueError, match=r"experiments\[0\] has unknown field\(s\): welz"
    ):
        validate_config(_config(experiments=[_entry(welz=[])]))


# ── wells ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("wells", [None, [], {"celltable": "t", "celldataset": "d"}])
def test_wells_must_be_a_non_empty_list(wells):
    entry = {"batch_stem": "expt1"} if wells is None else _entry(wells=wells)
    with pytest.raises(
        ValueError, match=r"experiments\[0\]\.wells must be a non-empty list"
    ):
        validate_config(_config(experiments=[entry]))


def test_old_style_well_names_raise_with_the_new_form():
    """wells used to name starcall's wells; now each is a celltable and a
    celldataset."""
    with pytest.raises(ValueError, match="no longer names starcall wells") as err:
        validate_config(_config(experiments=[_entry(wells=["well1", "well2"])]))
    assert "celldataset:" in str(err.value)


@pytest.mark.parametrize(
    "well",
    [
        {"celltable": "/t.csv"},
        {"celltable": "/t.csv", "celldataset": "/d", "well": "well1"},
        {"cell_table": "/t.csv", "celldataset": "/d"},
    ],
)
def test_each_well_has_exactly_a_celltable_and_a_celldataset(well):
    with pytest.raises(
        ValueError, match="exactly the fields celltable and celldataset"
    ):
        validate_config(_config(experiments=[_entry(wells=[well])]))


@pytest.mark.parametrize("path", ["", "  ", None, 3])
def test_well_paths_must_be_non_empty(path):
    well = {"celltable": "/t.csv", "celldataset": path}
    with pytest.raises(
        ValueError, match=r"wells\[0\]\.celldataset must be a non-empty path"
    ):
        validate_config(_config(experiments=[_entry(wells=[well])]))


def test_a_path_given_twice_in_an_experiment_raises():
    wells = _wells("expt1", 2)
    wells[1]["celldataset"] = wells[0]["celldataset"]
    with pytest.raises(ValueError, match=r"wells\[1\]\.celldataset .* is already"):
        validate_config(_config(experiments=[_entry(wells=wells)]))


def test_wells_are_checked_per_experiment():
    """Two experiments each with a well1: fine, each checks only its own paths."""
    validate_config(_config(experiments=[_entry("a"), _entry("b")]))


# ── routing ────────────────────────────────────────────────────────────────


def test_cell_table_overrides_carry_cp_features_and_the_table_fields():
    entry = _entry(
        cp_features=True,
        barcode_col_name="bc",
        wt_label="silent",
        feature_pattern=r"^Cells_\w+$",
    )
    assert cell_table_overrides(entry) == {
        "cp_features": True,
        "barcode_col_name": "bc",
        "feature_pattern": r"^Cells_\w+$",
        "wt_label": "silent",
    }
    assert cell_table_overrides(_entry()) == {"cp_features": False}


@pytest.mark.parametrize("key", ["barcode_col_name", "wt_label", "feature_pattern"])
@pytest.mark.parametrize("value", ["", 3])
def test_cell_table_fields_must_be_non_empty_strings(key, value):
    with pytest.raises(
        ValueError, match=f"experiments\\[0\\]\\.{key} must be a non-empty string"
    ):
        validate_config(_config(experiments=[_entry(**{key: value})]))


def test_a_null_feature_pattern_is_the_default():
    validate_config(_config(experiments=[_entry(feature_pattern=None)]))


# ── hydra_overrides ────────────────────────────────────────────────────────


def test_hydra_overrides_quotes_strings_for_hydra_and_the_shell():
    """A string stays a string (``null``, a number) and a regex keeps its
    characters, through the shell and Hydra's parser alike."""
    import shlex

    from hydra.core.override_parser.overrides_parser import OverridesParser

    values = {
        "feature_pattern": r"^(Mean_)?Cells_\d+_(a|b)$",
        "wt_label": "null",
        "barcode_col_name": "it's",
        "aa_changes_col_name": "trailing\\",
    }
    parser = OverridesParser.create()
    tokens = shlex.split(hydra_overrides(values))
    assert {o.key_or_group: o.value() for o in parser.parse_overrides(tokens)} == values


def test_hydra_overrides_renders_scalars_and_lists():
    assert hydra_overrides({"n": 224, "wells": ["w1", "w2"]}) == "n=224 'wells=[w1,w2]'"


def test_hydra_overrides_lowercases_booleans():
    # Hydra/YAML spell these lowercase; Python's str(True) does not.
    assert hydra_overrides({"cp_features": True}) == "cp_features=true"
    assert hydra_overrides({"cp_features": False}) == "cp_features=false"


def test_hydra_overrides_empty_mapping_is_empty_string():
    assert hydra_overrides({}) == ""


@pytest.mark.parametrize("mode", ["link", "copy"])
def test_publish_mode_accepts_link_or_copy(mode):
    validate_config(_config(publish_mode=mode))


@pytest.mark.parametrize("mode", [None, "symlink", "rellink", "move", "Link"])
def test_publish_mode_rejects_anything_else(mode):
    with pytest.raises(ValueError, match="publish_mode must be"):
        validate_config(_config(publish_mode=mode))


# ── plan_experiments / main ────────────────────────────────────────────────


def test_plan_experiments_renders_each_experiment():
    config = _config(
        experiments=[
            _entry(
                "expt1",
                wells=_wells("expt1", 2),
                cp_features=True,
                barcode_col_name="bc",
            ),
            _entry("expt2"),
        ],
    )
    plans = plan_experiments(config)

    assert [p["batch_stem"] for p in plans] == ["expt1", "expt2"]
    first = plans[0]
    assert first["cp_features"] is True and plans[1]["cp_features"] is False
    assert first["wells"] == _wells("expt1", 2)
    assert first["cell_table_args"] == hydra_overrides(
        {"cp_features": True, "barcode_col_name": "bc"}
    )
    assert plans[1]["cell_table_args"] == "cp_features=false"
    assert set(first) == {"batch_stem", "cp_features", "wells", "cell_table_args"}


def test_main_writes_plans_and_reports_validation_errors(tmp_path, capsys):
    import json

    params = tmp_path / "params.json"
    out = tmp_path / "plans.json"
    params.write_text(json.dumps(_config()))
    assert main([str(params), str(out)]) == 0
    assert json.loads(out.read_text())[0]["batch_stem"] == "expt1"

    params.write_text(json.dumps(_config(pipeline_dir=None)))
    assert main([str(params), str(tmp_path / "never.json")]) == 1
    assert "ERROR: pipeline_dir is required" in capsys.readouterr().err
    assert not (tmp_path / "never.json").exists()
