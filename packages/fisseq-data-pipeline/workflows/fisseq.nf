nextflow.enable.dsl = 2

// FisseqPipeline: the single end-to-end DAG.
//
//   INPUT -> QC_FILTER -> NORMALIZE
//                            |
//                            +-> OVWT_BATCHWISE (per experiment, gated by
//                            |     params.run_ovwt)
//                            |
//                            +-> stage-1 aggregates (per experiment, gated by
//                            |     params.run_aggregate)
//                            |     `-> bootstrap feature selection (per experiment,
//                            |           gated by params.run_feature_selection)
//                            |
//                            `-> ComBat across experiments (gated by params.run_combat):
//                                  stage-1 aggregates -> COMBAT_FEATURES (needs
//                                  run_aggregate), OVWT_BATCHWISE -> COMBAT_OVWT, one table each
//
// Every output but ComBat's is per experiment. Other cross-experiment aggregation (combining
// blocklists, medians across experiments) is left to the downstream fisseqborn package,
// which reads these published outputs.
//
// Experiments are declared as a list of maps under `experiments:` in
// params.yaml (loaded with -params-file); there is no <pipeline_dir>/configs/
// directory and no per-experiment override of arbitrary pipeline params. Each
// entry carries only batch_stem, input_paths, and the optional INPUT-stage fields, which fall back to their
// pipeline-wide defaults when omitted. Every other parameter -- including
// every run gate and the single params.random_seed -- is pipeline-wide.

// Shared modules (one copy for both pipelines) live in fisseq-common's nextflow/ directory;
// this pipeline's per-process settings for them are in conf/modules.config.
include { INPUT                  } from '../modules/local/input'
include { QC_FILTER              } from '../../fisseq-common/nextflow/modules/local/qc_filter/main'
include { FILTER as NORMALIZE    } from '../../fisseq-common/nextflow/modules/local/filter/main'
include { OVWT_BATCHWISE         } from '../../fisseq-common/nextflow/modules/local/ovwt_batchwise/main'
include { AGGREGATE               as AGGREGATE_FEATURE_TYPE_BATCHWISE  } from '../../fisseq-common/nextflow/modules/local/aggregate/main'
include { AGGREGATE               as AGGREGATE_FEATURE_TYPE_PASSTHROUGH } from '../../fisseq-common/nextflow/modules/local/aggregate/main'
include { GENERATE_SPLIT          as GENERATE_SPLIT_BATCHWISE          } from '../../fisseq-common/nextflow/modules/local/generate_split/main'
include { AGGREGATE               as AGGREGATE_HALF_BATCHWISE          } from '../../fisseq-common/nextflow/modules/local/aggregate/main'
include { CORRELATE_FEATURES      as CORRELATE_FEATURES_BATCHWISE      } from '../../fisseq-common/nextflow/modules/local/correlate_features/main'
include { BLOCKLIST               as BLOCKLIST_BATCHWISE               } from '../../fisseq-common/nextflow/modules/local/blocklist/main'
include { COMBINE_BLOCKLISTS      as COMBINE_BLOCKLISTS_BATCHWISE      } from '../../fisseq-common/nextflow/modules/local/combine_blocklists/main'
include { FINALIZE_FEATURE_SELECT as FINALIZE_FEATURE_SELECT_BATCHWISE } from '../../fisseq-common/nextflow/modules/local/finalize_feature_select/main'
include { COMBAT_FEATURES                                              } from '../../fisseq-common/nextflow/modules/local/combat_features/main'
include { COMBAT_OVWT                                                  } from '../../fisseq-common/nextflow/modules/local/combat_ovwt/main'
include { gatherBatches                                                } from '../../fisseq-common/nextflow/modules/local/functions'

// The only keys an `experiments:` entry may carry. Anything else is a typo
// or an attempt to set a pipeline-wide param per experiment -- both are
// rejected with a clear message rather than silently ignored. A function, not
// a top-level `def` binding: DSL2 forbids bare statements at script scope.
def experimentKeys() {
    [
        'batch_stem',
        'input_paths',
        'feature_allowlist_file',
        'feature_blocklist_file',
        'feature_pattern',
        'barcode_col',
        'aa_changes_col',
        'edit_distance_col',
        'wt_label',
    ] as Set
}

// Every key of aggregate.py's _AGGREGATORS registry -- the only legal entries
// of params.feature_select_types. Kept in step with the Python side by
// tests/unit/test_nextflow_params.py, which parses this function and asserts it
// matches _AGGREGATORS exactly.
//
// This list has to exist here because the value is interpolated straight into
// AGGREGATE_FEATURE_TYPE / AGGREGATE_HALF's shell script. aggregate() does
// raise a clear "Unknown aggregator" ValueError, but that code never runs: a
// malformed entry (a stray quote from a mis-quoted params.yaml list, say)
// breaks the generated .command.sh at the bash level first, and
// errorStrategy 'ignore' then swallows the task. Validating here fails the
// whole run, before a single task is submitted, with a message that names the
// offending value.
def aggregatorKeys() {
    [
        'mean',
        'median',
        'MAD',
        'std',
        'KS',
        'signedKS',
        'QQ',
        'AUROC',
        'KSnegLogP',
        'AUROCnegLogP',
    ] as Set
}

// Every accepted value of params.ovwt_cv_mode, mirroring ovwt.py's CV_MODES.
def ovwtCvModes() {
    ['kfold', 'barcode_holdout'] as Set
}

// params.ovwt_n_folds as an Integer, or null for "one fold per barcode".
// A -params-file null arrives as a real null, but a CLI override
// (--ovwt_n_folds 5) arrives as a String, so both spellings of null and of an
// integer have to be understood here.
def ovwtNFolds() {
    def raw = params.ovwt_n_folds
    if (raw == null || raw.toString().trim() in ['', 'null']) {
        return null
    }
    if (!(raw.toString() ==~ /-?\d+/)) {
        error "ERROR: params.ovwt_n_folds must be an integer or null, got '${raw}'."
    }
    return raw.toString() as Integer
}

// Nextflow CLI overrides (--run_ovwt false) arrive as the Groovy-truthy
// String "false", so every gate must be coerced before use. Replaces
// lib/BatchParams.groovy's asBool(), which went away with per-batch overrides.
def asBool(v) {
    v == null ? false : v.toString().toBoolean()
}

// A gate added after params files were already in use: absent means on, so an older
// params.yaml runs as it did.
def gate(String name) {
    params.containsKey(name) ? asBool(params[name]) : true
}

// Parameters of features this pipeline no longer has. Setting one is not an error -- an
// older params.yaml still runs -- but each is named in a warning so it isn't silently ignored.
def removedParams() {
    [
        'run_pca'           : 'PCA was removed: cross-experiment PCA is fisseqborn-global\'s',
        'pca_n_components'  : 'PCA was removed: cross-experiment PCA is fisseqborn-global\'s',
        'run_umap'          : 'UMAP was removed from the pipeline',
        'umap_n_components' : 'UMAP was removed from the pipeline',
        'umap_n_neighbors'  : 'UMAP was removed from the pipeline',
        'umap_metric'       : 'UMAP was removed from the pipeline',
        'umap_min_dist'     : 'UMAP was removed from the pipeline',
        'csv_schema_scan_rows': 'INPUT reads CSV columns at stated dtypes, never inferred',
        'feature_select_min_correlation': 'the blocklists report each feature\'s median_r ' +
            'with no threshold; pass --min-correlation to fisseqborn-global',
    ]
}

workflow FisseqPipeline {
    removedParams().each { key, reason ->
        if (params.containsKey(key)) {
            log.warn "params.${key} is ignored: ${reason}."
        }
    }

    // -params-file params.yaml is mandatory (nextflow.config carries no
    // parameter defaults), so fail fast with a specific message for every
    // required-with-no-default param rather than letting Nextflow's generic
    // "no such property" surface first.
    if (params.pipeline_dir == null) {
        error "ERROR: --pipeline_dir is required.\n  Usage: nextflow run . --pipeline_dir /path/to/data -params-file params.yaml"
    }
    if (!(params.experiments instanceof List) || params.experiments.isEmpty()) {
        error "ERROR: params.experiments must be a non-empty list of experiment maps (see params.yaml)."
    }
    // Every publishDir reads it; a symlink mode would leave pipeline_dir pointing into work/.
    if (!(params.publish_mode in ['link', 'copy'])) {
        error "ERROR: params.publish_mode must be 'link' or 'copy', got '${params.publish_mode}'."
    }
    // Stage-1 aggregates (run_aggregate) and the bootstrap feature selection on top of
    // them (run_feature_selection, whose FINALIZE joins those aggregates).
    def runAggregate = gate('run_aggregate')
    def runFeatureSelection = asBool(params.run_feature_selection)
    if (runFeatureSelection && !runAggregate) {
        error "ERROR: params.run_feature_selection needs params.run_aggregate: " +
              "FINALIZE_FEATURE_SELECT joins the stage-1 aggregates. Set run_aggregate: true, " +
              "or run_feature_selection: false for the aggregates alone."
    }
    // Only meaningful when the aggregates actually run, but checked before any of it is
    // wired up.
    if (runAggregate) {
        if (!(params.feature_select_types instanceof List) || params.feature_select_types.isEmpty()) {
            error "ERROR: params.feature_select_types must be a non-empty list of aggregator names. " +
                  "Valid names: ${aggregatorKeys().sort().join(', ')}."
        }
        def badTypes = params.feature_select_types.findAll { t -> !aggregatorKeys().contains(t) }
        if (badTypes) {
            error "ERROR: params.feature_select_types has unrecognized entry/entries: " +
                  "${badTypes.join(' | ')}. Valid names: ${aggregatorKeys().sort().join(', ')}. " +
                  "(A stray quote in one of those usually means a mis-quoted YAML list -- " +
                  "[median\", \"KS\"] instead of [\"median\", \"KS\"].)"
        }
        // The passthrough list may be empty -- that is the default -- but the
        // same name validation applies, and it has to be disjoint from
        // feature_select_types: the two lists publish <type>.parquet under the
        // same stem into sibling directories, and FINALIZE_FEATURE_SELECT
        // would then be asked to join two identically-named column sets.
        if (!(params.feature_select_passthrough_types instanceof List)) {
            error "ERROR: params.feature_select_passthrough_types must be a list of aggregator " +
                  "names (use [] for none). Valid names: ${aggregatorKeys().sort().join(', ')}."
        }
        def badPassthrough = params.feature_select_passthrough_types.findAll { t ->
            !aggregatorKeys().contains(t)
        }
        if (badPassthrough) {
            error "ERROR: params.feature_select_passthrough_types has unrecognized entry/entries: " +
                  "${badPassthrough.join(' | ')}. Valid names: ${aggregatorKeys().sort().join(', ')}."
        }
        def overlap = params.feature_select_passthrough_types.findAll { t ->
            params.feature_select_types.contains(t)
        }
        if (overlap) {
            error "ERROR: params.feature_select_passthrough_types overlaps params.feature_select_types: " +
                  "${overlap.join(' | ')}. A feature type is either selected on or passed through, " +
                  "not both."
        }
    }
    if (!ovwtCvModes().contains(params.ovwt_cv_mode)) {
        error "ERROR: params.ovwt_cv_mode must be one of ${ovwtCvModes().sort().join(', ')}, " +
              "got '${params.ovwt_cv_mode}'."
    }
    // Mirrors ovwt_batchwise()'s own guards, but at construction time -- a
    // bad fold count would otherwise die inside a task that
    // errorStrategy 'ignore' then swallows.
    def nFolds = ovwtNFolds()
    if (nFolds == null && params.ovwt_cv_mode != 'barcode_holdout') {
        error "ERROR: params.ovwt_n_folds = null (one fold per barcode) is only valid with " +
              "params.ovwt_cv_mode = 'barcode_holdout', not '${params.ovwt_cv_mode}'."
    }
    if (nFolds != null && nFolds < 2) {
        error "ERROR: params.ovwt_n_folds must be at least 2, got ${nFolds}."
    }
    // ComBat runs across experiments: with one experiment there is nothing to correct.
    def runCombat = asBool(params.run_combat)
    if (runCombat && params.experiments instanceof List && params.experiments.size() < 2) {
        log.warn "params.run_combat is ignored: ComBat needs at least 2 experiments."
        runCombat = false
    }
    if (runCombat && !runAggregate) {
        log.warn "COMBAT_FEATURES is skipped: it corrects the stage-1 aggregates, and " +
                 "params.run_aggregate is false. COMBAT_OVWT still runs."
    }

    // Validate and resolve every experiment map once, here, at
    // workflow-construction time. Global defaults fill in only the keys an
    // entry omits; an entry's own value always wins.
    def allowedKeys = experimentKeys()
    def resolvedExperiments = [:]
    params.experiments.eachWithIndex { entry, i ->
        if (!(entry instanceof Map)) {
            error "ERROR: params.experiments[${i}] must be a map, got ${entry?.getClass()?.simpleName}."
        }
        if (!(entry.batch_stem instanceof String) || entry.batch_stem.trim().isEmpty()) {
            error "ERROR: params.experiments[${i}] is missing a required, non-empty 'batch_stem' field."
        }
        def unknown = entry.keySet() - allowedKeys
        if (unknown) {
            def removed = unknown.findAll { key -> removedParams().containsKey(key) }
                .collect { key -> " '${key}' was removed: ${removedParams()[key]}." }.join('')
            error "ERROR: params.experiments[${i}] ('${entry.batch_stem}') has unrecognized key(s): " +
                  "${unknown.sort().join(', ')}. An experiment entry may only set " +
                  "${allowedKeys.sort().join(', ')} -- every other parameter is pipeline-wide, " +
                  "set it at the top level of params.yaml instead.${removed}"
        }
        if (!(entry.input_paths instanceof List) || entry.input_paths.isEmpty()) {
            error "ERROR: params.experiments[${i}] ('${entry.batch_stem}') is missing a required, " +
                  "non-empty 'input_paths' list."
        }
        resolvedExperiments[entry.batch_stem] = [
            input_paths           : entry.input_paths,
            feature_allowlist_file: entry.containsKey('feature_allowlist_file') ? entry.feature_allowlist_file : params.feature_allowlist_file,
            feature_blocklist_file: entry.containsKey('feature_blocklist_file') ? entry.feature_blocklist_file : params.feature_blocklist_file,
            // params.feature_pattern is absent from params files older than it: null, the default.
            feature_pattern       : entry.containsKey('feature_pattern') ? entry.feature_pattern : params.feature_pattern,
            barcode_col           : entry.containsKey('barcode_col') ? entry.barcode_col : params.barcode_col,
            aa_changes_col        : entry.containsKey('aa_changes_col') ? entry.aa_changes_col : params.aa_changes_col,
            edit_distance_col     : entry.containsKey('edit_distance_col') ? entry.edit_distance_col : params.edit_distance_col,
            // params.wt_label is absent from params files older than it: those mean "WT".
            wt_label              : entry.containsKey('wt_label') ? entry.wt_label : (params.wt_label ?: 'WT'),
        ]
    }
    def batch_stems = params.experiments.collect { experiment -> experiment.batch_stem }
    def duplicate_stems = batch_stems.findAll { s -> batch_stems.count(s) > 1 }.unique()
    if (duplicate_stems) {
        error "ERROR: params.experiments has duplicate batch_stem value(s): ${duplicate_stems.join(', ')}. " +
              "Every experiment's batch_stem must be unique."
    }

    // Step 0: INPUT -- one input/<batch_stem>.parquet per experiment.
    config_ch = channel.fromList(resolvedExperiments.keySet() as List).map { batch_stem ->
        def cfg = resolvedExperiments[batch_stem]
        tuple(batch_stem, cfg.input_paths, cfg.feature_allowlist_file,
              cfg.feature_blocklist_file, cfg.feature_pattern,
              cfg.barcode_col, cfg.aa_changes_col, cfg.edit_distance_col, cfg.wt_label)
    }
    input_ch = INPUT(config_ch)

    // Step 1: QC filter (per experiment).
    qc_ch = QC_FILTER(input_ch).qc

    // Step 2: normalization (per experiment) -- z-score fit on wildtype cells.
    // NORMALIZE publishes only the QC-passed keys and the fitted normalizer; every
    // consumer gets QC_FILTER's cells plus those two files and rebuilds the
    // normalized table itself (fisseq_common.stages.filter.load_cells).
    // qc_ch carries: (batch_stem, filtered_cells, barcode_counts, variants_per_barcode)
    norm_input_ch = qc_ch.map { batch_stem, fc, _bc, _vpb -> tuple(batch_stem, fc) }
    // The shared FILTER module reads the cells and the QC-passed table separately; here
    // they are the same file.
    NORMALIZE(norm_input_ch.map { batch_stem, fc -> tuple(batch_stem, fc, fc) })
    // tuple(batch_stem, filtered_cells, filtered_keys, normalizer)
    norm_ch = norm_input_ch.join(NORMALIZE.out.filtered)

    // Step 3: OvWT -- per experiment, k-fold cross-validated one-vs-wildtype
    // scoring. Every cell gets exactly one out-of-fold score; each variant
    // gets a pooled AUROC and a median-of-per-barcode AUROC.
    if (asBool(params.run_ovwt)) {
        OVWT_BATCHWISE(norm_ch)
    }

    // Step 4: feature selection -- decomposed bootstrap + per-feature-type
    // pipeline.
    //   Stage 1:    per-feature-type full aggregation (params.run_aggregate).
    //   Stage 2a-d: per-bootstrap split -> per-half aggregation -> correlation
    //               -> per-feature-type blocklist (gathered over bootstraps).
    //   Stage 3:    combine per-feature-type blocklists (median_r; no threshold).
    //   Stage 4:    join stage-1 aggregates (every feature),
    //               z-score to the synonymous variants.
    // Stages 2-4 are params.run_feature_selection, which needs run_aggregate.
    if (runAggregate) {
        feature_types_ch = channel.fromList(params.feature_select_types)

        // Stage 1: full per-feature-type aggregation, one task per
        // (experiment, feature_type). The published aggregates are z-scored
        // against the experiment's synonymous variants (conf/modules.config).
        // AGGREGATE's input: (batch_stem, cells, keys, normalizer, rep, half, split,
        // method); rep = half = 0 and no split file aggregate every cell.
        agg_input_ch = norm_ch
            .combine(feature_types_ch)
            .map { batch_stem, cells, keys, normalizer, feature_type ->
                tuple(batch_stem, cells, keys, normalizer, 0, 0, [], feature_type)
            }
        AGGREGATE_FEATURE_TYPE_BATCHWISE(agg_input_ch)
        agg_ch = AGGREGATE_FEATURE_TYPE_BATCHWISE.out.aggregate
            .map { batch_stem, _rep, feature_type, _half, agg_file -> tuple(batch_stem, feature_type, agg_file) }

        // Stage 1b: passthrough aggregation. Same process, and deliberately
        // nothing downstream of it but the stage-4 join -- passthrough types
        // never reach the bootstrap halves, the correlation, or the
        // blocklist, which is the whole point of the second list. They are
        // not z-scored (p-values must keep their own scale) and publish to
        // their own directory, so no aggregates/ glob ever mixes the two.
        passthrough_types_ch = channel.fromList(params.feature_select_passthrough_types)
        pt_agg_input_ch = norm_ch
            .combine(passthrough_types_ch)
            .map { batch_stem, cells, keys, normalizer, feature_type ->
                tuple(batch_stem, cells, keys, normalizer, 0, 0, [], feature_type)
            }
        AGGREGATE_FEATURE_TYPE_PASSTHROUGH(pt_agg_input_ch)
        pt_agg_ch = AGGREGATE_FEATURE_TYPE_PASSTHROUGH.out.aggregate
            .map { batch_stem, _rep, feature_type, _half, agg_file -> tuple(batch_stem, feature_type, agg_file) }
    }

    if (runFeatureSelection) {
        // Explicit cast: CLI overrides (--feature_select_bootstrap_reps 3)
        // arrive as Strings and silently produce a bogus range if left
        // uncoerced in a Groovy IntRange.
        bootstrap_ch = channel.of(1..(params.feature_select_bootstrap_reps as int))

        // Stage 2a: one 50/50 split per (experiment, bootstrap replicate).
        split_input_ch = norm_ch
            .combine(bootstrap_ch)
            .map { batch_stem, _cells, keys, _normalizer, bootstrap_idx ->
                tuple(batch_stem, keys, bootstrap_idx)
            }
        GENERATE_SPLIT_BATCHWISE(split_input_ch)
        split_ch = GENERATE_SPLIT_BATCHWISE.out.split  // (batch_stem, bootstrap_idx, half1, half2)

        // Stage 2b: expand each split into two per-half tuples, cross with
        // feature types, and re-attach the experiment's cells, keys and normalizer
        // via .combine(norm_ch, by: 0) (keyed on batch_stem -- norm_ch has exactly
        // one entry per experiment, so this is a per-experiment broadcast,
        // not a fan-out).
        // NOTE: .join() is NOT a broadcast operator -- for a many-to-one key
        // relationship like this one it silently keeps only one match per key
        // and drops the rest, starving every downstream stage. Only use
        // .join() where both sides are already collapsed to exactly one item
        // per key (see the finalize-stage joins below).
        half_ch = split_ch.flatMap { batch_stem, bootstrap_idx, half1, half2 ->
            [
                tuple(batch_stem, bootstrap_idx, 1, half1),
                tuple(batch_stem, bootstrap_idx, 2, half2),
            ]
        }
        agg_half_input_ch = half_ch
            .combine(feature_types_ch)
            // (batch_stem, bootstrap_idx, half_num, index_file, feature_type)
            .combine(norm_ch, by: 0)
            // (batch_stem, bootstrap_idx, half_num, index_file, feature_type, cells, keys, normalizer)
            .map { batch_stem, bootstrap_idx, half_num, index_file, feature_type, cells, keys, normalizer ->
                tuple(batch_stem, cells, keys, normalizer, bootstrap_idx, half_num, index_file, feature_type)
            }
        AGGREGATE_HALF_BATCHWISE(agg_half_input_ch)
        half_agg_ch = AGGREGATE_HALF_BATCHWISE.out.aggregate
        // (batch_stem, bootstrap_idx, feature_type, half_num, half_agg_file)

        // Stage 2c: group by (batch_stem, bootstrap_idx, feature_type) --
        // exactly 2 per group -- pair by half_num (not arrival order) before
        // correlating.
        corr_input_ch = half_agg_ch
            .groupTuple(by: [0, 1, 2])
            .map { batch_stem, bootstrap_idx, feature_type, half_nums, half_files ->
                def pairs = [half_nums, half_files].transpose().sort { pair -> pair[0] }
                tuple(batch_stem, bootstrap_idx, feature_type, pairs[0][1], pairs[1][1])
            }
        CORRELATE_FEATURES_BATCHWISE(corr_input_ch)
        corr_ch = CORRELATE_FEATURES_BATCHWISE.out.correlations  // (batch_stem, feature_type, corr_file)

        // Stage 2d: group by (batch_stem, feature_type) -- gathers all
        // bootstrap replicates. THE one intentional synchronization point,
        // scoped to this stage only.
        blocklist_input_ch = corr_ch.groupTuple(by: [0, 1])
        BLOCKLIST_BATCHWISE(blocklist_input_ch)
        bl_ch = BLOCKLIST_BATCHWISE.out.blocklist  // (batch_stem, blocklist_file)

        // Stage 3: group by batch_stem -- gathers all feature types.
        combine_bl_input_ch = bl_ch.groupTuple(by: 0)
        COMBINE_BLOCKLISTS_BATCHWISE(combine_bl_input_ch)
        // Published only: FINALIZE keeps every feature, and fisseqborn applies the threshold.

        // Stage 4: group stage-1 output by batch_stem (all feature types'
        // full aggregates) and join NORMALIZE's keys (for the per-variant metadata).
        // groupTuple() on an empty channel emits nothing, so with an empty
        // params.feature_select_passthrough_types this side of the join has no
        // entry for any batch. `remainder: true` is what keeps that from
        // starving FINALIZE_FEATURE_SELECT entirely (the stage would silently
        // never run); the null it yields instead becomes an empty file list.
        pt_files_ch = pt_agg_ch
            .map { batch_stem, _feature_type, agg_file -> tuple(batch_stem, agg_file) }
            .groupTuple(by: 0)
        finalize_input_ch = agg_ch
            .map { batch_stem, _feature_type, agg_file -> tuple(batch_stem, agg_file) }
            .groupTuple(by: 0)
            .join(norm_ch.map { batch_stem, _cells, keys, _normalizer -> tuple(batch_stem, keys) })
            .join(pt_files_ch, remainder: true)
            .map { batch_stem, agg_files, keys, pt_files ->
                tuple(batch_stem, agg_files, pt_files ?: [], keys)
            }
        FINALIZE_FEATURE_SELECT_BATCHWISE(finalize_input_ch)
    }

    // Step 5: ComBat across experiments (params.run_combat), the one step that doesn't run
    // per experiment. COMBAT_FEATURES corrects stage 1's aggregates (every method in
    // params.feature_select_types, every feature, before the blocklist), so it needs
    // params.run_aggregate (not the bootstrap chain); COMBAT_OVWT corrects the OvWT scores.
    // Each writes one table stacked across experiments into combat/.
    if (runCombat) {
        if (runAggregate) {
            COMBAT_FEATURES(gatherBatches(
                agg_ch.map { batch_stem, _feature_type, agg_file -> tuple(batch_stem, agg_file) },
                'COMBAT_FEATURES'
            ))
        }
        if (asBool(params.run_ovwt)) {
            COMBAT_OVWT(gatherBatches(
                OVWT_BATCHWISE.out.ovwt.map { batch_stem, results, _models -> tuple(batch_stem, results) },
                'COMBAT_OVWT'
            ))
        }
    }
}
