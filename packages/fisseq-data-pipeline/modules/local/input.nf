nextflow.enable.dsl = 2

include { threadEnv } from '../../../fisseq-common/nextflow/modules/local/functions'

// INPUT: wraps python -m fisseq_data_pipeline.input. Runs once per `experiments:` entry of
// params.yaml, merging that experiment's input_paths into one cell-level Parquet file.
//
// Takes the resolved per-experiment scalars as individual val() inputs rather than the raw
// YAML file, so -resume hashes only the keys this process consumes. The script rebuilds a
// minimal YAML from them because the entry point's config_path expects a file (input_paths
// is a list, so it can't be a single Hydra override).
process INPUT {
    errorStrategy 'ignore'
    label 'process_low'
    container "${params.container_image}"
    publishDir { "${params.pipeline_dir}/input" }, mode: params.publish_mode

    input:
    tuple val(name), val(input_paths), val(feature_allowlist_file), val(feature_blocklist_file), val(feature_pattern), val(barcode_col), val(aa_changes_col), val(edit_distance_col), val(wt_label)

    output:
    tuple val(name), path("${name}.parquet")

    when:
    task.ext.when == null || task.ext.when

    script:
    def inputPathsYaml = input_paths.collect { p -> "'${p}'" }.join(', ')
    def allowlistYaml = (feature_allowlist_file == null) ? 'null' : "'${feature_allowlist_file}'"
    def blocklistYaml = (feature_blocklist_file == null) ? 'null' : "'${feature_blocklist_file}'"
    // Single-quoted YAML: a regex's backslashes stay as they are; a quote is doubled.
    def featurePatternYaml = (feature_pattern == null) ? 'null' : "'${feature_pattern.toString().replace("'", "''")}'"
    """
    ${threadEnv(task.cpus)}
    echo "Starting INPUT for ${name}"
    cat > resolved_config.yaml <<'EOF'
input_paths: [${inputPathsYaml}]
feature_allowlist_file: ${allowlistYaml}
feature_blocklist_file: ${blocklistYaml}
feature_pattern: ${featurePatternYaml}
barcode_col: '${barcode_col}'
aa_changes_col: '${aa_changes_col}'
edit_distance_col: '${edit_distance_col}'
wt_label: '${wt_label}'
EOF
    python -m fisseq_data_pipeline.input \\
        output_dir=. \\
        output_root=${name} \\
        config_path=resolved_config.yaml
    mv ${name}.output.parquet ${name}.parquet
    """
}
