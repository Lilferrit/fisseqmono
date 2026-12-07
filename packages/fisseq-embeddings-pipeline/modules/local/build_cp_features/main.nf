// BUILD_CP_FEATURES. Column-select against cell_table.parquet, which BUILD_CELL_TABLE already
// read with the CellProfiler columns (cp_features: true).

include { threadEnv } from '../../../../fisseq-common/nextflow/modules/local/functions'

process BUILD_CP_FEATURES {
    errorStrategy 'ignore'
    label 'process_low'
    container "${params.container_image}"
    publishDir { "${params.pipeline_dir}/cp_features/${batch_stem}" }, mode: params.publish_mode

    input:
    tuple val(batch_stem), path(cell_table)

    output:
    tuple val(batch_stem), path("cp_features.parquet"), emit: cp_features

    script:
    """
    ${threadEnv(task.cpus)}
    python -m fisseq_embeddings_pipeline.cp_features \\
        output_dir=. \\
        batch_stem=${batch_stem} \\
        cell_table=${cell_table} \\
        random_seed=${params.random_seed}
    """
}
