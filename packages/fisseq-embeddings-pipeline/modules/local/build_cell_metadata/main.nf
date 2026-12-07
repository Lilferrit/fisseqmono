// BUILD_CELL_METADATA. Projects BUILD_CELL_TABLE's cell_table.parquet down
// to the six meta_* columns QC_FILTER reads (metadata.parquet) -- the
// stage that makes QC_FILTER the pipeline's shared fan-out point rather
// than the image-reading cellDINO track. CONCAT_EMBEDDINGS joins the same
// table onto the embeddings (EMBED_CELLS writes only each cell's key), so both
// tracks see identical meta_* values. See cell_metadata.py's module docstring.

include { threadEnv } from '../../../../fisseq-common/nextflow/modules/local/functions'

process BUILD_CELL_METADATA {
    errorStrategy 'ignore'
    label 'process_low'
    container "${params.container_image}"
    publishDir { "${params.pipeline_dir}/cell_metadata/${batch_stem}" }, mode: params.publish_mode

    input:
    tuple val(batch_stem), path(cell_table)

    output:
    tuple val(batch_stem), path("metadata.parquet"), emit: metadata

    script:
    """
    ${threadEnv(task.cpus)}
    python -m fisseq_embeddings_pipeline.cell_metadata \\
        output_dir=. \\
        cell_table=${cell_table} \\
        batch_stem=${batch_stem} \\
        random_seed=${params.random_seed}
    """
}
