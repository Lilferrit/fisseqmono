// BUILD_CELL_TABLE. One experiment's wells -- each a starcall cell table CSV
// (celltable) and the well's cell dataset (celldataset, the WebDataset
// starcall writes per well) -- into its cell_table.parquet: the cells' meta_*
// columns and, with cp_features, their CellProfiler features. Only the first
// sample of each cell dataset is read, for the well's name; EMBED_CELLS reads
// the rest.
//
// The paths are staged (one directory per well, so two wells' files may share
// a name), which also mounts them into the container. They pair up by
// position: celltables/<n>/ with celldatasets/<n>/.

include { threadEnv; hydraList } from '../../../../fisseq-common/nextflow/modules/local/functions'

process BUILD_CELL_TABLE {
    errorStrategy 'ignore'
    label 'process_low'
    container "${params.container_image}"
    publishDir { "${params.pipeline_dir}/cell_table/${batch_stem}" }, mode: params.publish_mode
    tag "${batch_stem}"

    input:
    tuple val(batch_stem), val(cell_table_args), path(celltables, stageAs: 'celltables/?/*'), path(celldatasets, stageAs: 'celldatasets/?/*')

    output:
    tuple val(batch_stem), path("cell_table.parquet"), emit: cell_table

    script:
    """
    ${threadEnv(task.cpus)}
    python -m fisseq_embeddings_pipeline.build_cell_table \\
        output_dir=. \\
        ${hydraList('celltables', celltables)} \\
        ${hydraList('celldatasets', celldatasets)} \\
        ${cell_table_args} \\
        random_seed=${params.random_seed}
    """
}
