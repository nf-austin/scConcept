process FIT_CLASSIFIER {
    // Once per reference embedding (one in panel_mode=full), so every query that shares a panel is
    // labelled by the same classifier.
    tag "${panel_hash}"

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(panel_hash), path(reference_npz)
    val classifier
    val knn_k
    val linear_lr
    val seed

    output:
    tuple val(panel_hash), path("classifier_${panel_hash}.npz"), emit: classifier

    script:
    """
    transfer.py fit \\
        --reference_npz ${reference_npz} \\
        --panel_hash ${panel_hash} \\
        --output classifier_${panel_hash}.npz \\
        --classifier ${classifier} \\
        --knn_k ${knn_k} \\
        --linear_lr ${linear_lr} \\
        --seed ${seed}
    """

    stub:
    """
    touch classifier_${panel_hash}.npz
    """
}

process TRANSFER_LABELS {
    tag "${meta.id}"
    publishDir path: { "${params.outdir}/${meta.id}" }, mode: 'copy'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(h5ad), path(query_npz), path(classifier_npz), path(qc), path(panel_json)
    val unknown_threshold
    val save_embeddings
    val xenium_groups_csv

    output:
    tuple val(meta), path("${meta.id}_labelled.h5ad"), path("${meta.id}_transfer.json"), emit: labelled
    path "${meta.id}_transfer.json", emit: summary
    path "${meta.id}_predictions.csv", emit: predictions
    path "${meta.id}_metrics.json", optional: true, emit: metrics
    path "${meta.id}_xenium_cell_groups.csv", optional: true, emit: xenium_groups

    script:
    def emb_flag    = save_embeddings ? '--save_embeddings' : ''
    def xenium_flag = xenium_groups_csv ? '--xenium_groups_csv' : ''
    """
    export NUMBA_CACHE_DIR="\$PWD/.numba_cache"
    export MPLCONFIGDIR="\$PWD/.mplconfig"

    transfer.py predict \\
        --id '${meta.id}' \\
        --modality '${meta.modality}' \\
        --input_h5ad ${h5ad} \\
        --query_npz ${query_npz} \\
        --classifier_npz ${classifier_npz} \\
        --qc_json ${qc} \\
        --panel_json ${panel_json} \\
        --truth_obs '${meta.truth_obs}' \\
        --unknown_threshold ${unknown_threshold} \\
        ${emb_flag} ${xenium_flag}
    """

    stub:
    """
    touch ${meta.id}_labelled.h5ad ${meta.id}_predictions.csv
    echo '{}' > ${meta.id}_transfer.json
    """
}
