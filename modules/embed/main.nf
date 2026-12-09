// Included twice from main.nf: as EMBED_REFERENCE (once per distinct panel) and EMBED_QUERY (once
// per sample). The only GPU process in the pipeline; its resources and GPU request are set in
// nextflow.config with withName: 'EMBED_.*'.

process EMBED {
    tag "${meta.id}:${panel_hash}"

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), val(panel_hash), path(h5ad), path(panel)
    path model_dir
    val species
    val batch_size
    val max_tokens
    val num_workers
    val flash_attention
    val use_gpu

    output:
    tuple val(meta), val(panel_hash), path("${meta.id}_${panel_hash}_emb.npz"), emit: emb

    script:
    def gpu_flag    = use_gpu ? '--use_gpu' : ''
    def labels_flag = meta.id == 'reference' ? '--with_labels' : ''
    // HF_HUB_OFFLINE: the model is loaded from explicit file paths and must never reach out to
    // HuggingFace from a compute node.
    """
    export NUMBA_CACHE_DIR="\$PWD/.numba_cache"
    export MPLCONFIGDIR="\$PWD/.mplconfig"
    export HF_HOME="\$PWD/.hf_home"
    export HF_HUB_OFFLINE=1

    embed.py \\
        --input_h5ad ${h5ad} \\
        --id '${meta.id}' \\
        --panel ${panel} \\
        --output ${meta.id}_${panel_hash}_emb.npz \\
        --model_dir ${model_dir} \\
        --species ${species} \\
        --batch_size ${batch_size} \\
        --max_tokens ${max_tokens ?: 0} \\
        --num_workers ${num_workers} \\
        --flash_attention ${flash_attention} \\
        ${gpu_flag} ${labels_flag}
    """

    stub:
    """
    touch ${meta.id}_${panel_hash}_emb.npz
    """
}
