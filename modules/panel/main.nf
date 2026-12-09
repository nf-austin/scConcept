process RESOLVE_PANEL {
    tag "${meta.id}"

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(prepped), path(query_genes), path(qc)
    path reference_genes
    val panel_mode
    val min_panel_genes

    output:
    tuple val(meta), path(prepped), path(qc), path("panel.txt"), path("${meta.id}_panel.json"), path("panel_hash.txt"), emit: resolved

    script:
    """
    resolve_panel.py \\
        --id '${meta.id}' \\
        --query_genes ${query_genes} \\
        --reference_genes ${reference_genes} \\
        --panel_mode ${panel_mode} \\
        --min_panel_genes ${min_panel_genes}
    """

    stub:
    // A real run hashes the shared gene list; the stub cannot, so every sample shares one panel.
    """
    touch panel.txt
    echo '{}' > ${meta.id}_panel.json
    echo '${panel_mode == 'full' ? 'full' : 'stub'}' > panel_hash.txt
    """
}
