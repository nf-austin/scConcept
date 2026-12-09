// Both processes run bin/prep.py; they differ in role and in which options apply.
// The task scripts export NUMBA_CACHE_DIR / MPLCONFIGDIR into the work dir: numba (via scanpy) and
// matplotlib otherwise try to write into a read-only Singularity image or $HOME and die on import.

process PREP_REFERENCE {
    tag "reference"
    publishDir "${params.outdir}/reference", mode: 'copy', pattern: '*.json'

    conda "${moduleDir}/environment.yml"

    input:
    path h5ad
    path model_dir
    val species
    val label_obs
    val counts_layer
    val gene_id_column
    val control_probe_regex
    val min_gene_mapping
    val min_counts
    val min_genes
    val min_cells_per_label
    val max_cells_per_label
    val seed

    output:
    tuple path("reference_prepped.h5ad"), path("reference_genes.txt"), emit: prepped
    path "reference_qc.json", emit: qc

    script:
    """
    export NUMBA_CACHE_DIR="\$PWD/.numba_cache"
    export MPLCONFIGDIR="\$PWD/.mplconfig"

    prep.py \\
        --input_h5ad ${h5ad} \\
        --id reference \\
        --role reference \\
        --model_dir ${model_dir} \\
        --species ${species} \\
        --label_obs '${label_obs}' \\
        --counts_layer '${counts_layer}' \\
        --gene_id_column '${gene_id_column}' \\
        --control_probe_regex '${control_probe_regex}' \\
        --min_gene_mapping ${min_gene_mapping} \\
        --min_counts ${min_counts} \\
        --min_genes ${min_genes} \\
        --min_cells_per_label ${min_cells_per_label} \\
        --max_cells_per_label ${max_cells_per_label} \\
        --seed ${seed}
    """

    stub:
    """
    touch reference_prepped.h5ad reference_genes.txt
    echo '{}' > reference_qc.json
    """
}

process PREP_QUERY {
    tag "${meta.id}"

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(h5ad)
    path model_dir
    val species
    val control_probe_regex
    val min_gene_mapping
    val min_counts
    val min_genes

    output:
    tuple val(meta), path("${meta.id}_prepped.h5ad"), path("${meta.id}_genes.txt"), path("${meta.id}_qc.json"), emit: prepped

    script:
    """
    export NUMBA_CACHE_DIR="\$PWD/.numba_cache"
    export MPLCONFIGDIR="\$PWD/.mplconfig"

    prep.py \\
        --input_h5ad ${h5ad} \\
        --id '${meta.id}' \\
        --role query \\
        --model_dir ${model_dir} \\
        --species ${species} \\
        --counts_layer '${meta.counts_layer}' \\
        --gene_id_column '${meta.gene_id_column}' \\
        --control_probe_regex '${control_probe_regex}' \\
        --min_gene_mapping ${min_gene_mapping} \\
        --min_counts ${min_counts} \\
        --min_genes ${min_genes}
    """

    stub:
    """
    touch ${meta.id}_prepped.h5ad ${meta.id}_genes.txt
    echo '{}' > ${meta.id}_qc.json
    """
}
