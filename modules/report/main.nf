process SAMPLE_REPORT {
    tag "${meta.id}"
    publishDir path: { "${params.outdir}/${meta.id}" }, mode: 'copy'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(labelled_h5ad), path(transfer_json), path(reference_npz)

    output:
    path "${meta.id}_report.pdf", emit: report

    script:
    """
    export NUMBA_CACHE_DIR="\$PWD/.numba_cache"
    export MPLCONFIGDIR="\$PWD/.mplconfig"

    report.py \\
        --labelled_h5ad ${labelled_h5ad} \\
        --transfer_json ${transfer_json} \\
        --reference_npz ${reference_npz} \\
        --output_pdf ${meta.id}_report.pdf
    """

    stub:
    """
    touch ${meta.id}_report.pdf
    """
}

process SUMMARY {
    // Spans every sample, so no `tag`.
    publishDir "${params.outdir}", mode: 'copy'

    conda "${moduleDir}/environment.yml"

    input:
    path transfer_jsons
    path reference_qc

    output:
    path "summary.tsv", emit: tsv
    path "summary.html", emit: html

    script:
    """
    summary.py \\
        --inputs ${transfer_jsons} \\
        --reference_qc ${reference_qc}
    """

    stub:
    """
    touch summary.tsv summary.html
    """
}
