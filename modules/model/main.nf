process FETCH_MODEL {
    // Needs internet (HuggingFace). On air-gapped compute, run once elsewhere and pass --model_dir.
    publishDir "${params.outdir}/model", mode: 'copy', enabled: params.publish_model

    conda "${moduleDir}/environment.yml"
    // Container comes from the process-level default in nextflow.config.

    input:
    val model_name

    output:
    path "scconcept_model", emit: model_dir

    script:
    """
    export NUMBA_CACHE_DIR="\$PWD/.numba_cache"
    export MPLCONFIGDIR="\$PWD/.mplconfig"
    export HF_HOME="\$PWD/.hf_home"

    fetch_model.py \\
        --model_name '${model_name}' \\
        --out_dir scconcept_model
    """

    stub:
    """
    mkdir -p scconcept_model/gene_mappings
    touch scconcept_model/config.yaml scconcept_model/model.ckpt scconcept_model/gene_mappings/hsapiens.csv
    """
}
