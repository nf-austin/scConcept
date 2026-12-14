#!/usr/bin/env nextflow

nextflow.enable.dsl = 2

include { FETCH_MODEL }                     from "./modules/model/main.nf"
include { PREP_REFERENCE; PREP_QUERY }      from "./modules/prep/main.nf"
include { RESOLVE_PANEL }                   from "./modules/panel/main.nf"
include { EMBED as EMBED_REFERENCE }        from "./modules/embed/main.nf"
include { EMBED as EMBED_QUERY }            from "./modules/embed/main.nf"
include { FIT_CLASSIFIER; TRANSFER_LABELS } from "./modules/transfer/main.nf"
include { SAMPLE_REPORT; SUMMARY }          from "./modules/report/main.nf"

def helpMessage() {
    log.info """
    nf-austin/scConcept -- cross-technology label transfer with pretrained scConcept models

    Usage:
      nextflow run main.nf -profile docker \\
          --reference reference.h5ad --label_obs cell_type \\
          --input samplesheet.csv --outdir results

      samplesheet.csv columns: sample, h5ad [, modality, gene_id_column, counts_layer, truth_obs]
        modality        free text (xenium, cosmx, scrna, ...); 'xenium' also writes a Xenium
                        Explorer cell-groups CSV
        gene_id_column  var column holding Ensembl IDs (blank = auto-detect from var_names)
        counts_layer    layer holding counts (blank = X)
        truth_obs       obs column with known labels; turns on accuracy/F1 for that sample

    Required:
      --reference     Labelled h5ad (any technology) whose labels are transferred.
      --label_obs     obs column of --reference with the labels.
      --input         Samplesheet of query h5ads.

    Common options:
      --outdir        Output directory (default: ${params.outdir}).
      --model_name    Pretrained model (default: ${params.model_name}).
      --model_dir     Pre-downloaded model directory; skips the HuggingFace download.
      --species       Species of the data (default: ${params.species}).
      --classifier    linear | knn (default: ${params.classifier}).
      --panel_mode    full | matched (default: ${params.panel_mode}).
      --use_gpu       Embed on GPU with the -cuda image (default: ${params.use_gpu}).

    On a cluster: -profile slurm,singularity --slurm_queue <partition> [--use_gpu true].
    See the README for every option.
    """.stripIndent()
}

/**
 * Resolve one samplesheet entry to a file.
 *
 * A relative entry is resolved against the samplesheet's OWN directory first, which is what
 * someone editing that sheet expects. Nextflow's default is the launch directory, and on Seqera
 * Platform the launch directory is the work directory -- so a relative path there silently
 * resolves somewhere unrelated. Falls back to launch-dir resolution, and only then reports the
 * entry missing.
 */
def resolveInput(path, sheet_dir, row_num) {
    if (path.startsWith('/') || path ==~ /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/.*/) {
        return file(path, checkIfExists: true)
    }
    def beside_sheet = sheet_dir.resolve(path)
    if (beside_sheet.exists()) {
        return beside_sheet
    }
    def from_launch = file(path)
    if (from_launch.exists()) {
        return from_launch
    }
    error "Samplesheet row ${row_num}: h5ad not found as '${beside_sheet}' (relative to the samplesheet) nor as '${from_launch}' (relative to the launch directory). Use an absolute path."
}

/**
 * Turn samplesheet rows into (meta, h5ad) tuples.
 *
 * Validated eagerly over the fully-read row list rather than inside a channel closure: errors
 * raised in a closure are lazy -- they never fire under -preview, and in a real run they surface
 * only once the channel is consumed. A bad samplesheet must fail at launch, before Platform
 * provisions compute.
 *
 * Optional columns become '' rather than null, so they interpolate safely into task scripts.
 */
def buildSamples(rows, sheet_dir) {
    if (!rows) {
        error "Samplesheet is empty: ${params.input}"
    }
    def required = ['sample', 'h5ad']
    def missing = required.findAll { c -> !rows[0].containsKey(c) }
    if (missing) {
        error "Samplesheet is missing column(s): ${missing.join(', ')}. Found: ${rows[0].keySet().join(', ')}"
    }
    def known = ['sample', 'h5ad', 'modality', 'gene_id_column', 'counts_layer', 'truth_obs']
    def unknown = rows[0].keySet().findAll { c -> !(c in known) }
    if (unknown) {
        log.warn "Samplesheet column(s) ignored: ${unknown.join(', ')}. Recognised: ${known.join(', ')}"
    }

    def seen = [] as Set
    return rows.withIndex().collect { row, idx ->
        def sample_id = row.sample?.trim()
        if (!sample_id) {
            error "Samplesheet row ${idx + 1} has an empty 'sample' value"
        }
        if (!(sample_id ==~ /^[A-Za-z0-9._-]+$/)) {
            error "Samplesheet row ${idx + 1}: sample id '${sample_id}' may only contain letters, digits, '.', '_' and '-' (it becomes a directory and file names)."
        }
        if (sample_id == 'reference') {
            error "Samplesheet row ${idx + 1}: 'reference' is reserved for the --reference dataset; rename the sample."
        }
        if (!seen.add(sample_id)) {
            error "Samplesheet has a duplicate sample id: '${sample_id}'. Sample ids become output paths and must be unique."
        }
        def h5ad = row.h5ad?.trim()
        if (!h5ad) {
            error "Samplesheet row ${idx + 1} ('${sample_id}') has an empty 'h5ad' value"
        }
        def meta = [
            id            : sample_id,
            modality      : row.modality?.trim() ?: '',
            gene_id_column: row.gene_id_column?.trim() ?: '',
            counts_layer  : row.counts_layer?.trim() ?: '',
            truth_obs     : row.truth_obs?.trim() ?: '',
        ]
        meta.each { k, v ->
            if (v.contains("'")) {
                error "Samplesheet row ${idx + 1}: column '${k}' must not contain a single quote."
            }
        }
        tuple(meta, resolveInput(h5ad, sheet_dir, idx + 1))
    }
}

def validateParams() {
    if (!params.input) {
        error "--input (samplesheet of query h5ads) is required. Run with --help for details."
    }
    if (!params.reference) {
        error "--reference (the labelled h5ad) is required."
    }
    if (!params.label_obs) {
        error "--label_obs (the obs column of --reference holding the labels) is required."
    }
    if (!(params.panel_mode in ['full', 'matched'])) {
        error "--panel_mode must be 'full' or 'matched', not '${params.panel_mode}'."
    }
    if (!(params.classifier in ['linear', 'knn'])) {
        error "--classifier must be 'linear' or 'knn', not '${params.classifier}'."
    }
    if (!(params.flash_attention.toString() in ['auto', 'true', 'false'])) {
        error "--flash_attention must be auto, true or false, not '${params.flash_attention}'."
    }
    if (params.unknown_threshold < 0 || params.unknown_threshold > 1) {
        error "--unknown_threshold must be between 0 and 1."
    }
    if (params.control_probe_regex.toString().contains("'")) {
        error "--control_probe_regex must not contain a single quote."
    }
    if (params.use_gpu && workflow.profile.tokenize(',').contains('conda')) {
        log.warn "--use_gpu with -profile conda: the conda environments have no flash-attn and rely on the host's CUDA driver. Prefer docker/singularity."
    }
}


workflow {
    if (params.help) {
        helpMessage()
        return
    }
    validateParams()

    def sheet = file(params.input, checkIfExists: true)
    ch_samples = channel.fromList(buildSamples(sheet.splitCsv(header: true, strip: true), sheet.parent))
    def reference = file(params.reference, checkIfExists: true)

    log.info """
    P I P E L I N E   nf-austin/scConcept
    =====================================
    reference  : ${params.reference} (labels: ${params.label_obs})
    queries    : ${params.input}
    model      : ${params.model_dir ?: "${params.model_name} (HuggingFace)"}
    classifier : ${params.classifier}
    panel mode : ${params.panel_mode}
    gpu        : ${params.use_gpu}
    outdir     : ${params.outdir}
    """.stripIndent()

    // ---- Model -------------------------------------------------------------------------------
    if (params.model_dir) {
        def model_dir = file(params.model_dir, checkIfExists: true)
        ['config.yaml', 'model.ckpt', 'gene_mappings'].each { name ->
            if (!model_dir.resolve(name).exists()) {
                error "--model_dir ${params.model_dir} has no '${name}'. Point it at a directory published by FETCH_MODEL (<outdir>/model/scconcept_model)."
            }
        }
        ch_model = channel.value(model_dir)
    } else {
        FETCH_MODEL(params.model_name)
        ch_model = FETCH_MODEL.out.model_dir   // already a value channel: every input is a value
    }

    // ---- Clean the reference and the queries ---------------------------------------------------
    PREP_REFERENCE(
        reference,
        ch_model,
        params.species,
        params.label_obs,
        params.reference_counts_layer,
        params.reference_gene_id_column,
        params.control_probe_regex,
        params.min_gene_mapping,
        params.min_counts,
        params.min_genes,
        params.min_cells_per_label,
        params.max_cells_per_label,
        params.seed
    )
    ch_ref_prepped = PREP_REFERENCE.out.prepped   // [ref_h5ad, ref_genes]; a value channel

    PREP_QUERY(
        ch_samples,
        ch_model,
        params.species,
        params.control_probe_regex,
        params.min_gene_mapping,
        params.min_counts,
        params.min_genes
    )

    // ---- Panels: which genes each query is embedded with --------------------------------------
    RESOLVE_PANEL(
        PREP_QUERY.out.prepped,
        ch_ref_prepped.map { _h5ad, genes -> genes },
        params.panel_mode,
        params.min_panel_genes
    )
    // [hash, meta, prepped, qc, panel, panel_json]; the hash also rides along in meta from here on.
    ch_resolved = RESOLVE_PANEL.out.resolved
        .map { meta, prepped, qc, panel, panel_json, hash_file ->
            def hash = hash_file.text.trim()
            tuple(hash, meta + [panel_hash: hash], prepped, qc, panel, panel_json)
        }

    // ---- Embed: the reference once per distinct panel (once in full mode), each query once ----
    ch_ref_jobs = ch_resolved
        .map { hash, _meta, _prepped, _qc, panel, _pj -> tuple(hash, panel) }
        .unique { row -> row[0] }
        .combine(ch_ref_prepped)
        .map { hash, panel, ref_h5ad, _genes -> tuple([id: 'reference'], hash, ref_h5ad, panel) }

    EMBED_REFERENCE(
        ch_ref_jobs,
        ch_model,
        params.species,
        params.embed_batch_size,
        params.max_tokens ?: 0,   // a val input cannot be null
        params.embed_num_workers,
        params.flash_attention,
        params.use_gpu
    )
    EMBED_QUERY(
        ch_resolved.map { hash, meta, prepped, _qc, panel, _pj -> tuple(meta, hash, prepped, panel) },
        ch_model,
        params.species,
        params.embed_batch_size,
        params.max_tokens ?: 0,   // a val input cannot be null
        params.embed_num_workers,
        params.flash_attention,
        params.use_gpu
    )
    ch_ref_emb = EMBED_REFERENCE.out.emb.map { _meta, hash, npz -> tuple(hash, npz) }

    // ---- Classify: fit once per reference embedding, predict per query -------------------------
    FIT_CLASSIFIER(ch_ref_emb, params.classifier, params.knn_k, params.linear_lr, params.seed)

    ch_original = ch_samples.map { meta, h5ad -> tuple(meta.id, h5ad) }
    ch_stats    = ch_resolved.map { _hash, meta, _prepped, qc, _panel, panel_json -> tuple(meta.id, qc, panel_json) }

    ch_transfer_in = EMBED_QUERY.out.emb
        .map { meta, hash, npz -> tuple(hash, meta, npz) }
        .combine(FIT_CLASSIFIER.out.classifier, by: 0)                   // [hash, meta, q_npz, clf]
        .map { _hash, meta, npz, clf -> tuple(meta.id, meta, npz, clf) }
        .join(ch_original)                                               // + h5ad
        .join(ch_stats)                                                  // + qc, panel_json
        .map { _id, meta, npz, clf, h5ad, qc, panel_json -> tuple(meta, h5ad, npz, clf, qc, panel_json) }

    TRANSFER_LABELS(
        ch_transfer_in,
        params.unknown_threshold,
        params.save_embeddings,
        params.xenium_groups_csv
    )

    // ---- Reports ----------------------------------------------------------------------------
    SAMPLE_REPORT(
        TRANSFER_LABELS.out.labelled
            .map { meta, h5ad, json -> tuple(meta.panel_hash, meta, h5ad, json) }
            .combine(ch_ref_emb, by: 0)
            .map { _hash, meta, h5ad, json, ref_npz -> tuple(meta, h5ad, json, ref_npz) }
    )

    SUMMARY(TRANSFER_LABELS.out.summary.collect(), PREP_REFERENCE.out.qc)
}
