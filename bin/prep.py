#!/usr/bin/env python3
"""Clean one dataset for scConcept: counts check, control-probe removal, gene-ID resolution, cell QC.

Writes an intermediate h5ad whose var_names are the model's Ensembl IDs (only genes in the model
vocabulary are kept) and whose cells are only those that can be embedded. The original file is
untouched; TRANSFER_LABELS writes results back onto it, so no cell or gene is ever lost from the
user's output.

--role reference additionally drops unlabelled cells, rare labels and caps cells per label.
"""

import argparse
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scconcept_common import load_vocabulary, log, resolve_gene_ids, write_gene_list, write_json  # noqa: E402


def _counts_matrix(adata: ad.AnnData, counts_layer: str):
    if counts_layer:
        if counts_layer not in adata.layers:
            raise SystemExit(
                f"counts_layer '{counts_layer}' not found (layers: {', '.join(adata.layers.keys()) or 'none'})."
            )
        X = adata.layers[counts_layer]
    else:
        X = adata.X
    if X is None:
        raise SystemExit("adata.X is empty; point counts_layer at the layer holding counts.")
    X = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
    values = X.data
    if values.size and not np.isfinite(values).all():
        raise SystemExit("The expression matrix contains NaN/inf values.")
    if values.size and (values < 0).any():
        raise SystemExit(
            "The expression matrix has negative values, so it has been scaled/centred. scConcept ranks "
            "genes within each cell, which scaling corrupts. Provide counts (or a per-cell normalised "
            "layer) via counts_layer."
        )
    sample = values[: min(values.size, 100_000)]
    if sample.size and not np.allclose(sample, np.round(sample)):
        log("prep", "WARNING: values are not integers. That is fine for per-cell normalised data "
                    "(within-cell ranks are preserved), but check it is not batch-corrected or scaled.")
    return X


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_h5ad", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--role", choices=["reference", "query"], required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--species", required=True)
    p.add_argument("--counts_layer", default="")
    p.add_argument("--gene_id_column", default="")
    p.add_argument("--control_probe_regex", default="")
    p.add_argument("--min_gene_mapping", type=float, default=0.8)
    p.add_argument("--min_counts", type=float, default=0)
    p.add_argument("--min_genes", type=int, default=0)
    # reference only
    p.add_argument("--label_obs", default="")
    p.add_argument("--min_cells_per_label", type=int, default=50)
    p.add_argument("--max_cells_per_label", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tag = f"prep:{args.id}"
    adata = ad.read_h5ad(args.input_h5ad)
    qc = {"id": args.id, "role": args.role, "n_cells_in": int(adata.n_obs), "n_genes_in": int(adata.n_vars)}
    log(tag, f"read {adata.n_obs} cells x {adata.n_vars} genes")
    if adata.n_obs == 0:
        raise SystemExit("Input has no cells.")
    if adata.obs_names.has_duplicates:
        raise SystemExit("obs_names are not unique; results are written back by cell ID, so they must be.")

    X = _counts_matrix(adata, args.counts_layer)
    var = adata.var.copy()
    var_names = pd.Index(adata.var_names.astype(str))

    # 1. Control probes / blank codewords: never biology, and they distort per-cell totals.
    probe_mask = np.zeros(adata.n_vars, dtype=bool)
    if args.control_probe_regex:
        rx = re.compile(args.control_probe_regex)
        probe_mask = np.array([bool(rx.search(n)) for n in var_names])
    qc["n_control_probes_removed"] = int(probe_mask.sum())
    if probe_mask.any():
        examples = ", ".join(var_names[probe_mask][:5])
        log(tag, f"removed {probe_mask.sum()} control probes (e.g. {examples})")

    # 2. Gene IDs.
    vocab = load_vocabulary(args.model_dir, args.species)
    vocab_ids = set(vocab["gene_id"].dropna().astype(str))
    gene_ids, source = resolve_gene_ids(var, var_names, vocab, args.gene_id_column)
    gene_ids = pd.Series(gene_ids, index=range(len(gene_ids)), dtype="object")
    keep_gene = (~probe_mask) & gene_ids.notna().to_numpy()
    in_vocab = keep_gene & gene_ids.isin(vocab_ids).to_numpy()

    # The check is on the share of COUNTS on vocabulary genes, not the share of genes: a correct
    # whole-transcriptome dataset has thousands of unmapped lncRNAs/pseudogenes (PBMC3k maps only
    # ~54 % of its genes) that carry few reads, while a wrong species or ID column leaves almost
    # nothing mapped by either measure.
    n_real = int((~probe_mask).sum())
    gene_counts = np.asarray(X.sum(axis=0)).ravel()
    real_counts = float(gene_counts[~probe_mask].sum())
    mapping_rate = float(in_vocab.sum() / n_real) if n_real else 0.0
    count_rate = float(gene_counts[in_vocab].sum() / real_counts) if real_counts > 0 else 0.0
    qc.update({"gene_id_source": source, "n_genes_mapped": int(in_vocab.sum()),
               "gene_mapping_rate": round(mapping_rate, 4), "count_mapping_rate": round(count_rate, 4)})
    log(tag, f"gene IDs from {source}: {in_vocab.sum()}/{n_real} genes ({mapping_rate:.1%}), carrying "
             f"{count_rate:.1%} of counts, are in the model vocabulary")
    if count_rate < args.min_gene_mapping:
        unmapped_idx = np.flatnonzero((~probe_mask) & ~in_vocab)
        top = unmapped_idx[np.argsort(-gene_counts[unmapped_idx], kind="stable")][:10]
        raise SystemExit(
            f"Only {count_rate:.1%} of counts fall on genes in the model vocabulary (min_gene_mapping="
            f"{args.min_gene_mapping}; {mapping_rate:.1%} of genes map). Most-expressed unmapped genes: "
            f"{', '.join(var_names[top])}. Usual causes: wrong --species, gene IDs in a var column that "
            f"gene_id_column should name, or a symbol/ID mix-up."
        )

    # Two input genes resolving to one ID (synonyms, versioned duplicates): keep the first.
    ids_in = gene_ids[in_vocab]
    dup = ids_in.duplicated(keep="first")
    if dup.any():
        log(tag, f"{int(dup.sum())} genes map to an Ensembl ID already used by another gene; keeping the first")
        in_vocab[ids_in.index[dup.to_numpy()]] = False
    qc["n_genes_duplicate_id"] = int(dup.sum())

    cols = np.flatnonzero(in_vocab)
    Xv = X[:, cols]
    new_var = pd.DataFrame({"original_name": var_names[cols].to_numpy()}, index=pd.Index(gene_ids.iloc[cols].astype(str), name="gene_id"))

    # 3. Cell QC on the vocabulary genes (the only ones the model sees).
    counts = np.asarray(Xv.sum(axis=1)).ravel()
    n_genes = np.asarray((Xv > 0).sum(axis=1)).ravel()
    keep_cell = (n_genes > 0) & (counts >= args.min_counts) & (n_genes >= args.min_genes)
    qc["n_cells_failed_qc"] = int((~keep_cell).sum())
    qc["median_counts"] = float(np.median(counts)) if counts.size else 0.0
    qc["median_genes"] = float(np.median(n_genes)) if n_genes.size else 0.0
    log(tag, f"{int((~keep_cell).sum())} cells fail QC (no vocabulary genes, <{args.min_counts} counts or <{args.min_genes} genes)")

    obs = pd.DataFrame(index=adata.obs_names.copy())
    labels = None
    if args.role == "reference":
        if not args.label_obs or args.label_obs not in adata.obs.columns:
            raise SystemExit(
                f"--label_obs '{args.label_obs}' is not an obs column of the reference "
                f"(found: {', '.join(map(str, adata.obs.columns))})."
            )
        labels = adata.obs[args.label_obs].astype("string")
        has_label = (labels.fillna("").str.strip() != "").to_numpy(dtype=bool)
        qc["n_cells_unlabelled"] = int((~has_label).sum())
        keep_cell &= has_label

    out = ad.AnnData(X=Xv[keep_cell], obs=obs.iloc[np.flatnonzero(keep_cell)].copy(), var=new_var)
    out.X = out.X.astype(np.float32)

    if args.role == "reference":
        out.obs["label"] = labels[keep_cell].astype(str).to_numpy()
        counts_per_label = out.obs["label"].value_counts()
        rare = counts_per_label[counts_per_label < args.min_cells_per_label]
        if len(rare):
            log(tag, f"dropping {len(rare)} labels with < {args.min_cells_per_label} cells: {', '.join(rare.index[:20])}")
        out = out[~out.obs["label"].isin(rare.index)].copy()
        qc["labels_dropped_rare"] = {str(k): int(v) for k, v in rare.items()}

        if args.max_cells_per_label > 0:
            rng = np.random.default_rng(args.seed)
            picks = []
            for _, idx in out.obs.groupby("label", observed=True).indices.items():
                picks.append(idx if len(idx) <= args.max_cells_per_label
                             else rng.choice(idx, size=args.max_cells_per_label, replace=False))
            keep = np.sort(np.concatenate(picks)) if picks else np.array([], dtype=int)
            log(tag, f"capped at {args.max_cells_per_label} cells per label: {out.n_obs} -> {len(keep)} cells")
            out = out[keep].copy()

        if out.n_obs == 0 or out.obs["label"].nunique() < 2:
            raise SystemExit("Fewer than two labels remain in the reference after filtering; nothing to transfer.")
        qc["label_counts"] = {str(k): int(v) for k, v in out.obs["label"].value_counts().items()}
        log(tag, f"{out.obs['label'].nunique()} labels, {out.n_obs} cells kept")
    elif out.n_obs == 0:
        raise SystemExit("No query cells pass QC; check min_counts/min_genes and the gene mapping.")

    qc["n_cells_out"] = int(out.n_obs)
    qc["n_genes_out"] = int(out.n_vars)

    out.write_h5ad(f"{args.id}_prepped.h5ad")
    write_gene_list(f"{args.id}_genes.txt", list(out.var_names))
    write_json(f"{args.id}_qc.json", qc)


if __name__ == "__main__":
    main()
