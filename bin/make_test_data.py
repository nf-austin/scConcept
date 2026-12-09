#!/usr/bin/env python3
"""Build the tiny fixtures for `-profile test` (run once; needs internet for the scanpy download).

    python bin/make_test_data.py --outdir assets/test

From PBMC3k (raw counts + Louvain labels from scanpy's processed copy, joined on barcodes):
  reference.h5ad       ~half the cells, all genes, obs['cell_type']
  xenium_like_a.h5ad   300-gene "panel", Ensembl IDs in var['gene_ids'], NegControlProbe_* genes,
                       random obsm['spatial'], obs['cell_id']
  xenium_like_b.h5ad   different cells, SAME panel as _a (exercises panel grouping)
  cosmx_like.h5ad      a different 400-gene panel, gene symbols only, NegPrb* genes
  samplesheet.csv      all three queries, with truth_obs=cell_type so accuracy is reported

These are synthetic panels cut from scRNA-seq, so they test the plumbing and give a sanity-check
accuracy. They are not a benchmark of real spatial performance.
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp


def with_probes(adata, prefix, n, rng):
    probes = sp.csr_matrix(rng.poisson(0.05, size=(adata.n_obs, n)).astype(np.float32))
    var = pd.DataFrame(index=[f"{prefix}{i:04d}" for i in range(n)])
    for col in adata.var.columns:
        var[col] = ""
    out = ad.AnnData(X=sp.hstack([adata.X, probes]).tocsr(), obs=adata.obs.copy(), var=pd.concat([adata.var, var]))
    out.obsm = adata.obsm.copy()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", default="assets/test")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    raw = sc.datasets.pbmc3k()
    labels = sc.datasets.pbmc3k_processed().obs["louvain"].astype(str)
    raw = raw[raw.obs_names.isin(labels.index)].copy()
    raw.obs["cell_type"] = labels.loc[raw.obs_names].to_numpy()
    raw.X = sp.csr_matrix(raw.X, dtype=np.float32)
    raw.var_names_make_unique()

    order = rng.permutation(raw.n_obs)
    n = raw.n_obs
    ref_idx, a_idx, b_idx, c_idx = np.split(order, [n // 2, n // 2 + n // 6, n // 2 + 2 * (n // 6)])

    reference = raw[np.sort(ref_idx)].copy()
    reference.write_h5ad(out / "reference.h5ad")

    detected = np.asarray((raw.X > 0).mean(axis=0)).ravel()
    candidates = np.flatnonzero(np.argsort(np.argsort(-detected)) < 1500)
    xenium_genes = np.sort(rng.choice(candidates, 300, replace=False))
    cosmx_genes = np.sort(rng.choice(candidates, 400, replace=False))

    def spatial(adata):
        adata.obsm["spatial"] = rng.uniform(0, 2000, size=(adata.n_obs, 2)).astype(np.float32)
        adata.obs["cell_id"] = adata.obs_names.astype(str)
        return adata

    for name, idx in (("xenium_like_a", a_idx), ("xenium_like_b", b_idx)):
        q = spatial(raw[np.sort(idx)][:, xenium_genes].copy())
        q = with_probes(q, "NegControlProbe_", 10, rng)
        q.write_h5ad(out / f"{name}.h5ad")

    c = raw[np.sort(c_idx)][:, cosmx_genes].copy()
    c.var = pd.DataFrame(index=c.var_names.copy())  # symbols only, no Ensembl column
    c = spatial(c)
    c = with_probes(c, "NegPrb", 10, rng)
    c.write_h5ad(out / "cosmx_like.h5ad")

    pd.DataFrame([
        {"sample": "xenium_like_a", "h5ad": "xenium_like_a.h5ad", "modality": "xenium", "gene_id_column": "gene_ids", "counts_layer": "", "truth_obs": "cell_type"},
        {"sample": "xenium_like_b", "h5ad": "xenium_like_b.h5ad", "modality": "xenium", "gene_id_column": "gene_ids", "counts_layer": "", "truth_obs": "cell_type"},
        {"sample": "cosmx_like", "h5ad": "cosmx_like.h5ad", "modality": "cosmx", "gene_id_column": "", "counts_layer": "", "truth_obs": "cell_type"},
    ]).to_csv(out / "samplesheet.csv", index=False)
    print(f"wrote fixtures to {out}: reference {reference.n_obs} cells; queries {len(a_idx)}, {len(b_idx)}, {len(c_idx)} cells")


if __name__ == "__main__":
    main()
