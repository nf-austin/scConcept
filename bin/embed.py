#!/usr/bin/env python3
"""Embed a prepped h5ad with scConcept and write the CLS cell embeddings to an .npz.

The .npz holds `emb` (float32, n_cells x d), `obs_names`, and for the reference `labels`. Cells
with no expression left after a matched-panel restriction cannot be embedded; they are left out and
end up 'Unassigned' downstream.
"""

import argparse
import logging
import sys
from pathlib import Path

import anndata as ad
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scconcept_common import load_concept, log, read_gene_list  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_h5ad", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--panel", required=True, help="Gene list to restrict to; empty file = no restriction")
    p.add_argument("--output", required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--species", required=True)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_tokens", type=int, default=0, help="0 = model default")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--flash_attention", choices=["auto", "true", "false"], default="auto")
    p.add_argument("--use_gpu", action="store_true")
    p.add_argument("--with_labels", action="store_true", help="Store obs['label'] (reference)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    tag = f"embed:{args.id}"

    adata = ad.read_h5ad(args.input_h5ad)
    panel = read_gene_list(args.panel)
    if panel:
        adata = adata[:, adata.var_names.isin(panel)].copy()
        log(tag, f"restricted to the matched panel: {adata.n_vars} genes")

    nonempty = np.asarray((adata.X > 0).sum(axis=1)).ravel() > 0
    if not nonempty.all():
        log(tag, f"{int((~nonempty).sum())} cells have no expression on this panel and are not embedded")
        adata = adata[nonempty].copy()
    if adata.n_obs == 0:
        raise SystemExit("No cells left to embed on this panel.")

    concept = load_concept(args.model_dir, args.flash_attention, args.use_gpu)
    log(tag, f"embedding {adata.n_obs} cells x {adata.n_vars} genes")
    result = concept.extract_embeddings(
        adata=adata,
        species=args.species,
        gene_id_column=None,  # prep.py already made var_names the model's Ensembl IDs
        batch_size=args.batch_size,
        max_tokens=args.max_tokens or None,
        num_workers=args.num_workers,
        return_type="numpy",
    )
    emb = np.asarray(result["cls_cell_emb"], dtype=np.float32)
    if emb.shape[0] != adata.n_obs or not np.isfinite(emb).all():
        raise SystemExit(f"scConcept returned {emb.shape} embeddings with non-finite values or a wrong cell count.")
    log(tag, f"embedding shape {emb.shape}")

    payload = {"emb": emb, "obs_names": adata.obs_names.to_numpy(dtype=str)}
    if args.with_labels:
        payload["labels"] = adata.obs["label"].to_numpy(dtype=str)
    np.savez_compressed(args.output, **payload)


if __name__ == "__main__":
    main()
