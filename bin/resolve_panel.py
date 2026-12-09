#!/usr/bin/env python3
"""Work out which genes a query is embedded with, and which reference embedding it pairs with.

--panel_mode full (default, the scConcept authors' setup): reference and query each keep all their
vocabulary genes. Every query pairs with the single reference embedding, hash 'full'.

--panel_mode matched (opt-in, not validated by the authors): reference and query are both cut to
their shared genes. Queries with the same shared panel get the same hash, so the reference is
embedded once per distinct panel, not once per sample.
"""

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scconcept_common import log, read_gene_list, write_gene_list, write_json  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", required=True)
    p.add_argument("--query_genes", required=True)
    p.add_argument("--reference_genes", required=True)
    p.add_argument("--panel_mode", choices=["full", "matched"], required=True)
    p.add_argument("--min_panel_genes", type=int, default=50)
    args = p.parse_args()

    tag = f"panel:{args.id}"
    query = set(read_gene_list(args.query_genes))
    reference = set(read_gene_list(args.reference_genes))
    shared = sorted(query & reference)

    stats = {
        "panel_mode": args.panel_mode,
        "n_query_genes": len(query),
        "n_reference_genes": len(reference),
        "n_shared_genes": len(shared),
        "frac_query_genes_in_reference": round(len(shared) / len(query), 4) if query else 0.0,
    }
    log(tag, f"query {len(query)} genes, reference {len(reference)} genes, shared {len(shared)}")

    if args.panel_mode == "matched":
        if len(shared) < args.min_panel_genes:
            raise SystemExit(
                f"Only {len(shared)} genes are shared between query and reference (min_panel_genes="
                f"{args.min_panel_genes}). Too few to embed both on a matched panel."
            )
        panel = shared
        panel_hash = hashlib.sha1("\n".join(panel).encode()).hexdigest()[:12]
    else:
        if len(query) < args.min_panel_genes:
            raise SystemExit(
                f"The query has only {len(query)} genes in the model vocabulary (min_panel_genes="
                f"{args.min_panel_genes})."
            )
        if stats["frac_query_genes_in_reference"] < 0.5:
            log(tag, "WARNING: under half of the query's genes are measured in the reference. With "
                     "panel_mode=full each side is embedded on its own genes; consider checking the "
                     "result against --panel_mode matched.")
        panel = []  # empty = no restriction
        panel_hash = "full"

    if len(panel) and len(panel) < 200:
        log(tag, f"WARNING: small panel ({len(panel)} genes); expect lower label-transfer accuracy.")

    stats["n_panel_genes"] = len(panel) if panel else len(query)
    stats["panel_hash"] = panel_hash
    write_gene_list("panel.txt", panel)
    Path("panel_hash.txt").write_text(panel_hash + "\n")
    write_json(f"{args.id}_panel.json", stats)


if __name__ == "__main__":
    main()
