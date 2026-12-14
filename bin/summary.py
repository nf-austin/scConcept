#!/usr/bin/env python3
"""One row per sample across the run: summary.tsv plus a self-contained summary.html."""

import argparse
import html
import json
from pathlib import Path

import pandas as pd


def row(run: dict) -> dict:
    qc, panel, metrics = run.get("qc") or {}, run.get("panel") or {}, run.get("metrics") or {}
    n = run.get("n_cells") or 0
    return {
        "sample": run["id"],
        "modality": run.get("modality") or "",
        "cells": n,
        "assigned_pct": round(100 * run.get("n_assigned", 0) / n, 1) if n else None,
        "unknown_pct": round(100 * run.get("n_unknown", 0) / n, 1) if n else None,
        "unassigned_pct": round(100 * run.get("n_unassigned", 0) / n, 1) if n else None,
        "mean_confidence": round(run["mean_confidence"], 3) if run.get("mean_confidence") is not None else None,
        "query_genes": panel.get("n_query_genes"),
        "shared_genes": panel.get("n_shared_genes"),
        "embedded_genes": panel.get("n_panel_genes"),
        "panel_mode": panel.get("panel_mode"),
        "gene_mapping_rate": qc.get("gene_mapping_rate"),
        "count_mapping_rate": qc.get("count_mapping_rate"),
        "control_probes_removed": qc.get("n_control_probes_removed"),
        "accuracy": round(metrics["accuracy"], 3) if metrics.get("accuracy") is not None else None,
        "f1_macro": round(metrics["f1_macro"], 3) if metrics.get("f1_macro") is not None else None,
        "top_labels": ", ".join(f"{k} ({v})" for k, v in list((run.get("label_counts") or {}).items())[:5]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--reference_qc", required=True)
    args = p.parse_args()

    runs = [json.loads(Path(f).read_text()) for f in args.inputs]
    table = pd.DataFrame([row(r) for r in runs]).sort_values("sample")
    table.to_csv("summary.tsv", sep="\t", index=False)

    ref = json.loads(Path(args.reference_qc).read_text())
    ref_items = [
        ("cells in reference file", ref.get("n_cells_in")),
        ("cells used (after label filters and caps)", ref.get("n_cells_out")),
        ("labels used", len(ref.get("label_counts") or {})),
        ("labels dropped as too rare", ", ".join(ref.get("labels_dropped_rare") or {}) or "none"),
        ("genes in model vocabulary", f"{ref.get('n_genes_mapped')} ({ref.get('gene_mapping_rate', 0):.1%} of genes, {ref.get('count_mapping_rate', 0):.1%} of counts)"),
    ]
    ref_html = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>" for k, v in ref_items)

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>scConcept label transfer summary</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
 table {{ border-collapse: collapse; font-size: 0.85rem; margin-bottom: 2rem; }}
 th, td {{ border: 1px solid #ddd; padding: 0.3rem 0.6rem; text-align: left; }}
 thead th {{ background: #f4f4f4; }}
 .note {{ color: #666; font-size: 0.85rem; max-width: 60rem; }}
</style></head><body>
<h1>scConcept label transfer</h1>
<h2>Reference</h2><table>{ref_html}</table>
<h2>Queries</h2>
{table.to_html(index=False, na_rep="", border=0, escape=True)}
<p class="note">assigned/unknown/unassigned are percentages of the query's cells. Unknown = confidence below
--unknown_threshold. Unassigned = failed QC or had no expressed genes the model can read.
accuracy and f1_macro are only shown for samples with a truth_obs column. Per-sample detail is in
&lt;sample&gt;/&lt;sample&gt;_report.pdf.</p>
</body></html>
"""
    Path("summary.html").write_text(page)


if __name__ == "__main__":
    main()
