#!/usr/bin/env python3
"""Per-sample label-transfer report (PDF).

Pages: spatial map of labels, spatial confidence + histogram, label proportions vs the reference,
joint UMAP of reference + query embeddings, confusion matrix (if truth labels), QC table.
"""

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scconcept_common import LATENT_KEY, log  # noqa: E402

MAX_UMAP_REF, MAX_UMAP_QUERY, MAX_SPATIAL = 20_000, 50_000, 300_000


def _palette(labels):
    cats = sorted(set(labels))
    cmap = plt.get_cmap("tab20", max(len(cats), 1))
    colors = {c: cmap(i % 20) for i, c in enumerate(cats)}
    colors.update({"Unassigned": (0.85, 0.85, 0.85, 1.0), "Unknown": (0.5, 0.5, 0.5, 1.0)})
    return colors


def _subsample(n, cap, rng):
    return np.arange(n) if n <= cap else np.sort(rng.choice(n, cap, replace=False))


def _legend(ax, colors, labels):
    present = [c for c in colors if c in set(labels)]
    handles = [plt.Line2D([], [], marker="o", ls="", color=colors[c], label=c) for c in present]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)


def page_spatial(pdf, adata, colors, title, rng):
    if "spatial" not in adata.obsm:
        return
    xy = np.asarray(adata.obsm["spatial"])[:, :2]
    idx = _subsample(adata.n_obs, MAX_SPATIAL, rng)
    labels = adata.obs["scconcept_label"].astype(str).to_numpy()
    size = max(0.5, 30000 / max(len(idx), 1))

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.scatter(xy[idx, 0], xy[idx, 1], c=[colors[l] for l in labels[idx]], s=size, linewidths=0, rasterized=True)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(f"{title}: predicted labels")
    _legend(ax, colors, labels[idx])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 9))
    conf = adata.obs["scconcept_confidence"].to_numpy()
    # Unassigned cells have NaN confidence. scatter() skips non-finite values unless plotnonfinite
    # is set, and then draws them in the colormap's "bad" colour, which is transparent by default.
    cmap = plt.get_cmap("viridis").with_extremes(bad=colors["Unassigned"])
    sc_ = ax.scatter(xy[idx, 0], xy[idx, 1], c=conf[idx], s=size, cmap=cmap, vmin=0, vmax=1,
                     plotnonfinite=True, linewidths=0, rasterized=True)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(f"{title}: prediction confidence (grey = unassigned)")
    fig.colorbar(sc_, ax=ax, shrink=0.6)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_confidence_and_proportions(pdf, adata, ref_labels, colors, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 2]})
    conf = adata.obs["scconcept_confidence"].dropna().to_numpy()
    ax1.hist(conf, bins=40, range=(0, 1), color="#4c72b0")
    ax1.set_xlabel("confidence")
    ax1.set_ylabel("cells")
    ax1.set_title("Confidence distribution")

    q = adata.obs["scconcept_label"].astype(str).value_counts(normalize=True)
    r = pd.Series(ref_labels).value_counts(normalize=True)
    cats = sorted(set(q.index) | set(r.index), key=lambda c: -q.get(c, 0))
    x = np.arange(len(cats))
    ax2.bar(x - 0.2, [r.get(c, 0) for c in cats], 0.4, label="reference (after caps)", color="#bbbbbb")
    ax2.bar(x + 0.2, [q.get(c, 0) for c in cats], 0.4, label="query (predicted)", color=[colors.get(c, "k") for c in cats])
    ax2.set_xticks(x, cats, rotation=90, fontsize=7)
    ax2.set_ylabel("fraction of cells")
    ax2.set_title("Label proportions")
    ax2.legend(fontsize=8)
    fig.suptitle(title)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_joint_umap(pdf, adata, ref, colors, title, rng):
    if LATENT_KEY not in adata.obsm:
        log("report", "no query embedding in the h5ad (save_embeddings=false); skipping joint UMAP")
        return
    import scanpy as sc

    q_emb = np.asarray(adata.obsm[LATENT_KEY])
    ok = np.isfinite(q_emb).all(axis=1)
    qi = np.flatnonzero(ok)
    qi = qi[_subsample(len(qi), MAX_UMAP_QUERY, rng)]
    ri = _subsample(len(ref["labels"]), MAX_UMAP_REF, rng)

    emb = np.vstack([ref["emb"][ri], q_emb[qi]])
    obs = pd.DataFrame({
        "dataset": ["reference"] * len(ri) + ["query"] * len(qi),
        "label": np.concatenate([ref["labels"][ri].astype(str), adata.obs["scconcept_label"].astype(str).to_numpy()[qi]]),
    })
    joint = ad.AnnData(X=np.zeros((len(obs), 1), dtype=np.float32), obs=obs)
    joint.obsm["X_emb"] = emb
    sc.pp.neighbors(joint, use_rep="X_emb")
    sc.tl.umap(joint)
    um = joint.obsm["X_umap"]

    size = min(8.0, max(0.5, 20000 / max(len(obs), 1)))  # visible on small runs, not a blob on big ones
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for name, color in (("reference", "#bbbbbb"), ("query", "#c44e52")):
        m = (obs["dataset"] == name).to_numpy()
        axes[0].scatter(um[m, 0], um[m, 1], s=size, c=color, label=name, linewidths=0, rasterized=True)
    axes[0].legend(markerscale=max(1.0, 3 / np.sqrt(size)))  # legend dots ~3 pt wide whatever the point size
    axes[0].set_title("Reference vs query (mixing)")
    labels = obs["label"].to_numpy()
    axes[1].scatter(um[:, 0], um[:, 1], s=size, c=[colors.get(l, "k") for l in labels], linewidths=0, rasterized=True)
    axes[1].set_title("Reference labels / query predictions")
    _legend(axes[1], colors, labels)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{title}: joint UMAP of scConcept embeddings")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_confusion(pdf, adata, truth_obs, metrics, title):
    if not truth_obs or truth_obs not in adata.obs.columns:
        return
    truth = adata.obs[truth_obs].astype("string")
    pred = adata.obs["scconcept_label"].astype(str)
    ok = truth.notna().to_numpy(dtype=bool)
    table = pd.crosstab(truth[ok].astype(str), pred[ok])
    frac = table.div(table.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(max(8, 0.4 * frac.shape[1] + 4), max(6, 0.4 * frac.shape[0] + 3)))
    im = ax.imshow(frac.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(frac.shape[1]), frac.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(frac.shape[0]), frac.index, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel(f"truth ({truth_obs})")
    fig.colorbar(im, ax=ax, shrink=0.6, label="fraction of truth row")
    subtitle = ""
    if metrics and metrics.get("n_evaluated"):
        subtitle = f" -- accuracy {metrics['accuracy']:.3f}, macro-F1 {metrics['f1_macro']:.3f} (n={metrics['n_evaluated']})"
    ax.set_title(f"{title}: confusion matrix{subtitle}")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_qc(pdf, run, title):
    qc, panel = run.get("qc", {}), run.get("panel", {})
    rows = [
        ("modality", run.get("modality") or "-"),
        ("classifier", run.get("classifier")),
        ("cells in input", run.get("n_cells")),
        ("cells assigned", run.get("n_assigned")),
        ("cells unknown (below threshold)", run.get("n_unknown")),
        ("cells unassigned (failed QC / not embeddable)", run.get("n_unassigned")),
        ("mean confidence", f"{run['mean_confidence']:.3f}" if run.get("mean_confidence") is not None else "-"),
        ("gene IDs from", qc.get("gene_id_source")),
        ("control probes removed", qc.get("n_control_probes_removed")),
        ("genes mapped to model vocabulary", f"{qc.get('n_genes_mapped')} ({qc.get('gene_mapping_rate', 0):.1%} of genes, {qc.get('count_mapping_rate', 0):.1%} of counts)"),
        ("median counts / genes per cell", f"{qc.get('median_counts')} / {qc.get('median_genes')}"),
        ("panel mode", panel.get("panel_mode")),
        ("query genes / reference genes / shared", f"{panel.get('n_query_genes')} / {panel.get('n_reference_genes')} / {panel.get('n_shared_genes')}"),
        ("genes embedded with", panel.get("n_panel_genes")),
    ]
    fig, ax = plt.subplots(figsize=(11, 0.4 * len(rows) + 1))
    ax.axis("off")
    tbl = ax.table(cellText=[[k, str(v)] for k, v in rows], colLabels=["", "value"], loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.3)
    ax.set_title(f"{title}: QC summary")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labelled_h5ad", required=True)
    p.add_argument("--transfer_json", required=True)
    p.add_argument("--reference_npz", required=True)
    p.add_argument("--output_pdf", required=True)
    args = p.parse_args()

    rng = np.random.default_rng(0)
    run = json.loads(Path(args.transfer_json).read_text())
    metrics = run.get("metrics")
    adata = ad.read_h5ad(args.labelled_h5ad)
    ref = np.load(args.reference_npz, allow_pickle=False)
    title = f"{run['id']}" + (f" ({run['modality']})" if run.get("modality") else "")

    colors = _palette(list(ref["labels"].astype(str)) + list(adata.obs["scconcept_label"].astype(str)))
    with PdfPages(args.output_pdf) as pdf:
        page_qc(pdf, run, title)
        page_spatial(pdf, adata, colors, title, rng)
        page_confidence_and_proportions(pdf, adata, ref["labels"].astype(str), colors, title)
        page_joint_umap(pdf, adata, ref, colors, title, rng)
        page_confusion(pdf, adata, run.get("truth_obs"), metrics, title)
    log("report", f"wrote {args.output_pdf}")


if __name__ == "__main__":
    main()
