#!/usr/bin/env python3
"""Label transfer on scConcept embeddings, following the scConcept authors' benchmark code.

  transfer.py fit      reference .npz -> classifier .npz   (once per reference embedding)
  transfer.py predict  query .npz + classifier -> labelled copy of the ORIGINAL query h5ad

Classifiers (theislab/scConcept_rep, src/scconcept_rep/celltype/celltype_pred.py):

  linear (default, the authors' main benchmark classifier) -- Dropout -> Linear on the embeddings,
    AdamW lr 0.005 / weight_decay 0.01, dropout 0.1 (both doubled with < 5000 training cells or
    embeddings wider than 1024), batch 256, stratified 10 % validation split (random_state 42), early
    stopping on validation macro-F1 checked every 300 steps (patience 5, min_delta 0.003),
    max 1000 epochs, no class weights. Final weights are kept, as Lightning's EarlyStopping does.
  knn -- KNeighborsClassifier(n_neighbors=10, algorithm='brute'), euclidean, uniform weights, as in
    their HLCA -> spatial atlas-mapping notebook (embeddings are unit-norm, so this is cosine order).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scconcept_common import LATENT_KEY, log, write_json  # noqa: E402


# ---------------------------------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------------------------------


def fit_linear(emb, labels, lr, seed, tag):
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split

    classes = np.unique(labels)  # sorted, like sklearn's LabelEncoder
    y = np.searchsorted(classes, labels)
    if np.bincount(y).min() < 2 or int(np.ceil(0.1 * len(y))) < len(classes):
        raise SystemExit(
            "The linear probe's stratified 10 % validation split needs at least 2 cells per label and "
            "at least as many validation cells as labels. Raise --min_cells_per_label (the authors use "
            "50) or use --classifier knn."
        )

    x_tr, x_val, y_tr, y_val = train_test_split(emb, y, test_size=0.1, stratify=y, random_state=42)

    dropout, weight_decay = 0.1, 0.01
    if emb.shape[1] > 1024 or len(y_tr) < 5000:
        dropout, weight_decay = dropout * 2, weight_decay * 2
        log(tag, "small reference or wide embedding: doubling dropout/weight decay, as the authors do")

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Dropout(dropout), nn.Linear(emb.shape[1], len(classes))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    xt = torch.tensor(x_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    xv = torch.tensor(x_val, dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)

    batch_size, val_every, patience, min_delta, max_epochs = 256, 300, 5, 0.003, 1000
    best, wait, step, stop = -np.inf, 0, 0, False
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for start in range(0, len(xt), batch_size):
            idx = order[start:start + batch_size]
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % val_every == 0:
                model.eval()
                with torch.no_grad():
                    pred = model(xv).argmax(dim=1).cpu().numpy()
                model.train()
                score = f1_score(y_val, pred, average="macro", labels=np.arange(len(classes)), zero_division=0)
                if score > best + min_delta:
                    best, wait = score, 0
                else:
                    wait += 1
                log(tag, f"epoch {epoch} step {step}: val macro-F1 {score:.4f} (best {best:.4f}, wait {wait})")
                if wait >= patience:
                    stop = True
                    break
        if stop:
            break
    log(tag, f"linear probe trained for {step} steps ({epoch + 1} epochs)")

    linear = model[1]
    return {
        "kind": np.array("linear"),
        "classes": classes.astype(str),
        "W": linear.weight.detach().cpu().numpy().astype(np.float32),
        "b": linear.bias.detach().cpu().numpy().astype(np.float32),
        "val_macro_f1": np.array(best if np.isfinite(best) else np.nan),
    }


def cmd_fit(args):
    tag = f"fit:{args.panel_hash}"
    ref = np.load(args.reference_npz, allow_pickle=False)
    emb, labels = ref["emb"], ref["labels"].astype(str)
    log(tag, f"{args.classifier} classifier on {emb.shape[0]} reference cells, {len(np.unique(labels))} labels")

    if args.classifier == "linear":
        out = fit_linear(emb, labels, args.linear_lr, args.seed, tag)
    else:
        out = {"kind": np.array("knn"), "classes": np.unique(labels).astype(str), "emb": emb,
               "labels": labels, "k": np.array(args.knn_k)}
    np.savez_compressed(args.output, **out)


# ---------------------------------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------------------------------


def predict(clf, emb):
    kind = str(clf["kind"])
    classes = clf["classes"].astype(str)
    if kind == "linear":
        logits = emb @ clf["W"].T + clf["b"]
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        return classes[probs.argmax(axis=1)], probs.max(axis=1)

    from sklearn.neighbors import KNeighborsClassifier

    k = int(min(int(clf["k"]), len(clf["labels"])))
    knn = KNeighborsClassifier(n_neighbors=k, algorithm="brute", metric="euclidean")
    knn.fit(clf["emb"], clf["labels"].astype(str))
    probs = knn.predict_proba(emb)
    return knn.classes_[probs.argmax(axis=1)].astype(str), probs.max(axis=1)


def truth_metrics(truth, pred, reference_classes):
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    truth = truth.astype("string")
    known = truth.notna().to_numpy(dtype=bool)
    in_ref = known & truth.isin(reference_classes).fillna(False).to_numpy(dtype=bool)
    excluded = sorted(set(truth[known & ~in_ref].astype(str)))
    t, p = truth[in_ref].astype(str).to_numpy(), pred[in_ref]
    if t.size == 0:
        return {"n_evaluated": 0, "note": "no query cell has a truth label that exists in the reference"}
    eval_labels = np.unique(t)
    return {
        "n_evaluated": int(t.size),
        "n_excluded_truth_not_in_reference": int((known & ~in_ref).sum()),
        "truth_labels_not_in_reference": excluded,
        "accuracy": float(accuracy_score(t, p)),
        "f1_macro": float(f1_score(t, p, labels=eval_labels, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(t, p, labels=eval_labels, average="weighted", zero_division=0)),
        "per_class": classification_report(t, p, labels=eval_labels, output_dict=True, zero_division=0),
        "note": "Unassigned/Unknown cells count as errors; cells whose truth label is absent from the reference are excluded, as in the authors' benchmark.",
    }


def cmd_predict(args):
    import anndata as ad
    import pandas as pd

    tag = f"predict:{args.id}"
    clf = np.load(args.classifier_npz, allow_pickle=False)
    q = np.load(args.query_npz, allow_pickle=False)
    qc = json.loads(Path(args.qc_json).read_text())
    panel = json.loads(Path(args.panel_json).read_text())

    pred, conf = predict(clf, q["emb"])
    adata = ad.read_h5ad(args.input_h5ad)
    pos = adata.obs_names.get_indexer(q["obs_names"])
    if (pos < 0).any():
        raise SystemExit("Embedded cell IDs do not match the input h5ad's obs_names.")

    labels = np.full(adata.n_obs, "Unassigned", dtype=object)
    status = np.full(adata.n_obs, "unassigned", dtype=object)
    confidence = np.full(adata.n_obs, np.nan, dtype=np.float32)
    labels[pos], confidence[pos], status[pos] = pred, conf, "assigned"
    if args.unknown_threshold > 0:
        low = pos[conf < args.unknown_threshold]
        labels[low], status[low] = "Unknown", "unknown"

    adata.obs["scconcept_label"] = pd.Categorical(labels)
    adata.obs["scconcept_confidence"] = confidence
    adata.obs["scconcept_status"] = pd.Categorical(status, categories=["assigned", "unknown", "unassigned"])
    if args.save_embeddings:
        full = np.full((adata.n_obs, q["emb"].shape[1]), np.nan, dtype=np.float32)
        full[pos] = q["emb"]
        adata.obsm[LATENT_KEY] = full

    metrics = None
    if args.truth_obs:
        if args.truth_obs not in adata.obs.columns:
            raise SystemExit(f"truth_obs '{args.truth_obs}' is not an obs column of {args.id}.")
        metrics = truth_metrics(adata.obs[args.truth_obs], labels, clf["classes"].astype(str))
        write_json(f"{args.id}_metrics.json", metrics)
        if metrics.get("n_evaluated"):
            log(tag, f"accuracy {metrics['accuracy']:.3f}, macro-F1 {metrics['f1_macro']:.3f} on {metrics['n_evaluated']} cells")

    run = {
        "id": args.id,
        "modality": args.modality,
        "classifier": str(clf["kind"]),
        "unknown_threshold": args.unknown_threshold,
        "truth_obs": args.truth_obs or None,
        "n_cells": int(adata.n_obs),
        "n_assigned": int((status == "assigned").sum()),
        "n_unknown": int((status == "unknown").sum()),
        "n_unassigned": int((status == "unassigned").sum()),
        "mean_confidence": float(np.nanmean(confidence)) if np.isfinite(confidence).any() else None,
        "label_counts": {str(k): int(v) for k, v in pd.Series(labels).value_counts().items()},
        "qc": qc,
        "panel": panel,
        "metrics": {k: v for k, v in (metrics or {}).items() if k != "per_class"} or None,
    }
    adata.uns["scconcept_run"] = json.dumps(run, default=str)
    write_json(f"{args.id}_transfer.json", run)

    cell_ids = adata.obs["cell_id"].astype(str).to_numpy() if "cell_id" in adata.obs.columns else adata.obs_names.to_numpy(dtype=str)
    pd.DataFrame({"cell_id": cell_ids, "label": labels, "confidence": confidence, "status": status}).to_csv(
        f"{args.id}_predictions.csv", index=False
    )
    if args.xenium_groups_csv and args.modality.lower() == "xenium":
        # Xenium Explorer "Cell groups" import: a CSV with columns cell_id,group.
        pd.DataFrame({"cell_id": cell_ids, "group": labels}).to_csv(f"{args.id}_xenium_cell_groups.csv", index=False)

    try:
        with ad.settings.override(allow_write_nullable_strings=True):
            adata.write_h5ad(f"{args.id}_labelled.h5ad", compression="gzip")
    except AttributeError:  # anndata without that setting
        adata.write_h5ad(f"{args.id}_labelled.h5ad", compression="gzip")
    log(tag, f"{run['n_assigned']} assigned, {run['n_unknown']} unknown, {run['n_unassigned']} unassigned")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit")
    f.add_argument("--reference_npz", required=True)
    f.add_argument("--panel_hash", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--classifier", choices=["linear", "knn"], required=True)
    f.add_argument("--knn_k", type=int, default=10)
    f.add_argument("--linear_lr", type=float, default=0.005)
    f.add_argument("--seed", type=int, default=0)

    r = sub.add_parser("predict")
    r.add_argument("--id", required=True)
    r.add_argument("--modality", default="")
    r.add_argument("--input_h5ad", required=True)
    r.add_argument("--query_npz", required=True)
    r.add_argument("--classifier_npz", required=True)
    r.add_argument("--qc_json", required=True)
    r.add_argument("--panel_json", required=True)
    r.add_argument("--truth_obs", default="")
    r.add_argument("--unknown_threshold", type=float, default=0.0)
    r.add_argument("--save_embeddings", action="store_true")
    r.add_argument("--xenium_groups_csv", action="store_true")

    args = p.parse_args()
    cmd_fit(args) if args.cmd == "fit" else cmd_predict(args)


if __name__ == "__main__":
    main()
