# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this pipeline does

Transfers cell-type labels from one labelled reference h5ad to many query h5ads of any technology
(scRNA-seq, Xenium, CosMx, ...) by embedding both with a **pretrained** scConcept model and
training a classifier on the reference embeddings. It never trains or adapts scConcept itself.
Layout and conventions mirror the sibling `../scArches` pipeline.

## Running and testing

The development machine has Nextflow 26.04 (strict v2 parser) but no Python data stack or container
runs. `nextflow lint` and `-stub-run` work locally; the default JDK (27) is too new, so prefix them
with `JAVA_HOME="$(brew --prefix openjdk@25)/libexec/openjdk.jdk/Contents/Home"` and unset
`JAVA_CMD`. Real runs are done by the user, following the README's "Testing" section.

Nextflow pitfalls already hit (lint does not catch them; `-stub-run` does):
- A `publishDir` path that mentions an input (`meta.id`) must be a closure, `path: { ... }`. A plain
  string is evaluated when the module loads.
- A `val` input cannot be null: pass `params.x ?: <default>` for params that default to null.
- `process.container` in `nextflow.config` must not be a closure reading params: it is evaluated at
  session start, before script params exist.

## Architecture

`main.nf` wires the modules; Python CLIs live in `bin/` and are called bare (Nextflow puts `bin/` on
PATH). Every process has a `stub:` block.

| Module | Processes | Script |
|---|---|---|
| `modules/model` | `FETCH_MODEL` | `fetch_model.py` |
| `modules/prep` | `PREP_REFERENCE`, `PREP_QUERY` | `prep.py` |
| `modules/panel` | `RESOLVE_PANEL` | `resolve_panel.py` |
| `modules/embed` | `EMBED` (included as `EMBED_REFERENCE`, `EMBED_QUERY`) | `embed.py` |
| `modules/transfer` | `FIT_CLASSIFIER`, `TRANSFER_LABELS` | `transfer.py fit` / `transfer.py predict` |
| `modules/report` | `SAMPLE_REPORT`, `SUMMARY` | `report.py`, `summary.py` |

- **Shared helper.** `bin/scconcept_common.py` holds the gene-vocabulary loading, gene-ID resolution
  and the offline model loader `load_concept()`. Scripts import it after adding their own directory
  to `sys.path`.
- **Data flow.**
  - The prepped h5ads are intermediates: `var_names` = the model's Ensembl IDs, and only cells that
    can be embedded are kept.
  - Embeddings travel as `.npz` (`emb`, `obs_names`, plus `labels` for the reference).
  - `TRANSFER_LABELS` writes results back onto the **original** query h5ad by obs_names. Cells
    missing from the embedding become `Unassigned`.
- **Panel hash.** `RESOLVE_PANEL` writes `panel_hash.txt`:
  - `full` in full mode;
  - in matched mode, a sha1 of the shared gene list.

  `main.nf` reads it into `meta.panel_hash` and uses it as the key for `unique` (one reference
  embedding per panel), `combine(by: 0)` with the fitted classifier, and the report.

## scConcept facts the code depends on (sc-concept 0.2.5)

- **Loading.**
  - `load_config_and_model(model_name=...)` always calls HuggingFace `list_repo_files`, even when
    the files are cached. `load_concept()` therefore always uses the direct-path form:
    `config`, `model_path` and the `gene_mappings` **directory**. This is confirmed by nf-core
    `scdownstream`'s scConcept module.
  - Flash attention is set via `cfg.model.flash_attention` before loading.
  - The 0.2.5 `load_config_and_model` has no `strict` argument.
- **`extract_embeddings`.**
  - It has no device argument: CUDA if visible, else CPU, under bf16 autocast.
  - It reads `adata.X` (no layer argument) and ranks genes within each cell (`rank_encoding`,
    `top-nonzero`, `max_tokens`).
  - Unknown genes are dropped silently.
- **Flash attention.** scConcept only falls back from flash attention when `flash_attn` is **not
  installed**. With it installed (the `-cuda` image), CPU runs and pre-Ampere GPUs need
  `flash_attention=false`. That is what `--flash_attention auto` does.
- **Gene mapping.** `gene_mappings/<species>.csv` has `gene_id`, `gene_name`, `token`. Symbol
  mapping is case-folded, first occurrence wins. `prep.py` re-implements this with pandas so CPU
  steps need no torch.

## Where the defaults come from

The scConcept authors' reproducibility repo is `theislab/scConcept_rep`; see
`src/scconcept_rep/celltype/{01_benchmark.py, celltype_pred.py}`, `utils/pytorch_mlp.py` and
`atlas_mapping/mapping.ipynb`. In their benchmarks:
- **Linear probe** (the main classifier): AdamW, lr 0.005, weight decay 0.01, dropout 0.1 (both
  doubled with fewer than 5000 training cells or embeddings wider than 1024), batch 256, early stopping on val macro-F1 every 300
  steps (patience 5, min_delta 0.003).
- **kNN:** k = 10, uniform.
- **Rare labels:** min 50 cells per label.
- **Panels:** reference on its full genes, query on its panel.

`transfer.py` re-implements the probe in plain torch. Keep it in step with that code if the defaults
change.

## Open items

- Confirm that the Xenium Explorer cell-groups CSV columns (`cell_id,group`) are what the current
  Explorer version imports.
- The `-cuda` image build is manual-only until a GPU run is verified, then set `CUDA_ON_PUSH: 'true'`
  in `.github/workflows/docker.yml`.
