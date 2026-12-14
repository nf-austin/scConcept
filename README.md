# nf-austin/scConcept

A Nextflow DSL2 pipeline that **transfers cell-type labels from one labelled dataset to many others
across technologies** (scRNA-seq → Xenium, scRNA-seq → CosMx, CosMx → Xenium, Xenium → CosMx, or
any combination), using pretrained [scConcept](https://github.com/theislab/scconcept) models.

scConcept is a transformer trained contrastively so that two different gene subsets ("panels")
of the same cell embed together. That makes its embedding largely panel-agnostic: a 300-gene
Xenium cell and a whole-transcriptome scRNA-seq cell of the same type land close together. The
pipeline only **applies** pretrained models. It never trains or adapts them.

## How labels are transferred

The defaults follow the scConcept authors' own evaluation code
([theislab/scConcept_rep](https://github.com/theislab/scConcept_rep), `src/scconcept_rep/celltype/`):

- **Embedding.** Reference and query are each embedded on all of their own genes
  (`--panel_mode full`). This is the setup of the authors' scRNA-seq → spatial and small-panel
  benchmarks.
- **Classifier.** A **linear probe** trained on the reference embeddings (`--classifier linear`),
  the classifier of the authors' main cell-type benchmark:
  - Dropout → Linear, AdamW, learning rate 0.005, weight decay 0.01;
  - early stopping on validation macro-F1.

  `--classifier knn` uses their atlas-mapping alternative: 10 nearest neighbours, uniform vote.
- **Rare labels.** Reference labels with fewer than 50 cells are dropped (`--min_cells_per_label`),
  as the authors do.

`--panel_mode matched` cuts reference and query to their shared genes before embedding. It is an
opt-in experiment that the authors did not evaluate. It is useful to compare against when a query
shares few genes with the reference.

## Pipeline steps

1. **FETCH_MODEL**: downloads the pretrained model from HuggingFace once and publishes it to
   `results/model/scconcept_model`. Skipped with `--model_dir`.
2. **PREP_REFERENCE / PREP_QUERY**: per dataset, in order:
   - check the matrix holds counts (not scaled);
   - remove control probes;
   - resolve gene IDs to the model's Ensembl vocabulary (from a var column, Ensembl `var_names`, or
     gene symbols);
   - flag cells with too few counts.

   For the reference, it also drops unlabelled cells and rare labels, then caps cells per label.
3. **RESOLVE_PANEL**: per query, works out the genes it is embedded with and which reference
   embedding it pairs with.
4. **EMBED_REFERENCE / EMBED_QUERY** (GPU-capable): scConcept CLS embeddings. The reference is
   embedded once per distinct panel, which in `full` mode means once in total.
5. **FIT_CLASSIFIER**: trains the classifier once per reference embedding, so all slides that
   share a panel are labelled by the same model.
6. **TRANSFER_LABELS**: predicts every query cell and writes the results back onto **the original
   query h5ad**, so no cell or gene is lost.
7. **SAMPLE_REPORT / SUMMARY**: a per-sample PDF and a run-wide summary table.

## Requirements

- Nextflow >= 24.04.0
- Docker (local) or Singularity/Apptainer (HPC); Conda works as a fallback
- Optional: a GPU (strongly recommended for references over ~100k cells), a SLURM cluster

## Usage

```bash
nextflow run nf-austin/scConcept \
    -profile docker \
    --reference /data/scrna_reference.h5ad \
    --label_obs cell_type \
    --input samplesheet.csv \
    --outdir results
```

### Samplesheet

| Column | Required | Meaning |
|---|---|---|
| `sample` | yes | Unique ID; becomes the output folder. Letters, digits, `.`, `_`, `-`. `reference` is reserved. |
| `h5ad` | yes | Query AnnData. Relative paths resolve against the samplesheet's folder. |
| `modality` | no | Free text (`xenium`, `cosmx`, `merfish`, `scrna`, ...). `xenium` also writes a Xenium Explorer cell-groups CSV. |
| `gene_id_column` | no | `var` column holding Ensembl IDs. Blank = use `var_names` if they are Ensembl IDs, else map gene symbols. |
| `counts_layer` | no | `layers` key holding counts. Blank = `X`. |
| `truth_obs` | no | `obs` column with known labels: adds accuracy, F1 and a confusion matrix for that sample. |

See `assets/samplesheet_example.csv`.

### Cross-technology checklist

- **Counts, not scaled data.** scConcept reads `X` (or `counts_layer`) and uses only the *rank* of
  each gene within a cell. Per-cell normalisation is harmless; z-scoring or `sc.pp.scale` corrupts
  the ranks, and prep refuses negative values.
- **Gene identifiers.**
  - Xenium h5ads usually carry Ensembl IDs in `var['gene_ids']`: pass that column.
  - CosMx usually has only symbols, which are mapped through the model's vocabulary
    (case-insensitive).
  - A dataset with under `--min_gene_mapping` (80 %) of its counts on genes the model knows fails,
    listing its most-expressed unmapped genes. The share is of counts, not genes: a
    whole-transcriptome dataset has many unmapped lncRNAs and pseudogenes with few reads. The usual causes
    are a wrong `--species`, or IDs sitting in a column you did not name.
- **Control probes** (Xenium `NegControlProbe_*`, `BLANK_*`, `UnassignedCodeword_*`; CosMx
  `NegPrb*`, `FalseCode*`, `SystemControl*`) are removed by `--control_probe_regex`.
- **Low-quality cells** (below `--min_counts` / `--min_genes`, counted on genes the model knows) are
  not embedded. They come out labelled `Unassigned`, never dropped.
- **Small panels.** The authors' small-panel study shrinks query panels to as few as 10 genes;
  accuracy falls as the panel shrinks. Queries with fewer than `--min_panel_genes` (50) usable genes
  fail. Expect a warning under 200.
- **Label vocabulary.** Only labels present in the reference can be predicted. Use
  `--unknown_threshold` to mark low-confidence cells `Unknown` rather than force a label.

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `--input` | _(required)_ | Samplesheet of query h5ads. |
| `--reference` | _(required)_ | Labelled h5ad of any technology. |
| `--label_obs` | _(required)_ | `obs` column of `--reference` with the labels. |
| `--outdir` | `results` | Output directory. |
| `--reference_counts_layer` | _(X)_ | Layer of `--reference` holding counts. |
| `--reference_gene_id_column` | _(auto)_ | `var` column of `--reference` with Ensembl IDs. |
| `--min_cells_per_label` | `50` | Drop reference labels with fewer cells (authors' value). |
| `--max_cells_per_label` | `10000` | Cap on reference cells per label before embedding; `0` = all. |
| `--seed` | `0` | Seed for subsampling and classifier training. |
| `--model_name` | `corpus40M-model30M` | Pretrained model. `corpus360M[multi-species]-model170M` = 16 species, 20k genes/cell, much more GPU memory. |
| `--model_dir` | _(none)_ | Pre-downloaded model directory; skips the download (needed when compute has no internet). |
| `--publish_model` | `true` | Copy the fetched model to `<outdir>/model`. |
| `--species` | `hsapiens` | Species, as named in the model's `gene_mappings/`. |
| `--max_tokens` | _(model default)_ | Genes per cell fed to the model (1000 / 20000). |
| `--embed_batch_size` | `128` | Cells per embedding batch; lower on GPU OOM. |
| `--embed_num_workers` | `0` | DataLoader workers while embedding (see [GPU](#gpu)). |
| `--flash_attention` | `auto` | `auto` \| `true` \| `false` (see [GPU](#gpu)). |
| `--panel_mode` | `full` | `full` (authors' setup) or `matched` (opt-in). |
| `--min_panel_genes` | `50` | Fail a query with fewer usable genes. |
| `--min_gene_mapping` | `0.8` | Fail a dataset with less than this fraction of its counts on vocabulary genes. |
| `--control_probe_regex` | _(Xenium + CosMx probes)_ | Gene names to remove. |
| `--min_counts` | `10` | Cells below this are `Unassigned`. |
| `--min_genes` | `5` | Cells below this are `Unassigned`. |
| `--classifier` | `linear` | `linear` (authors' main) or `knn`. |
| `--knn_k` | `10` | Neighbours for `knn`. |
| `--linear_lr` | `0.005` | Linear-probe learning rate. |
| `--unknown_threshold` | `0` | Confidence below this → `Unknown`; `0` = off. |
| `--save_embeddings` | `true` | Store `X_scConcept` in each labelled h5ad. |
| `--xenium_groups_csv` | `true` | Write a Xenium Explorer cell-groups CSV for `modality=xenium` samples. |
| `--use_gpu` | `false` | Embed on GPU with the `-cuda` image. |
| `--scconcept_container` | `ghcr.io/nf-austin/scconcept:1.0.1` | CPU image. |
| `--scconcept_container_gpu` | `ghcr.io/nf-austin/scconcept:1.0.1-cuda` | GPU image (flash-attn). |
| `--scconcept_container_any` | _(auto)_ | Pin one image for everything. |
| `--gpu_cluster_options` | `--gres=gpu:1` | sbatch options requesting a GPU on SLURM. |
| `--slurm_queue` / `--slurm_account` / `--cluster_options` | _(none)_ | SLURM settings for `-profile slurm`. |
| `--singularity_cache_dir` / `--conda_cache_dir` | _(env vars)_ | Shared caches. |
| `--singularity_bind` | _(none)_ | Extra bind mounts, comma-separated. |
| `--max_memory` / `--max_cpus` / `--max_time` | `128.GB` / `32` / `72.h` | Caps for every process. |

## Output structure

```text
results/
├── summary.html / summary.tsv          # one row per query: % assigned, confidence, genes, accuracy
├── reference/reference_qc.json         # cells/labels kept, labels dropped, gene mapping
├── model/scconcept_model/              # reusable with --model_dir
├── <sample>/
│   ├── <sample>_labelled.h5ad          # the ORIGINAL query + obs scconcept_label,
│   │                                   #   scconcept_confidence, scconcept_status; obsm X_scConcept
│   ├── <sample>_predictions.csv        # cell_id, label, confidence, status
│   ├── <sample>_xenium_cell_groups.csv # modality=xenium only: import into Xenium Explorer
│   ├── <sample>_report.pdf             # QC table, spatial maps, joint UMAP, confusion matrix
│   ├── <sample>_transfer.json
│   └── <sample>_metrics.json           # only with truth_obs
└── pipeline_info/                      # execution report, timeline, trace, DAG
```

`scconcept_status` is `assigned`, `unknown` (below `--unknown_threshold`) or `unassigned`
(failed QC or nothing the model could read). `cell_id` in the CSVs is `obs['cell_id']` when
present (as in spatialdata-io Xenium exports), otherwise `obs_names`.

## GPU

- `--use_gpu true` does three things:
  - it switches every process to the `-cuda` image;
  - it requests a GPU for the two embedding steps: `accelerator` on cloud/Kubernetes, `--gres` via
    `--gpu_cluster_options` on SLURM, `--gpus all` under Docker, `--nv` under Singularity;
  - it makes the embedding step **fail** if no GPU is visible, rather than run silently on CPU.
- **flash-attn** is installed in the `-cuda` image only. `--flash_attention auto` turns it on only
  with an Ampere-or-newer GPU (compute capability ≥ 8.0). scConcept would otherwise try flash
  kernels on CPU or on a V100 and crash.
- **DataLoader workers.** `--embed_num_workers` defaults to 0: DataLoader workers pass batches
  through `/dev/shm`, which Docker limits to 64 MB. If raised under Docker, add a matching
  `--shm-size` via `docker.runOptions`.
- **CPU** works, using bf16 autocast, but is slow for large references. `--max_cells_per_label`
  keeps the reference small.

## HPC / SLURM

```bash
nextflow run nf-austin/scConcept \
    -profile slurm,singularity \
    --slurm_queue gpu --use_gpu true \
    --reference /mnt/gpfs/project/reference.h5ad --label_obs cell_type \
    --input /mnt/gpfs/project/samples.csv \
    --outdir /mnt/gpfs/project/results \
    --singularity_cache_dir /mnt/gpfs/shared/singularity
```

The same notes as nf-austin/scArches apply:
- write values that start with `--` in the `=` form: `--cluster_options='--qos=long'`;
- put the Singularity cache on shared storage;
- use `--singularity_bind` for symlinked filesystems;
- use absolute paths.

**Compute nodes without internet.** Run `FETCH_MODEL` once where there is internet (any run
publishes `results/model/scconcept_model`), then pass `--model_dir` to that folder. Embedding always
loads the model from explicit file paths with `HF_HUB_OFFLINE=1`, so it never contacts HuggingFace.

## Seqera Platform (Nextflow Tower)

- **`nextflow_schema.json`**: the launch form. `--input` and `--reference` are file pickers; tuning
  knobs are hidden.
- **`assets/schema_input.json`**: the samplesheet contract.
- **`tower.yml`**: puts `summary.html`, the per-sample PDFs, metrics and predictions in the
  **Reports** tab.

Use absolute paths (e.g. `s3://...`) for `--input`, every h5ad it lists, `--reference` and
`--outdir`. If the compute environment has no internet, upload `results/model/scconcept_model` to
cloud storage once and pass it as `--model_dir`.

## Container images

Built from `modules/embed/Dockerfile` by `.github/workflows/docker.yml`:

| Tag | Platforms | flash-attn | Used when |
|---|---|---|---|
| `ghcr.io/nf-austin/scconcept:<ver>` | amd64, arm64 | no | default |
| `ghcr.io/nf-austin/scconcept:<ver>-cuda` | amd64 | yes (prebuilt 2.8.3 wheel) | `--use_gpu true` |

Both are `python:3.12-slim` plus `sc-concept==0.2.5`. Its `torch==2.9` wheel bundles the CUDA
runtime on amd64, so no CUDA base image is needed.

Both variants build on every push to `main` and on `v*` tags. The `-cuda` image has been checked
on an RTX 6000 Ada: flash attention on, and labels identical to a run without it. The GHCR packages must be public for
`nextflow run` to pull them without credentials.

## Testing

```bash
nextflow lint main.nf nextflow.config modules/*/main.nf conf/test.config
python bin/make_test_data.py --outdir assets/test   # once; downloads PBMC3k via scanpy
nextflow run . -profile test -stub-run              # wiring only, no containers
nextflow run . -profile test,docker                 # CPU, a few minutes
nextflow run . -profile test,docker --panel_mode matched
```

`-stub-run` reads no data, but the samplesheet and the files it lists must exist. Before the
fixtures are built, any empty placeholder files will do, passed with `--input` and `--reference`.

- **Fixtures.** The test fixtures are synthetic panels cut from PBMC3k:
  - two "Xenium-like" samples sharing a 300-gene panel with Ensembl IDs and fake `NegControlProbe_`
    genes;
  - one "CosMx-like" sample with a different 400-gene panel, symbols only, plus `NegPrb` genes.

  All three carry truth labels, so `summary.tsv` shows accuracy. They check the plumbing and give
  a sanity accuracy; they are not a spatial benchmark.
- **Panel grouping.** In `matched` mode the two Xenium-like samples share one reference embedding,
  so expect **2** `EMBED_REFERENCE` tasks, not 3.
- **Stub runs.** The stubs cannot hash gene panels, so `-stub-run` always shows one.
