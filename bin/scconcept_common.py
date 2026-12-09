"""Helpers shared by the scripts in bin/.

Nextflow puts bin/ on PATH but not on PYTHONPATH, so every script that imports this module first
adds its own directory to sys.path.

Nothing in here imports torch or scConcept at module level: prep.py and resolve_panel.py run on
CPU-only nodes and only need pandas/anndata.
"""

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Ensembl gene IDs for any species (ENSG, ENSMUSG, ...), optionally with a version suffix.
ENSEMBL_RE = re.compile(r"^(ENS[A-Z]*G\d+)(?:\.\d+)?$")

# The flat model layout FETCH_MODEL publishes and --model_dir must follow.
MODEL_CONFIG = "config.yaml"
MODEL_CKPT = "model.ckpt"
MODEL_GENE_MAPPINGS = "gene_mappings"
MODEL_PANELS = "panels"
MODEL_PRETRAINED_VOCAB = "pretrained_vocabulary"

LATENT_KEY = "X_scConcept"


def log(tag: str, message: str) -> None:
    print(f"[{tag}] {message}", flush=True)


def write_json(path: str, payload: dict) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def read_gene_list(path: str) -> list[str]:
    text = Path(path).read_text().strip()
    return [line.strip() for line in text.splitlines() if line.strip()] if text else []


def write_gene_list(path: str, genes) -> None:
    Path(path).write_text("\n".join(genes) + ("\n" if len(genes) else ""))


# ---------------------------------------------------------------------------------------------------
# Gene vocabulary
# ---------------------------------------------------------------------------------------------------


def load_vocabulary(model_dir: str, species: str) -> pd.DataFrame:
    """The model's gene vocabulary for one species: columns gene_id, gene_name.

    Read straight from gene_mappings/<species>.csv, which is what scConcept's own tokenizer and
    map_gene_names_to_ids() read, so no torch is needed to resolve gene IDs.
    """
    csv_path = Path(model_dir) / MODEL_GENE_MAPPINGS / f"{species}.csv"
    if not csv_path.exists():
        available = sorted(p.stem for p in (Path(model_dir) / MODEL_GENE_MAPPINGS).glob("*.csv"))
        raise SystemExit(
            f"No gene mapping for species '{species}' in {csv_path.parent}. "
            f"This model supports: {', '.join(available) or 'none found'}."
        )
    vocab = pd.read_csv(csv_path, dtype={"gene_id": "string", "gene_name": "string"})
    missing = {"gene_id", "gene_name"} - set(vocab.columns)
    if missing:
        raise SystemExit(f"{csv_path} is missing column(s) {sorted(missing)}.")
    return vocab


def symbol_to_id_map(vocab: pd.DataFrame) -> dict[str, str]:
    """Case-folded symbol -> Ensembl ID, first occurrence wins.

    Mirrors scConcept's load_gene_name_to_id_mapping() + map_gene_names_to_ids(): rows with a missing
    id or name are dropped, duplicates of the case-folded name keep the first row.
    """
    table = vocab.dropna(subset=["gene_id", "gene_name"])
    mapping: dict[str, str] = {}
    for name, gene_id in zip(table["gene_name"].astype(str), table["gene_id"].astype(str)):
        mapping.setdefault(name.casefold(), gene_id)
    return mapping


def resolve_gene_ids(var: pd.DataFrame, var_names: pd.Index, vocab: pd.DataFrame, gene_id_column: str):
    """Return (gene_ids, source) for every var row; unresolvable rows are None.

    Precedence: an explicit var column; var_names if they are mostly Ensembl IDs; else symbol lookup
    against the model's vocabulary.
    """
    if gene_id_column:
        if gene_id_column not in var.columns:
            raise SystemExit(
                f"gene_id_column '{gene_id_column}' is not a column of adata.var "
                f"(found: {', '.join(map(str, var.columns)) or 'none'})."
            )
        raw = var[gene_id_column].astype("string").fillna("").tolist()
        return [_strip_version(x) for x in raw], f"var['{gene_id_column}']"

    names = [str(x) for x in var_names]
    ensembl_frac = np.mean([bool(ENSEMBL_RE.match(n)) for n in names]) if names else 0.0
    if ensembl_frac >= 0.9:
        return [_strip_version(n) for n in names], "var_names (Ensembl IDs)"

    lookup = symbol_to_id_map(vocab)
    return [lookup.get(n.casefold()) for n in names], "var_names (gene symbols, mapped via the model vocabulary)"


def _strip_version(value: str):
    match = ENSEMBL_RE.match(value or "")
    return match.group(1) if match else None


# ---------------------------------------------------------------------------------------------------
# Model loading (torch / scConcept imported lazily)
# ---------------------------------------------------------------------------------------------------


def resolve_flash_attention(mode: str) -> tuple[bool, str]:
    """Decide whether scConcept should use flash attention.

    scConcept only falls back to standard attention when the flash_attn package is *missing*. When it
    is installed (the -cuda image), a CPU run or a pre-Ampere GPU would try the flash kernels and
    fail, so 'auto' turns it on only where it can work.
    """
    import importlib.util

    import torch

    installed = importlib.util.find_spec("flash_attn") is not None
    cuda = torch.cuda.is_available()
    capability = torch.cuda.get_device_capability(0) if cuda else None

    if mode == "true":
        return True, f"forced on (installed={installed}, cuda={cuda}, capability={capability})"
    if mode == "false":
        return False, "forced off"
    usable = installed and cuda and capability is not None and capability[0] >= 8
    reason = f"auto: installed={installed}, cuda={cuda}, capability={capability}"
    return usable, reason


def load_concept(model_dir: str, flash_attention: str = "auto", use_gpu: bool = False):
    """Load scConcept from a flat model directory, never touching the network.

    load_config_and_model(model_name=...) always lists the HuggingFace repo, even with every file
    cached, which fails on compute nodes without internet. The direct-path form does not.
    """
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    from omegaconf import OmegaConf

    from concept import scConcept

    model_dir = Path(model_dir)
    for required in (MODEL_CONFIG, MODEL_CKPT, MODEL_GENE_MAPPINGS):
        if not (model_dir / required).exists():
            raise SystemExit(
                f"Model directory {model_dir} has no '{required}'. Expected the layout FETCH_MODEL "
                f"publishes: {MODEL_CONFIG}, {MODEL_CKPT}, {MODEL_GENE_MAPPINGS}/ (and optionally "
                f"{MODEL_PANELS}/, {MODEL_PRETRAINED_VOCAB}/)."
            )

    cuda = torch.cuda.is_available()
    if use_gpu and not cuda:
        raise SystemExit(
            "--use_gpu is set but torch sees no CUDA device. Check the GPU reached the container "
            "(docker: --gpus all; singularity: --nv; SLURM: --gres via --gpu_cluster_options) and "
            "that the -cuda image is in use. Refusing to fall back to a silent CPU run."
        )

    use_flash, reason = resolve_flash_attention(flash_attention)
    cfg = OmegaConf.load(model_dir / MODEL_CONFIG)
    cfg.model.flash_attention = use_flash

    kwargs = {}
    panels = model_dir / MODEL_PANELS
    if panels.is_dir():
        kwargs["panels_dir"] = str(panels)
    vocab_dir = model_dir / MODEL_PRETRAINED_VOCAB
    if vocab_dir.is_dir() and any(vocab_dir.iterdir()):
        kwargs["pretrained_vocabulary_path"] = str(vocab_dir)

    concept = scConcept(cache_dir=str(Path.cwd() / ".scconcept_cache"))
    concept.load_config_and_model(
        config=cfg,
        model_path=str(model_dir / MODEL_CKPT),
        gene_mappings_path=str(model_dir / MODEL_GENE_MAPPINGS),
        **kwargs,
    )

    device_name = torch.cuda.get_device_name(0) if cuda else "cpu"
    log("model", f"device={concept.device} ({device_name}); flash_attention={'on' if use_flash else 'off'} ({reason})")
    log("model", f"species supported: {', '.join(concept.species)}")
    return concept
