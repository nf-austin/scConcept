#!/usr/bin/env python3
"""Download a pretrained scConcept model and publish it as a flat, offline-loadable directory."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scconcept_common import (  # noqa: E402
    MODEL_CKPT,
    MODEL_CONFIG,
    MODEL_GENE_MAPPINGS,
    MODEL_PANELS,
    MODEL_PRETRAINED_VOCAB,
    log,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    from concept import scConcept

    cache = Path("hf_cache")
    # Loading through scConcept (rather than huggingface_hub directly) downloads exactly the files
    # load_config_and_model() needs, laid out the way it expects: <cache>/<model_name>/...
    concept = scConcept(cache_dir=str(cache))
    concept.load_config_and_model(model_name=args.model_name)

    src = cache / args.model_name
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Copy only the model's own files, not the HuggingFace hub blob cache next to them (which would
    # double the size of the published directory).
    for name in (MODEL_CONFIG, MODEL_CKPT):
        shutil.copy2(src / name, out / name)
    for name in (MODEL_GENE_MAPPINGS, MODEL_PANELS, MODEL_PRETRAINED_VOCAB):
        if (src / name).is_dir():
            shutil.copytree(src / name, out / name, dirs_exist_ok=True)
    (out / "MODEL_NAME").write_text(args.model_name + "\n")

    log("fetch", f"{args.model_name} -> {out} ({', '.join(sorted(p.name for p in out.iterdir()))})")


if __name__ == "__main__":
    main()
