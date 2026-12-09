# One image for every process in the pipeline: sc-concept pulls in scanpy, anndata, scikit-learn,
# torch and matplotlib, a superset of what the prep/transfer/report steps need.
#
# Two variants from this file (see .github/workflows/docker.yml):
#   ghcr.io/nf-austin/scconcept:<ver>        WITH_FLASH_ATTN=false  linux/amd64 + linux/arm64
#   ghcr.io/nf-austin/scconcept:<ver>-cuda   WITH_FLASH_ATTN=true   linux/amd64
#
# No CUDA base image is needed: the PyPI torch==2.9 wheel on linux/amd64 bundles the CUDA 12.8
# runtime as nvidia-* pip packages, so the GPU only has to be passed through by the container
# engine (docker --gpus all / singularity --nv). The arm64 wheel is CPU-only.
ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

ARG SCCONCEPT_VERSION=0.2.5
ARG WITH_FLASH_ATTN=false
# Prebuilt flash-attn wheel matching sc-concept's torch==2.9 pin, CUDA 12, Python 3.12 and the
# cxx11 ABI torch >= 2.6 is built with. Building from source instead takes about an hour and needs
# nvcc. Bump together with SCCONCEPT_VERSION if sc-concept changes its torch pin.
ARG FLASH_ATTN_WHEEL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

RUN apt-get update && apt-get install -y --no-install-recommends \
        procps \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "sc-concept==${SCCONCEPT_VERSION}"

RUN if [ "${WITH_FLASH_ATTN}" = "true" ]; then \
        pip install --no-cache-dir "${FLASH_ATTN_WHEEL}" \
        && python3 -c 'import flash_attn; print("flash_attn", flash_attn.__version__)'; \
    fi

# Import check only: no GPU exists at build time.
RUN python3 -c 'import torch, scanpy, anndata, sklearn, matplotlib; from concept import scConcept; print("torch", torch.__version__, "cuda build", torch.version.cuda); print("All packages OK")'
