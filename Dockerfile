# Reproducible container for HW-SSDCL (CPU-only).
# Produces the same numbers as the IJIES R1 manuscript.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        curl \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements-lock.txt ./
RUN pip install --upgrade pip setuptools wheel \
    && pip install -r requirements-lock.txt

COPY pyproject.toml README.md LICENSE CITATION.cff ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY splits/ ./splits/
COPY tests/ ./tests/
COPY Makefile ./

RUN pip install --no-deps -e .

# Determinism settings used in the paper
ENV PYTHONHASHSEED=0 \
    CUBLAS_WORKSPACE_CONFIG=":4096:8" \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

CMD ["bash"]
