# syntax=docker/dockerfile:1
# Use this standalone repository as the build context.
ARG PYTHON_IMAGE=python:3.11.11-slim-bookworm
FROM ${PYTHON_IMAGE} AS core

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/cache \
    HF_HOME=/tmp/huggingface

WORKDIR /app/paper_sqc
COPY requirements-container.txt requirements-inference.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-container.txt \
    && python -m pip install --no-cache-dir setuptools==80.9.0 wheel==0.43.0 \
    && python -m pip check

COPY . /app/paper_sqc
# Install the reusable package as well as retaining source-based CLI entrypoints.
# --no-deps preserves the explicitly selected statistical versions.
RUN python -m pip install --no-cache-dir --no-build-isolation --no-deps . \
    && groupadd --gid 1000 sqc \
    && useradd --uid 1000 --gid 1000 --no-create-home --home-dir /tmp sqc \
    && mkdir -p /output /input /models \
    && chown 1000:1000 /output

USER 1000:1000

# Opt in explicitly: docker build --target inference -t sqc-guard-inference .
# This stage installs CPU PyTorch. It includes no trained weights or clinical data.
FROM core AS inference
USER root
RUN python -m pip install --no-cache-dir --only-binary=:all: \
        --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 \
    && python -m pip install --no-cache-dir --only-binary=:all: \
        -c requirements-container.txt -r requirements-inference.txt \
        -r requirements-plots.txt -r requirements-excel.txt \
    && python -m pip check
USER 1000:1000
ENTRYPOINT ["python", "run.py"]
CMD ["--help"]

# Keep this last so an ordinary build produces the lightweight offline example.
FROM core AS example
CMD ["python", "examples/run_example.py", "--output", "/output"]
