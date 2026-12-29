# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
#
# Reproducible offline/CI verification container for axon-verify-oss.
#
# Build:
#   docker build -t axon-verify-oss .
#
# Run self-test:
#   docker run --rm axon-verify-oss self-test
#
# Audit two evaluation transcripts mounted from host:
#   docker run --rm -v "$(pwd):/work" axon-verify-oss audit-transcripts \
#     /work/examples/sample_eval_transcripts/baseline_b1.jsonl \
#     /work/examples/sample_eval_transcripts/drifted_b8.jsonl \
#     --out-dir /tmp/receipt

FROM python:3.12-slim

LABEL org.opencontainers.image.title="axon-verify-oss" \
      org.opencontainers.image.description="Apache-2.0 0-ULP determinism auditor & CNSA 2.0 (ML-DSA-87 + Ed25519) detached attestation kit" \
      org.opencontainers.image.vendor="QUANT LAB USA INC" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        openssl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/axon-verify-oss
COPY LICENSE README.md pyproject.toml /opt/axon-verify-oss/
COPY src /opt/axon-verify-oss/src
COPY examples /opt/axon-verify-oss/examples

RUN python -m pip install --upgrade pip \
    && python -m pip install ".[pq]" \
    && axon-verify self-test

ENTRYPOINT ["axon-verify"]
CMD ["self-test"]
