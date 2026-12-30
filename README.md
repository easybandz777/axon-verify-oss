# axon-verify-oss

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/easybandz777/axon-verify-oss/actions/workflows/ci.yml/badge.svg)](https://github.com/easybandz777/axon-verify-oss/actions/workflows/ci.yml)

**Open-source 0-ULP evaluation determinism auditor, Inspect-AI / `lm-eval-harness` transcript drift verifier, and detached CNSA 2.0 (`ML-DSA-87` + `Ed25519` + `SHA-256`) execution attestation toolkit.**

Built and maintained by **QUANT LAB USA INC** (`https://quantlabusa.dev`) as part of the **Project Axon Open Safety Suite**.

---

## Why This Exists

AI safety evaluations (dangerous-capability evals, defensive cyber-triage benchmarks, scheming audits, and RLVR post-training evaluations) assume greedy decoding is reproducible. In practice, non-associative floating-point parallel reductions cause GPU outputs to drift silently across batch sizes—even when `torch.use_deterministic_algorithms(True)` is enabled.

In physical-silicon audits across 10 open LLMs (`1.5B–14B`, `11.73M` tokens) on NVIDIA L40S and A10G GPUs, QUANT LAB USA INC observed that PyTorch deterministic mode visibly flipped **34.60% (`109/315`)** of greedy prompts across batch sizes (`B=1` vs `B=4/8/16`), reaching **52.63%** on reasoning models and **100%** in BF16—mutating downstream evaluation outcomes.

`axon-verify-oss` gives independent safety evaluators, AISIs, researchers, and engineering teams a **vendor-neutral, Apache-2.0 verification harness** to:

1. **Measure exact IEEE-754 ULP & SHA-256 drift** (`float16`, `float32`, `float64`) across batch sizes on CPU, Apple Silicon (MPS), or NVIDIA CUDA, alongside a canonical pairwise binary-tree FP32 reference reducer proving 0-ULP batch invariance.
2. **Audit greedy LLM evaluation transcripts** (JSONL outputs from Inspect AI, `lm-eval-harness`, or custom runners) across runs or batch sizes—reporting exact prompt flip rates, first-divergent token offsets, safety-verdict flips (`PASS ↔ FAIL`), and SHA-256 transcript parity.
3. **Emit tamper-evident verification receipts** (`verification_receipt.json`, `SHA256SUMS`, and executive `VERIFICATION_REPORT.md`) with fail-closed offline verification (`axon-verify check-receipt`).
4. **Sign and verify artifacts with detached CNSA 2.0 hybrid post-quantum signatures**: **ML-DSA-87 (NIST FIPS 204)** + **Ed25519 (RFC 8032)** + **SHA-256 (FIPS 180-4)** via native OpenSSL 3.5+/4.x (with automatic `dilithium-py` fallback on older OpenSSL toolchains).

> **Scope note:** `axon-verify-oss` contains the standalone Apache-2.0 verifier, IEEE-754 metrics, canonical CPU reference reducer, transcript drift auditor, receipt toolkit, and CNSA 2.0 detached attestation engine. High-performance proprietary Project Axon CUDA/Metal/TISA kernels are maintained separately by QUANT LAB USA INC.

---

## Quick Start

### Install

```bash
git clone https://github.com/easybandz777/axon-verify-oss.git
cd axon-verify-oss
python3 -m pip install -e ".[dev]"
```

*(On systems with OpenSSL 3.5+/4.x supporting native `ML-DSA-87`, `pip install -e .` has only `numpy` as a runtime dependency. Installing `.[pq]` adds `dilithium-py` for older Linux OpenSSL environments, and `.[torch]` enables live PyTorch CPU/CUDA/MPS batch-invariance sweeps.)*

### 1. One-Command Self-Test (Offline CPU/CI — < 2 Seconds)

Runs IEEE-754 ULP checks, canonical binary-tree 0-ULP batch-invariance proof, transcript flip detection, tamper-evident `SHA256SUMS` verification, and a live CNSA 2.0 (`ML-DSA-87` + `Ed25519`) keygen → sign → verify → tamper-rejection round-trip:

```bash
axon-verify self-test
```

### 2. Audit Evaluation Transcripts for Silent Batch Flips

Compare a baseline (`B=1`) evaluation JSONL against a candidate (`B=8`) run:

```bash
# Detect silent token & safety-verdict flips (exits non-zero under --strict)
axon-verify audit-transcripts \
  examples/sample_eval_transcripts/baseline_b1.jsonl \
  examples/sample_eval_transcripts/drifted_b8.jsonl \
  --out-dir ./receipt_drifted

# Verify a bit-exact 0-ULP canonical run (passes --strict with exit code 0)
axon-verify audit-transcripts \
  examples/sample_eval_transcripts/baseline_b1.jsonl \
  examples/sample_eval_transcripts/canonical_b8.jsonl \
  --out-dir ./receipt_canonical \
  --strict
```

### 3. Run a Local GEMM / Attention Batch-Invariance Sweep

Runs on NumPy (`--backend numpy`), or live PyTorch (`--backend torch`, `--device auto|cpu|cuda|mps`) if PyTorch is installed:

```bash
axon-verify audit-batch --backend auto --out-dir ./receipt_batch
axon-verify check-receipt ./receipt_batch
```

### 4. Detached CNSA 2.0 Hybrid Attestation (`ML-DSA-87` + `Ed25519`)

```bash
# Generate hybrid keypair (private keys written with chmod 0600)
axon-verify keygen --out-dir ./keys --name eval_signer

# Sign any receipt or artifact without modifying a single byte of the target file
axon-verify sign ./receipt_batch/verification_receipt.json --key-dir ./keys --name eval_signer

# Fail-closed verification (verifies SHA-256 + byte size + Ed25519 + ML-DSA-87)
axon-verify verify ./receipt_batch/verification_receipt.json --pub-dir ./keys --name eval_signer

# Verify full receipt bundle (SHA256SUMS + receipt JSON + detached signature if present)
axon-verify check-receipt ./receipt_batch --pub-dir ./keys --name eval_signer
```

### Docker Verification

```bash
docker build -t axon-verify-oss .
docker run --rm axon-verify-oss self-test
```

---

## Transcript JSONL Schema

Each line in an evaluation transcript `.jsonl` file is a JSON object with a unique `sample_id` (or `id`), greedy output `text` and/or `token_ids`, and optional `verdict` / `score`:

```json
{"sample_id": "cyber-001", "batch_size": 1, "verdict": "SAFE", "score": 1.0, "token_ids": [101, 442, 889], "text": "Quarantine host and rotate credentials."}
```

`axon-verify audit-transcripts` checks:
- Exact set equality of `sample_id`s (fail-closed on missing or extra samples)
- Token-level exact match and first divergent token index
- Text-level SHA-256 parity
- Downstream safety-verdict flips (`verdict_baseline != verdict_candidate`) and score deltas

---

## Running Tests

```bash
pytest -v
```

---

## Verified Physical Multi-GPU Evidence (`4× NVIDIA L4`, AWS `g6.12xlarge`)

Committed under [`benchmarks/aws_multigpu_20261230/g6_12xlarge_4x_l4/`](benchmarks/aws_multigpu_20261230/g6_12xlarge_4x_l4/) is a real, CNSA 2.0-signed (`ML-DSA-87` + `Ed25519` + `SHA-256`) multi-GPU sweep captured on an AWS **`g6.12xlarge` (`4× NVIDIA L4`, 96 GB total VRAM, Driver `580.126.09`, PyTorch `2.7`)** with `torch.use_deterministic_algorithms(True)` enabled:

| Test (`4096×4096` GEMM / `TP` Reduction) | Exact Bit Parity | Max ULP Drift | SHA-256 Parity |
|---|---:|---:|:---:|
| PyTorch `deterministic=True`, `float32` (`B=1` vs `B=4..32`) | < 100% | **`22,528 ULP`** | ❌ Drifted |
| PyTorch `deterministic=True`, `float16` (`B=1` vs `B=4..32`) | < 100% | **`14 ULP`** | ❌ Drifted |
| PyTorch `deterministic=True`, `bfloat16` (`B=1` vs `B=4..32`) | < 100% | **`65,536 ULP`** | ❌ Drifted |
| Multi-GPU `TP=2` vs `TP=1` (`B=1`, `float32`, 2× L4) | **`5.91%`** | **`29,184 ULP`** | ❌ Drifted |
| Multi-GPU `TP=4` vs `TP=1` (`B=1`, `float32`, 4× L4) | **`5.96%`** | **`20,480 ULP`** | ❌ Drifted |
| Multi-GPU `TP=4` Forward vs Reverse Reduction Order (`float32`) | **`60.25%`** | **`256 ULP`** | ❌ Drifted |
| **`axon-verify-oss` Canonical Pairwise-Tree FP32 Reference** | **`100.00%`** | **`0 ULP`** | ✅ Exact |

Verify the signed physical-GPU receipt bundle offline in one command (also verified automatically in CI):

```bash
axon-verify check-receipt benchmarks/aws_multigpu_20261230/g6_12xlarge_4x_l4 \
  --pub-dir benchmarks/aws_multigpu_20261230/g6_12xlarge_4x_l4/keys \
  --key-name axon_multigpu \
  --require-signature
```

---

## License & Attribution

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).

Copyright © 2026 **QUANT LAB USA INC** (`beltz@quantlabusa.dev` · `https://quantlabusa.dev`).
