# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""axon-verify-oss: 0-ULP evaluation determinism auditor & CNSA 2.0 attestation kit."""

from axon_verify.attest import (
    DOMAIN_PREFIX,
    SCHEMA_VERSION as ATTEST_SCHEMA_VERSION,
    generate_hybrid_keypair,
    resolve_crypto_backend,
    sign_artifact,
    verify_artifact,
)
from axon_verify.batch_audit import run_batch_invariance_audit
from axon_verify.canonical import (
    canonical_matmul,
    canonical_scaled_dot_product_attention,
    canonical_softmax,
    canonical_sum_last_axis,
)
from axon_verify.metrics import (
    bootstrap_ci,
    sha256_array,
    sha256_bytes,
    sha256_file,
    sha256_tokens,
    ulp_and_linf,
)
from axon_verify.receipt import (
    RECEIPT_SCHEMA_VERSION,
    check_receipt_dir,
    write_receipt_bundle,
)
from axon_verify.transcript_audit import audit_transcript_files, audit_transcript_records

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ATTEST_SCHEMA_VERSION",
    "DOMAIN_PREFIX",
    "RECEIPT_SCHEMA_VERSION",
    "audit_transcript_files",
    "audit_transcript_records",
    "bootstrap_ci",
    "canonical_matmul",
    "canonical_scaled_dot_product_attention",
    "canonical_softmax",
    "canonical_sum_last_axis",
    "check_receipt_dir",
    "generate_hybrid_keypair",
    "resolve_crypto_backend",
    "run_batch_invariance_audit",
    "sha256_array",
    "sha256_bytes",
    "sha256_file",
    "sha256_tokens",
    "sign_artifact",
    "ulp_and_linf",
    "verify_artifact",
    "write_receipt_bundle",
]
