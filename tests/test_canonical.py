# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

from __future__ import annotations

import numpy as np

from axon_verify.canonical import (
    canonical_matmul,
    canonical_scaled_dot_product_attention,
    canonical_softmax,
    canonical_sum_last_axis,
)
from axon_verify.metrics import sha256_array, ulp_and_linf


def test_canonical_sum_edge_cases() -> None:
    assert canonical_sum_last_axis(np.zeros((2, 0), dtype=np.float32)).shape == (2,)
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    assert float(canonical_sum_last_axis(v)) == 15.0


def test_canonical_matmul_zero_ulp_batch_invariance() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((16, 97)).astype(np.float32)
    w = rng.standard_normal((97, 53)).astype(np.float32)

    ref = canonical_matmul(x[:1], w)[0]
    ref_sha = sha256_array(ref)
    for b in (2, 3, 4, 8, 16):
        row0 = canonical_matmul(x[:b], w)[0]
        check = ulp_and_linf(ref, row0)
        assert check["max_ulp"] == 0
        assert check["sha256_equal"] is True
        assert sha256_array(row0) == ref_sha


def test_canonical_softmax_and_attention_batch_invariance() -> None:
    rng = np.random.default_rng(99)
    logits = rng.standard_normal((8, 19)).astype(np.float32)
    sm_ref = canonical_softmax(logits[:1])[0]
    assert np.isclose(float(sm_ref.sum()), 1.0, atol=1e-5)
    assert ulp_and_linf(sm_ref, canonical_softmax(logits)[0])["max_ulp"] == 0

    q = rng.standard_normal((8, 12, 24)).astype(np.float32)
    k = rng.standard_normal((8, 12, 24)).astype(np.float32)
    v = rng.standard_normal((8, 12, 24)).astype(np.float32)
    attn_ref = canonical_scaled_dot_product_attention(q[:1], k[:1], v[:1])[0]
    for b in (2, 4, 8):
        row0 = canonical_scaled_dot_product_attention(q[:b], k[:b], v[:b])[0]
        check = ulp_and_linf(attn_ref, row0)
        assert check["max_ulp"] == 0
        assert check["sha256_equal"] is True
