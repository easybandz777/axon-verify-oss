# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

from __future__ import annotations

import numpy as np
import pytest

from axon_verify.metrics import bootstrap_ci, sha256_array, sha256_tokens, ulp_and_linf


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_ulp_zero_and_one_step(dtype: type) -> None:
    a = np.array([1.0, -3.5, 42.25], dtype=dtype)
    r0 = ulp_and_linf(a, a.copy())
    assert r0["max_ulp"] == 0
    assert r0["linf"] == 0.0
    assert r0["exact_bits_pct"] == 100.0
    assert r0["sha256_equal"] is True
    assert r0["nonfinite"] is False

    b = a.copy()
    b[0] = np.nextafter(dtype(1.0), dtype(2.0))
    r1 = ulp_and_linf(a, b)
    assert r1["max_ulp"] == 1
    assert r1["sha256_equal"] is False
    assert r1["nonfinite"] is False


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_signed_zero_and_cross_zero_subnormals(dtype: type) -> None:
    neg_zero = np.array([-0.0], dtype=dtype)
    pos_zero = np.array([+0.0], dtype=dtype)
    rz = ulp_and_linf(neg_zero, pos_zero)
    assert rz["max_ulp"] == 0
    assert rz["exact_bits_pct"] == 0.0
    assert rz["sha256_equal"] is False

    min_sub = np.nextafter(dtype(0.0), dtype(1.0))
    rc = ulp_and_linf(np.array([-min_sub], dtype=dtype), np.array([+min_sub], dtype=dtype))
    assert rc["max_ulp"] == 2


def test_nonfinite_fails_closed() -> None:
    a = np.array([1.0, np.nan], dtype=np.float32)
    b = np.array([1.0, np.nan], dtype=np.float32)
    r = ulp_and_linf(a, b)
    assert r["nonfinite"] is True
    assert r["max_ulp"] is None
    assert r["linf"] is None

    c = np.array([np.inf], dtype=np.float32)
    d = np.array([1.0], dtype=np.float32)
    r2 = ulp_and_linf(c, d)
    assert r2["nonfinite"] is True
    assert r2["max_ulp"] is None


def test_shape_mismatch_and_empty() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        ulp_and_linf(np.zeros((2, 2), dtype=np.float32), np.zeros((2, 3), dtype=np.float32))

    empty = ulp_and_linf(np.array([], dtype=np.float32), np.array([], dtype=np.float32))
    assert empty["max_ulp"] == 0
    assert empty["exact_bits_pct"] == 100.0


def test_sha256_helpers_and_bootstrap_ci() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert sha256_array(a) == sha256_array(a.copy())
    assert sha256_tokens([1, 2, 3]) == sha256_tokens([1, 2, 3])
    assert sha256_tokens([1, 2, 3]) != sha256_tokens([1, 2, 4])

    ci1 = bootstrap_ci([1.5, 1.6, 1.7, 1.65, 1.55], n_resamples=2_000, seed=123)
    ci2 = bootstrap_ci([1.5, 1.6, 1.7, 1.65, 1.55], n_resamples=2_000, seed=123)
    assert ci1 == ci2
    assert ci1["ci_low"] <= ci1["mean"] <= ci1["ci_high"]

    with pytest.raises(ValueError):
        bootstrap_ci([])
