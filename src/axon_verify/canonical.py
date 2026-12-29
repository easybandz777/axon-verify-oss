# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""Standalone textbook canonical binary-tree FP32 reference operations.

Provides a vendor-neutral CPU/NumPy reference proving that fixed reduction topology
yields 0-ULP, SHA-256 bit-exact batch invariance across arbitrary batch sizes `B`.
"""

from __future__ import annotations

import math

import numpy as np


def canonical_sum_last_axis(x: np.ndarray) -> np.ndarray:
    """Pairwise binary-tree FP32 sum along the last axis.

    Because the reduction tree depends solely on the reduction length `K` (never on
    batch size `B` or thread scheduling), row `i` produces identical IEEE-754 bits
    regardless of whether it is evaluated at `B=1` or inside a batched tensor.
    """
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 0:
        return arr.copy()
    k = arr.shape[-1]
    if k == 0:
        return np.zeros(arr.shape[:-1], dtype=np.float32)
    cur = arr
    while cur.shape[-1] > 1:
        n = cur.shape[-1]
        even_n = (n // 2) * 2
        paired = np.add(cur[..., 0:even_n:2], cur[..., 1:even_n:2], dtype=np.float32)
        if n % 2 == 1:
            cur = np.concatenate([paired, cur[..., -1:]], axis=-1)
        else:
            cur = paired
    out = np.asarray(cur[..., 0], dtype=np.float32)
    return np.ascontiguousarray(out, dtype=np.float32) if out.ndim > 0 else out


def canonical_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reference batch-invariant FP32 matrix multiplication using pairwise tree reduction.

    Computes `C[..., m, n] = sum_k A[..., m, k] * B[k, n]` with an identical IEEE-754
    summation tree for every row independent of the batch/row dimension `M`.
    """
    af = np.ascontiguousarray(a, dtype=np.float32)
    bf = np.ascontiguousarray(b, dtype=np.float32)
    if af.ndim < 2 or bf.ndim != 2:
        raise ValueError(f"Expected a.ndim >= 2 and b.ndim == 2; got {af.shape} and {bf.shape}")
    if af.shape[-1] != bf.shape[0]:
        raise ValueError(f"Inner dimension mismatch: {af.shape[-1]} vs {bf.shape[0]}")
    # Shape: (..., M, N, K) -> pairwise reduce along K.
    bt = np.ascontiguousarray(bf.T, dtype=np.float32)  # (N, K)
    prods = np.multiply(af[..., :, None, :], bt[None, :, :], dtype=np.float32)
    return canonical_sum_last_axis(prods)


def canonical_softmax(logits: np.ndarray) -> np.ndarray:
    """Reference batch-invariant FP32 softmax along the last axis."""
    x = np.ascontiguousarray(logits, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = np.subtract(x, m, dtype=np.float32)
    exps = np.exp(shifted, dtype=np.float32)
    denom = canonical_sum_last_axis(exps)[..., None]
    return np.divide(exps, denom, dtype=np.float32)


def canonical_scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Reference batch-invariant FP32 scaled dot-product attention.

    Shapes: `q: (B, T, D)`, `k: (B, S, D)`, `v: (B, S, Dv)` -> `(B, T, Dv)`.
    """
    qf = np.ascontiguousarray(q, dtype=np.float32)
    kf = np.ascontiguousarray(k, dtype=np.float32)
    vf = np.ascontiguousarray(v, dtype=np.float32)
    if qf.ndim != 3 or kf.ndim != 3 or vf.ndim != 3:
        raise ValueError("Expected 3D tensors (B, seq, dim) for q, k, v")
    if qf.shape[0] != kf.shape[0] or qf.shape[0] != vf.shape[0]:
        raise ValueError("Batch dimensions must match across q, k, v")
    if qf.shape[2] != kf.shape[2] or kf.shape[1] != vf.shape[1]:
        raise ValueError("Head or sequence dimensions do not match")

    scale = np.float32(1.0 / math.sqrt(float(qf.shape[2])))
    # Scores: (B, T, S, D) -> pairwise sum over D -> (B, T, S)
    score_prods = np.multiply(qf[:, :, None, :], kf[:, None, :, :], dtype=np.float32)
    scores = np.multiply(canonical_sum_last_axis(score_prods), scale, dtype=np.float32)
    probs = canonical_softmax(scores)
    # Output: (B, T, Dv, S) -> pairwise sum over S -> (B, T, Dv)
    vt = np.swapaxes(vf, 1, 2)  # (B, Dv, S)
    out_prods = np.multiply(probs[:, :, None, :], vt[:, None, :, :], dtype=np.float32)
    return canonical_sum_last_axis(out_prods)
