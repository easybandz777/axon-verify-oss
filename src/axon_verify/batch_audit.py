# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""Reproducible GEMM and Scaled Dot-Product Attention batch-invariance auditor."""

from __future__ import annotations

import platform
from typing import Any, Sequence

import numpy as np

from axon_verify.canonical import canonical_matmul, canonical_scaled_dot_product_attention
from axon_verify.metrics import sha256_array, ulp_and_linf


def _resolve_torch(backend: str, device: str) -> tuple[Any | None, str]:
    if backend == "numpy":
        return None, "cpu"
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        if backend == "torch":
            raise RuntimeError("PyTorch is not installed; install with `pip install 'axon-verify-oss[torch]'`")
        return None, "cpu"

    if device == "auto":
        if torch.cuda.is_available():
            return torch, "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch, "mps"
        return torch, "cpu"
    return torch, device


def run_batch_invariance_audit(
    *,
    backend: str = "auto",
    device: str = "auto",
    batch_sizes: Sequence[int] = (1, 4, 8, 16),
    hidden_dim: int = 128,
    out_dim: int = 64,
    seq_len: int = 16,
    attn_dim: int = 32,
    seed: int = 20260412,
) -> dict[str, Any]:
    """Measure row-0 batch invariance (`B=1` vs larger `B`) for GEMM and Attention.

    Always runs the standalone canonical pairwise-tree FP32 reference (proving 0-ULP
    SHA-256 bit-exact parity) plus standard BLAS/PyTorch execution on the host device.
    """
    bs_list = sorted(set(int(b) for b in batch_sizes))
    if 1 not in bs_list:
        bs_list = [1] + bs_list
    max_b = max(bs_list)

    rng = np.random.default_rng(seed)
    x_full = rng.standard_normal((max_b, hidden_dim)).astype(np.float32)
    w = rng.standard_normal((hidden_dim, out_dim)).astype(np.float32)

    q_full = rng.standard_normal((max_b, seq_len, attn_dim)).astype(np.float32)
    k_full = rng.standard_normal((max_b, seq_len, attn_dim)).astype(np.float32)
    v_full = rng.standard_normal((max_b, seq_len, attn_dim)).astype(np.float32)

    # 1. Canonical pairwise-tree FP32 reference (always 0-ULP batch-invariant)
    canon_gemm_ref = canonical_matmul(x_full[:1], w)[0]
    canon_attn_ref = canonical_scaled_dot_product_attention(q_full[:1], k_full[:1], v_full[:1])[0]
    canon_gemm_checks: list[dict[str, Any]] = []
    canon_attn_checks: list[dict[str, Any]] = []
    for b in bs_list:
        if b == 1:
            continue
        out_g = canonical_matmul(x_full[:b], w)[0]
        out_a = canonical_scaled_dot_product_attention(q_full[:b], k_full[:b], v_full[:b])[0]
        canon_gemm_checks.append({"batch_size": b, **ulp_and_linf(canon_gemm_ref, out_g)})
        canon_attn_checks.append({"batch_size": b, **ulp_and_linf(canon_attn_ref, out_a)})

    # 2. Host BLAS (NumPy) baseline sweep
    np_gemm_ref = (x_full[:1] @ w)[0]
    np_gemm_checks: list[dict[str, Any]] = []
    for b in bs_list:
        if b == 1:
            continue
        out_g = (x_full[:b] @ w)[0]
        np_gemm_checks.append({"batch_size": b, **ulp_and_linf(np_gemm_ref, out_g)})

    result: dict[str, Any] = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "parameters": {
            "batch_sizes": bs_list,
            "hidden_dim": hidden_dim,
            "out_dim": out_dim,
            "seq_len": seq_len,
            "attn_dim": attn_dim,
            "seed": seed,
        },
        "canonical_reference": {
            "gemm_b1_sha256": sha256_array(canon_gemm_ref),
            "attn_b1_sha256": sha256_array(canon_attn_ref),
            "gemm_checks": canon_gemm_checks,
            "attn_checks": canon_attn_checks,
            "all_zero_ulp": all(
                c["max_ulp"] == 0 and c["sha256_equal"] for c in canon_gemm_checks + canon_attn_checks
            ),
        },
        "numpy_blas": {
            "gemm_b1_sha256": sha256_array(np_gemm_ref),
            "gemm_checks": np_gemm_checks,
            "max_ulp_observed": max((int(c["max_ulp"] or 0) for c in np_gemm_checks), default=0),
        },
        "pytorch": None,
    }

    torch, resolved_device = _resolve_torch(backend, device)
    if torch is not None:
        dev = torch.device(resolved_device)
        t_x = torch.from_numpy(x_full).to(dev)
        t_w = torch.from_numpy(w).to(dev)
        t_q = torch.from_numpy(q_full).to(dev)
        t_k = torch.from_numpy(k_full).to(dev)
        t_v = torch.from_numpy(v_full).to(dev)

        def _sweep(deterministic: bool) -> dict[str, Any]:
            prev = torch.are_deterministic_algorithms_enabled()
            torch.use_deterministic_algorithms(deterministic, warn_only=True)
            try:
                g_ref = (t_x[:1] @ t_w)[0].detach().cpu().numpy()
                a_ref = torch.nn.functional.scaled_dot_product_attention(
                    t_q[:1], t_k[:1], t_v[:1]
                )[0].detach().cpu().numpy()
                g_checks: list[dict[str, Any]] = []
                a_checks: list[dict[str, Any]] = []
                for b in bs_list:
                    if b == 1:
                        continue
                    g_b = (t_x[:b] @ t_w)[0].detach().cpu().numpy()
                    a_b = torch.nn.functional.scaled_dot_product_attention(
                        t_q[:b], t_k[:b], t_v[:b]
                    )[0].detach().cpu().numpy()
                    g_checks.append({"batch_size": b, **ulp_and_linf(g_ref, g_b)})
                    a_checks.append({"batch_size": b, **ulp_and_linf(a_ref, a_b)})
                return {
                    "gemm_b1_sha256": sha256_array(g_ref),
                    "attn_b1_sha256": sha256_array(a_ref),
                    "gemm_checks": g_checks,
                    "attn_checks": a_checks,
                    "max_ulp_observed": max(
                        (int(c["max_ulp"] or 0) for c in g_checks + a_checks),
                        default=0,
                    ),
                }
            finally:
                torch.use_deterministic_algorithms(prev)

        result["pytorch"] = {
            "torch_version": torch.__version__,
            "device": resolved_device,
            "default_mode": _sweep(False),
            "deterministic_mode": _sweep(True),
        }

    return result
