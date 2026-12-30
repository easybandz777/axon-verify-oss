#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""Multi-GPU CUDA / CPU determinism & tensor-parallel AllReduce drift sweep.

Designed to run in a short (<15 min) burst on AWS `g6e.12xlarge` (4x NVIDIA L40S)
or `p4d.24xlarge` (8x NVIDIA A100), as well as offline CPU CI (`--cpu-smoke`),
and emit a tamper-evident `axon-verify-oss` receipt bundle optionally signed with
detached CNSA 2.0 (`ML-DSA-87` + `Ed25519` + `SHA-256`) attestation.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from axon_verify.attest import generate_hybrid_keypair
from axon_verify.canonical import canonical_matmul, canonical_scaled_dot_product_attention
from axon_verify.metrics import sha256_array, ulp_and_linf
from axon_verify.receipt import DRIFT_BADGE, PASS_BADGE, check_receipt_dir, write_receipt_bundle


def _collect_hardware_info(torch_mod: Any | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
    }
    if torch_mod is not None:
        info["torch_version"] = torch_mod.__version__
        info["cuda_version"] = getattr(torch_mod.version, "cuda", None)
        if torch_mod.cuda.is_available():
            count = int(torch_mod.cuda.device_count())
            info["cuda_available"] = True
            info["gpu_count"] = count
            for idx in range(count):
                props = torch_mod.cuda.get_device_properties(idx)
                info["gpus"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                        "major": props.major,
                        "minor": props.minor,
                        "multi_processor_count": props.multi_processor_count,
                    }
                )
    return info


def _run_canonical_reference(batch_sizes: list[int], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    max_b = max(batch_sizes)
    x = rng.standard_normal((max_b, 128)).astype(np.float32)
    w = rng.standard_normal((128, 64)).astype(np.float32)
    q = rng.standard_normal((max_b, 16, 32)).astype(np.float32)
    k = rng.standard_normal((max_b, 16, 32)).astype(np.float32)
    v = rng.standard_normal((max_b, 16, 32)).astype(np.float32)

    g_ref = canonical_matmul(x[:1], w)[0]
    a_ref = canonical_scaled_dot_product_attention(q[:1], k[:1], v[:1])[0]
    g_checks = []
    a_checks = []
    for b in batch_sizes:
        if b == 1:
            continue
        g_checks.append({"batch_size": b, **ulp_and_linf(g_ref, canonical_matmul(x[:b], w)[0])})
        a_checks.append(
            {
                "batch_size": b,
                **ulp_and_linf(a_ref, canonical_scaled_dot_product_attention(q[:b], k[:b], v[:b])[0]),
            }
        )
    return {
        "gemm_b1_sha256": sha256_array(g_ref),
        "attn_b1_sha256": sha256_array(a_ref),
        "gemm_checks": g_checks,
        "attn_checks": a_checks,
        "all_zero_ulp": all(
            c["max_ulp"] == 0 and c["sha256_equal"] for c in g_checks + a_checks
        ),
    }


def _run_cuda_sweeps(
    torch_mod: Any,
    *,
    batch_sizes: list[int],
    hidden_dim: int,
    out_dim: int,
    seq_len: int,
    heads: int,
    head_dim: int,
    seed: int,
) -> dict[str, Any]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    rng = np.random.default_rng(seed)
    max_b = max(batch_sizes)

    x_np = rng.standard_normal((max_b, hidden_dim)).astype(np.float32)
    w_np = rng.standard_normal((hidden_dim, out_dim)).astype(np.float32)
    q_np = rng.standard_normal((max_b, heads, seq_len, head_dim)).astype(np.float32)
    k_np = rng.standard_normal((max_b, heads, seq_len, head_dim)).astype(np.float32)
    v_np = rng.standard_normal((max_b, heads, seq_len, head_dim)).astype(np.float32)

    dtypes = [
        ("float32", torch_mod.float32, np.float32),
        ("float16", torch_mod.float16, np.float16),
        ("bfloat16", torch_mod.bfloat16, np.float32),
    ]

    single_gpu_results: dict[str, Any] = {}
    dev0 = torch_mod.device("cuda:0")

    for det_mode in (False, True):
        mode_key = "deterministic_true" if det_mode else "default_false"
        torch_mod.use_deterministic_algorithms(det_mode, warn_only=True)
        torch_mod.backends.cudnn.deterministic = det_mode
        torch_mod.backends.cudnn.benchmark = False
        torch_mod.backends.cuda.matmul.allow_tf32 = False

        mode_out: dict[str, Any] = {}
        for dtype_name, td, np_cast in dtypes:
            t_x = torch_mod.from_numpy(x_np).to(device=dev0, dtype=td)
            t_w = torch_mod.from_numpy(w_np).to(device=dev0, dtype=td)
            t_q = torch_mod.from_numpy(q_np).to(device=dev0, dtype=td)
            t_k = torch_mod.from_numpy(k_np).to(device=dev0, dtype=td)
            t_v = torch_mod.from_numpy(v_np).to(device=dev0, dtype=td)

            with torch_mod.no_grad():
                g_ref = (t_x[:1] @ t_w)[0].float().cpu().numpy().astype(np_cast)
                a_ref = (
                    torch_mod.nn.functional.scaled_dot_product_attention(
                        t_q[:1], t_k[:1], t_v[:1]
                    )[0]
                    .float()
                    .cpu()
                    .numpy()
                    .astype(np_cast)
                )
                g_checks = []
                a_checks = []
                for b in batch_sizes:
                    if b == 1:
                        continue
                    g_b = (t_x[:b] @ t_w)[0].float().cpu().numpy().astype(np_cast)
                    a_b = (
                        torch_mod.nn.functional.scaled_dot_product_attention(
                            t_q[:b], t_k[:b], t_v[:b]
                        )[0]
                        .float()
                        .cpu()
                        .numpy()
                        .astype(np_cast)
                    )
                    g_checks.append({"batch_size": b, **ulp_and_linf(g_ref, g_b)})
                    a_checks.append({"batch_size": b, **ulp_and_linf(a_ref, a_b)})

            mode_out[dtype_name] = {
                "gemm_b1_sha256": sha256_array(g_ref),
                "attn_b1_sha256": sha256_array(a_ref),
                "gemm_checks": g_checks,
                "attn_checks": a_checks,
                "max_ulp_gemm": max((int(c["max_ulp"] or 0) for c in g_checks), default=0),
                "max_ulp_attn": max((int(c["max_ulp"] or 0) for c in a_checks), default=0),
            }
        single_gpu_results[mode_key] = mode_out

    # Multi-GPU Tensor-Parallel column-split partial-sum reduction across available GPUs
    gpu_count = int(torch_mod.cuda.device_count())
    tp_results: dict[str, Any] = {"gpu_count": gpu_count, "tp_degrees": {}}
    if gpu_count >= 2:
        torch_mod.use_deterministic_algorithms(True, warn_only=True)
        with torch_mod.no_grad():
            ref_tp1 = (
                torch_mod.from_numpy(x_np[:1]).to(dev0)
                @ torch_mod.from_numpy(w_np).to(dev0)
            )[0].cpu().numpy()

            for tp in [d for d in (2, 4, 8) if d <= gpu_count and hidden_dim % d == 0]:
                shard = hidden_dim // tp
                partials_b1 = []
                for rank in range(tp):
                    dev_r = torch_mod.device(f"cuda:{rank}")
                    x_s = torch_mod.from_numpy(x_np[:1, rank * shard : (rank + 1) * shard]).to(dev_r)
                    w_s = torch_mod.from_numpy(w_np[rank * shard : (rank + 1) * shard, :]).to(dev_r)
                    partials_b1.append((x_s @ w_s)[0].to(dev0))

                # Compare left-to-right vs reversed reduction order across shards (simulating NCCL ring order)
                sum_fwd = partials_b1[0].clone()
                for p in partials_b1[1:]:
                    sum_fwd = sum_fwd + p
                sum_rev = partials_b1[-1].clone()
                for p in reversed(partials_b1[:-1]):
                    sum_rev = sum_rev + p

                tp_results["tp_degrees"][f"tp_{tp}"] = {
                    "tp_vs_tp1_b1": ulp_and_linf(ref_tp1, sum_fwd.cpu().numpy()),
                    "tp_fwd_vs_rev_reduction": ulp_and_linf(
                        sum_fwd.cpu().numpy(), sum_rev.cpu().numpy()
                    ),
                }

    return {"single_gpu": single_gpu_results, "tensor_parallel": tp_results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-GPU CUDA / CPU determinism sweep for axon-verify-oss")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for receipt bundle")
    parser.add_argument("--batch-sizes", default="1,4,8,16,32", help="Comma-separated batch sizes")
    parser.add_argument("--hidden-dim", type=int, default=4096)
    parser.add_argument("--out-dim", type=int, default=4096)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--cpu-smoke", action="store_true", help="Skip CUDA and run lightweight CPU canonical + NumPy check")
    parser.add_argument("--sign", action="store_true", help="Generate ephemeral keypair and sign receipt with CNSA 2.0 (ML-DSA-87 + Ed25519)")
    args = parser.parse_args(argv)

    t0 = time.time()
    batch_sizes = sorted(set(int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()))
    if 1 not in batch_sizes:
        batch_sizes = [1] + batch_sizes

    torch_mod = None
    if not args.cpu_smoke:
        try:
            import torch  # type: ignore[import-not-found]
            torch_mod = torch
        except ImportError:
            torch_mod = None

    hw = _collect_hardware_info(torch_mod)
    canon = _run_canonical_reference(batch_sizes, args.seed)
    cuda_payload = None
    if torch_mod is not None and hw["cuda_available"]:
        cuda_payload = _run_cuda_sweeps(
            torch_mod,
            batch_sizes=batch_sizes,
            hidden_dim=args.hidden_dim,
            out_dim=args.out_dim,
            seq_len=args.seq_len,
            heads=args.heads,
            head_dim=args.head_dim,
            seed=args.seed,
        )

    elapsed = round(time.time() - t0, 2)
    det_drift_detected = False
    max_det_ulp = 0
    if cuda_payload is not None:
        det_block = cuda_payload["single_gpu"]["deterministic_true"]
        for dt_metrics in det_block.values():
            max_det_ulp = max(max_det_ulp, dt_metrics["max_ulp_gemm"], dt_metrics["max_ulp_attn"])
        det_drift_detected = max_det_ulp > 0

    sign_dir: Path | None = None
    if args.sign:
        sign_dir = args.out_dir / "keys"
        generate_hybrid_keypair(sign_dir, name="axon_multigpu")

    summary = {
        "canonical_reference_zero_ulp": canon["all_zero_ulp"],
        "cuda_available": hw["cuda_available"],
        "gpu_count": hw["gpu_count"],
        "gpu_models": [g["name"] for g in hw["gpus"]],
        "pytorch_deterministic_max_ulp": max_det_ulp,
        "pytorch_deterministic_drift_detected": det_drift_detected,
        "elapsed_seconds": elapsed,
    }
    badge = PASS_BADGE if canon["all_zero_ulp"] and not det_drift_detected else DRIFT_BADGE

    written = write_receipt_bundle(
        args.out_dir,
        audit_type="multigpu_determinism_sweep",
        passed=bool(canon["all_zero_ulp"]),
        badge=badge,
        summary=summary,
        payload={
            "hardware": hw,
            "canonical_reference": canon,
            "cuda_sweeps": cuda_payload,
        },
        sign_key_dir=sign_dir,
        key_name="axon_multigpu",
    )

    verified = check_receipt_dir(
        args.out_dir,
        pub_dir=sign_dir,
        key_name="axon_multigpu",
        require_signature=bool(args.sign),
    )
    print(json.dumps({"written": written, "verified": verified}, indent=2))
    return 0 if verified["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
