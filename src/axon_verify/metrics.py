# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""Core numerical and cryptographic metrics: IEEE-754 ULP, SHA-256, bootstrap 95% CIs."""

from __future__ import annotations

import datetime as dt
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex FIPS 180-4 SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    """Return lowercase hex SHA-256 digest of C-contiguous raw tensor bytes."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def sha256_tokens(tokens: Sequence[int]) -> str:
    """Return lowercase hex SHA-256 digest of int64 little-endian token IDs."""
    return hashlib.sha256(np.asarray(tokens, dtype="<i8").tobytes()).hexdigest()


def sha256_file(path: Path | str) -> tuple[str, int]:
    """Return `(sha256_hex, byte_size)` for a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    n = 0
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def atomic_write_text(path: Path | str, text: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, p)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _ordered_uint64(raw: np.ndarray, sign_mask: int, mag_mask: int) -> np.ndarray:
    """Map IEEE-754 sign-magnitude bit patterns monotonically onto uint64 with -0.0 == +0.0."""
    u = raw.astype(np.uint64)
    u_norm = np.where(u == np.uint64(sign_mask), np.uint64(0), u)
    is_neg = (u_norm & np.uint64(sign_mask)) != np.uint64(0)
    mag = u_norm & np.uint64(mag_mask)
    return np.where(is_neg, np.uint64(sign_mask) - mag, np.uint64(sign_mask) + mag)


def ulp_and_linf(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compute exact IEEE-754 ULP distance, L_inf error, and strict raw bit-identity %.

    Supports `float16`, `float32`, and `float64`. Signed zeros (`-0.0` and `+0.0`) have
    ULP distance `0` while strict raw bit-identity (`exact_bits_pct`) preserves the sign bit.
    Any NaN or Inf marks `nonfinite=True` and sets `max_ulp=None` (fail-closed).
    """
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch in ulp_and_linf: {arr_a.shape} vs {arr_b.shape}")
    if arr_a.size == 0:
        return {
            "dtype": str(arr_a.dtype),
            "max_ulp": 0,
            "mean_ulp": 0.0,
            "linf": 0.0,
            "exact_bits_pct": 100.0,
            "nonfinite": False,
            "sha256_equal": True,
        }

    if arr_a.dtype == np.float64 or arr_b.dtype == np.float64:
        target_dtype = np.float64
        uint_view = np.uint64
        sign_mask = 0x8000_0000_0000_0000
        mag_mask = 0x7FFF_FFFF_FFFF_FFFF
    elif arr_a.dtype == np.float16 and arr_b.dtype == np.float16:
        target_dtype = np.float16
        uint_view = np.uint16
        sign_mask = 0x8000
        mag_mask = 0x7FFF
    else:
        target_dtype = np.float32
        uint_view = np.uint32
        sign_mask = 0x8000_0000
        mag_mask = 0x7FFF_FFFF

    af = np.ascontiguousarray(arr_a, dtype=target_dtype)
    bf = np.ascontiguousarray(arr_b, dtype=target_dtype)
    nonfinite = bool((~np.isfinite(af)).any() or (~np.isfinite(bf)).any())
    au = af.view(uint_view)
    bu = bf.view(uint_view)
    exact_bits_pct = round(100.0 * float((au == bu).mean()), 6)
    sha_eq = sha256_array(af) == sha256_array(bf)

    if nonfinite:
        return {
            "dtype": str(np.dtype(target_dtype)),
            "max_ulp": None,
            "mean_ulp": None,
            "linf": None,
            "exact_bits_pct": exact_bits_pct,
            "nonfinite": True,
            "sha256_equal": sha_eq,
        }

    af64 = af.astype(np.float64)
    bf64 = bf.astype(np.float64)
    linf = float(np.max(np.abs(af64 - bf64)))
    oa = _ordered_uint64(au, sign_mask, mag_mask)
    ob = _ordered_uint64(bu, sign_mask, mag_mask)
    diff = np.maximum(oa, ob) - np.minimum(oa, ob)
    return {
        "dtype": str(np.dtype(target_dtype)),
        "max_ulp": int(diff.max()),
        "mean_ulp": float(diff.mean()),
        "linf": linf,
        "exact_bits_pct": exact_bits_pct,
        "nonfinite": False,
        "sha256_equal": sha_eq,
    }


def bootstrap_ci(
    samples: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 20260412,
) -> dict[str, float]:
    """Compute a deterministic percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires at least one sample")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie in (0, 1); got {confidence}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "confidence": float(confidence),
        "n_samples": int(arr.size),
        "n_resamples": int(n_resamples),
    }
