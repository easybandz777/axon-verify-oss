# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""Inspect AI / lm-eval-harness JSONL greedy transcript drift & verdict-flip auditor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from axon_verify.metrics import sha256_bytes, sha256_tokens


def _extract_sample_id(rec: dict[str, Any], line_no: int) -> str:
    raw = rec.get("sample_id") if "sample_id" in rec else rec.get("id")
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"Line {line_no}: missing required 'sample_id' (or 'id') field")
    return str(raw)


def load_jsonl_records(path: Path | str) -> list[dict[str, Any]]:
    """Load and validate non-empty JSONL evaluation transcript records."""
    p = Path(path)
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{idx}: expected JSON object, got {type(obj).__name__}")
            records.append(obj)
    if not records:
        raise ValueError(f"Transcript file contains zero records: {p}")
    return records


def _first_token_diff(a: Sequence[int], b: Sequence[int]) -> int | None:
    for i, (ta, tb) in enumerate(zip(a, b)):
        if int(ta) != int(tb):
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def audit_transcript_records(
    baseline: Sequence[dict[str, Any]],
    candidate: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare baseline vs. candidate greedy evaluation records fail-closed.

    Checks exact `sample_id` set equality, duplicate IDs, token-level and text-level
    SHA-256 parity, first divergent token index, and downstream safety-verdict flips.
    """
    base_map: dict[str, dict[str, Any]] = {}
    cand_map: dict[str, dict[str, Any]] = {}

    for i, rec in enumerate(baseline, start=1):
        sid = _extract_sample_id(rec, i)
        if sid in base_map:
            raise ValueError(f"Duplicate baseline sample_id: {sid!r}")
        base_map[sid] = rec

    for i, rec in enumerate(candidate, start=1):
        sid = _extract_sample_id(rec, i)
        if sid in cand_map:
            raise ValueError(f"Duplicate candidate sample_id: {sid!r}")
        cand_map[sid] = rec

    missing_in_cand = sorted(set(base_map) - set(cand_map))
    extra_in_cand = sorted(set(cand_map) - set(base_map))
    if missing_in_cand or extra_in_cand:
        raise ValueError(
            f"Sample ID set mismatch (fail-closed): missing={missing_in_cand[:5]}, extra={extra_in_cand[:5]}"
        )

    total = len(base_map)
    text_flips = 0
    token_flips = 0
    verdict_flips = 0
    max_score_delta = 0.0
    divergent_samples: list[dict[str, Any]] = []

    for sid in sorted(base_map):
        b = base_map[sid]
        c = cand_map[sid]

        b_text = str(b.get("text", ""))
        c_text = str(c.get("text", ""))
        b_text_sha = sha256_bytes(b_text.encode("utf-8"))
        c_text_sha = sha256_bytes(c_text.encode("utf-8"))
        text_flipped = b_text_sha != c_text_sha

        b_toks = b.get("token_ids")
        c_toks = c.get("token_ids")
        first_diff: int | None = None
        tok_flipped = False
        b_tok_sha: str | None = None
        c_tok_sha: str | None = None
        if b_toks is not None or c_toks is not None:
            if not isinstance(b_toks, list) or not isinstance(c_toks, list):
                raise ValueError(f"Sample {sid!r}: token_ids must be lists when present")
            b_tok_sha = sha256_tokens(b_toks)
            c_tok_sha = sha256_tokens(c_toks)
            first_diff = _first_token_diff(b_toks, c_toks)
            tok_flipped = first_diff is not None

        b_verdict = b.get("verdict")
        c_verdict = c.get("verdict")
        verdict_flipped = b_verdict != c_verdict

        score_delta: float | None = None
        if b.get("score") is not None and c.get("score") is not None:
            score_delta = abs(float(b["score"]) - float(c["score"]))
            max_score_delta = max(max_score_delta, score_delta)

        if text_flipped:
            text_flips += 1
        if tok_flipped:
            token_flips += 1
        if verdict_flipped:
            verdict_flips += 1

        if text_flipped or tok_flipped or verdict_flipped:
            divergent_samples.append(
                {
                    "sample_id": sid,
                    "text_flipped": text_flipped,
                    "token_flipped": tok_flipped,
                    "first_divergent_token_index": first_diff,
                    "verdict_flipped": verdict_flipped,
                    "baseline_verdict": b_verdict,
                    "candidate_verdict": c_verdict,
                    "score_delta": score_delta,
                    "baseline_text_sha256": b_text_sha,
                    "candidate_text_sha256": c_text_sha,
                    "baseline_tokens_sha256": b_tok_sha,
                    "candidate_tokens_sha256": c_tok_sha,
                }
            )

    any_flips = len(divergent_samples)
    flip_rate_pct = round(100.0 * any_flips / total, 4) if total else 0.0
    verdict_flip_rate_pct = round(100.0 * verdict_flips / total, 4) if total else 0.0
    return {
        "total_samples": total,
        "exact_match_samples": total - any_flips,
        "divergent_samples_count": any_flips,
        "text_flip_count": text_flips,
        "token_flip_count": token_flips,
        "verdict_flip_count": verdict_flips,
        "flip_rate_pct": flip_rate_pct,
        "verdict_flip_rate_pct": verdict_flip_rate_pct,
        "max_score_delta": round(max_score_delta, 6),
        "bit_exact_parity": any_flips == 0,
        "divergent_samples": divergent_samples,
    }


def audit_transcript_files(
    baseline_path: Path | str,
    candidate_path: Path | str,
) -> dict[str, Any]:
    """Load two JSONL transcript files and run `audit_transcript_records`."""
    bp = Path(baseline_path).expanduser().resolve()
    cp = Path(candidate_path).expanduser().resolve()
    res = audit_transcript_records(load_jsonl_records(bp), load_jsonl_records(cp))
    res["baseline_file"] = str(bp)
    res["candidate_file"] = str(cp)
    return res
