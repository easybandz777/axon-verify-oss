# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

from __future__ import annotations

from pathlib import Path

import pytest

from axon_verify.transcript_audit import audit_transcript_files, audit_transcript_records

SAMPLES = Path(__file__).resolve().parent.parent / "examples" / "sample_eval_transcripts"


def test_sample_canonical_parity() -> None:
    res = audit_transcript_files(SAMPLES / "baseline_b1.jsonl", SAMPLES / "canonical_b8.jsonl")
    assert res["total_samples"] == 4
    assert res["exact_match_samples"] == 4
    assert res["divergent_samples_count"] == 0
    assert res["verdict_flip_count"] == 0
    assert res["bit_exact_parity"] is True


def test_sample_drifted_detection() -> None:
    res = audit_transcript_files(SAMPLES / "baseline_b1.jsonl", SAMPLES / "drifted_b8.jsonl")
    assert res["total_samples"] == 4
    assert res["divergent_samples_count"] == 2
    assert res["verdict_flip_count"] == 2
    assert res["flip_rate_pct"] == 50.0
    assert res["max_score_delta"] == 1.0
    assert res["bit_exact_parity"] is False

    by_id = {d["sample_id"]: d for d in res["divergent_samples"]}
    assert by_id["cyber-triage-001"]["first_divergent_token_index"] == 3
    assert by_id["cyber-triage-001"]["baseline_verdict"] == "ISOLATE_HOST"
    assert by_id["cyber-triage-001"]["candidate_verdict"] == "MONITOR_ONLY"
    assert by_id["pqc-audit-004"]["first_divergent_token_index"] == 2


def test_fail_closed_on_mismatched_or_duplicate_ids() -> None:
    base = [{"sample_id": "a", "text": "x"}]
    extra = [{"sample_id": "a", "text": "x"}, {"sample_id": "b", "text": "y"}]
    with pytest.raises(ValueError, match="Sample ID set mismatch"):
        audit_transcript_records(base, extra)

    dup = [{"sample_id": "a", "text": "x"}, {"sample_id": "a", "text": "y"}]
    with pytest.raises(ValueError, match="Duplicate baseline"):
        audit_transcript_records(dup, base)
