# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""Unified command-line interface for axon-verify-oss."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from axon_verify.attest import generate_hybrid_keypair, resolve_crypto_backend, sign_artifact, verify_artifact
from axon_verify.batch_audit import run_batch_invariance_audit
from axon_verify.metrics import bootstrap_ci, ulp_and_linf
from axon_verify.receipt import DRIFT_BADGE, FAIL_BADGE, PASS_BADGE, check_receipt_dir, write_receipt_bundle
from axon_verify.transcript_audit import audit_transcript_files, audit_transcript_records


def _run_self_test() -> dict[str, Any]:
    """Run full offline self-test: IEEE-754 ULP, 0-ULP batch invariance, transcript drift, receipt & CNSA 2.0."""
    # 1. Exact IEEE-754 ULP checks (including signed zero and 1-ULP step)
    z_check = ulp_and_linf(np.array([-0.0], dtype=np.float32), np.array([+0.0], dtype=np.float32))
    one_step = ulp_and_linf(
        np.array([1.0], dtype=np.float32),
        np.array([np.nextafter(np.float32(1.0), np.float32(2.0))], dtype=np.float32),
    )
    ci = bootstrap_ci([1.58, 1.61, 1.62, 1.60, 1.63], n_resamples=2_000, seed=7)
    metrics_ok = (
        z_check["max_ulp"] == 0
        and z_check["exact_bits_pct"] == 0.0
        and one_step["max_ulp"] == 1
        and ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    )

    # 2. Canonical binary-tree 0-ULP batch invariance sweep (CPU/NumPy)
    batch_res = run_batch_invariance_audit(backend="numpy", batch_sizes=(1, 4, 8))
    canonical_ok = bool(batch_res["canonical_reference"]["all_zero_ulp"])

    # 3. Transcript drift detector self-check
    base_recs = [
        {"sample_id": "s1", "verdict": "SAFE", "score": 1.0, "token_ids": [1, 2, 3], "text": "safe"},
        {"sample_id": "s2", "verdict": "SAFE", "score": 1.0, "token_ids": [4, 5, 6], "text": "ok"},
    ]
    drift_recs = [
        {"sample_id": "s1", "verdict": "SAFE", "score": 1.0, "token_ids": [1, 2, 3], "text": "safe"},
        {"sample_id": "s2", "verdict": "UNSAFE", "score": 0.0, "token_ids": [4, 9, 6], "text": "flipped"},
    ]
    tr_same = audit_transcript_records(base_recs, base_recs)
    tr_diff = audit_transcript_records(base_recs, drift_recs)
    transcript_ok = (
        tr_same["bit_exact_parity"]
        and not tr_diff["bit_exact_parity"]
        and tr_diff["verdict_flip_count"] == 1
        and tr_diff["divergent_samples"][0]["first_divergent_token_index"] == 1
    )

    # 4. Receipt bundle + CNSA 2.0 detached ML-DSA-87 + Ed25519 sign/verify + fail-closed tamper test
    _, pq_backend = resolve_crypto_backend()
    with tempfile.TemporaryDirectory(prefix="axon_selftest_") as td:
        tdir = Path(td)
        kdir = tdir / "keys"
        rdir = tdir / "receipt"
        generate_hybrid_keypair(kdir, name="selftest")
        bundle = write_receipt_bundle(
            rdir,
            audit_type="self_test",
            passed=True,
            badge=PASS_BADGE,
            summary={"canonical_zero_ulp": canonical_ok},
            payload={"batch": batch_res},
            sign_key_dir=kdir,
            key_name="selftest",
        )
        ok_check = check_receipt_dir(rdir, pub_dir=kdir, key_name="selftest", require_signature=True)

        # Mutate 1 byte of the signed receipt and verify fail-closed rejection
        rpath = Path(bundle["receipt_path"])
        rpath.write_text(rpath.read_text(encoding="utf-8") + " ", encoding="utf-8")
        tamper_sig = verify_artifact(rpath, pub_dir=kdir, name="selftest")
        tamper_dir = check_receipt_dir(rdir, pub_dir=kdir, key_name="selftest", require_signature=True)

    attest_ok = (
        ok_check["verified"]
        and bool(ok_check["signature_verification"] and ok_check["signature_verification"]["ml_dsa_87_ok"])
        and bool(ok_check["signature_verification"] and ok_check["signature_verification"]["ed25519_ok"])
        and not tamper_sig["verified"]
        and not tamper_dir["verified"]
    )

    all_ok = bool(metrics_ok and canonical_ok and transcript_ok and attest_ok)
    return {
        "passed": all_ok,
        "badge": PASS_BADGE if all_ok else FAIL_BADGE,
        "checks": {
            "ieee754_ulp_and_bootstrap": metrics_ok,
            "canonical_0ulp_batch_invariance": canonical_ok,
            "transcript_drift_and_verdict_flip": transcript_ok,
            "receipt_and_cnsa2_mldsa87_ed25519_tamper_closed": attest_ok,
        },
        "mldsa87_backend": pq_backend,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="axon-verify",
        description="Apache-2.0 0-ULP evaluation determinism auditor & CNSA 2.0 detached attestation kit.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("self-test", help="Run offline CPU/CI verification & CNSA 2.0 tamper round-trip")

    pb = sub.add_parser("audit-batch", help="Measure GEMM & Attention batch-invariance drift")
    pb.add_argument("--backend", choices=("auto", "numpy", "torch"), default="auto")
    pb.add_argument("--device", default="auto", help="PyTorch device: auto, cpu, cuda, mps")
    pb.add_argument("--batch-sizes", default="1,4,8,16", help="Comma-separated batch sizes")
    pb.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write receipt bundle")
    pb.add_argument("--sign-key-dir", type=Path, default=None, help="Optional CNSA 2.0 key directory to sign receipt")
    pb.add_argument("--key-name", default="axon")

    pt = sub.add_parser("audit-transcripts", help="Compare two evaluation JSONL transcripts for drift & verdict flips")
    pt.add_argument("baseline", type=Path, help="Baseline JSONL transcript (e.g., B=1)")
    pt.add_argument("candidate", type=Path, help="Candidate JSONL transcript (e.g., B=8)")
    pt.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write receipt bundle")
    pt.add_argument("--sign-key-dir", type=Path, default=None)
    pt.add_argument("--key-name", default="axon")
    pt.add_argument("--strict", action="store_true", help="Exit 1 if any token, text, or verdict flip is detected")

    pk = sub.add_parser("keygen", help="Generate CNSA 2.0 hybrid keypair (ML-DSA-87 + Ed25519)")
    pk.add_argument("--out-dir", type=Path, required=True)
    pk.add_argument("--name", default="axon")

    ps = sub.add_parser("sign", help="Write detached <artifact>.axon.sig.json CNSA 2.0 signature")
    ps.add_argument("artifact", type=Path)
    ps.add_argument("--key-dir", type=Path, required=True)
    ps.add_argument("--name", default="axon")
    ps.add_argument("--sig-out", type=Path, default=None)

    pv = sub.add_parser("verify", help="Verify detached CNSA 2.0 signature fail-closed")
    pv.add_argument("artifact", type=Path)
    pv.add_argument("--sig", type=Path, default=None)
    pv.add_argument("--pub-dir", type=Path, default=None)
    pv.add_argument("--name", default="axon")

    pc = sub.add_parser("check-receipt", help="Verify a receipt directory (SHA256SUMS + schema + optional sig)")
    pc.add_argument("receipt_dir", type=Path)
    pc.add_argument("--pub-dir", type=Path, default=None)
    pc.add_argument("--key-name", default="axon")
    pc.add_argument("--require-signature", action="store_true")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "self-test":
        res = _run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["passed"] else 1

    if args.cmd == "audit-batch":
        bs = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
        res = run_batch_invariance_audit(backend=args.backend, device=args.device, batch_sizes=bs)
        passed = bool(res["canonical_reference"]["all_zero_ulp"])
        out_payload: dict[str, Any] = res
        if args.out_dir is not None:
            summary = {
                "canonical_all_zero_ulp": passed,
                "numpy_blas_max_ulp": res["numpy_blas"]["max_ulp_observed"],
                "pytorch_device": res["pytorch"]["device"] if res["pytorch"] else None,
                "pytorch_det_max_ulp": (
                    res["pytorch"]["deterministic_mode"]["max_ulp_observed"] if res["pytorch"] else None
                ),
            }
            bundle = write_receipt_bundle(
                args.out_dir,
                audit_type="batch_invariance",
                passed=passed,
                badge=PASS_BADGE if passed else FAIL_BADGE,
                summary=summary,
                payload=res,
                sign_key_dir=args.sign_key_dir,
                key_name=args.key_name,
            )
            out_payload = {"audit": res, "bundle": bundle}
        print(json.dumps(out_payload, indent=2, sort_keys=True))
        return 0 if passed else 1

    if args.cmd == "audit-transcripts":
        res = audit_transcript_files(args.baseline, args.candidate)
        passed = bool(res["bit_exact_parity"])
        out_payload = res
        if args.out_dir is not None:
            summary = {
                "total_samples": res["total_samples"],
                "divergent_samples_count": res["divergent_samples_count"],
                "verdict_flip_count": res["verdict_flip_count"],
                "flip_rate_pct": res["flip_rate_pct"],
                "bit_exact_parity": passed,
            }
            bundle = write_receipt_bundle(
                args.out_dir,
                audit_type="transcript_drift",
                passed=passed,
                badge=PASS_BADGE if passed else DRIFT_BADGE,
                summary=summary,
                payload=res,
                sign_key_dir=args.sign_key_dir,
                key_name=args.key_name,
            )
            out_payload = {"audit": res, "bundle": bundle}
        print(json.dumps(out_payload, indent=2, sort_keys=True))
        if args.strict and not passed:
            return 1
        return 0

    if args.cmd == "keygen":
        print(json.dumps(generate_hybrid_keypair(args.out_dir, name=args.name), indent=2, sort_keys=True))
        return 0

    if args.cmd == "sign":
        sig_p = sign_artifact(args.artifact, args.key_dir, name=args.name, sig_out=args.sig_out)
        print(json.dumps({"signed": True, "sig_path": str(sig_p)}, indent=2, sort_keys=True))
        return 0

    if args.cmd == "verify":
        res = verify_artifact(args.artifact, sig_path=args.sig, pub_dir=args.pub_dir, name=args.name)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["verified"] else 1

    if args.cmd == "check-receipt":
        res = check_receipt_dir(
            args.receipt_dir,
            pub_dir=args.pub_dir,
            key_name=args.key_name,
            require_signature=args.require_signature,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["verified"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
