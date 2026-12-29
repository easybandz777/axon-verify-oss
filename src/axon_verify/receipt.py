# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""Tamper-evident receipt bundle generator and fail-closed offline verifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from axon_verify.attest import sign_artifact, verify_artifact
from axon_verify.metrics import atomic_write_text, sha256_file, utc_now_iso

RECEIPT_SCHEMA_VERSION = "axon.verify_oss_receipt/1"
PASS_BADGE = "PASS / 0-ULP VERIFIED"
DRIFT_BADGE = "DRIFT DETECTED / NON-DETERMINISTIC"
FAIL_BADGE = "FAIL / VERIFICATION REJECTED"


def _render_markdown_report(receipt: dict[str, Any]) -> str:
    lines = [
        "# axon-verify-oss Verification Report",
        "",
        f"- **Badge:** `{receipt['badge']}`",
        f"- **Schema:** `{receipt['schema']}`",
        f"- **Audit Type:** `{receipt['audit_type']}`",
        f"- **UTC Timestamp:** `{receipt['utc_timestamp']}`",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(receipt["summary"], indent=2, sort_keys=True),
        "```",
        "",
    ]
    return "\n".join(lines)


def write_receipt_bundle(
    out_dir: Path | str,
    *,
    audit_type: str,
    passed: bool,
    badge: str,
    summary: dict[str, Any],
    payload: dict[str, Any],
    sign_key_dir: Path | str | None = None,
    key_name: str = "axon",
) -> dict[str, Any]:
    """Write `verification_receipt.json`, `VERIFICATION_REPORT.md`, and `SHA256SUMS`."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    receipt = {
        "schema": RECEIPT_SCHEMA_VERSION,
        "audit_type": audit_type,
        "passed": bool(passed),
        "badge": badge,
        "utc_timestamp": utc_now_iso(),
        "summary": summary,
        "payload": payload,
    }

    receipt_path = out / "verification_receipt.json"
    report_path = out / "VERIFICATION_REPORT.md"
    sums_path = out / "SHA256SUMS"

    atomic_write_text(receipt_path, json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    atomic_write_text(report_path, _render_markdown_report(receipt))

    r_sha, _ = sha256_file(receipt_path)
    m_sha, _ = sha256_file(report_path)
    atomic_write_text(
        sums_path,
        f"{r_sha}  {receipt_path.name}\n{m_sha}  {report_path.name}\n",
    )

    sig_path: Path | None = None
    if sign_key_dir is not None:
        sig_path = sign_artifact(receipt_path, sign_key_dir, name=key_name)

    return {
        "out_dir": str(out),
        "receipt_path": str(receipt_path),
        "report_path": str(report_path),
        "sha256sums_path": str(sums_path),
        "sig_path": str(sig_path) if sig_path else None,
        "receipt_sha256": r_sha,
        "badge": badge,
        "passed": bool(passed),
    }


def check_receipt_dir(
    receipt_dir: Path | str,
    *,
    pub_dir: Path | str | None = None,
    key_name: str = "axon",
    require_signature: bool = False,
) -> dict[str, Any]:
    """Fail-closed verification of a receipt directory (`SHA256SUMS` + schema + optional CNSA 2.0 sig)."""
    d = Path(receipt_dir).expanduser().resolve()
    receipt_path = d / "verification_receipt.json"
    sums_path = d / "SHA256SUMS"
    sig_path = Path(f"{receipt_path}.axon.sig.json")

    errors: list[str] = []
    if not receipt_path.is_file():
        errors.append(f"Missing {receipt_path.name}")
    if not sums_path.is_file():
        errors.append(f"Missing {sums_path.name}")

    checked_files: dict[str, bool] = {}
    if sums_path.is_file():
        lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            errors.append("SHA256SUMS is empty")
        saw_receipt = False
        for ln in lines:
            parts = ln.split(None, 1)
            if len(parts) != 2:
                errors.append(f"Malformed SHA256SUMS line: {ln!r}")
                continue
            expected_hex, rel_name = parts[0].strip(), parts[1].strip()
            target = (d / rel_name).resolve()
            if target.parent != d or not target.is_file():
                errors.append(f"Referenced file missing or escapes receipt dir: {rel_name}")
                checked_files[rel_name] = False
                continue
            actual_hex, _ = sha256_file(target)
            ok = actual_hex == expected_hex
            checked_files[rel_name] = ok
            if not ok:
                errors.append(f"SHA-256 mismatch for {rel_name}")
            if rel_name == receipt_path.name:
                saw_receipt = True
        if not saw_receipt:
            errors.append("SHA256SUMS does not cover verification_receipt.json")

    schema_ok = False
    receipt_passed = False
    if receipt_path.is_file():
        try:
            doc = json.loads(receipt_path.read_text(encoding="utf-8"))
            schema_ok = isinstance(doc, dict) and doc.get("schema") == RECEIPT_SCHEMA_VERSION
            receipt_passed = bool(doc.get("passed")) if isinstance(doc, dict) else False
            if not schema_ok:
                errors.append(f"Unexpected receipt schema: {doc.get('schema') if isinstance(doc, dict) else None!r}")
        except Exception as exc:
            errors.append(f"Invalid verification_receipt.json: {exc}")

    sig_result: dict[str, Any] | None = None
    if sig_path.is_file():
        sig_result = verify_artifact(receipt_path, sig_path=sig_path, pub_dir=pub_dir, name=key_name)
        if not sig_result["verified"]:
            errors.extend(sig_result["errors"])
    elif require_signature:
        errors.append("Detached CNSA 2.0 signature required but missing")

    return {
        "verified": len(errors) == 0,
        "schema_ok": schema_ok,
        "receipt_passed": receipt_passed,
        "checked_files": checked_files,
        "signature_verification": sig_result,
        "errors": errors,
    }
