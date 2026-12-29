# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

from __future__ import annotations

import json
from pathlib import Path

from axon_verify.cli import main
from axon_verify.receipt import check_receipt_dir

SAMPLES = Path(__file__).resolve().parent.parent / "examples" / "sample_eval_transcripts"


def test_cli_self_test(capsys) -> None:
    rc = main(["self-test"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True
    assert all(out["checks"].values())


def test_cli_batch_audit_signed_receipt_and_tamper_rejection(tmp_path: Path, capsys) -> None:
    kdir = tmp_path / "keys"
    rdir = tmp_path / "receipt"
    assert main(["keygen", "--out-dir", str(kdir), "--name", "ci"]) == 0
    capsys.readouterr()

    rc = main(
        [
            "audit-batch",
            "--backend",
            "numpy",
            "--batch-sizes",
            "1,4,8",
            "--out-dir",
            str(rdir),
            "--sign-key-dir",
            str(kdir),
            "--key-name",
            "ci",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    rc_check = main(["check-receipt", str(rdir), "--pub-dir", str(kdir), "--key-name", "ci", "--require-signature"])
    assert rc_check == 0
    check_json = json.loads(capsys.readouterr().out)
    assert check_json["verified"] is True

    # Tamper VERIFICATION_REPORT.md and confirm SHA256SUMS rejects it.
    report = rdir / "VERIFICATION_REPORT.md"
    report.write_text(report.read_text(encoding="utf-8") + "\ntampered\n", encoding="utf-8")
    tampered = check_receipt_dir(rdir, pub_dir=kdir, key_name="ci", require_signature=True)
    assert tampered["verified"] is False
    assert any("VERIFICATION_REPORT.md" in e for e in tampered["errors"])


def test_cli_transcript_strict_exit_codes(tmp_path: Path, capsys) -> None:
    r_pass = tmp_path / "r_pass"
    r_fail = tmp_path / "r_fail"

    assert (
        main(
            [
                "audit-transcripts",
                str(SAMPLES / "baseline_b1.jsonl"),
                str(SAMPLES / "canonical_b8.jsonl"),
                "--out-dir",
                str(r_pass),
                "--strict",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert check_receipt_dir(r_pass)["verified"] is True

    assert (
        main(
            [
                "audit-transcripts",
                str(SAMPLES / "baseline_b1.jsonl"),
                str(SAMPLES / "drifted_b8.jsonl"),
                "--out-dir",
                str(r_fail),
                "--strict",
            ]
        )
        == 1
    )
    capsys.readouterr()
    # Even when drift is detected, the receipt bundle itself is cryptographically intact.
    chk = check_receipt_dir(r_fail)
    assert chk["verified"] is True
    assert chk["receipt_passed"] is False


def test_check_receipt_blocks_path_traversal(tmp_path: Path) -> None:
    rdir = tmp_path / "r"
    rdir.mkdir()
    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")
    (rdir / "verification_receipt.json").write_text('{"schema":"axon.verify_oss_receipt/1","passed":true}\n', encoding="utf-8")
    (rdir / "SHA256SUMS").write_text("0000  ../outside.txt\n", encoding="utf-8")
    res = check_receipt_dir(rdir)
    assert res["verified"] is False
    assert any("escapes" in e for e in res["errors"])
