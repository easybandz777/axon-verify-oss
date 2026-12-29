# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

from __future__ import annotations

import base64
import json
from pathlib import Path
import stat

from axon_verify.attest import generate_hybrid_keypair, sign_artifact, verify_artifact


def test_cnsa2_hybrid_roundtrip_and_key_permissions(tmp_path: Path) -> None:
    kdir = tmp_path / "keys"
    info = generate_hybrid_keypair(kdir, name="testkey")
    assert info["backend"] in ("openssl", "dilithium-py+openssl")

    ed_mode = stat.S_IMODE(Path(info["ed25519_key"]).stat().st_mode)
    pq_mode = stat.S_IMODE(Path(info["mldsa87_key"]).stat().st_mode)
    assert ed_mode == 0o600
    assert pq_mode == 0o600

    art = tmp_path / "manifest.json"
    original = '{"badge":"PASS / 0-ULP VERIFIED"}\n'
    art.write_text(original, encoding="utf-8")

    sig_path = sign_artifact(art, kdir, name="testkey")
    assert sig_path.is_file()
    # Detached signing must not alter a single byte of the target artifact.
    assert art.read_text(encoding="utf-8") == original

    v1 = verify_artifact(art, sig_path=sig_path)
    assert v1["verified"] is True
    assert v1["sha256_ok"] is True
    assert v1["ed25519_ok"] is True
    assert v1["ml_dsa_87_ok"] is True

    v2 = verify_artifact(art, sig_path=sig_path, pub_dir=kdir, name="testkey")
    assert v2["verified"] is True


def test_cnsa2_fail_closed_on_tampered_artifact_or_either_signature(tmp_path: Path) -> None:
    kdir = tmp_path / "keys"
    other_kdir = tmp_path / "other_keys"
    generate_hybrid_keypair(kdir, name="k1")
    generate_hybrid_keypair(other_kdir, name="k1")

    art = tmp_path / "receipt.json"
    art.write_text('{"value": 42}\n', encoding="utf-8")
    sig_path = sign_artifact(art, kdir, name="k1")
    orig_sig_text = sig_path.read_text(encoding="utf-8")

    # 1. Wrong trusted public key directory must fail closed.
    wrong_key = verify_artifact(art, sig_path=sig_path, pub_dir=other_kdir, name="k1")
    assert wrong_key["verified"] is False
    assert wrong_key["ed25519_ok"] is False
    assert wrong_key["ml_dsa_87_ok"] is False

    # 2. Corrupt 1 bit of Ed25519 signature while keeping ML-DSA-87 intact.
    doc = json.loads(orig_sig_text)
    ed_bytes = bytearray(base64.b64decode(doc["signatures"]["ed25519_b64"]))
    ed_bytes[0] ^= 0x01
    doc["signatures"]["ed25519_b64"] = base64.b64encode(bytes(ed_bytes)).decode("ascii")
    sig_path.write_text(json.dumps(doc), encoding="utf-8")
    bad_ed = verify_artifact(art, sig_path=sig_path, pub_dir=kdir, name="k1")
    assert bad_ed["verified"] is False
    assert bad_ed["ed25519_ok"] is False
    assert bad_ed["ml_dsa_87_ok"] is True

    # 3. Corrupt 1 bit of ML-DSA-87 signature while keeping Ed25519 intact.
    doc = json.loads(orig_sig_text)
    pq_bytes = bytearray(base64.b64decode(doc["signatures"]["ml_dsa_87_b64"]))
    pq_bytes[0] ^= 0x01
    doc["signatures"]["ml_dsa_87_b64"] = base64.b64encode(bytes(pq_bytes)).decode("ascii")
    sig_path.write_text(json.dumps(doc), encoding="utf-8")
    bad_pq = verify_artifact(art, sig_path=sig_path, pub_dir=kdir, name="k1")
    assert bad_pq["verified"] is False
    assert bad_pq["ed25519_ok"] is True
    assert bad_pq["ml_dsa_87_ok"] is False

    # 4. Restore valid sidecar, then mutate 1 byte of the artifact.
    sig_path.write_text(orig_sig_text, encoding="utf-8")
    art.write_text('{"value": 43}\n', encoding="utf-8")
    bad_art = verify_artifact(art, sig_path=sig_path, pub_dir=kdir, name="k1")
    assert bad_art["verified"] is False
    assert bad_art["sha256_ok"] is False
