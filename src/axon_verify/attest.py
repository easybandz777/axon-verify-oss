# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

"""Detached CNSA 2.0 Hybrid Attestation: ML-DSA-87 (FIPS 204) + Ed25519 (RFC 8032).

Writes detached `<artifact>.axon.sig.json` sidecars without modifying a single byte of
attested receipts, manifests, or evaluation logs. Uses OpenSSL 3.5+/4.x natively when
ML-DSA-87 is available, falling back to `dilithium-py` (ML-DSA-87) + OpenSSL (`ED25519`)
on older OpenSSL toolchains.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from axon_verify.metrics import atomic_write_text, sha256_file

SCHEMA_VERSION = "axon.cnsa2_hybrid_attestation/1"
DOMAIN_PREFIX = b"AXON-CNSA2-HYBRID-V1\n"


def _ossl(ossl: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([ossl, *args], capture_output=True, timeout=30, check=False)


def _has_alg(ossl: str, token: str) -> bool:
    try:
        r = subprocess.run(
            [ossl, "list", "-signature-algorithms"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return r.returncode == 0 and token in r.stdout
    except Exception:
        return False


def resolve_crypto_backend() -> tuple[str, str]:
    """Return `(openssl_bin, mldsa_backend)` where backend is `'openssl'` or `'dilithium-py'`."""
    raw = [
        os.environ.get("AXON_OPENSSL_BIN", "").strip(),
        shutil.which("openssl") or "",
        "/opt/homebrew/bin/openssl",
        "/opt/homebrew/opt/openssl@3/bin/openssl",
        "/usr/local/bin/openssl",
        "/usr/bin/openssl",
    ]
    cands = [c for i, c in enumerate(raw) if c and Path(c).is_file() and c not in raw[:i]]
    for c in cands:
        if _has_alg(c, "ML-DSA-87") and _has_alg(c, "ED25519"):
            return c, "openssl"
    ed = next((c for c in cands if _has_alg(c, "ED25519")), cands[0] if cands else "")
    if not ed:
        raise RuntimeError("No OpenSSL binary with ED25519 found; set AXON_OPENSSL_BIN")
    try:
        import dilithium_py.ml_dsa  # noqa: F401

        return ed, "dilithium-py"
    except ImportError as exc:
        raise RuntimeError(
            f"OpenSSL ({ed}) lacks native ML-DSA-87 and dilithium-py is not installed. "
            "Install with `pip install 'axon-verify-oss[pq]'` or use OpenSSL >= 3.5."
        ) from exc


def _msg_bytes(meta: dict[str, Any]) -> bytes:
    canonical = json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return DOMAIN_PREFIX + canonical.encode("utf-8")


def _mldsa87_py() -> Any:
    from dilithium_py.ml_dsa import ML_DSA_87  # type: ignore[import-not-found]

    return ML_DSA_87


def generate_hybrid_keypair(out_dir: Path | str, name: str = "axon") -> dict[str, Any]:
    """Generate a CNSA 2.0 hybrid keypair (`ED25519` + `ML-DSA-87`) in `out_dir`."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    ossl, pq = resolve_crypto_backend()
    ed_sk, ed_pk = out / f"{name}.ed25519.key", out / f"{name}.ed25519.pub"
    pq_sk, pq_pk = out / f"{name}.mldsa87.key", out / f"{name}.mldsa87.pub"

    openssl_algs: list[tuple[str, Path, Path]] = [("ED25519", ed_sk, ed_pk)]
    if pq == "openssl":
        openssl_algs.append(("ML-DSA-87", pq_sk, pq_pk))

    for alg, sk, pk in openssl_algs:
        r_gen = _ossl(ossl, "genpkey", "-algorithm", alg, "-out", str(sk))
        if r_gen.returncode != 0:
            raise RuntimeError(f"OpenSSL {alg} keygen failed: {r_gen.stderr.decode(errors='replace').strip()}")
        os.chmod(sk, 0o600)
        r_pub = _ossl(ossl, "pkey", "-in", str(sk), "-pubout", "-out", str(pk))
        if r_pub.returncode != 0:
            raise RuntimeError(f"OpenSSL {alg} pubkey export failed: {r_pub.stderr.decode(errors='replace').strip()}")

    if pq != "openssl":
        pk_b, sk_b = _mldsa87_py().keygen()
        pq_sk.write_text(
            json.dumps({"format": "dilithium-py-raw-b64", "sk_b64": base64.b64encode(sk_b).decode()}) + "\n",
            encoding="utf-8",
        )
        os.chmod(pq_sk, 0o600)
        pq_pk.write_text(
            json.dumps({"format": "dilithium-py-raw-b64", "pk_b64": base64.b64encode(pk_b).decode()}) + "\n",
            encoding="utf-8",
        )

    return {
        "schema": SCHEMA_VERSION,
        "backend": "openssl" if pq == "openssl" else "dilithium-py+openssl",
        "openssl_bin": ossl,
        "ed25519_key": str(ed_sk),
        "ed25519_pub": str(ed_pk),
        "mldsa87_key": str(pq_sk),
        "mldsa87_pub": str(pq_pk),
        "ed25519_pub_sha256": hashlib.sha256(ed_pk.read_bytes()).hexdigest(),
        "mldsa87_pub_sha256": hashlib.sha256(pq_pk.read_bytes()).hexdigest(),
    }


def sign_artifact(
    artifact_path: Path | str,
    key_dir: Path | str,
    *,
    name: str = "axon",
    sig_out: Path | str | None = None,
) -> Path:
    """Create detached `<artifact>.axon.sig.json` without mutating `artifact_path`."""
    art = Path(artifact_path).expanduser().resolve()
    if not art.is_file():
        raise FileNotFoundError(f"Artifact not found: {art}")
    kdir = Path(key_dir).expanduser().resolve()
    ed_sk, ed_pk = kdir / f"{name}.ed25519.key", kdir / f"{name}.ed25519.pub"
    pq_sk, pq_pk = kdir / f"{name}.mldsa87.key", kdir / f"{name}.mldsa87.pub"
    ossl, _ = resolve_crypto_backend()

    digest, size_b = sha256_file(art)
    meta = {
        "schema": SCHEMA_VERSION,
        "artifact_name": art.name,
        "artifact_sha256": digest,
        "artifact_size_bytes": size_b,
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    msg = _msg_bytes(meta)

    with tempfile.TemporaryDirectory(prefix="axon_attest_") as td:
        mp, es, ps = Path(td) / "m.bin", Path(td) / "e.sig", Path(td) / "p.sig"
        mp.write_bytes(msg)
        r_ed = _ossl(ossl, "pkeyutl", "-sign", "-rawin", "-inkey", str(ed_sk), "-in", str(mp), "-out", str(es))
        if r_ed.returncode != 0:
            raise RuntimeError(f"Ed25519 sign failed: {r_ed.stderr.decode(errors='replace').strip()}")
        ed_sig = es.read_bytes()
        pq_raw = pq_sk.read_text(encoding="utf-8")
        if pq_raw.lstrip().startswith("{"):
            sk_bytes = base64.b64decode(json.loads(pq_raw)["sk_b64"])
            pq_sig = _mldsa87_py().sign(sk_bytes, msg)
            pq_used = "dilithium-py"
        else:
            r_pq = _ossl(ossl, "pkeyutl", "-sign", "-rawin", "-inkey", str(pq_sk), "-in", str(mp), "-out", str(ps))
            if r_pq.returncode != 0:
                raise RuntimeError(f"ML-DSA-87 sign failed: {r_pq.stderr.decode(errors='replace').strip()}")
            pq_sig = ps.read_bytes()
            pq_used = "openssl"

    ed_pub = ed_pk.read_text(encoding="utf-8")
    pq_pub = pq_pk.read_text(encoding="utf-8")
    sidecar = {
        **meta,
        "detached": True,
        "cnsa_2_0_suite": "ML-DSA-87 (FIPS 204) + Ed25519 (RFC 8032)",
        "mldsa87_backend": pq_used,
        "signatures": {
            "ed25519_b64": base64.b64encode(ed_sig).decode("ascii"),
            "ml_dsa_87_b64": base64.b64encode(pq_sig).decode("ascii"),
        },
        "public_keys": {
            "ed25519_pem": ed_pub,
            "ml_dsa_87": pq_pub,
            "ed25519_pub_sha256": hashlib.sha256(ed_pub.encode("utf-8")).hexdigest(),
            "ml_dsa_87_pub_sha256": hashlib.sha256(pq_pub.encode("utf-8")).hexdigest(),
        },
    }
    out_p = Path(sig_out).expanduser().resolve() if sig_out else Path(f"{art}.axon.sig.json")
    atomic_write_text(out_p, json.dumps(sidecar, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return out_p


def verify_artifact(
    artifact_path: Path | str,
    *,
    sig_path: Path | str | None = None,
    pub_dir: Path | str | None = None,
    name: str = "axon",
) -> dict[str, Any]:
    """Fail-closed verification of detached CNSA 2.0 hybrid sidecar."""
    art = Path(artifact_path).expanduser().resolve()
    sp = Path(sig_path).expanduser().resolve() if sig_path else Path(f"{art}.axon.sig.json")
    if not art.is_file() or not sp.is_file():
        return {
            "verified": False,
            "sha256_ok": False,
            "ed25519_ok": False,
            "ml_dsa_87_ok": False,
            "errors": [f"Missing artifact ({art.is_file()}) or signature ({sp.is_file()})"],
        }

    errors: list[str] = []
    try:
        doc = json.loads(sp.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "verified": False,
            "sha256_ok": False,
            "ed25519_ok": False,
            "ml_dsa_87_ok": False,
            "errors": [f"Invalid signature JSON: {exc}"],
        }

    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_VERSION:
        errors.append(f"Unexpected schema: {doc.get('schema') if isinstance(doc, dict) else type(doc).__name__!r}")

    digest, size_b = sha256_file(art)
    sha_ok = bool(
        isinstance(doc, dict)
        and digest == doc.get("artifact_sha256")
        and size_b == doc.get("artifact_size_bytes")
    )
    if not sha_ok:
        errors.append("Artifact SHA-256 or byte size mismatch")

    ed_ok = False
    pq_ok = False
    try:
        meta = {
            k: doc.get(k)
            for k in ("schema", "artifact_name", "artifact_sha256", "artifact_size_bytes", "utc_timestamp")
        }
        msg = _msg_bytes(meta)
        ossl, _ = resolve_crypto_backend()
        pks = doc.get("public_keys") or {}
        sigs = doc.get("signatures") or {}

        if pub_dir is not None:
            pd = Path(pub_dir).expanduser().resolve()
            ed_pub = (pd / f"{name}.ed25519.pub").read_text(encoding="utf-8")
            pq_pub = (pd / f"{name}.mldsa87.pub").read_text(encoding="utf-8")
        else:
            ed_pub = str(pks.get("ed25519_pem", ""))
            pq_pub = str(pks.get("ml_dsa_87", ""))

        ed_sig = base64.b64decode(str(sigs.get("ed25519_b64", "")), validate=True)
        pq_sig = base64.b64decode(str(sigs.get("ml_dsa_87_b64", "")), validate=True)

        with tempfile.TemporaryDirectory(prefix="axon_verify_") as td:
            mp = Path(td) / "m.bin"
            epk = Path(td) / "e.pub"
            esg = Path(td) / "e.sig"
            ppk = Path(td) / "p.pub"
            psg = Path(td) / "p.sig"
            mp.write_bytes(msg)
            epk.write_text(ed_pub, encoding="utf-8")
            esg.write_bytes(ed_sig)

            ed_ok = (
                _ossl(
                    ossl,
                    "pkeyutl",
                    "-verify",
                    "-rawin",
                    "-pubin",
                    "-inkey",
                    str(epk),
                    "-in",
                    str(mp),
                    "-sigfile",
                    str(esg),
                ).returncode
                == 0
            )
            if not ed_ok:
                errors.append("Ed25519 signature verification failed")

            if pq_pub.lstrip().startswith("{"):
                pk_bytes = base64.b64decode(json.loads(pq_pub)["pk_b64"], validate=True)
                pq_ok = bool(_mldsa87_py().verify(pk_bytes, msg, pq_sig))
            else:
                ppk.write_text(pq_pub, encoding="utf-8")
                psg.write_bytes(pq_sig)
                pq_ok = (
                    _ossl(
                        ossl,
                        "pkeyutl",
                        "-verify",
                        "-rawin",
                        "-pubin",
                        "-inkey",
                        str(ppk),
                        "-in",
                        str(mp),
                        "-sigfile",
                        str(psg),
                    ).returncode
                    == 0
                )
            if not pq_ok:
                errors.append("ML-DSA-87 signature verification failed")
    except Exception as exc:
        errors.append(f"Signature verification error: {exc}")

    return {
        "verified": bool(sha_ok and ed_ok and pq_ok and not errors),
        "sha256_ok": sha_ok,
        "ed25519_ok": ed_ok,
        "ml_dsa_87_ok": pq_ok,
        "artifact_sha256": digest,
        "sig_path": str(sp),
        "errors": errors,
    }
