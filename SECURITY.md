# Security Policy

## Scope

`axon-verify-oss` provides offline cryptographic verification, IEEE-754 floating-point
drift measurement, evaluation transcript auditing, and detached CNSA 2.0 hybrid
attestation (`ML-DSA-87` FIPS 204 + `Ed25519` RFC 8032 + `SHA-256`).

Security properties enforced by design:

- **Fail-closed verification:** `verify_artifact()` and `check-receipt` reject any
  mismatch in SHA-256 digest, byte size, schema version, Ed25519 signature, or
  ML-DSA-87 signature. Both classical and post-quantum signatures must verify.
- **Detached sidecars:** Attestation writes `<artifact>.axon.sig.json` without
  mutating a single byte of the attested receipt, manifest, or evaluation log.
- **Domain separation:** All signatures bind a fixed domain-separation prefix
  (`AXON-CNSA2-HYBRID-V1\n`) over canonicalized JSON metadata (`sort_keys=True`,
  `allow_nan=False`, compact separators).
- **Private key permissions:** Generated private key files are written with `0600`
  permissions; never commit private keys (`.key`, `.pem`) to source control.

## Reporting a Vulnerability

Please report security issues privately to **beltz@quantlabusa.dev** with
`[SECURITY] axon-verify-oss` in the subject line. Include reproduction steps,
affected versions, and expected vs. observed verification behavior. We aim to
acknowledge reports within 48 hours.
