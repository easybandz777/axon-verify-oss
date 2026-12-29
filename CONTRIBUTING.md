# Contributing to axon-verify-oss

We welcome bug reports, new evaluation harness adapters (Inspect AI, `lm-eval-harness`,
HELM), IEEE-754 corner-case tests, and cryptographic verification improvements.

## Guidelines

1. **License:** All contributions are licensed under the **Apache License 2.0** (`LICENSE`).
2. **Fail-Closed Verification:** Any verifier change must preserve strict fail-closed
   behavior (no silent fallback to single-signature verification or unverified hashes).
3. **Tests Required:** Run `pytest -v` and `axon-verify self-test` before opening a PR.
4. **Reproducibility:** Avoid non-deterministic test fixtures; seed PRNGs explicitly
   and verify bit-exact SHA-256 digests where applicable.

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
axon-verify self-test
```
