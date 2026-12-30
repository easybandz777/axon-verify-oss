# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_sweep_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "multigpu_determinism_sweep.py"
    spec = importlib.util.spec_from_file_location("multigpu_determinism_sweep", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_multigpu_sweep_cpu_smoke_and_cnsa_signing(tmp_path: Path) -> None:
    mod = _load_sweep_module()
    out_dir = tmp_path / "receipt"
    rc = mod.main(["--out-dir", str(out_dir), "--batch-sizes", "1,4,8", "--cpu-smoke", "--sign"])
    assert rc == 0
    assert (out_dir / "verification_receipt.json").is_file()
    assert (out_dir / "VERIFICATION_REPORT.md").is_file()
    assert (out_dir / "SHA256SUMS").is_file()
    assert (out_dir / "verification_receipt.json.axon.sig.json").is_file()


def test_committed_aws_4x_l4_signed_receipt_verifies_offline() -> None:
    from axon_verify.receipt import check_receipt_dir

    bundle = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "aws_multigpu_20261230"
        / "g6_12xlarge_4x_l4"
    )
    res = check_receipt_dir(
        bundle,
        pub_dir=bundle / "keys",
        key_name="axon_multigpu",
        require_signature=True,
    )
    assert res["verified"] is True
    assert res["signature_verification"]["ml_dsa_87_ok"] is True
    assert res["signature_verification"]["ed25519_ok"] is True
    assert res["signature_verification"]["sha256_ok"] is True
