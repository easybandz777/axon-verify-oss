# axon-verify-oss Verification Report

- **Badge:** `DRIFT DETECTED / NON-DETERMINISTIC`
- **Schema:** `axon.verify_oss_receipt/1`
- **Audit Type:** `multigpu_determinism_sweep`
- **UTC Timestamp:** `2026-12-30T10:30:53.413528+00:00`

## Summary

```json
{
  "canonical_reference_zero_ulp": true,
  "cuda_available": true,
  "elapsed_seconds": 8.53,
  "gpu_count": 4,
  "gpu_models": [
    "NVIDIA L4",
    "NVIDIA L4",
    "NVIDIA L4",
    "NVIDIA L4"
  ],
  "pytorch_deterministic_drift_detected": true,
  "pytorch_deterministic_max_ulp": 65536
}
```
