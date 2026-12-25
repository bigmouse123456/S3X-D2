# Final Four Supplement Audit (`final_four_supplement_audit_v3/`)

Versioned clean run (v3; v1/v2 untouched to preserve non-overwrite lock discipline) completing all four pre-paper supplement audits for the frozen main candidate **`OrigM1 + SharedRaw B10 M2 + scalar w0 + C4_srr15 M3`** (with `N2`, `P0+D2`, and `C0` retained as controls).

- **Nature**: Retrospective exploratory verification on previously used benchmarks (ZERO retraining, ZERO test-set tuning, ZERO modification of historical files).
- **Lock Verification**: `LOCK.json` hashed 108 static files in Stage A (strict zero test reads) and passed 108/108 SHA256 checks in Stage B.
- **Quality Check**: `statistical_quality_check.json` passed 6/6 independent pure-NumPy cross-checks (`max_numpy_err = 0.00e+00`, 0 degenerate non-zero CIs, 0 zero p-values, strict `bool(sd['sig'])`).

See [REPORT.md](file:///home/lyz/CARAT_research_20261213/final_four_supplement_audit_v3/REPORT.md) for the complete Chinese audit report answering all 10 research questions.
