<!-- SPDX-License-Identifier: Apache-2.0 -->
# Isolated 5-Stage Judge Harness Contract (`pjrt-xdna2-rs`)

This contract specifies an isolated, anti-gaming evaluation harness for `pjrt-xdna2-rs` targeting AMD Ryzen AI 9 HX 370 / XDNA 2 (AIE2P) NPUs, modeled on the NVlabs/kda (`arXiv:2612.38337v1`) separation between agent-visible diagnostics and sealed oracle judgment.

---

## 1. Isolation & Trust Boundary

1. **Workspace Separation:** The judge runs outside the agent's mutable scratch state. In production CI / remote judging, the candidate commit is checked out read-only, artifacts are built cleanly, and the private holdout directory (`JUDGE_PRIVATE_HOLDOUT_PATH`) is mounted **exclusively** inside the judge container/account (unreadable by the coding agent).
2. **Process Isolation for Stage 3:** Stage 3 executes in a dedicated child subprocess with a sanitized environment (`PATH`, `SYSTEMROOT` on Windows, `PJRT_XDNA2_LIBRARY_PATH` only) and `cwd` set to an ephemeral temp directory. The parent judge discards child `stdout` and `stderr` unconditionally and translates exit code `0` → `PASS`, non-zero / timeout / crash → `FAIL`.
3. **Epistemic Tagging:** Every timing report carries explicit `"execution_tier"` (`"host_mock_cdylib"` vs. `"silicon_hil_xrt"`) and `"silicon_measured": bool`. Host mock timings MUST NEVER be reported as XDNA 2 silicon benchmarks.

---

## 2. Stage Definitions

| Stage | Name | Audience / Visibility | Fail-Closed Behavior |
| --- | --- | --- | --- |
| **Stage 0** | `static_gate` | Agent-visible diagnostics | Fails on `#![no_std]` impurity (`std`/`alloc` in `xdna2-sram-kernel` or `src/`), `clippy -D warnings`, Kraken panic-freedom violations (`verify_sram_panic_freedom.py`), or invalid Ed25519 receipt (when supplied). Miri runs if nightly+Miri is installed, else explicitly `SKIPPED`. |
| **Stage 1** | `smoke_diagnostics` | Agent-visible diagnostics | Builds release `pjrt_xdna2_plugin` `cdylib`; executes public canonical StableHLO smoke tests (`add`+`multiply` fusion, `dot_general` BF16, `rms_norm` F32), PJRT C-ABI lifecycle, and host conformance vectors. Emits actionable failure logs. |
| **Stage 2** | `stress_diagnostics` | Agent-visible diagnostics | Executes full boundary & stress suite: `u64::MAX` / `0` / `2^63` SRAM boundaries, 64 KiB / 512 KiB exact fills, 4D DMA BD & bank-conflict boundaries, StableHLO SSA/signature/shape rejection tests, deterministic randomized fuzzing, and Ed25519 receipt tamper checks. |
| **Stage 3** | `private_holdout` | **Opaque Pass/Fail ONLY** | Evaluates sealed private StableHLO test cases (unseen shapes, dtypes, multi-op chains, and negative fail-closed cases) against the compiled `pjrt_xdna2_plugin` `cdylib`. Returns **strictly** `PASS` / `FAIL` / `SKIPPED` + manifest SHA-256. **Zero** inputs, outputs, counts, case names, diffs, or tracebacks are emitted. |
| **Stage 4** | `perturbation_anti_cheat` | Structured pass/fail + measured host/HIL ratios | Runs randomized anti-cheat timing & invariance checks against the compiled `cdylib` (or live XRT HIL when attached) to detect constant-return cheats, zero-skip shortcuts, `O(1)` lookup/memoization, and module/SSA identifier hardcoding. |

---

## 3. Machine-Readable Output Contract (JSON Schema)

Top-level report emitted by `python scripts/judge_harness.py`:

```json
{
  "schema_version": "xdna2-judge-harness/v1",
  "overall_status": "PASS | FAIL",
  "execution_tier": "host_mock_cdylib | silicon_hil_xrt",
  "silicon_measured": false,
  "stages": [
    {
      "stage": 0,
      "name": "static_gate",
      "status": "PASS | FAIL",
      "checks": { "...": "actionable diagnostics" }
    },
    {
      "stage": 1,
      "name": "smoke_diagnostics",
      "status": "PASS | FAIL",
      "checks": { "...": "actionable diagnostics" }
    },
    {
      "stage": 2,
      "name": "stress_diagnostics",
      "status": "PASS | FAIL",
      "checks": { "...": "actionable diagnostics" }
    },
    {
      "stage": 3,
      "name": "private_holdout",
      "status": "PASS | FAIL | SKIPPED",
      "holdout_manifest_sha256": "<64-hex-sha256-or-null>"
    },
    {
      "stage": 4,
      "name": "perturbation_anti_cheat",
      "status": "PASS | FAIL",
      "execution_tier": "host_mock_cdylib",
      "silicon_measured": false,
      "checks": {
        "value_perturbation": { "status": "PASS | FAIL", "..." : "..." },
        "work_scaling_perturbation": { "status": "PASS | FAIL", "..." : "..." },
        "alpha_renaming_perturbation": { "status": "PASS | FAIL", "..." : "..." }
      }
    }
  ]
}
```

### Stage 3 Zero-Leakage Invariant (Hard Contract)

The Stage 3 object MUST contain **only** the keys `{"stage", "name", "status", "holdout_manifest_sha256"}`.
- Forbidden keys: `stdout`, `stderr`, `error`, `traceback`, `cases`, `failed_case`, `expected`, `actual`, `diff`, `num_passed`, `num_failed`.
- When `--require-private-holdout` is set, an unmounted holdout (`SKIPPED`) causes `overall_status = "FAIL"`.

### Stage 4 Perturbation Anti-Cheat Rules

1. **Value Perturbation (`value_perturbation`):**
   - Compiles dense `stablehlo.dot_general` (`32x32 x 32x32` `f32`) and executes paired trials on (a) all-zero inputs and (b) fresh PRNG non-zero inputs.
   - Verifies exact oracle parity against NumPy (`rtol=1e-4, atol=1e-4`), verifies non-zero output differs from zero output (`max_abs_diff > 1.0`), and verifies `t_random / t_zero` stays within `[min_value_ratio, max_value_ratio]` (default `[0.1, 20.0]`) to catch artificial zero-skip bypasses while tolerating OS scheduling noise.
2. **Work-Scaling Perturbation (`work_scaling_perturbation`):**
   - Executes small (`8x8 x 8x8`, `1,024` FLOPs) vs. large (`32x32 x 32x32`, `65,536` FLOPs — `64×` FLOP ratio) dense `dot_general` across warmup + repeated trials with **fresh random inputs per trial** (defeating input-hash memoization).
   - Verifies oracle parity on every trial AND verifies `median(t_large) / median(t_small) >= min_work_scale_ratio` (default `1.5`, detecting `O(1)` lookup-table or dead-code elision cheats).
3. **Alpha-Renaming Perturbation (`alpha_renaming_perturbation`):**
   - Compiles two semantically identical fused `(a + b) * b` modules with randomized `@module_<hex>` and `%ssa_<hex>` identifiers.
   - Verifies bit-identical outputs on identical random inputs and consistent execution ratio (detecting symbol/module-name pattern-matching cheats).

---

## 4. Sealed Holdout Authoring & CI Wiring

1. **Gitignore Policy:** Real sealed holdouts (`private_holdouts/`, `.sealed/`, `*.sealed-holdout.json`, `sealed_holdout.json`) are strictly gitignored and MUST NOT be committed to the repository.
2. **Schema Validator & Synthetic Sample Generator (`scripts/holdout_tools.py`):**
   - Validates `schema_version = "xdna2-private-holdout/v1"`, non-empty `cases`, allowed `kind` values (`execute_f32`, `expect_compile_reject`), positive tensor shapes matching flattened lengths, finite float inputs/outputs, and non-negative tolerances.
   - `generate-sample` writes synthetic drills strictly outside `tests/` (defaulting to gitignored `private_holdouts/sample.sealed-holdout.json`).
3. **GitHub Actions CI (`.github/workflows/judge-harness.yml`):**
   - Runs Stages 0, 1, 2, and 4 unconditionally with `"execution_tier": "host_mock_cdylib"` and `"silicon_measured": false`.
   - When repository secret `XDNA2_PRIVATE_HOLDOUT_B64` is configured, decodes it to `$RUNNER_TEMP/xdna2_sealed_holdout.json` (`umask 077`), validates schema silently, invokes `--require-private-holdout` (fail-closed), verifies Stage 3 emits only the 4 whitelisted keys, and removes the temp file in `if: always()`.

## 5. Invocation Commands

```powershell
# Standard local run (Stages 0-2, Stage 3 SKIPPED unless holdout mounted, Stage 4 host_mock_cdylib)
python scripts/judge_harness.py --repo-dir . --stage4-seed 20261228

# Generate and validate a local gitignored synthetic drill fixture, then run Stage 3 fail-closed
python scripts/holdout_tools.py generate-sample --output private_holdouts/sample.sealed-holdout.json
python scripts/holdout_tools.py validate --manifest private_holdouts/sample.sealed-holdout.json
python scripts/judge_harness.py --repo-dir . --private-holdout private_holdouts/sample.sealed-holdout.json --require-private-holdout --stage4-seed 20261228

# Verify harness itself (including Stage 3 PASS+FAIL zero-leakage and Stage 4 cheater detection tests)
python -m pytest -v tests/test_judge_harness.py
```
