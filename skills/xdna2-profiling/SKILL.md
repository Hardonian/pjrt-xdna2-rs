---
# SPDX-License-Identifier: Apache-2.0
name: xdna2-profiling
description: Actionable profiling, roofline triage, and Stage 3 CI measurement discipline for pjrt-xdna2-rs on AMD HX 370 / XDNA 2 NPU.
---

# XDNA 2 (AIE2P / HX 370) Profiling & Triage Playbook

Compact diagnostic workflow for `pjrt-xdna2-rs` without manual bloat or fabricated silicon metrics.

## 1. Epistemic Measurement Tiers (Strict Rule)

Tag every metric with its tier; NEVER present T1/T2 numbers as T3 silicon measurements:

| Tier | Mode | What It Measures | What It Cannot Prove |
| --- | --- | --- | --- |
| **T1: Host Mock** | `cargo test`, `judge_harness.py`, `benchmark_roofline.py` | PJRT C-ABI latency, SRAM/bank/DMA static validity, functional & anti-cheat checks (`silicon_measured: false`) | Silicon cycle counts, DMA backpressure, real NPU TOPS |
| **T2: MLIR-AIE Sim** | `aie-opt`, `aie-translate`, `aiesimulator` | Lowered buffer assignment, lock-step trace, cycle-accurate tile sim | Host `bo.sync` overhead, thermal/driver throttling |
| **T3: Silicon HIL** | HX 370 + `xrt-smi` + `pyxrt` | Live XCLBIN latency, BO sync time, hardware trace stall ratios | — (ground truth for target silicon) |

## 2. Three-Stage Bottleneck Triage Ladder

### Step A — Static & Pre-Silicon Audit (Zero NPU Required)
1. **Panic-freedom gate:** `python scripts/verify_sram_panic_freedom.py` → require `0` violations, `.data == 0`, `.bss == 0`.
2. **SRAM & bank-conflict audit:** Check `compute_tile_total_bytes / 65536` and `mem_tile_total_bytes / 524288`. When concurrent DMA + core stalls appear on small slots (`< 8 KiB`), switch `CompileOptions.compute_tile_placement` from `SequentialPacked64B` to `BankSeparated8KiB`.
3. **Vectorization check (Peano/Chess):** Verify 512-bit lane alignment (`alignas(64)`, `__restrict`), zero scalar fallback tails.

### Step B — Analytical Roofline Triage
Compute `OI_ddr = Total_FLOPs / DDR_Bytes_Moved` and `OI_mem = Tile_FLOPs / MemTile_Bytes_Moved` (analytical bounds via `scripts/benchmark_roofline.py`, `silicon_measured: false`):

| Diagnosis | Primary Symptom | Concrete Fix |
| --- | --- | --- |
| **DMA / Memory-Bound** | High S2MM/MM2S wait, low core active ratio | Fuse elementwise chains; raise MemTile reuse; use `bf16`/`i8`; verify ping-pong `depth = 2`; eliminate `32 KiB` MemTile bank collisions |
| **Bank-Conflict Bound** | Stalls despite high local SRAM hit rate | Opt into `ComputeTilePlacementMode::BankSeparated8KiB` (`8 KiB` stride); keep `32 KiB` MemTile stride and `16 B` DMA beats |
| **Compute-Bound** | High core active %, low IPC | Align to `64 B`; hoist invariants; unroll/software-pipeline inner MAC loop; keep accumulators resident |
| **Host Dispatch Bound** | Small tensors dominated by PJRT / `bo.sync` | Fuse/batch subgraphs; separate `bo.sync` from `run.wait()` |

### Step C — On-Silicon HIL Profiling (When HX 370 + XRT Attached)
1. Verify device & columns: `xrt-smi examine` and `xrt-smi examine -r aie`.
2. Split timing into `t_h2d` (`bo_in.sync(TO_DEVICE)`), `t_exec` (`run.wait()`), and `t_d2h` (`bo_out.sync(FROM_DEVICE)`).
3. Discard warmups; report median + p95 across >= 20 runs with perturbed non-zero PRNG inputs and scaled shapes (`N` vs `4N`).

## 3. Isolated 5-Stage Judge & Stage 3 CI Contract

- Workflow `.github/workflows/judge-harness.yml` runs Stages 0, 1, 2, 4 unconditionally (`host_mock_cdylib`, `silicon_measured: false`).
- When secret `XDNA2_PRIVATE_HOLDOUT_B64` is configured, CI decodes to `$RUNNER_TEMP` (`umask 077`), validates via `scripts/holdout_tools.py validate`, runs `scripts/judge_harness.py --require-private-holdout` (fail-closed, opaque Stage 3 `PASS`/`FAIL` only, zero leakage), and shreds the temp file in `if: always()`.
- Real private holdouts stay strictly outside git (`private_holdouts/`, `*.sealed-holdout.json` gitignored).
