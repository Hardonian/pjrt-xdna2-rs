---
name: xdna2-profiling
description: Actionable profiling, roofline triage, and epistemic measurement discipline for pjrt-xdna2-rs on AMD HX 370 / XDNA 2 NPU.
---

# XDNA 2 (AIE2P / HX 370) Profiling & Triage Playbook

Compact diagnostic workflow for optimizing `pjrt-xdna2-rs` kernels without manual bloat or fabricated metrics.

## 1. Epistemic Measurement Boundaries (Strict Rule)

Always tag every metric with its exact execution tier — NEVER present Tier 1/2 numbers as silicon measurements:

| Tier | Mode | What It Measures | What It Cannot Prove |
| --- | --- | --- | --- |
| **T1: Host Static / Mock** | `cargo test`, `scripts/benchmark_roofline.py`, `mock-npu` | PJRT C-ABI dispatch latency, SRAM/bank/DMA static validity, functional parity | Silicon cycle counts, DMA backpressure, real NPU TOPS |
| **T2: MLIR-AIE Sim** | `aie-opt`, `aie-translate`, `aiesimulator` | Lowered buffer assignment, lock-step trace, cycle-accurate tile simulation | PCIe/host `bo.sync` overhead, thermal/driver throttling |
| **T3: Silicon HIL** | HX 370 + `xrt-smi` + `pyxrt` | End-to-end XCLBIN latency, BO sync time, hardware trace stall ratios | — (ground truth for target silicon) |

## 2. Three-Stage Bottleneck Triage Ladder

Run in order; stop and fix the earliest failing or bottlenecked tier before optimizing lower tiers.

### Step A — Static & Pre-Silicon Audit (Zero NPU Required)
1. **Panic-freedom & zero-state check (host `#![no_std]` kernel):**
   ```powershell
   python scripts/verify_sram_panic_freedom.py
   ```
   Require `panic_unwind_call_violations == 0`, `.data == 0`, `.bss == 0`.
2. **SRAM utilization & bank-conflict check:**
   - Inspect `compute_tile_total_bytes / 65536` and `mem_tile_total_bytes / 524288`.
   - Flag ComputeTile slots packed into the same `8 KiB` bank when DMA + core access them concurrently; verify MemTile ports occupy disjoint `32 KiB` banks.
3. **AIE2P C++ kernel vectorization check (when Peano/Chess available):**
   - Confirm inner loops vectorize to 512-bit lanes (`alignas(64)`, `__restrict`, no scalar fallback, no division/sqrt inside inner reduction loop except final `rms_norm` reciprocal-sqrt).

### Step B — Analytical Roofline Triage
Compute operational intensity at both memory boundaries before editing tile sizes:
- `OI_ddr = Total_FLOPs / DDR_Bytes_Moved`
- `OI_mem = Tile_FLOPs / MemTile_Bytes_Moved`
- Compare against analytical ridge point (`scripts/benchmark_roofline.py` reports analytical bounds only — `silicon_measured: false`).

| Diagnosis | Primary Symptom | Concrete Fix |
| --- | --- | --- |
| **DMA / Memory-Bound** (`OI < ridge`) | High S2MM/MM2S wait or low core active ratio | Fuse elementwise chains; increase MemTile tile reuse; switch `f32` → `bf16`/`i8`; verify ping-pong `depth = 2` overlap; eliminate `32 KiB` MemTile bank collisions |
| **Bank-Conflict Bound** | Stalls despite high MemTile hit rate | Stride concurrent buffers by `32 KiB` (MemTile) or `8 KiB` (ComputeTile); align DMA strides to `16 B` beats |
| **Compute / Pipeline Bound** (`OI >= ridge`) | Core active near 100%, low IPC | Ensure `64 B` vector alignment; hoist loop invariants; unroll/software-pipeline inner MAC loop; keep accumulators resident |
| **Host Dispatch Bound** | Small tensors dominated by PJRT / `bo.sync` | Batch or fuse subgraphs; measure `bo.sync` separately from kernel `run.wait()` |

### Step C — On-Silicon HIL Profiling (When HX 370 + XRT Attached)
1. **Verify device & column topology:**
   ```powershell
   xrt-smi examine
   xrt-smi examine -r aie
   ```
2. **Split timing into three distinct buckets** (never lump into one opaque number):
   - `t_h2d`: `bo_in.sync(XCL_BO_SYNC_BO_TO_DEVICE)`
   - `t_exec`: `kernel(...).wait(timeout_ms)`
   - `t_d2h`: `bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE)`
3. **Statistical rigor & anti-gaming protocol:**
   - Discard warmup runs; report median + p95 across >= 20 steady-state runs.
   - Re-run with fresh non-zero PRNG inputs and scaled shapes (`N` vs `4N`) to verify real work scaling (matches Stage 4 of `scripts/judge_harness.py`).
   - Capture AIE trace events (`xrt.ini` / MLIR-AIE `--trace-size`) to classify lock-acquire stalls vs. DMA FIFO backpressure vs. core execution cycles.

## 3. Anti-Bloat & Anti-Cheat Guardrails

- Keep this skill and `xdna2-hardware` concise; do not paste raw TRMs, ISA tables, or full MLIR dumps into prompts.
- Never claim speedups from `mock-npu` host runs or analytical roofline formulas as XDNA 2 silicon performance.
- Never benchmark solely on zero-filled tensors or a single hardcoded shape.
