<!-- SPDX-License-Identifier: Apache-2.0 -->
# XDNA 2 / AIE2P Hardware-Side Conformance Layer

This document defines the explicit assurance boundary between **host-verified SRAM partitioning invariants** and **on-device AMD XDNA 2 (AIE2P) execution**, plus the concrete MLIR-AIE simulator and XRT Hardware-in-the-Loop (HIL) conformance test matrix.

> **Honest Status Notice:** As of 2026-12-24 on the local development host, `xrt-smi`, `xbutil`, `aie-opt`, `aie-translate`, `mlir_aie`, `pyxrt`, `peano`, `chess`, and an attached XDNA 2 NPU device are **not available**. All simulator and HIL conformance tests are scaffolded as explicitly **SKIPPED** until MLIR-AIE/XRT or NPU hardware is attached. **No on-device or simulator hardware run is claimed to have passed.**

---

## 1. Host-Verified vs. On-Device Assurance Boundary

| Layer | Verified Component | What Is Proved / Checked | What Remains Unproved Until Simulator / HIL |
|---|---|---|---|
| **1. MIR Formal Spec (Aeneas)** | `crates/xdna2-sram-kernel` | Alignment, checked `u64` endpoint, capacity `<= sram_limit`, pairwise disjointness of 1D `[offset, offset + size)` regions | Compiler/LLVM lowering, C-ABI marshalling, NPU DMA/routing |
| **2. Host Machine Code (Kraken)** | `crates/xdna2-sram-kernel` (x86-64 / AArch64) | Emitted host object code matches Aeneas theorems with zero panic/unwind branches | AIE2P VLIW vector codegen (Peano/Chess), XCLBIN binary |
| **3. Host C-ABI Boundary (Miri/Kani)** | `src/c_abi.rs`, `src/abi_guard.rs` | Null, alignment, aliasing, `struct_size` prefix reads, `isize::MAX` slice bounds, buffer handle double-release freedom | Host PCIe/IOMMU DMA BO pinning, XRT driver ioctls |
| **4. Host Static Conformance (`src/xdna2_conformance.rs`)** | `validate_dma_bd_bounds`, `validate_buffer_lifetimes`, `check_memory_tile_bank_conflicts`, `validate_vector_access` | 4D DMA BD extent containment, epoch-level lifetime race & lock-ID checks, same-cycle MemTile/ComputeTile bank conflicts, 256b/512b vector alignment | Actual cycle-accurate switchbox routing, DMA FIFO backpressure, real lock deadlock, AIE2P silicon hazards |
| **5. On-Device Execution (GAP)** | MLIR-AIE + Peano/Chess + XRT + XDNA 2 Silicon | **Not yet executed locally** — must be discharged by Simulator & HIL suites below | End-to-end numerical fidelity, stall/throughput budgets, thermal/reset recovery |

---

## 2. AMD XDNA 2 (AIE2P) Reference Geometry

Modeled in `src/xdna2_conformance.rs::XDNA2_AIE2P_SPEC`:

- **Compute Tile Local SRAM:** `64 KiB` (`65_536 B`), `8` banks × `8 KiB`
- **Memory Tile (MemTile) SRAM:** `512 KiB` (`524_288 B`), `16` banks × `32 KiB`, 4D DMA Buffer Descriptors
- **DMA Alignment:** `4 B` (32-bit word minimum) / `16 B` (128-bit AXI-Stream width)
- **AIE2P Vector Alignment:** `32 B` (256-bit single vector load/store) / `64 B` (512-bit wide vector lanes)

---

## 3. Concrete Simulator & HIL Conformance Test Matrix

All tests are registered in [`tests/test_xdna2_conformance.py`](../../tests/test_xdna2_conformance.py) and gated on actual runtime discovery of MLIR-AIE / XRT / XDNA 2 hardware:

| Test ID | Target Tier | Invariant Under Test | Concrete Pass Criterion | Current Status |
|---|---|---|---|---|
| `HOST-DMA-01` | Host Static (`cargo test` / `pytest`) | 4D DMA BD stride/count extent stays within Aeneas-verified `SramRegion` | Rejects OOB/overflow/misaligned strides fail-closed | **PASS (Host Only)** |
| `HOST-LIFE-02` | Host Static | Ping-pong double buffering epochs & mandatory DMA lock IDs | Rejects concurrent R/W or W/W and lockless DMA | **PASS (Host Only)** |
| `HOST-BANK-03` | Host Static | 16×32 KiB MemTile & 8×8 KiB ComputeTile bank-conflict freedom | Detects same-bank & cross-bank collisions | **PASS (Host Only)** |
| `HOST-VEC-04` | Host Static | 256-bit (32 B) & 512-bit (64 B) AIE2P vector load/store alignment | Rejects misaligned addresses, odd lengths, OOB | **PASS (Host Only)** |
| `SIM-MLIR-01` | MLIR-AIE Simulator (`aie-opt` + `aie-translate`) | Lowered `aie.objectfifo` / `aie.dma_bd` matches `validate_dma_bd_bounds` | `aie-opt --aie-assign-buffer-addresses` succeeds with 0 overlap & matches SRAM receipt | **SKIPPED (`aie-opt` missing)** |
| `SIM-MLIR-02` | MLIR-AIE / `aiesimulator` | Ping-pong lock-step trace has zero lock deadlock and zero out-of-bounds BD wrap | Cycle trace completes within timeout; output tensor bit-exact vs NumPy reference | **SKIPPED (`mlir_aie` missing)** |
| `HIL-XRT-01` | XDNA 2 NPU (`pyxrt` / `xrt-smi`) | End-to-end XCLBIN load + BO sync + kernel launch via XRT | `ert_cmd_state.ERT_CMD_STATE_COMPLETED`, bit-exact output vs CPU baseline | **SKIPPED (`pyxrt`/NPU missing)** |
| `HIL-XRT-02` | XDNA 2 NPU (`pyxrt` / `xrt-smi`) | MemTile conflict-free vs bank-conflicting layout throughput delta | Conflict-free partition achieves lower cycle count than intentional conflict control | **SKIPPED (`pyxrt`/NPU missing)** |
| `HIL-XRT-03` | XDNA 2 NPU (`pyxrt` / `xrt-smi`) | 512-bit vector kernel alignment conformance on AIE2P core | Aligned BF16/INT8 GEMM tile passes without fault; unaligned rejected by host gate before XCLBIN build | **SKIPPED (`pyxrt`/NPU missing)** |

---

## 4. How to Run Once Tools / Hardware Are Attached

```sh
# 1. Host conformance (Rust + Miri)
cargo test --workspace
cargo +nightly miri test --workspace

# 2. Python host + simulator + HIL conformance scaffold
#    Simulator & HIL tests auto-skip unless MLIR-AIE / XRT / NPU are detected.
python -m pytest -v -rs tests/test_xdna2_conformance.py

# 3. Once MLIR-AIE & XRT are installed on a Linux/Windows XDNA 2 host:
#    Ensure `aie-opt`, `aie-translate`, `xrt-smi`, `mlir_aie`, and `pyxrt` are on PATH/PYTHONPATH,
#    then re-run pytest with -rs to verify SIM-* and HIL-* tests transition from SKIPPED -> PASSED.
```
