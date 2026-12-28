---
# SPDX-License-Identifier: Apache-2.0
name: xdna2-hardware
description: Compact AMD Ryzen AI 9 HX 370 / XDNA 2 (AIE2P) SRAM, bank, DMA, and vector tiling constraints for pjrt-xdna2-rs.
---

# XDNA 2 (AIE2P / HX 370) Hardware & Tiling Constraints

Distilled rules for `pjrt-xdna2-rs` (`aie.device(npu2)`). Every constraint maps to a fail-closed check in `xdna2-sram-kernel` or `src/xdna2_conformance.rs`. Do not inject vendor manuals.

## 1. Memory Hierarchy & Bank Geometry (`XDNA2_AIE2P_SPEC`)

| Tier (`PJRT_Memory` kind) | Capacity | Banks | Bank Stride | Address-to-Bank Map |
| --- | --- | --- | --- | --- |
| `host_ddr` | Host DRAM | — | Page/BO | XRT `host_only` BO via Shim DMA (`aie.tile(col, 0)`) |
| `xdna2_mem_tile_512k` | `512 KiB` (`524_288 B`) | `16` | `32 KiB` (`32_768 B`) | `(addr / 32_768) % 16` (`aie.tile(col, 1)`) |
| `xdna2_compute_tile_64k` | `64 KiB` (`65_536 B`) | `8` | `8 KiB` (`8_192 B`) | `(addr / 8_192) % 8` (`aie.tile(col, 2..=5)`) |

- **HX 370 (Strix Point) array:** 4 compute rows × 8 columns (32 compute tiles, 8 MemTiles, 8 ShimTiles; XRT partitions 4-col/8-col contexts).
- **Local isolation:** Verified per-tile partitions in `xdna2-sram-kernel` MUST stay strictly within `65_536 B` (`end <= sram_limit`) and pairwise disjoint.

## 2. Mandatory Alignment Matrix (Fail-Closed)

| Operation | Alignment | Constant / Rule |
| --- | --- | --- |
| DMA 32-bit word minimum | `4 B` | `dma_word_align_bytes` |
| AXI-Stream / DMA beat | `16 B` | `dma_stream_align_bytes` (128-bit stream) |
| AIE2P vector load/store (min) | `32 B` | `vector_min_align_bytes` (256-bit) |
| AIE2P wide vector lane (target) | `64 B` | `vector_wide_align_bytes` (512-bit, `alignas(64)`) |
| ComputeTile bank-separated mode | `8 KiB` | `compute_tile_bank_bytes` (`ComputeTilePlacementMode::BankSeparated8KiB`) |
| MemTile bank-separated staging | `32 KiB` | `mem_tile_bank_bytes`; align `mem_in_a`, `mem_in_b`, `mem_out` to `32 KiB` |

## 3. Tiling & SRAM Placement Modes

1. **Vector-multiple inner tiles (`64 B`):** `16×` `f32`/`i32`, `32×` `bf16`/`f16`/`i16`, `64×` `i8`. Avoid scalar tail loops.
2. **ComputeTile 4-slot ping-pong (`<= 64 KiB`):** `in_ping + in_pong + out_ping + out_pong <= 65_536 B` (symmetric cap `<= 16 KiB`/slot):
   - **`SequentialPacked64B` (default / `SIM-MLIR-01`):** Packs slots at `64 B` stride from offset `0` (backward-compatible).
   - **`BankSeparated8KiB` (opt-in via `CompileOptions.compute_tile_placement`):** Enforces `8 KiB` stride across the `8 × 8 KiB` banks (`0, 8192, 16384, 24576` for `<= 8 KiB`; `0, 16384, 32768, 49152` for `8..=16 KiB` exact 64 KiB fill), validated via `validate_partition(..., 8_192, 65_536)`, `validate_vector_access`, and `check_memory_tile_bank_conflicts(BankGeometry::xdna2_compute_tile(), ...)`.
3. **MemTile staging (`<= 512 KiB`):** Align `mem_in_a`, `mem_in_b`, `mem_out` to `32 KiB` and validate via `validate_partition(..., 32_768, 524_288)` + `check_memory_tile_bank_conflicts(BankGeometry::xdna2_mem_tile(), ...)`.
4. **Fusion:** Fuse adjacent same-shape elementwise ops (`add`, `multiply`) to keep intermediates in registers/accumulators; keep `dot_general` and `rms_norm` as dedicated tiled subgraphs (`bf16/f16 -> f32`, `i8/i16 -> i32` widening supported).

## 4. 4D DMA BDs & Lock-Step Invariants

- `dims: [DmaDim; 4]` with `count >= 1`; when `count > 1`, `(stride_elems * elem_bytes) % dma_align == 0` (`stride_elems == 0` legal for broadcast).
- `base + sum((count_d - 1) * stride_d * elem_bytes) + elem_bytes <= region_end` under checked `u64` arithmetic.
- Every DMA access requires `lock_id: Some(id)`. Same-region overlapping epochs allowed ONLY for concurrent reads (never R/W or W/W).

## 5. Pre-Emission Verification Checklist

1. `xdna2_sram_kernel::validate_partition` passes on ComputeTile (`64 B` or `8 KiB`, `65_536 B`) and MemTile (`32 KiB`, `524_288 B`).
2. `validate_vector_access` (`64 B`) and `check_memory_tile_bank_conflicts` pass on active tiers.
3. `validate_dma_bd_bounds` and `validate_buffer_lifetimes` pass on all ping-pong epochs.
4. `python scripts/verify_sram_panic_freedom.py` passes (`0` violations, `.data == 0`, `.bss == 0`).
