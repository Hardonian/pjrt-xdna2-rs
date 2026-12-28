---
name: xdna2-hardware
description: Compact AMD Ryzen AI 9 HX 370 / XDNA 2 (AIE2P) SRAM, bank, DMA, and vector tiling constraints for pjrt-xdna2-rs.
---

# XDNA 2 (AIE2P / HX 370) Hardware & Tiling Constraints

Distilled execution rules for `pjrt-xdna2-rs` (`aie.device(npu2)`). Every rule below maps directly to a fail-closed check in `xdna2-sram-kernel` or `src/xdna2_conformance.rs`. Do not inject full vendor manuals into context.

## 1. Memory Hierarchy & Bank Geometry (`XDNA2_AIE2P_SPEC`)

| Tier (`PJRT_Memory` kind) | Capacity | Banks | Bank Stride | Address-to-Bank Map |
| --- | --- | --- | --- | --- |
| `host_ddr` | Host DRAM | — | Page/BO | XRT `host_only` BO via Shim DMA (`aie.tile(col, 0)`) |
| `xdna2_mem_tile_512k` | `512 KiB` (`524_288 B`) | `16` | `32 KiB` (`32_768 B`) | `(addr / 32_768) % 16` (`aie.tile(col, 1)`) |
| `xdna2_compute_tile_64k` | `64 KiB` (`65_536 B`) | `8` | `8 KiB` (`8_192 B`) | `(addr / 8_192) % 8` (`aie.tile(col, 2..=5)`) |

- **HX 370 (Strix Point) array:** 4 compute rows × 8 columns (32 AIE2P compute tiles, 8 MemTiles, 8 ShimTiles); XRT partitions columns (4-col / 8-col contexts).
- **Local isolation rule:** Although AIE2P compute tiles physically see N/S/W/E neighbor local memory, formally verified per-tile partitions in `xdna2-sram-kernel` MUST stay strictly within `65_536 B` (`end <= sram_limit`) and pairwise disjoint.

## 2. Mandatory Alignment Matrix (Fail-Closed)

| Operation | Alignment | Constant / Rule |
| --- | --- | --- |
| DMA 32-bit word minimum | `4 B` | `dma_word_align_bytes` |
| AXI-Stream / DMA beat | `16 B` | `dma_stream_align_bytes` (128-bit stream) |
| AIE2P vector load/store (min) | `32 B` | `vector_min_align_bytes` (256-bit) |
| AIE2P wide vector lane (target) | `64 B` | `vector_wide_align_bytes` (512-bit, `alignas(64)`) |
| ComputeTile bank-free separation | `8 KiB` | Separate concurrent core/DMA buffers into distinct banks |
| MemTile bank-free separation | `32 KiB` | `mem_tile_bank_bytes`; align `mem_in_a`, `mem_in_b`, `mem_out` to `32 KiB` |

## 3. Tiling & SRAM Partitioning Rules

1. **Vector-multiple inner tiles:** Size inner compute-tile buffers as multiples of `64 B`:
   - `f32` / `i32` (4 B): multiples of `16` elements
   - `bf16` / `f16` / `i16` (2 B): multiples of `32` elements
   - `i8` (1 B): multiples of `64` elements
   Avoid scalar tail loops; pad or tile so `length_bytes % 64 == 0`.
2. **Ping-pong 4-slot ceiling (`64 KiB`):**
   - `in_ping + in_pong + out_ping + out_pong <= 65_536 B`.
   - Symmetric ping-pong cap: `<= 16 KiB` per slot (asymmetric budgets permitted iff verified by `xdna2_sram_kernel::validate_partition`).
   - **Bank-conflict trade-off:** Sequential 64 B-aligned small slots (`< 8 KiB`) pack into ComputeTile bank 0 and can serialize concurrent DMA + core accesses; when throughput-critical and `slot_size <= 8 KiB`, place `in_ping`/`in_pong`/`out_ping`/`out_pong` on distinct `8 KiB` banks (`0`, `8192`, `16384`, `24576`) and verify with `check_memory_tile_bank_conflicts(BankGeometry::xdna2_compute_tile(), ...)`.
3. **MemTile staging (`512 KiB`):**
   - Align every concurrently active S2MM/MM2S buffer (`mem_in_a`, `mem_in_b`, `mem_out`) to `32 KiB` (`mem_tile_bank_bytes`) and cap per-buffer staging so total `<= 512 KiB` and no two active ports share a bank index `mod 16`.
   - Always call `validate_partition(mem_regions, 32_768, 524_288)` (not `64 B`) plus `check_memory_tile_bank_conflicts(BankGeometry::xdna2_mem_tile(), ...)`.
4. **Operator fusion:**
   - Fuse adjacent same-shape elementwise ops (`stablehlo.add`, `stablehlo.multiply`) into one compute-tile kernel to keep intermediates in AIE2P vector registers/accumulators instead of spilling to 64 KiB SRAM.
   - Keep `dot_general` (rank-2 GEMM) and `rms_norm` as dedicated tiled subgraphs; prefer `bf16`/`i8` inputs with widening accumulation (`f32`/`i32`) where numerically permitted.

## 4. 4D DMA Buffer Descriptors & Lock-Step Invariants

- Every DMA BD specifies `dims: [DmaDim; 4]` with `count >= 1`.
- When `count > 1`, `stride_elems * elem_bytes` MUST be a multiple of `dma_align_bytes` (`stride_elems == 0` is valid for broadcast/repeat reads).
- Maximum touched exclusive byte address `base + sum((count_d - 1) * stride_d * elem_bytes) + elem_bytes` MUST satisfy `<= region.offset + region.size` under checked `u64` arithmetic.
- Every DMA lifetime access (`HostDmaWrite`, `TileDmaRead`, `TileDmaWrite`) MUST carry an explicit hardware `lock_id: Some(id)`.
- Same-region epochs `[start, end)` may overlap ONLY for concurrent reads; any overlapping R/W or W/W is a hard failure (`LifetimeDataRace`).

## 5. Pre-Emission Verification Checklist

Before emitting MLIR-AIE (`aie.device(npu2)`) or signing a receipt:
1. `xdna2_sram_kernel::validate_partition` passes on both ComputeTile (`64 B` or `8 KiB`, `65_536 B`) and MemTile (`32 KiB`, `524_288 B`).
2. `validate_vector_access` passes at `64 B` for every compute-tile slot.
3. `check_memory_tile_bank_conflicts` passes for concurrent MemTile ports (and ComputeTile ports when bank-separated).
4. `validate_dma_bd_bounds` and `validate_buffer_lifetimes` pass for all BDs and ping-pong epochs.
5. `python scripts/verify_sram_panic_freedom.py` passes (`0` calls/panics/unwinds, `.data == 0`, `.bss == 0`).
