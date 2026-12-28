// SPDX-License-Identifier: Apache-2.0
//! StableHLO -> AMD XDNA 2 (AIE2P) compiler passes and pure-Rust receipt cryptography.
//!
//! Pipeline stages:
//! 1. `stablehlo`: Parse & validate StableHLO IR (fail-closed on unsupported ops/dtypes/shapes)
//! 2. `partition`: Graph partitioning & elementwise/GEMM/RMSNorm fusion
//! 3. `tiling`: DDR -> 512 KiB MemTile -> 64 KiB Compute Tile vector-aligned tiling
//! 4. `sram_alloc`: Verified SRAM allocation via `xdna2-sram-kernel` + bank-conflict check
//! 5. `dma_schedule`: 4D DMA BD & ping-pong lock-step schedule validated via `xdna2_conformance`
//! 6. `mlir_aie`: Deterministic MLIR-AIE (`aie.device(npu2)`) & AIE2P C++ kernel emission
//! 7. `crypto`: Pure-Rust RFC 6234 SHA-256, SHA-512, and RFC 8032 Ed25519 receipt verification

pub mod crypto;
pub mod dma_schedule;
pub mod mlir_aie;
pub mod partition;
pub mod pipeline;
pub mod sram_alloc;
pub mod stablehlo;
pub mod tiling;

pub use pipeline::{compile_stablehlo_to_xdna2, CompileError, CompileOptions, CompiledXdna2Artifact};
pub use sram_alloc::ComputeTilePlacementMode;
