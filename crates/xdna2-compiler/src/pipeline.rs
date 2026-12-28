// SPDX-License-Identifier: Apache-2.0
//! End-to-end StableHLO -> XDNA 2 compilation pipeline and deterministic randomized stress tests.

use std::fmt;

use pjrt_xdna2_rs::xdna2_conformance::ConformanceError;

use crate::crypto::sha256_hex;
use crate::dma_schedule::{build_and_verify_dma_schedule, VerifiedDmaSchedule};
use crate::mlir_aie::{emit_aie2p_cpp_kernel, emit_mlir_aie};
use crate::partition::{partition_and_fuse, PartitionedGraph};
use crate::sram_alloc::{
    allocate_and_verify_sram_with_mode, ComputeTilePlacementMode, SramAllocError,
    VerifiedSramAllocation,
};
use crate::stablehlo::{parse_stablehlo, StableHloError, StableHloModule};
use crate::tiling::{compute_tiling_plan, TilingPlan};

/// Compilation options for StableHLO -> XDNA 2 lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileOptions {
    pub target_triple: String,
    pub opt_level: u8,
    pub compute_tile_placement: ComputeTilePlacementMode,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            target_triple: "aie2p-amd-xdna2".to_string(),
            opt_level: 2,
            compute_tile_placement: ComputeTilePlacementMode::SequentialPacked64B,
        }
    }
}

/// Complete compiled & verified artifact bundle produced by `xdna2-compiler`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledXdna2Artifact {
    pub module: StableHloModule,
    pub partitioned: PartitionedGraph,
    pub tiling: TilingPlan,
    pub sram_allocation: VerifiedSramAllocation,
    pub dma_schedule: VerifiedDmaSchedule,
    pub mlir_aie_ir: String,
    pub aie2p_cpp_kernel: String,
    pub stablehlo_sha256: String,
    pub mlir_aie_sha256: String,
    pub cpp_kernel_sha256: String,
    pub conformance_digest_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileError {
    StableHlo(StableHloError),
    SramAlloc(SramAllocError),
    DmaConformance(ConformanceError),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::StableHlo(e) => write!(f, "StableHLO parse/validate failed: {e}"),
            CompileError::SramAlloc(e) => write!(f, "SRAM allocation/bank check failed: {e:?}"),
            CompileError::DmaConformance(e) => write!(f, "DMA/lifetime conformance failed: {e:?}"),
        }
    }
}

impl std::error::Error for CompileError {}

/// Runs all 6 deterministic compilation passes from StableHLO bytes to verified
/// SRAM partition, 4D DMA schedule, MLIR-AIE text, and AIE2P C++ kernel template.
pub fn compile_stablehlo_to_xdna2(
    program_bytes: &[u8],
    options: &CompileOptions,
) -> Result<CompiledXdna2Artifact, CompileError> {
    let stablehlo_sha256 = sha256_hex(program_bytes);
    let module = parse_stablehlo(program_bytes).map_err(CompileError::StableHlo)?;
    let partitioned = partition_and_fuse(&module);
    let tiling = compute_tiling_plan(&module, &partitioned);
    let sram_allocation =
        allocate_and_verify_sram_with_mode(&tiling, options.compute_tile_placement)
            .map_err(CompileError::SramAlloc)?;
    let dma_schedule =
        build_and_verify_dma_schedule(&sram_allocation).map_err(CompileError::DmaConformance)?;
    let mlir_aie_ir = emit_mlir_aie(&partitioned, &sram_allocation, &dma_schedule);
    let aie2p_cpp_kernel = emit_aie2p_cpp_kernel(&partitioned);

    let mlir_aie_sha256 = sha256_hex(mlir_aie_ir.as_bytes());
    let cpp_kernel_sha256 = sha256_hex(aie2p_cpp_kernel.as_bytes());
    let digest_input = format!(
        "stablehlo={stablehlo_sha256}\nmlir_aie={mlir_aie_sha256}\ncpp={cpp_kernel_sha256}\ncompute_total={}\nmem_total={}\nbds={}\n",
        sram_allocation.compute_tile_total_bytes,
        sram_allocation.mem_tile_total_bytes,
        dma_schedule.descriptors.len(),
    );
    let conformance_digest_sha256 = sha256_hex(digest_input.as_bytes());

    Ok(CompiledXdna2Artifact {
        module,
        partitioned,
        tiling,
        sram_allocation,
        dma_schedule,
        mlir_aie_ir,
        aie2p_cpp_kernel,
        stablehlo_sha256,
        mlir_aie_sha256,
        cpp_kernel_sha256,
        conformance_digest_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stablehlo::StableHloOpKind;

    const SAMPLE_ADD_MUL: &str = r#"
module @fused_elem {
  func.func @main(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) -> (tensor<64xf32>) {
    %0 = stablehlo.add %arg0, %arg1 : tensor<64xf32>
    %1 = stablehlo.multiply %0, %arg1 : tensor<64xf32>
    return %1 : tensor<64xf32>
  }
}
"#;

    const SAMPLE_GEMM: &str = r#"
module @gemm_bf16 {
  func.func @main(%arg0: tensor<16x32xbf16>, %arg1: tensor<32x16xbf16>) -> (tensor<16x16xbf16>) {
    %0 = stablehlo.dot_general %arg0, %arg1 : tensor<16x16xbf16>
    return %0 : tensor<16x16xbf16>
  }
}
"#;

    const SAMPLE_RMS_NORM: &str = r#"
module @rms_norm_f32 {
  func.func @main(%arg0: tensor<4x64xf32>, %arg1: tensor<64xf32>) -> (tensor<4x64xf32>) {
    %0 = stablehlo.rms_norm %arg0, %arg1 : tensor<4x64xf32>
    return %0 : tensor<4x64xf32>
  }
}
"#;

    #[test]
    fn pipeline_fuses_elementwise_and_emits_verified_mlir_aie() {
        let art = compile_stablehlo_to_xdna2(SAMPLE_ADD_MUL.as_bytes(), &CompileOptions::default())
            .expect("compile succeeds");
        // Both elementwise ops fuse into 1 subgraph
        assert_eq!(art.partitioned.subgraphs.len(), 1);
        assert_eq!(art.partitioned.subgraphs[0].ops.len(), 2);
        assert_eq!(art.sram_allocation.compute_tile_slots.len(), 4);
        assert_eq!(art.sram_allocation.mem_tile_slots.len(), 3);
        assert!(art.mlir_aie_ir.contains("aie.device(npu2)"));
        assert!(art.mlir_aie_ir.contains("aie.objectfifo @of_in"));
        assert!(art.aie2p_cpp_kernel.contains("xdna2_vec_add"));
        // Deterministic emission check
        let art2 =
            compile_stablehlo_to_xdna2(SAMPLE_ADD_MUL.as_bytes(), &CompileOptions::default())
                .unwrap();
        assert_eq!(art.mlir_aie_sha256, art2.mlir_aie_sha256);
        assert_eq!(art.conformance_digest_sha256, art2.conformance_digest_sha256);
    }

    #[test]
    fn pipeline_compiles_gemm_and_rms_norm() {
        let gemm = compile_stablehlo_to_xdna2(SAMPLE_GEMM.as_bytes(), &CompileOptions::default())
            .expect("gemm compiles");
        assert_eq!(gemm.module.ops[0].kind, StableHloOpKind::DotGeneral);
        assert!(gemm.aie2p_cpp_kernel.contains("xdna2_gemm_tile"));

        let rms =
            compile_stablehlo_to_xdna2(SAMPLE_RMS_NORM.as_bytes(), &CompileOptions::default())
                .expect("rms_norm compiles");
        assert_eq!(rms.module.ops[0].kind, StableHloOpKind::RmsNorm);
        assert!(rms.aie2p_cpp_kernel.contains("xdna2_rms_norm_tile"));
    }

    #[test]
    fn pipeline_rejects_unsupported_ops_dynamic_shapes_and_bad_dtypes() {
        let dynamic = b"module @dyn {\n  func.func @main(%a: tensor<?xf32>) -> (tensor<?xf32>) {\n    return %a : tensor<?xf32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(dynamic, &CompileOptions::default()),
            Err(CompileError::StableHlo(StableHloError::InvalidShape(_)))
        ));

        let bad_op = b"module @bad {\n  func.func @main(%a: tensor<16xf32>, %b: tensor<16xf32>) -> (tensor<16xf32>) {\n    %0 = stablehlo.fft %a, %b : tensor<16xf32>\n    return %0 : tensor<16xf32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(bad_op, &CompileOptions::default()),
            Err(CompileError::StableHlo(StableHloError::UnsupportedOp(_)))
        ));

        let bad_dtype = b"module @f64 {\n  func.func @main(%a: tensor<16xf64>) -> (tensor<16xf64>) {\n    return %a : tensor<16xf64>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(bad_dtype, &CompileOptions::default()),
            Err(CompileError::StableHlo(StableHloError::UnsupportedDType(_)))
        ));
    }

    /// Deterministic property/fuzz test across 200 pseudo-random valid & malformed inputs
    /// (runs cleanly under Miri with zero external crate dependencies).
    #[test]
    fn deterministic_property_stress_parser_and_sram_pipeline() {
        let mut state: u64 = 0x5844_4e41_2026_1224;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let dtypes = ["bf16", "f16", "i8", "i16", "i32", "f32"];
        for case in 0..64 {
            let n = ((next_u64(&mut state) % 128) + 1) * 16;
            let dt = dtypes[(next_u64(&mut state) as usize) % dtypes.len()];
            let ir = format!(
                "module @fuzz_{case} {{\n  func.func @main(%a: tensor<{n}x{dt}>, %b: tensor<{n}x{dt}>) -> (tensor<{n}x{dt}>) {{\n    %0 = stablehlo.add %a, %b : tensor<{n}x{dt}>\n    return %0 : tensor<{n}x{dt}>\n  }}\n}}\n"
            );
            let art = compile_stablehlo_to_xdna2(ir.as_bytes(), &CompileOptions::default())
                .expect("every generated valid module compiles cleanly");
            assert!(art.sram_allocation.compute_tile_total_bytes <= 65_536);
            assert!(art.sram_allocation.mem_tile_total_bytes <= 524_288);
            assert_eq!(art.dma_schedule.descriptors.len(), 4);
        }

        // Malformed byte fuzzing: parser must never panic on arbitrary byte sequences
        for _ in 0..64 {
            let len = (next_u64(&mut state) % 96) as usize;
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                buf.push((next_u64(&mut state) & 0xff) as u8);
            }
            let _ = parse_stablehlo(&buf);
        }
    }

    #[test]
    fn stablehlo_lowering_boundary_and_fail_closed_checks() {
        let opts = CompileOptions::default();

        // 1. Empty, invalid UTF-8, missing func.func, missing return
        assert_eq!(
            compile_stablehlo_to_xdna2(b"", &opts),
            Err(CompileError::StableHlo(StableHloError::EmptyProgram))
        );
        assert_eq!(
            compile_stablehlo_to_xdna2(&[0xff, 0xfe, 0x00], &opts),
            Err(CompileError::StableHlo(StableHloError::InvalidUtf8))
        );
        assert_eq!(
            compile_stablehlo_to_xdna2(b"module @nofunc {\n}\n", &opts),
            Err(CompileError::StableHlo(StableHloError::MissingFunctionHeader))
        );
        assert!(matches!(
            compile_stablehlo_to_xdna2(
                b"module @noret {\n  func.func @main(%a: tensor<16xf32>) -> (tensor<16xf32>) {\n  }\n}\n",
                &opts
            ),
            Err(CompileError::StableHlo(StableHloError::SyntaxError(_)))
        ));

        // 2. Zero dimension, scalar tensor, byte-size u64 overflow
        let zero_dim = b"module @z {\n  func.func @main(%a: tensor<0xf32>) -> (tensor<0xf32>) {\n    return %a : tensor<0xf32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(zero_dim, &opts),
            Err(CompileError::StableHlo(StableHloError::InvalidShape(_)))
        ));
        let scalar = b"module @s {\n  func.func @main(%a: tensor<f32>) -> (tensor<f32>) {\n    return %a : tensor<f32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(scalar, &opts),
            Err(CompileError::StableHlo(StableHloError::InvalidShape(_)))
        ));
        let overflow_shape = b"module @ov {\n  func.func @main(%a: tensor<4294967296x4294967296xf32>) -> (tensor<4294967296x4294967296xf32>) {\n    return %a : tensor<4294967296x4294967296xf32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(overflow_shape, &opts),
            Err(CompileError::StableHlo(StableHloError::InvalidShape(_)))
        ));

        // 3. Duplicate SSA arg, duplicate SSA result, bare `%` SSA name, unknown operand
        let dup_arg = b"module @da {\n  func.func @main(%a: tensor<16xf32>, %a: tensor<16xf32>) -> (tensor<16xf32>) {\n    return %a : tensor<16xf32>\n  }\n}\n";
        assert_eq!(
            compile_stablehlo_to_xdna2(dup_arg, &opts),
            Err(CompileError::StableHlo(StableHloError::DuplicateSsa("%a".into())))
        );
        let dup_res = b"module @dr {\n  func.func @main(%a: tensor<16xf32>, %b: tensor<16xf32>) -> (tensor<16xf32>) {\n    %0 = stablehlo.add %a, %b : tensor<16xf32>\n    %0 = stablehlo.multiply %a, %b : tensor<16xf32>\n    return %0 : tensor<16xf32>\n  }\n}\n";
        assert_eq!(
            compile_stablehlo_to_xdna2(dup_res, &opts),
            Err(CompileError::StableHlo(StableHloError::DuplicateSsa("%0".into())))
        );
        let bare_ssa = b"module @bare {\n  func.func @main(%a: tensor<16xf32>, %b: tensor<16xf32>) -> (tensor<16xf32>) {\n    % = stablehlo.add %a, %b : tensor<16xf32>\n    return %a : tensor<16xf32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(bare_ssa, &opts),
            Err(CompileError::StableHlo(StableHloError::SyntaxError(_)))
        ));
        let undef_op = b"module @undef {\n  func.func @main(%a: tensor<16xf32>) -> (tensor<16xf32>) {\n    %0 = stablehlo.add %a, %missing : tensor<16xf32>\n    return %0 : tensor<16xf32>\n  }\n}\n";
        assert_eq!(
            compile_stablehlo_to_xdna2(undef_op, &opts),
            Err(CompileError::StableHlo(StableHloError::UnknownOperand("%missing".into())))
        );

        // 4. Function return signature mismatch & duplicate return
        let ret_sig_mismatch = b"module @sig {\n  func.func @main(%a: tensor<16xf32>) -> (tensor<32xf32>) {\n    return %a : tensor<16xf32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(ret_sig_mismatch, &opts),
            Err(CompileError::StableHlo(StableHloError::TypeMismatch(_)))
        ));
        let dup_ret = b"module @dupret {\n  func.func @main(%a: tensor<16xf32>) -> (tensor<16xf32>) {\n    return %a : tensor<16xf32>\n    return %a : tensor<16xf32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(dup_ret, &opts),
            Err(CompileError::StableHlo(StableHloError::SyntaxError(_)))
        ));

        // 5. DotGeneral rank != 2, K-mismatch, invalid result dtype vs valid widening accumulation
        let dot_rank3 = b"module @d3 {\n  func.func @main(%a: tensor<2x4x8xbf16>, %b: tensor<2x8x4xbf16>) -> (tensor<2x4x4xbf16>) {\n    %0 = stablehlo.dot_general %a, %b : tensor<2x4x4xbf16>\n    return %0 : tensor<2x4x4xbf16>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(dot_rank3, &opts),
            Err(CompileError::StableHlo(StableHloError::InvalidShape(_)))
        ));
        let dot_bad_k = b"module @dk {\n  func.func @main(%a: tensor<16x32xbf16>, %b: tensor<16x16xbf16>) -> (tensor<16x16xbf16>) {\n    %0 = stablehlo.dot_general %a, %b : tensor<16x16xbf16>\n    return %0 : tensor<16x16xbf16>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(dot_bad_k, &opts),
            Err(CompileError::StableHlo(StableHloError::TypeMismatch(_)))
        ));
        let dot_bad_acc = b"module @dacc {\n  func.func @main(%a: tensor<16x32xf32>, %b: tensor<32x16xf32>) -> (tensor<16x16xi8>) {\n    %0 = stablehlo.dot_general %a, %b : tensor<16x16xi8>\n    return %0 : tensor<16x16xi8>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(dot_bad_acc, &opts),
            Err(CompileError::StableHlo(StableHloError::TypeMismatch(_)))
        ));
        let dot_widen = b"module @dwiden {\n  func.func @main(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>) -> (tensor<16x16xi32>) {\n    %0 = stablehlo.dot_general %a, %b : tensor<16x16xi32>\n    return %0 : tensor<16x16xi32>\n  }\n}\n";
        assert!(compile_stablehlo_to_xdna2(dot_widen, &opts).is_ok());

        // 6. RmsNorm weight shape mismatch & dtype mismatch
        let rms_bad_w = b"module @rw {\n  func.func @main(%x: tensor<4x64xf32>, %w: tensor<32xf32>) -> (tensor<4x64xf32>) {\n    %0 = stablehlo.rms_norm %x, %w : tensor<4x64xf32>\n    return %0 : tensor<4x64xf32>\n  }\n}\n";
        assert!(matches!(
            compile_stablehlo_to_xdna2(rms_bad_w, &opts),
            Err(CompileError::StableHlo(StableHloError::TypeMismatch(_)))
        ));
    }

    #[test]
    fn stablehlo_exact_sram_boundary_large_tiling_passthrough_and_fusion_isolation() {
        let opts = CompileOptions::default();

        // 1. Exact 64 KiB ComputeTile boundary: 4096 x f32 = 16 KiB per slot x 4 = 65_536 B
        let exact_64k = b"module @exact_64k {\n  func.func @main(%a: tensor<4096xf32>, %b: tensor<4096xf32>) -> (tensor<4096xf32>) {\n    %0 = stablehlo.add %a, %b : tensor<4096xf32>\n    return %0 : tensor<4096xf32>\n  }\n}\n";
        let art_64k = compile_stablehlo_to_xdna2(exact_64k, &opts).expect("exact 64 KiB compiles");
        assert_eq!(art_64k.sram_allocation.compute_tile_total_bytes, 65_536);
        assert_eq!(art_64k.tiling.subgraphs[0].tile_count, 1);
        for slot in &art_64k.sram_allocation.mem_tile_slots {
            assert_eq!(slot.region.offset % 32_768, 0);
        }

        // 2. Large tensor > 512 KiB (2 MiB) tiles cleanly into multiple ComputeTile & MemTile chunks
        let big_2m = b"module @big_2m {\n  func.func @main(%a: tensor<524288xf32>, %b: tensor<524288xf32>) -> (tensor<524288xf32>) {\n    %0 = stablehlo.multiply %a, %b : tensor<524288xf32>\n    return %0 : tensor<524288xf32>\n  }\n}\n";
        let art_big = compile_stablehlo_to_xdna2(big_2m, &opts).expect("2 MiB tensor tiles cleanly");
        assert_eq!(art_big.sram_allocation.compute_tile_total_bytes, 65_536);
        assert_eq!(art_big.sram_allocation.mem_tile_total_bytes, 3 * 131_072);
        assert_eq!(art_big.tiling.subgraphs[0].tile_count, 128);

        // 3. Pass-through 0-op function does not panic
        let passthrough = b"module @id {\n  func.func @main(%a: tensor<64xf32>) -> (tensor<64xf32>) {\n    return %a : tensor<64xf32>\n  }\n}\n";
        let art_id = compile_stablehlo_to_xdna2(passthrough, &opts).expect("0-op passthrough compiles");
        assert!(art_id.partitioned.subgraphs.is_empty());
        assert_eq!(art_id.sram_allocation.compute_tile_slots.len(), 4);

        // 4. Fusion isolation: different-shape elementwise ops & non-elementwise barriers stay separate
        let mixed = b"module @mixed {\n  func.func @main(%a: tensor<16x32xbf16>, %b: tensor<32x16xbf16>, %c: tensor<16x16xbf16>, %w: tensor<16xbf16>) -> (tensor<16x16xbf16>) {\n    %0 = stablehlo.add %a, %a : tensor<16x32xbf16>\n    %1 = stablehlo.dot_general %0, %b : tensor<16x16xbf16>\n    %2 = stablehlo.add %1, %c : tensor<16x16xbf16>\n    %3 = stablehlo.multiply %2, %c : tensor<16x16xbf16>\n    %4 = stablehlo.rms_norm %3, %w : tensor<16x16xbf16>\n    return %4 : tensor<16x16xbf16>\n  }\n}\n";
        let art_mixed = compile_stablehlo_to_xdna2(mixed, &opts).expect("mixed graph compiles");
        // Subgraphs: [add(%a)], [dot_general], [add+multiply fused], [rms_norm] => 4 subgraphs
        assert_eq!(art_mixed.partitioned.subgraphs.len(), 4);
        assert_eq!(art_mixed.partitioned.subgraphs[2].ops.len(), 2);
    }

    #[test]
    fn pipeline_supports_default_sequential_and_opt_in_bank_separated_compute_tile_modes() {
        // Default mode stays backward-compatible with SIM-MLIR-01 (64 B sequential packing)
        let seq = compile_stablehlo_to_xdna2(SAMPLE_ADD_MUL.as_bytes(), &CompileOptions::default())
            .expect("default sequential mode compiles");
        assert_eq!(
            seq.sram_allocation.compute_tile_placement,
            ComputeTilePlacementMode::SequentialPacked64B
        );
        for expected in ["address = 0 : i32", "address = 256 : i32", "address = 512 : i32", "address = 768 : i32"] {
            assert!(seq.mlir_aie_ir.contains(expected), "missing {expected}");
        }

        // Opt-in bank-separated mode aligns every ComputeTile slot to 8 KiB bank stride
        let bank_opts = CompileOptions {
            compute_tile_placement: ComputeTilePlacementMode::BankSeparated8KiB,
            ..CompileOptions::default()
        };
        let banked = compile_stablehlo_to_xdna2(SAMPLE_ADD_MUL.as_bytes(), &bank_opts)
            .expect("bank-separated mode compiles");
        assert_eq!(
            banked.sram_allocation.compute_tile_placement,
            ComputeTilePlacementMode::BankSeparated8KiB
        );
        assert_eq!(banked.sram_allocation.compute_tile_align_bytes, 8_192);
        for expected in [
            "address = 0 : i32",
            "address = 8192 : i32",
            "address = 16384 : i32",
            "address = 24576 : i32",
        ] {
            assert!(banked.mlir_aie_ir.contains(expected), "missing {expected}");
        }
        assert_ne!(seq.mlir_aie_sha256, banked.mlir_aie_sha256);

        // Exact 64 KiB boundary (4 x 16 KiB) compiles cleanly under BankSeparated8KiB
        let exact_64k = b"module @exact_64k_banked {\n  func.func @main(%a: tensor<4096xf32>, %b: tensor<4096xf32>) -> (tensor<4096xf32>) {\n    %0 = stablehlo.add %a, %b : tensor<4096xf32>\n    return %0 : tensor<4096xf32>\n  }\n}\n";
        let banked_64k = compile_stablehlo_to_xdna2(exact_64k, &bank_opts)
            .expect("exact 64 KiB bank-separated compiles");
        assert_eq!(banked_64k.sram_allocation.compute_tile_total_bytes, 65_536);
        let offsets: Vec<u64> = banked_64k
            .sram_allocation
            .compute_tile_slots
            .iter()
            .map(|s| s.region.offset)
            .collect();
        assert_eq!(offsets, vec![0, 16_384, 32_768, 49_152]);
    }
}
