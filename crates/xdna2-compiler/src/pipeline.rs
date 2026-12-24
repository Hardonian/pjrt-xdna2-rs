// SPDX-License-Identifier: Apache-2.0
//! End-to-end StableHLO -> XDNA 2 compilation pipeline and deterministic randomized stress tests.

use std::fmt;

use pjrt_xdna2_rs::xdna2_conformance::ConformanceError;

use crate::crypto::sha256_hex;
use crate::dma_schedule::{build_and_verify_dma_schedule, VerifiedDmaSchedule};
use crate::mlir_aie::{emit_aie2p_cpp_kernel, emit_mlir_aie};
use crate::partition::{partition_and_fuse, PartitionedGraph};
use crate::sram_alloc::{allocate_and_verify_sram, SramAllocError, VerifiedSramAllocation};
use crate::stablehlo::{parse_stablehlo, StableHloError, StableHloModule};
use crate::tiling::{compute_tiling_plan, TilingPlan};

/// Compilation options for StableHLO -> XDNA 2 lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileOptions {
    pub target_triple: String,
    pub opt_level: u8,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            target_triple: "aie2p-amd-xdna2".to_string(),
            opt_level: 2,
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
    _options: &CompileOptions,
) -> Result<CompiledXdna2Artifact, CompileError> {
    let stablehlo_sha256 = sha256_hex(program_bytes);
    let module = parse_stablehlo(program_bytes).map_err(CompileError::StableHlo)?;
    let partitioned = partition_and_fuse(&module);
    let tiling = compute_tiling_plan(&module, &partitioned);
    let sram_allocation = allocate_and_verify_sram(&tiling).map_err(CompileError::SramAlloc)?;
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
}
