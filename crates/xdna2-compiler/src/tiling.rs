// SPDX-License-Identifier: Apache-2.0
//! Pass 3: Multi-level tiling (DDR -> 512 KiB MemTile -> 64 KiB Compute Tile).

use pjrt_xdna2_rs::xdna2_conformance::XDNA2_AIE2P_SPEC;
use xdna2_sram_kernel::align_up;

use crate::partition::PartitionedGraph;
use crate::stablehlo::{StableHloModule, StableHloOpKind, TensorType};

/// Tile specification for a single subgraph across MemTile and Compute Tile hierarchy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubgraphTilePlan {
    pub subgraph_id: usize,
    pub vector_align_bytes: u64,
    pub compute_tile_input_bytes: u64,
    pub compute_tile_output_bytes: u64,
    pub mem_tile_staging_bytes: u64,
    pub ping_pong_buffers: u32,
    pub tile_count: u64,
}

/// Complete tiling plan for a compiled module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilingPlan {
    pub vector_align_bytes: u64,
    pub subgraphs: Vec<SubgraphTilePlan>,
}

/// Computes deterministic DDR -> MemTile (512 KiB) -> Compute Tile (64 KiB) tiles
/// aligned to AIE2P 512-bit (`64 B`) vector lanes using the verified `xdna2-sram-kernel::align_up`.
pub fn compute_tiling_plan(module: &StableHloModule, graph: &PartitionedGraph) -> TilingPlan {
    let vec_align = XDNA2_AIE2P_SPEC.vector_wide_align_bytes; // 64 B (512-bit)
    // Reserve up to 16 KiB per logical compute buffer so 4 ping-pong buffers fit easily in 64 KiB.
    let max_compute_buf_bytes: u64 = 16 * 1024;
    let max_mem_tile_buf_bytes: u64 = 128 * 1024;

    let mut subgraphs = Vec::with_capacity(graph.subgraphs.len());
    for sg in &graph.subgraphs {
        let Some(primary_op) = sg.ops.first() else {
            continue;
        };
        let out_bytes = primary_op.result_type.byte_size().unwrap_or(vec_align);
        let input_bytes =
            lookup_max_input_bytes(module, &primary_op.result_type, &primary_op.operands)
                .max(out_bytes);

        let compute_in =
            align_up(input_bytes.min(max_compute_buf_bytes), vec_align).unwrap_or(max_compute_buf_bytes);
        let compute_out =
            align_up(out_bytes.min(max_compute_buf_bytes), vec_align).unwrap_or(max_compute_buf_bytes);
        let mem_stage = align_up(
            input_bytes.max(out_bytes).min(max_mem_tile_buf_bytes),
            XDNA2_AIE2P_SPEC.mem_tile_bank_bytes, // 32 KiB MemTile bank alignment
        )
        .unwrap_or(max_mem_tile_buf_bytes);
        let tile_count = input_bytes.div_ceil(compute_in.max(1)).max(1);
        let ping_pong_buffers = if matches!(
            primary_op.kind,
            StableHloOpKind::DotGeneral
                | StableHloOpKind::Add
                | StableHloOpKind::Multiply
                | StableHloOpKind::RmsNorm
        ) {
            2
        } else {
            1
        };

        subgraphs.push(SubgraphTilePlan {
            subgraph_id: sg.id,
            vector_align_bytes: vec_align,
            compute_tile_input_bytes: compute_in,
            compute_tile_output_bytes: compute_out,
            mem_tile_staging_bytes: mem_stage,
            ping_pong_buffers,
            tile_count,
        });
    }

    TilingPlan {
        vector_align_bytes: vec_align,
        subgraphs,
    }
}

fn lookup_max_input_bytes(
    module: &StableHloModule,
    fallback: &TensorType,
    operands: &[String],
) -> u64 {
    let mut best = fallback.byte_size().unwrap_or(64);
    for op_name in operands {
        if let Some((_, ty)) = module.inputs.iter().find(|(n, _)| n == op_name) {
            if let Ok(sz) = ty.byte_size() {
                best = best.max(sz);
            }
        }
        if let Some(prev) = module.ops.iter().find(|o| &o.result_name == op_name) {
            if let Ok(sz) = prev.result_type.byte_size() {
                best = best.max(sz);
            }
        }
    }
    best
}
