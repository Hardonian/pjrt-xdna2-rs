// SPDX-License-Identifier: Apache-2.0
//! Pass 4: Verified SRAM allocation & bank-conflict-free placement.
//!
//! Invokes the Aeneas/Kraken-verified `xdna2-sram-kernel` (`next_aligned_region`,
//! `validate_partition`) and `pjrt_xdna2_rs::xdna2_conformance`
//! (`check_memory_tile_bank_conflicts`, `validate_vector_access`).

use pjrt_xdna2_rs::xdna2_conformance::{
    check_memory_tile_bank_conflicts, validate_vector_access, BankGeometry, ConcurrentPortAccess,
    ConformanceError, XDNA2_AIE2P_SPEC,
};
use xdna2_sram_kernel::{next_aligned_region, validate_partition, SramError, SramRegion};

use crate::tiling::TilingPlan;

/// Named SRAM slot inside either a Compute Tile (64 KiB) or MemTile (512 KiB).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedSramSlot {
    pub name: String,
    pub region: SramRegion,
}

/// Compute Tile (64 KiB, 8 x 8 KiB banks) SRAM slot placement strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputeTilePlacementMode {
    /// Backward-compatible default (`SIM-MLIR-01`): sequentially pack ping-pong
    /// slots at 64 B (512-bit vector) alignment starting at offset 0.
    #[default]
    SequentialPacked64B,
    /// Opt-in bank-separated mode: align every ComputeTile ping-pong slot to full
    /// 8 KiB (`compute_tile_bank_bytes`) bank boundaries across the 8 x 8 KiB banks
    /// and verify zero bank conflicts across concurrent slots.
    BankSeparated8KiB,
}

/// Verified SRAM layout for both Compute Tile and MemTile tiers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSramAllocation {
    pub align_bytes: u64,
    pub compute_tile_align_bytes: u64,
    pub compute_tile_placement: ComputeTilePlacementMode,
    pub compute_tile_limit_bytes: u64,
    pub compute_tile_slots: Vec<NamedSramSlot>,
    pub compute_tile_total_bytes: u64,
    pub mem_tile_limit_bytes: u64,
    pub mem_tile_slots: Vec<NamedSramSlot>,
    pub mem_tile_total_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SramAllocError {
    Kernel(SramError),
    Conformance(ConformanceError),
}

/// Allocates and formally verifies ping-pong buffers in Compute Tile (64 KiB) using
/// the backward-compatible default `SequentialPacked64B` mode and bank-separated
/// buffers in MemTile (512 KiB).
pub fn allocate_and_verify_sram(plan: &TilingPlan) -> Result<VerifiedSramAllocation, SramAllocError> {
    allocate_and_verify_sram_with_mode(plan, ComputeTilePlacementMode::SequentialPacked64B)
}

/// Allocates and formally verifies ping-pong buffers in Compute Tile (64 KiB) under
/// an explicit [`ComputeTilePlacementMode`] and bank-separated buffers in MemTile (512 KiB).
pub fn allocate_and_verify_sram_with_mode(
    plan: &TilingPlan,
    placement_mode: ComputeTilePlacementMode,
) -> Result<VerifiedSramAllocation, SramAllocError> {
    let vec_align = plan.vector_align_bytes;
    let compute_limit = XDNA2_AIE2P_SPEC.compute_tile_sram_bytes;
    let compute_bank_align = XDNA2_AIE2P_SPEC.compute_tile_bank_bytes; // 8 KiB per bank
    let mem_limit = XDNA2_AIE2P_SPEC.mem_tile_sram_bytes;
    let mem_bank_align = XDNA2_AIE2P_SPEC.mem_tile_bank_bytes; // 32 KiB per bank

    let compute_align = match placement_mode {
        ComputeTilePlacementMode::SequentialPacked64B => vec_align,
        ComputeTilePlacementMode::BankSeparated8KiB => compute_bank_align,
    };

    let in_size = plan
        .subgraphs
        .iter()
        .map(|s| s.compute_tile_input_bytes)
        .max()
        .unwrap_or(vec_align);
    let out_size = plan
        .subgraphs
        .iter()
        .map(|s| s.compute_tile_output_bytes)
        .max()
        .unwrap_or(vec_align);

    // 1. Compute tile ping-pong slots: in_ping, in_pong, out_ping, out_pong
    let mut cursor: u64 = 0;
    let mut compute_slots = Vec::with_capacity(4);
    let mut compute_regions = [SramRegion { offset: 0, size: 0 }; 4];
    for (idx, (name, sz)) in [
        ("in_ping", in_size),
        ("in_pong", in_size),
        ("out_ping", out_size),
        ("out_pong", out_size),
    ]
    .into_iter()
    .enumerate()
    {
        let (region, next_c) = next_aligned_region(cursor, sz, compute_align, compute_limit)
            .map_err(SramAllocError::Kernel)?;
        // Confirm AIE2P 512-bit vector access fits cleanly inside each region
        validate_vector_access(region, 0, vec_align, vec_align)
            .map_err(SramAllocError::Conformance)?;
        compute_regions[idx] = region;
        compute_slots.push(NamedSramSlot {
            name: name.to_string(),
            region,
        });
        cursor = next_c;
    }

    let compute_total = validate_partition(&compute_regions, compute_align, compute_limit)
        .map_err(SramAllocError::Kernel)?;

    if placement_mode == ComputeTilePlacementMode::BankSeparated8KiB {
        let compute_ports = [
            ConcurrentPortAccess {
                port_id: 0,
                addr: compute_regions[0].offset,
                access_bytes: compute_regions[0].size,
            },
            ConcurrentPortAccess {
                port_id: 1,
                addr: compute_regions[1].offset,
                access_bytes: compute_regions[1].size,
            },
            ConcurrentPortAccess {
                port_id: 2,
                addr: compute_regions[2].offset,
                access_bytes: compute_regions[2].size,
            },
            ConcurrentPortAccess {
                port_id: 3,
                addr: compute_regions[3].offset,
                access_bytes: compute_regions[3].size,
            },
        ];
        check_memory_tile_bank_conflicts(BankGeometry::xdna2_compute_tile(), &compute_ports)
            .map_err(SramAllocError::Conformance)?;
    }

    // 2. MemTile bank-separated slots (32 KiB bank-aligned so concurrent S2MM/MM2S ports never collide)
    let mem_stage = plan
        .subgraphs
        .iter()
        .map(|s| s.mem_tile_staging_bytes)
        .max()
        .unwrap_or(mem_bank_align);

    let mut mem_cursor: u64 = 0;
    let mut mem_slots = Vec::with_capacity(3);
    let mut mem_regions = [SramRegion { offset: 0, size: 0 }; 3];
    for (idx, name) in ["mem_in_a", "mem_in_b", "mem_out"].into_iter().enumerate() {
        let (region, next_c) = next_aligned_region(mem_cursor, mem_stage, mem_bank_align, mem_limit)
            .map_err(SramAllocError::Kernel)?;
        validate_vector_access(region, 0, vec_align, vec_align)
            .map_err(SramAllocError::Conformance)?;
        mem_regions[idx] = region;
        mem_slots.push(NamedSramSlot {
            name: name.to_string(),
            region,
        });
        mem_cursor = next_c;
    }

    // Enforce full 32 KiB MemTile bank alignment in `validate_partition` (not just 64 B vector align).
    let mem_total =
        validate_partition(&mem_regions, mem_bank_align, mem_limit).map_err(SramAllocError::Kernel)?;

    // Verify concurrent MemTile DMA ports on (mem_in_a, mem_in_b, mem_out) have zero bank conflicts
    let concurrent_ports = [
        ConcurrentPortAccess {
            port_id: 0,
            addr: mem_slots[0].region.offset,
            access_bytes: vec_align,
        },
        ConcurrentPortAccess {
            port_id: 1,
            addr: mem_slots[1].region.offset,
            access_bytes: vec_align,
        },
        ConcurrentPortAccess {
            port_id: 2,
            addr: mem_slots[2].region.offset,
            access_bytes: vec_align,
        },
    ];
    check_memory_tile_bank_conflicts(BankGeometry::xdna2_mem_tile(), &concurrent_ports)
        .map_err(SramAllocError::Conformance)?;

    Ok(VerifiedSramAllocation {
        align_bytes: vec_align,
        compute_tile_align_bytes: compute_align,
        compute_tile_placement: placement_mode,
        compute_tile_limit_bytes: compute_limit,
        compute_tile_slots: compute_slots,
        compute_tile_total_bytes: compute_total,
        mem_tile_limit_bytes: mem_limit,
        mem_tile_slots: mem_slots,
        mem_tile_total_bytes: mem_total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiling::SubgraphTilePlan;

    fn plan_with_sizes(compute_in: u64, compute_out: u64, mem_stage: u64) -> TilingPlan {
        TilingPlan {
            vector_align_bytes: XDNA2_AIE2P_SPEC.vector_wide_align_bytes,
            subgraphs: vec![SubgraphTilePlan {
                subgraph_id: 0,
                vector_align_bytes: XDNA2_AIE2P_SPEC.vector_wide_align_bytes,
                compute_tile_input_bytes: compute_in,
                compute_tile_output_bytes: compute_out,
                mem_tile_staging_bytes: mem_stage,
                ping_pong_buffers: 2,
                tile_count: 1,
            }],
        }
    }

    #[test]
    fn default_sequential_packed_mode_preserves_sim_mlir_01_offsets() {
        let plan = plan_with_sizes(256, 256, 32_768);
        let alloc = allocate_and_verify_sram(&plan).expect("default mode allocates cleanly");
        assert_eq!(alloc.compute_tile_placement, ComputeTilePlacementMode::SequentialPacked64B);
        assert_eq!(alloc.compute_tile_align_bytes, 64);
        let offsets: Vec<u64> = alloc.compute_tile_slots.iter().map(|s| s.region.offset).collect();
        assert_eq!(offsets, vec![0, 256, 512, 768]);
        assert_eq!(alloc.compute_tile_total_bytes, 1024);
    }

    #[test]
    fn bank_separated_8kib_mode_places_slots_on_distinct_compute_banks() {
        // Small 256 B buffers occupy banks 0, 1, 2, 3 (8 KiB stride)
        let small = allocate_and_verify_sram_with_mode(
            &plan_with_sizes(256, 256, 32_768),
            ComputeTilePlacementMode::BankSeparated8KiB,
        )
        .expect("bank-separated small slots succeed");
        assert_eq!(small.compute_tile_placement, ComputeTilePlacementMode::BankSeparated8KiB);
        assert_eq!(small.compute_tile_align_bytes, 8_192);
        let small_offsets: Vec<u64> = small.compute_tile_slots.iter().map(|s| s.region.offset).collect();
        assert_eq!(small_offsets, vec![0, 8_192, 16_384, 24_576]);
        assert_eq!(small.compute_tile_total_bytes, 1024);

        // Exact 1-bank (8 KiB) boundary fill -> 32 KiB total across banks 0..3
        let exact_8k = allocate_and_verify_sram_with_mode(
            &plan_with_sizes(8_192, 8_192, 32_768),
            ComputeTilePlacementMode::BankSeparated8KiB,
        )
        .expect("exact 8 KiB bank fill succeeds");
        let exact_8k_offsets: Vec<u64> = exact_8k.compute_tile_slots.iter().map(|s| s.region.offset).collect();
        assert_eq!(exact_8k_offsets, vec![0, 8_192, 16_384, 24_576]);
        assert_eq!(exact_8k.compute_tile_total_bytes, 32_768);

        // Exact 2-bank (16 KiB) boundary fill -> full 64 KiB tile across banks {0,1},{2,3},{4,5},{6,7}
        let exact_16k = allocate_and_verify_sram_with_mode(
            &plan_with_sizes(16_384, 16_384, 32_768),
            ComputeTilePlacementMode::BankSeparated8KiB,
        )
        .expect("exact 16 KiB x 4 = 64 KiB bank-separated fill succeeds");
        let exact_16k_offsets: Vec<u64> = exact_16k.compute_tile_slots.iter().map(|s| s.region.offset).collect();
        assert_eq!(exact_16k_offsets, vec![0, 16_384, 32_768, 49_152]);
        assert_eq!(exact_16k.compute_tile_total_bytes, 65_536);

        // Cross-bank (8 KiB + 64 B) slots advance to 16 KiB stride and still stay bank-disjoint
        let cross_bank = allocate_and_verify_sram_with_mode(
            &plan_with_sizes(8_256, 8_256, 32_768),
            ComputeTilePlacementMode::BankSeparated8KiB,
        )
        .expect("8 KiB + 64 B bank-separated slots fit in 2 banks each");
        let cross_offsets: Vec<u64> = cross_bank.compute_tile_slots.iter().map(|s| s.region.offset).collect();
        assert_eq!(cross_offsets, vec![0, 16_384, 32_768, 49_152]);
    }

    #[test]
    fn bank_separated_mode_rejects_oob_and_bank_wrap_collisions() {
        // 16 KiB + 64 B per slot requires 24 KiB bank stride -> slot 2 overflows 64 KiB ComputeTile
        let oob = allocate_and_verify_sram_with_mode(
            &plan_with_sizes(16_448, 16_448, 32_768),
            ComputeTilePlacementMode::BankSeparated8KiB,
        );
        assert!(matches!(
            oob,
            Err(SramAllocError::Kernel(SramError::CapacityExceeded { limit: 65_536, .. }))
        ));

        // Direct bank-wrap check on ComputeTile 8 x 8 KiB geometry: addr 0 (bank 0) vs 65_536 (bank 8 % 8 == 0)
        let wrap_ports = [
            ConcurrentPortAccess { port_id: 0, addr: 0, access_bytes: 64 },
            ConcurrentPortAccess { port_id: 1, addr: 65_536, access_bytes: 64 },
        ];
        assert_eq!(
            check_memory_tile_bank_conflicts(BankGeometry::xdna2_compute_tile(), &wrap_ports),
            Err(ConformanceError::BankConflict {
                port_a: 0,
                port_b: 1,
                bank_id: 0,
            })
        );
    }
}
