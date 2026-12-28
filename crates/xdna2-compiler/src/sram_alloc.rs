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

/// Verified SRAM layout for both Compute Tile and MemTile tiers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSramAllocation {
    pub align_bytes: u64,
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

/// Allocates and formally verifies ping-pong buffers in Compute Tile (64 KiB) and
/// bank-separated buffers in MemTile (512 KiB).
pub fn allocate_and_verify_sram(plan: &TilingPlan) -> Result<VerifiedSramAllocation, SramAllocError> {
    let vec_align = plan.vector_align_bytes;
    let compute_limit = XDNA2_AIE2P_SPEC.compute_tile_sram_bytes;
    let mem_limit = XDNA2_AIE2P_SPEC.mem_tile_sram_bytes;
    let mem_bank_align = XDNA2_AIE2P_SPEC.mem_tile_bank_bytes; // 32 KiB per bank

    // Pick representative tile sizes (capped to 4 ping-pong buffers fitting within 64 KiB)
    let in_size = plan
        .subgraphs
        .iter()
        .map(|s| s.compute_tile_input_bytes)
        .max()
        .unwrap_or(vec_align)
        .min(16 * 1024);
    let out_size = plan
        .subgraphs
        .iter()
        .map(|s| s.compute_tile_output_bytes)
        .max()
        .unwrap_or(vec_align)
        .min(16 * 1024);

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
        let (region, next_c) =
            next_aligned_region(cursor, sz, vec_align, compute_limit).map_err(SramAllocError::Kernel)?;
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

    let compute_total =
        validate_partition(&compute_regions, vec_align, compute_limit).map_err(SramAllocError::Kernel)?;

    // 2. MemTile bank-separated slots (32 KiB bank-aligned so concurrent S2MM/MM2S ports never collide)
    let mem_stage = plan
        .subgraphs
        .iter()
        .map(|s| s.mem_tile_staging_bytes)
        .max()
        .unwrap_or(mem_bank_align)
        .min(128 * 1024);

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
        compute_tile_limit_bytes: compute_limit,
        compute_tile_slots: compute_slots,
        compute_tile_total_bytes: compute_total,
        mem_tile_limit_bytes: mem_limit,
        mem_tile_slots: mem_slots,
        mem_tile_total_bytes: mem_total,
    })
}
