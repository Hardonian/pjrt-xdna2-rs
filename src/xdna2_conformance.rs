// SPDX-License-Identifier: Apache-2.0
//! Host-side XDNA 2 / AIE2P hardware conformance pre-checks (`#![no_std]`).
//!
//! Bridges the Aeneas/Kraken-verified 1D SRAM partition invariants in
//! `xdna2-sram-kernel` to on-device XDNA 2 / AIE2P execution constraints:
//!
//! 1. **4D DMA Buffer Descriptor (BD) bounds** (no out-of-region strided gather/scatter)
//! 2. **Buffer lifetimes & lock-step synchronization** (no concurrent R/W or W/W hazard)
//! 3. **Memory-tile & compute-tile bank conflicts** (16x32 KiB MemTile / 8x8 KiB ComputeTile)
//! 4. **AIE2P vector kernel alignment** (256-bit / 32 B and 512-bit / 64 B vector lanes)
//!
//! Passing these host checks is **necessary but not sufficient** for silicon
//! conformance; see `verification/xdna2-conformance/README.md` for the MLIR-AIE
//! simulator and XRT Hardware-in-the-Loop (HIL) conformance test matrix.

use xdna2_sram_kernel::{check_aligned, is_valid_alignment, region_end, SramError, SramRegion};

/// Architectural parameters for an AMD XDNA 2 (AIE2P) tile profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xdna2TileSpec {
    pub compute_tile_sram_bytes: u64,
    pub compute_tile_banks: u32,
    pub compute_tile_bank_bytes: u64,
    pub mem_tile_sram_bytes: u64,
    pub mem_tile_banks: u32,
    pub mem_tile_bank_bytes: u64,
    pub dma_word_align_bytes: u64,
    pub dma_stream_align_bytes: u64,
    pub vector_min_align_bytes: u64,
    pub vector_wide_align_bytes: u64,
}

/// Default AMD XDNA 2 / AIE2P (Ryzen AI 300 / Strix) tile geometry profile.
pub const XDNA2_AIE2P_SPEC: Xdna2TileSpec = Xdna2TileSpec {
    compute_tile_sram_bytes: 64 * 1024, // 64 KiB local data memory
    compute_tile_banks: 8,              // 8 banks x 8 KiB
    compute_tile_bank_bytes: 8 * 1024,
    mem_tile_sram_bytes: 512 * 1024,    // 512 KiB MemTile SRAM
    mem_tile_banks: 16,                 // 16 banks x 32 KiB
    mem_tile_bank_bytes: 32 * 1024,
    dma_word_align_bytes: 4,            // 32-bit DMA word granularity
    dma_stream_align_bytes: 16,         // 128-bit AXI-Stream width
    vector_min_align_bytes: 32,         // 256-bit vector load/store
    vector_wide_align_bytes: 64,        // 512-bit wide vector lane alignment
};

/// Single dimension of an XDNA 2 4D DMA Buffer Descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaDim {
    /// Number of iterations along this dimension (must be >= 1).
    pub count: u64,
    /// Stride in elements between consecutive iterations along this dimension.
    pub stride_elems: u64,
}

/// 4D DMA Buffer Descriptor targeting a verified `SramRegion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufferDescriptor {
    pub region: SramRegion,
    pub base_offset_in_region: u64,
    pub elem_bytes: u64,
    pub dims: [DmaDim; 4],
    pub dma_align_bytes: u64,
}

/// Classification of an access in a scheduled tile/DMA lifetime timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferAccessKind {
    HostDmaWrite,
    TileDmaRead,
    TileDmaWrite,
    KernelRead,
    KernelWrite,
}

impl BufferAccessKind {
    pub const fn is_write(self) -> bool {
        matches!(
            self,
            BufferAccessKind::HostDmaWrite
                | BufferAccessKind::TileDmaWrite
                | BufferAccessKind::KernelWrite
        )
    }

    pub const fn is_dma(self) -> bool {
        matches!(
            self,
            BufferAccessKind::HostDmaWrite
                | BufferAccessKind::TileDmaRead
                | BufferAccessKind::TileDmaWrite
        )
    }
}

/// Scheduled buffer lifetime access over half-open logical epoch `[start_epoch, end_epoch)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferLifetimeAccess {
    pub region_index: usize,
    pub start_epoch: u32,
    pub end_epoch: u32,
    pub kind: BufferAccessKind,
    /// Explicit AIE hardware lock ID required for DMA producer/consumer handoffs.
    pub lock_id: Option<u8>,
}

/// Bank geometry for Memory-Tile or Compute-Tile conflict checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BankGeometry {
    pub bank_size_bytes: u64,
    pub num_banks: u32,
}

impl BankGeometry {
    pub const fn xdna2_mem_tile() -> Self {
        Self {
            bank_size_bytes: XDNA2_AIE2P_SPEC.mem_tile_bank_bytes,
            num_banks: XDNA2_AIE2P_SPEC.mem_tile_banks,
        }
    }

    pub const fn xdna2_compute_tile() -> Self {
        Self {
            bank_size_bytes: XDNA2_AIE2P_SPEC.compute_tile_bank_bytes,
            num_banks: XDNA2_AIE2P_SPEC.compute_tile_banks,
        }
    }
}

/// Concurrent SRAM port access issued in the same clock cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConcurrentPortAccess {
    pub port_id: u8,
    pub addr: u64,
    pub access_bytes: u64,
}

/// Fail-closed errors for XDNA 2 / AIE2P hardware-side conformance pre-checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConformanceError {
    Sram(SramError),
    ZeroElementSize,
    ZeroDimensionCount { dim_index: usize },
    UnalignedDmaBase { addr: u64, align: u64 },
    UnalignedDmaStride { dim_index: usize, stride_bytes: u64, align: u64 },
    DmaOutOfRegionBounds { max_end: u64, region_end: u64 },
    ArithmeticOverflow,
    InvalidEpochWindow { access_index: usize },
    RegionIndexOutOfBounds { access_index: usize, region_index: usize, num_regions: usize },
    MissingDmaLock { access_index: usize },
    LifetimeDataRace { first_index: usize, second_index: usize, region_index: usize },
    InvalidBankGeometry,
    ZeroAccessBytes { port_id: u8 },
    BankConflict { port_a: u8, port_b: u8, bank_id: u32 },
    UnalignedVectorLength { length_bytes: u64, vector_align: u64 },
    VectorOutOfRegionBounds { access_end: u64, region_end: u64 },
}

/// Validates a 4D DMA Buffer Descriptor against its enclosing verified `SramRegion`.
///
/// Returns the exact exclusive maximum touched byte address on success.
pub fn validate_dma_bd_bounds(bd: &DmaBufferDescriptor) -> Result<u64, ConformanceError> {
    let reg_end = region_end(bd.region).map_err(ConformanceError::Sram)?;
    if !is_valid_alignment(bd.dma_align_bytes) {
        return Err(ConformanceError::Sram(SramError::InvalidAlignment {
            align: bd.dma_align_bytes,
        }));
    }
    if bd.elem_bytes == 0 {
        return Err(ConformanceError::ZeroElementSize);
    }

    let base_addr = bd
        .region
        .offset
        .checked_add(bd.base_offset_in_region)
        .ok_or(ConformanceError::ArithmeticOverflow)?;
    if base_addr % bd.dma_align_bytes != 0 {
        return Err(ConformanceError::UnalignedDmaBase {
            addr: base_addr,
            align: bd.dma_align_bytes,
        });
    }

    let mut max_span_bytes: u64 = 0;
    let mut d = 0;
    while d < bd.dims.len() {
        let dim = bd.dims[d];
        if dim.count == 0 {
            return Err(ConformanceError::ZeroDimensionCount { dim_index: d });
        }
        let stride_bytes = dim
            .stride_elems
            .checked_mul(bd.elem_bytes)
            .ok_or(ConformanceError::ArithmeticOverflow)?;
        if dim.count > 1 && stride_bytes % bd.dma_align_bytes != 0 {
            return Err(ConformanceError::UnalignedDmaStride {
                dim_index: d,
                stride_bytes,
                align: bd.dma_align_bytes,
            });
        }
        let steps = dim.count - 1;
        let dim_span = steps
            .checked_mul(stride_bytes)
            .ok_or(ConformanceError::ArithmeticOverflow)?;
        max_span_bytes = max_span_bytes
            .checked_add(dim_span)
            .ok_or(ConformanceError::ArithmeticOverflow)?;
        d += 1;
    }

    let max_end = base_addr
        .checked_add(max_span_bytes)
        .and_then(|v| v.checked_add(bd.elem_bytes))
        .ok_or(ConformanceError::ArithmeticOverflow)?;

    if max_end > reg_end {
        return Err(ConformanceError::DmaOutOfRegionBounds {
            max_end,
            region_end: reg_end,
        });
    }
    Ok(max_end)
}

/// Validates scheduled buffer lifetimes and DMA hardware lock annotations.
///
/// Rejects:
/// - invalid epoch windows (`start_epoch >= end_epoch`),
/// - out-of-bounds `region_index`,
/// - DMA accesses missing a hardware `lock_id`,
/// - overlapping epochs on the same region where at least one access is a write.
pub fn validate_buffer_lifetimes(
    num_regions: usize,
    accesses: &[BufferLifetimeAccess],
) -> Result<(), ConformanceError> {
    let mut i = 0;
    while i < accesses.len() {
        let a = accesses[i];
        if a.start_epoch >= a.end_epoch {
            return Err(ConformanceError::InvalidEpochWindow { access_index: i });
        }
        if a.region_index >= num_regions {
            return Err(ConformanceError::RegionIndexOutOfBounds {
                access_index: i,
                region_index: a.region_index,
                num_regions,
            });
        }
        if a.kind.is_dma() && a.lock_id.is_none() {
            return Err(ConformanceError::MissingDmaLock { access_index: i });
        }
        i += 1;
    }

    let mut a_idx = 0;
    while a_idx < accesses.len() {
        let a = accesses[a_idx];
        let mut b_idx = a_idx + 1;
        while b_idx < accesses.len() {
            let b = accesses[b_idx];
            if a.region_index == b.region_index && (a.kind.is_write() || b.kind.is_write()) {
                let disjoint_time = a.end_epoch <= b.start_epoch || b.end_epoch <= a.start_epoch;
                if !disjoint_time {
                    return Err(ConformanceError::LifetimeDataRace {
                        first_index: a_idx,
                        second_index: b_idx,
                        region_index: a.region_index,
                    });
                }
            }
            b_idx += 1;
        }
        a_idx += 1;
    }
    Ok(())
}

/// Computes the bitmask of banks (up to 64 banks) touched by a byte access `[addr, addr + bytes)`.
fn touched_bank_mask(
    access: ConcurrentPortAccess,
    geom: BankGeometry,
) -> Result<u64, ConformanceError> {
    if geom.bank_size_bytes == 0 || geom.num_banks == 0 || geom.num_banks > 64 {
        return Err(ConformanceError::InvalidBankGeometry);
    }
    if access.access_bytes == 0 {
        return Err(ConformanceError::ZeroAccessBytes {
            port_id: access.port_id,
        });
    }
    let end_inclusive = access
        .addr
        .checked_add(access.access_bytes - 1)
        .ok_or(ConformanceError::ArithmeticOverflow)?;
    let first_bank_idx = access.addr / geom.bank_size_bytes;
    let last_bank_idx = end_inclusive / geom.bank_size_bytes;
    let span = last_bank_idx - first_bank_idx;
    if span >= (geom.num_banks as u64) {
        return Ok(if geom.num_banks == 64 {
            u64::MAX
        } else {
            (1u64 << geom.num_banks) - 1
        });
    }

    let mut mask: u64 = 0;
    let mut step: u64 = 0;
    while step <= span {
        let bank_id = ((first_bank_idx + step) % (geom.num_banks as u64)) as u32;
        mask |= 1u64 << bank_id;
        step += 1;
    }
    Ok(mask)
}

/// Checks a set of same-cycle SRAM port accesses for bank conflicts.
pub fn check_memory_tile_bank_conflicts(
    geom: BankGeometry,
    accesses: &[ConcurrentPortAccess],
) -> Result<(), ConformanceError> {
    if geom.bank_size_bytes == 0 || geom.num_banks == 0 || geom.num_banks > 64 {
        return Err(ConformanceError::InvalidBankGeometry);
    }

    let mut i = 0;
    while i < accesses.len() {
        let mask_i = touched_bank_mask(accesses[i], geom)?;
        let mut j = i + 1;
        while j < accesses.len() {
            let mask_j = touched_bank_mask(accesses[j], geom)?;
            let overlap = mask_i & mask_j;
            if overlap != 0 {
                let bank_id = overlap.trailing_zeros();
                return Err(ConformanceError::BankConflict {
                    port_a: accesses[i].port_id,
                    port_b: accesses[j].port_id,
                    bank_id,
                });
            }
            j += 1;
        }
        i += 1;
    }
    Ok(())
}

/// Validates an AIE2P vector load/store inside a verified `SramRegion`.
///
/// Enforces power-of-two `vector_align_bytes` (typically 32 B for 256-bit or
/// 64 B for 512-bit lanes), aligned effective address, non-zero multiple length,
/// and strict containment within `region`.
pub fn validate_vector_access(
    region: SramRegion,
    offset_in_region: u64,
    length_bytes: u64,
    vector_align_bytes: u64,
) -> Result<u64, ConformanceError> {
    let reg_end = region_end(region).map_err(ConformanceError::Sram)?;
    if !is_valid_alignment(vector_align_bytes) {
        return Err(ConformanceError::Sram(SramError::InvalidAlignment {
            align: vector_align_bytes,
        }));
    }
    if length_bytes == 0 || length_bytes % vector_align_bytes != 0 {
        return Err(ConformanceError::UnalignedVectorLength {
            length_bytes,
            vector_align: vector_align_bytes,
        });
    }
    let addr = region
        .offset
        .checked_add(offset_in_region)
        .ok_or(ConformanceError::ArithmeticOverflow)?;
    check_aligned(addr, vector_align_bytes).map_err(ConformanceError::Sram)?;
    let end = addr
        .checked_add(length_bytes)
        .ok_or(ConformanceError::ArithmeticOverflow)?;
    if end > reg_end {
        return Err(ConformanceError::VectorOutOfRegionBounds {
            access_end: end,
            region_end: reg_end,
        });
    }
    Ok(end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dma_4d_bd_valid_and_out_of_bounds() {
        let region = SramRegion {
            offset: 4096,
            size: 16_384,
        };
        // 4D tiled BF16 transfer: 8 x 4 x 4 x 8 elements (elem = 2 B, total = 2048 B)
        let valid_bd = DmaBufferDescriptor {
            region,
            base_offset_in_region: 0,
            elem_bytes: 2,
            dims: [
                DmaDim { count: 8, stride_elems: 2 },   // 4 B stride (word-aligned)
                DmaDim { count: 4, stride_elems: 16 },  // 32 B stride
                DmaDim { count: 4, stride_elems: 64 },  // 128 B stride
                DmaDim { count: 8, stride_elems: 256 }, // 512 B stride
            ],
            dma_align_bytes: XDNA2_AIE2P_SPEC.dma_word_align_bytes,
        };
        // Max offset = 4096 + (7*4 + 3*32 + 3*128 + 7*512) + 2 = 4096 + 4092 + 2 = 8190 <= 20480
        assert_eq!(validate_dma_bd_bounds(&valid_bd), Ok(8190));

        // Exceed region end
        let oob_bd = DmaBufferDescriptor {
            base_offset_in_region: 14_000,
            ..valid_bd
        };
        assert_eq!(
            validate_dma_bd_bounds(&oob_bd),
            Err(ConformanceError::DmaOutOfRegionBounds {
                max_end: 4096 + 14_000 + 4094,
                region_end: 4096 + 16_384,
            })
        );

        // Unaligned stride for 16-byte stream alignment
        let bad_stride_bd = DmaBufferDescriptor {
            dma_align_bytes: XDNA2_AIE2P_SPEC.dma_stream_align_bytes,
            ..valid_bd
        };
        assert_eq!(
            validate_dma_bd_bounds(&bad_stride_bd),
            Err(ConformanceError::UnalignedDmaStride {
                dim_index: 0,
                stride_bytes: 4,
                align: 16,
            })
        );
    }

    #[test]
    fn buffer_lifetimes_ping_pong_ok_and_race_detected() {
        // Ping-pong double buffering across regions 0 and 1:
        // Epoch [0,1): Host DMA writes ping (0)
        // Epoch [1,2): Kernel reads ping (0) WHILE Host DMA writes pong (1)
        // Epoch [2,3): Kernel reads pong (1) WHILE Host DMA overwrites ping (0)
        let ping_pong = [
            BufferLifetimeAccess {
                region_index: 0,
                start_epoch: 0,
                end_epoch: 1,
                kind: BufferAccessKind::HostDmaWrite,
                lock_id: Some(0),
            },
            BufferLifetimeAccess {
                region_index: 0,
                start_epoch: 1,
                end_epoch: 2,
                kind: BufferAccessKind::KernelRead,
                lock_id: None,
            },
            BufferLifetimeAccess {
                region_index: 1,
                start_epoch: 1,
                end_epoch: 2,
                kind: BufferAccessKind::HostDmaWrite,
                lock_id: Some(1),
            },
            BufferLifetimeAccess {
                region_index: 1,
                start_epoch: 2,
                end_epoch: 3,
                kind: BufferAccessKind::KernelRead,
                lock_id: None,
            },
            BufferLifetimeAccess {
                region_index: 0,
                start_epoch: 2,
                end_epoch: 3,
                kind: BufferAccessKind::HostDmaWrite,
                lock_id: Some(0),
            },
        ];
        assert_eq!(validate_buffer_lifetimes(2, &ping_pong), Ok(()));

        // Overlapping DMA write and Kernel read on region 0 -> LifetimeDataRace
        let racy = [
            BufferLifetimeAccess {
                region_index: 0,
                start_epoch: 0,
                end_epoch: 2,
                kind: BufferAccessKind::HostDmaWrite,
                lock_id: Some(0),
            },
            BufferLifetimeAccess {
                region_index: 0,
                start_epoch: 1,
                end_epoch: 3,
                kind: BufferAccessKind::KernelRead,
                lock_id: None,
            },
        ];
        assert_eq!(
            validate_buffer_lifetimes(2, &racy),
            Err(ConformanceError::LifetimeDataRace {
                first_index: 0,
                second_index: 1,
                region_index: 0,
            })
        );

        // Missing lock on DMA transfer -> MissingDmaLock
        let missing_lock = [BufferLifetimeAccess {
            region_index: 0,
            start_epoch: 0,
            end_epoch: 1,
            kind: BufferAccessKind::TileDmaRead,
            lock_id: None,
        }];
        assert_eq!(
            validate_buffer_lifetimes(2, &missing_lock),
            Err(ConformanceError::MissingDmaLock { access_index: 0 })
        );
    }

    #[test]
    fn mem_tile_bank_conflict_detection() {
        let mem_geom = BankGeometry::xdna2_mem_tile(); // 16 banks x 32 KiB

        // Distinct banks (bank 0, bank 1, bank 2) -> conflict-free
        let clean = [
            ConcurrentPortAccess {
                port_id: 0,
                addr: 0,
                access_bytes: 64,
            },
            ConcurrentPortAccess {
                port_id: 1,
                addr: 32_768,
                access_bytes: 64,
            },
            ConcurrentPortAccess {
                port_id: 2,
                addr: 65_536,
                access_bytes: 64,
            },
        ];
        assert_eq!(check_memory_tile_bank_conflicts(mem_geom, &clean), Ok(()));

        // Port 0 spans boundary from bank 0 into bank 1, colliding with Port 1 on bank 1
        let cross_bank = [
            ConcurrentPortAccess {
                port_id: 0,
                addr: 32_768 - 32,
                access_bytes: 64,
            },
            ConcurrentPortAccess {
                port_id: 1,
                addr: 32_768 + 128,
                access_bytes: 32,
            },
        ];
        assert_eq!(
            check_memory_tile_bank_conflicts(mem_geom, &cross_bank),
            Err(ConformanceError::BankConflict {
                port_a: 0,
                port_b: 1,
                bank_id: 1,
            })
        );
    }

    #[test]
    fn vector_kernel_alignment_256b_and_512b() {
        let region = SramRegion {
            offset: 128,
            size: 1024,
        };
        assert_eq!(
            validate_vector_access(region, 64, 512, XDNA2_AIE2P_SPEC.vector_wide_align_bytes),
            Ok(128 + 64 + 512)
        );
        // Unaligned effective address (128 + 16 = 144, not 32-byte aligned)
        assert_eq!(
            validate_vector_access(region, 16, 32, XDNA2_AIE2P_SPEC.vector_min_align_bytes),
            Err(ConformanceError::Sram(SramError::UnalignedOffset {
                offset: 144,
                align: 32,
            }))
        );
        // Non-multiple vector byte length
        assert_eq!(
            validate_vector_access(region, 0, 48, XDNA2_AIE2P_SPEC.vector_min_align_bytes),
            Err(ConformanceError::UnalignedVectorLength {
                length_bytes: 48,
                vector_align: 32,
            })
        );
        // Out of region bounds
        assert_eq!(
            validate_vector_access(region, 960, 128, XDNA2_AIE2P_SPEC.vector_wide_align_bytes),
            Err(ConformanceError::VectorOutOfRegionBounds {
                access_end: 128 + 960 + 128,
                region_end: 128 + 1024,
            })
        );
        // Exact region boundary succeeds
        assert_eq!(
            validate_vector_access(region, 960, 64, XDNA2_AIE2P_SPEC.vector_wide_align_bytes),
            Ok(128 + 1024)
        );
        // Zero length, invalid alignment, zero-size region, and overflow fail closed
        assert_eq!(
            validate_vector_access(region, 0, 0, 64),
            Err(ConformanceError::UnalignedVectorLength {
                length_bytes: 0,
                vector_align: 64,
            })
        );
        assert_eq!(
            validate_vector_access(region, 0, 64, 48),
            Err(ConformanceError::Sram(SramError::InvalidAlignment { align: 48 }))
        );
        assert_eq!(
            validate_vector_access(SramRegion { offset: 0, size: 0 }, 0, 64, 64),
            Err(ConformanceError::Sram(SramError::ZeroSize))
        );
        assert_eq!(
            validate_vector_access(region, u64::MAX, 64, 64),
            Err(ConformanceError::ArithmeticOverflow)
        );
    }

    #[test]
    fn dma_4d_bd_boundary_and_overflow_checks() {
        let region = SramRegion {
            offset: 64,
            size: 256,
        };
        // Zero-stride broadcast (count > 1, stride = 0) is legal and touches only elem_bytes
        let broadcast_bd = DmaBufferDescriptor {
            region,
            base_offset_in_region: 0,
            elem_bytes: 16,
            dims: [
                DmaDim { count: 16, stride_elems: 0 },
                DmaDim { count: 1, stride_elems: 0 },
                DmaDim { count: 1, stride_elems: 0 },
                DmaDim { count: 1, stride_elems: 0 },
            ],
            dma_align_bytes: XDNA2_AIE2P_SPEC.dma_stream_align_bytes,
        };
        assert_eq!(validate_dma_bd_bounds(&broadcast_bd), Ok(80));

        // Exact region end fit (16 beats x 16 B = 256 B -> 64 + 256 = 320)
        let exact_bd = DmaBufferDescriptor {
            dims: [
                DmaDim { count: 16, stride_elems: 1 },
                DmaDim { count: 1, stride_elems: 0 },
                DmaDim { count: 1, stride_elems: 0 },
                DmaDim { count: 1, stride_elems: 0 },
            ],
            ..broadcast_bd
        };
        assert_eq!(validate_dma_bd_bounds(&exact_bd), Ok(320));

        // Zero elem_bytes, zero dim count, unaligned base, invalid align, and overflow
        assert_eq!(
            validate_dma_bd_bounds(&DmaBufferDescriptor { elem_bytes: 0, ..exact_bd }),
            Err(ConformanceError::ZeroElementSize)
        );
        assert_eq!(
            validate_dma_bd_bounds(&DmaBufferDescriptor {
                dims: [
                    DmaDim { count: 1, stride_elems: 0 },
                    DmaDim { count: 0, stride_elems: 0 },
                    DmaDim { count: 1, stride_elems: 0 },
                    DmaDim { count: 1, stride_elems: 0 },
                ],
                ..exact_bd
            }),
            Err(ConformanceError::ZeroDimensionCount { dim_index: 1 })
        );
        assert_eq!(
            validate_dma_bd_bounds(&DmaBufferDescriptor {
                base_offset_in_region: 4,
                ..exact_bd
            }),
            Err(ConformanceError::UnalignedDmaBase { addr: 68, align: 16 })
        );
        assert_eq!(
            validate_dma_bd_bounds(&DmaBufferDescriptor {
                dma_align_bytes: 3,
                ..exact_bd
            }),
            Err(ConformanceError::Sram(SramError::InvalidAlignment { align: 3 }))
        );
        assert_eq!(
            validate_dma_bd_bounds(&DmaBufferDescriptor {
                dims: [
                    DmaDim { count: u64::MAX, stride_elems: 1 },
                    DmaDim { count: 1, stride_elems: 0 },
                    DmaDim { count: 1, stride_elems: 0 },
                    DmaDim { count: 1, stride_elems: 0 },
                ],
                ..exact_bd
            }),
            Err(ConformanceError::ArithmeticOverflow)
        );
    }

    #[test]
    fn lifetimes_and_compute_tile_bank_boundaries() {
        // Concurrent reads on same region are race-free
        let concurrent_reads = [
            BufferLifetimeAccess {
                region_index: 0,
                start_epoch: 0,
                end_epoch: 2,
                kind: BufferAccessKind::KernelRead,
                lock_id: None,
            },
            BufferLifetimeAccess {
                region_index: 0,
                start_epoch: 1,
                end_epoch: 3,
                kind: BufferAccessKind::TileDmaRead,
                lock_id: Some(1),
            },
        ];
        assert_eq!(validate_buffer_lifetimes(1, &concurrent_reads), Ok(()));
        assert_eq!(validate_buffer_lifetimes(0, &[]), Ok(()));

        // Invalid epoch window (start == end) and out-of-bounds region_index
        assert_eq!(
            validate_buffer_lifetimes(
                1,
                &[BufferLifetimeAccess {
                    region_index: 0,
                    start_epoch: 2,
                    end_epoch: 2,
                    kind: BufferAccessKind::KernelRead,
                    lock_id: None,
                }]
            ),
            Err(ConformanceError::InvalidEpochWindow { access_index: 0 })
        );
        assert_eq!(
            validate_buffer_lifetimes(
                1,
                &[BufferLifetimeAccess {
                    region_index: 1,
                    start_epoch: 0,
                    end_epoch: 1,
                    kind: BufferAccessKind::KernelRead,
                    lock_id: None,
                }]
            ),
            Err(ConformanceError::RegionIndexOutOfBounds {
                access_index: 0,
                region_index: 1,
                num_regions: 1,
            })
        );

        // ComputeTile (8 x 8 KiB) bank-free vs bank-0 conflict vs wrap-around conflict
        let ct = BankGeometry::xdna2_compute_tile();
        let ct_clean = [
            ConcurrentPortAccess { port_id: 0, addr: 0, access_bytes: 64 },
            ConcurrentPortAccess { port_id: 1, addr: 8_192, access_bytes: 64 },
            ConcurrentPortAccess { port_id: 2, addr: 16_384, access_bytes: 64 },
            ConcurrentPortAccess { port_id: 3, addr: 24_576, access_bytes: 64 },
        ];
        assert_eq!(check_memory_tile_bank_conflicts(ct, &ct_clean), Ok(()));

        // Bank wrap-around: addr 0 (bank 0) collides with addr 65_536 (bank 8 % 8 == 0)
        let ct_wrap = [
            ConcurrentPortAccess { port_id: 0, addr: 0, access_bytes: 64 },
            ConcurrentPortAccess { port_id: 1, addr: 65_536, access_bytes: 64 },
        ];
        assert_eq!(
            check_memory_tile_bank_conflicts(ct, &ct_wrap),
            Err(ConformanceError::BankConflict {
                port_a: 0,
                port_b: 1,
                bank_id: 0,
            })
        );

        // Invalid bank geometry, zero access bytes, and address overflow
        assert_eq!(
            check_memory_tile_bank_conflicts(
                BankGeometry { bank_size_bytes: 8_192, num_banks: 65 },
                &[]
            ),
            Err(ConformanceError::InvalidBankGeometry)
        );
        assert_eq!(
            check_memory_tile_bank_conflicts(
                ct,
                &[ConcurrentPortAccess { port_id: 7, addr: 0, access_bytes: 0 }]
            ),
            Err(ConformanceError::ZeroAccessBytes { port_id: 7 })
        );
        assert_eq!(
            check_memory_tile_bank_conflicts(
                ct,
                &[ConcurrentPortAccess { port_id: 7, addr: u64::MAX, access_bytes: 2 }]
            ),
            Err(ConformanceError::ArithmeticOverflow)
        );
    }
}
