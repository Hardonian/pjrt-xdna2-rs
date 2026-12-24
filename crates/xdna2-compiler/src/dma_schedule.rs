// SPDX-License-Identifier: Apache-2.0
//! Pass 5: 4D DMA Buffer Descriptor & ping-pong lock-step schedule synthesis + validation.

use pjrt_xdna2_rs::xdna2_conformance::{
    validate_buffer_lifetimes, validate_dma_bd_bounds, BufferAccessKind, BufferLifetimeAccess,
    ConformanceError, DmaBufferDescriptor, DmaDim, XDNA2_AIE2P_SPEC,
};

use crate::sram_alloc::VerifiedSramAllocation;

/// Validated DMA and ping-pong lock-step schedule for a tile execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedDmaSchedule {
    pub descriptors: Vec<(String, DmaBufferDescriptor, u64)>,
    pub lifetime_accesses: Vec<BufferLifetimeAccess>,
}

/// Synthesizes 4D DMA Buffer Descriptors and ping-pong double-buffered lock-step
/// epochs for the allocated compute-tile SRAM slots, validating every BD and epoch
/// fail-closed against `pjrt_xdna2_rs::xdna2_conformance`.
pub fn build_and_verify_dma_schedule(
    alloc: &VerifiedSramAllocation,
) -> Result<VerifiedDmaSchedule, ConformanceError> {
    let dma_align = XDNA2_AIE2P_SPEC.dma_stream_align_bytes; // 16 B (128-bit AXI-Stream)
    let elem_bytes = dma_align; // 16-byte stream beats
    let mut descriptors = Vec::with_capacity(alloc.compute_tile_slots.len());

    for slot in &alloc.compute_tile_slots {
        let beats = (slot.region.size / elem_bytes).max(1);
        let bd = DmaBufferDescriptor {
            region: slot.region,
            base_offset_in_region: 0,
            elem_bytes,
            dims: [
                DmaDim {
                    count: beats,
                    stride_elems: 1,
                },
                DmaDim {
                    count: 1,
                    stride_elems: 0,
                },
                DmaDim {
                    count: 1,
                    stride_elems: 0,
                },
                DmaDim {
                    count: 1,
                    stride_elems: 0,
                },
            ],
            dma_align_bytes: dma_align,
        };
        let max_end = validate_dma_bd_bounds(&bd)?;
        descriptors.push((slot.name.clone(), bd, max_end));
    }

    // Ping-pong double-buffered schedule across slots:
    // 0 = in_ping, 1 = in_pong, 2 = out_ping, 3 = out_pong
    // Epoch [0,1): HostDMA -> in_ping (lock 0)
    // Epoch [1,2): Kernel reads in_ping, writes out_ping | HostDMA -> in_pong (lock 1)
    // Epoch [2,3): TileDMA drains out_ping (lock 2) | Kernel reads in_pong, writes out_pong | HostDMA -> in_ping (lock 0)
    // Epoch [3,4): TileDMA drains out_pong (lock 3)
    let lifetime_accesses = vec![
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
            region_index: 2,
            start_epoch: 1,
            end_epoch: 2,
            kind: BufferAccessKind::KernelWrite,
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
            region_index: 2,
            start_epoch: 2,
            end_epoch: 3,
            kind: BufferAccessKind::TileDmaRead,
            lock_id: Some(2),
        },
        BufferLifetimeAccess {
            region_index: 1,
            start_epoch: 2,
            end_epoch: 3,
            kind: BufferAccessKind::KernelRead,
            lock_id: None,
        },
        BufferLifetimeAccess {
            region_index: 3,
            start_epoch: 2,
            end_epoch: 3,
            kind: BufferAccessKind::KernelWrite,
            lock_id: None,
        },
        BufferLifetimeAccess {
            region_index: 0,
            start_epoch: 2,
            end_epoch: 3,
            kind: BufferAccessKind::HostDmaWrite,
            lock_id: Some(0),
        },
        BufferLifetimeAccess {
            region_index: 3,
            start_epoch: 3,
            end_epoch: 4,
            kind: BufferAccessKind::TileDmaRead,
            lock_id: Some(3),
        },
    ];

    validate_buffer_lifetimes(alloc.compute_tile_slots.len(), &lifetime_accesses)?;

    Ok(VerifiedDmaSchedule {
        descriptors,
        lifetime_accesses,
    })
}
