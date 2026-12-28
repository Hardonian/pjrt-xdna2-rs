// SPDX-License-Identifier: Apache-2.0
//! Pure safe `#![no_std]` SRAM partitioning, alignment, and capacity-check kernel.
//!
//! Designed for direct Charon -> Aeneas -> Lean 4 translation:
//! - `#![no_std]` and `#![forbid(unsafe_code)]`
//! - Zero FFI, zero concurrency, zero closures/iterators, zero labeled nested loops
//! - Zero generic `&mut` instantiations (pure value & shared-slice inputs)
//! - Checked arithmetic throughout (no wrapping or panicking overflow)

#![no_std]
#![forbid(unsafe_code)]

/// Half-open SRAM byte region `[offset, offset + size)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SramRegion {
    pub offset: u64,
    pub size: u64,
}

/// Fail-closed validation errors for SRAM partitioning and alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SramError {
    ZeroSize,
    InvalidAlignment { align: u64 },
    UnalignedOffset { offset: u64, align: u64 },
    ArithmeticOverflow,
    CapacityExceeded { required: u64, limit: u64 },
    OverlappingRegions { first_index: usize, second_index: usize },
}

/// Returns true iff `align` is a non-zero power of two.
pub fn is_valid_alignment(align: u64) -> bool {
    align > 0 && (align & (align - 1)) == 0
}

/// Computes the exclusive end offset `offset + size`, rejecting zero-size regions and overflow.
pub fn region_end(region: SramRegion) -> Result<u64, SramError> {
    if region.size == 0 {
        return Err(SramError::ZeroSize);
    }
    match region.offset.checked_add(region.size) {
        Some(end) => Ok(end),
        None => Err(SramError::ArithmeticOverflow),
    }
}

/// Rounds `value` up to the next multiple of `align` without overflow.
pub fn align_up(value: u64, align: u64) -> Result<u64, SramError> {
    if !is_valid_alignment(align) {
        return Err(SramError::InvalidAlignment { align });
    }
    let rem = value % align;
    if rem == 0 {
        return Ok(value);
    }
    let pad = align - rem;
    match value.checked_add(pad) {
        Some(aligned) => Ok(aligned),
        None => Err(SramError::ArithmeticOverflow),
    }
}

/// Verifies `align` is valid and `offset % align == 0`.
pub fn check_aligned(offset: u64, align: u64) -> Result<(), SramError> {
    if !is_valid_alignment(align) {
        return Err(SramError::InvalidAlignment { align });
    }
    if offset % align != 0 {
        return Err(SramError::UnalignedOffset { offset, align });
    }
    Ok(())
}

/// Returns `Ok(true)` iff half-open intervals `[a.offset, a_end)` and `[b.offset, b_end)` do not overlap.
pub fn regions_disjoint(a: SramRegion, b: SramRegion) -> Result<bool, SramError> {
    let a_end = region_end(a)?;
    let b_end = region_end(b)?;
    Ok(a_end <= b.offset || b_end <= a.offset)
}

/// Checks that `regions[base_idx]` is valid and disjoint from every subsequent region `regions[j]` (`j > base_idx`).
fn check_disjoint_after(regions: &[SramRegion], base_idx: usize) -> Result<(), SramError> {
    let a = regions[base_idx];
    // Validate `a` even when `base_idx` is the last (or only) element in `regions`.
    let _ = region_end(a)?;
    let mut j = base_idx + 1;
    while j < regions.len() {
        let disjoint = regions_disjoint(a, regions[j])?;
        if !disjoint {
            return Err(SramError::OverlappingRegions {
                first_index: base_idx,
                second_index: j,
            });
        }
        j += 1;
    }
    Ok(())
}

/// Checks pairwise disjointness across all regions without nested loops.
pub fn check_all_disjoint(regions: &[SramRegion]) -> Result<(), SramError> {
    let mut i = 0;
    while i < regions.len() {
        check_disjoint_after(regions, i)?;
        i += 1;
    }
    Ok(())
}

/// Allocates the next aligned SRAM region starting at or after `cursor`, enforcing `end <= sram_limit`.
pub fn next_aligned_region(
    cursor: u64,
    size: u64,
    align: u64,
    sram_limit: u64,
) -> Result<(SramRegion, u64), SramError> {
    if size == 0 {
        return Err(SramError::ZeroSize);
    }
    let offset = align_up(cursor, align)?;
    let end = match offset.checked_add(size) {
        Some(v) => v,
        None => return Err(SramError::ArithmeticOverflow),
    };
    if end > sram_limit {
        return Err(SramError::CapacityExceeded {
            required: end,
            limit: sram_limit,
        });
    }
    Ok((SramRegion { offset, size }, end))
}

/// Validates an entire SRAM partition: alignment, non-zero sizes, no overflow,
/// bounds & total capacity `<= sram_limit`, and pairwise disjointness.
/// Returns the total allocated bytes on success.
pub fn validate_partition(
    regions: &[SramRegion],
    align: u64,
    sram_limit: u64,
) -> Result<u64, SramError> {
    if !is_valid_alignment(align) {
        return Err(SramError::InvalidAlignment { align });
    }
    let mut total: u64 = 0;
    let mut i = 0;
    while i < regions.len() {
        let r = regions[i];
        check_aligned(r.offset, align)?;
        let end = region_end(r)?;
        if end > sram_limit {
            return Err(SramError::CapacityExceeded {
                required: end,
                limit: sram_limit,
            });
        }
        total = match total.checked_add(r.size) {
            Some(v) => v,
            None => return Err(SramError::ArithmeticOverflow),
        };
        if total > sram_limit {
            return Err(SramError::CapacityExceeded {
                required: total,
                limit: sram_limit,
            });
        }
        i += 1;
    }
    check_all_disjoint(regions)?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_basics_and_overflow() {
        assert!(is_valid_alignment(1));
        assert!(is_valid_alignment(64));
        assert!(!is_valid_alignment(0));
        assert!(!is_valid_alignment(48));

        assert_eq!(align_up(0, 64), Ok(0));
        assert_eq!(align_up(1, 64), Ok(64));
        assert_eq!(align_up(64, 64), Ok(64));
        assert_eq!(align_up(65, 64), Ok(128));
        assert_eq!(align_up(10, 0), Err(SramError::InvalidAlignment { align: 0 }));
        assert_eq!(align_up(10, 3), Err(SramError::InvalidAlignment { align: 3 }));
        assert_eq!(align_up(u64::MAX, 64), Err(SramError::ArithmeticOverflow));
    }

    #[test]
    fn next_region_sequential_and_bounds() {
        let limit = 65_536; // 64 KiB tile SRAM
        let (r0, c0) = next_aligned_region(0, 100, 64, limit).unwrap();
        assert_eq!(r0, SramRegion { offset: 0, size: 100 });
        assert_eq!(c0, 100);

        let (r1, c1) = next_aligned_region(c0, 256, 64, limit).unwrap();
        assert_eq!(r1, SramRegion { offset: 128, size: 256 });
        assert_eq!(c1, 384);

        assert_eq!(
            next_aligned_region(limit - 32, 64, 64, limit),
            Err(SramError::CapacityExceeded {
                required: limit + 64,
                limit,
            })
        );
        assert_eq!(next_aligned_region(0, 0, 64, limit), Err(SramError::ZeroSize));
        assert_eq!(
            next_aligned_region(u64::MAX - 16, 32, 1, u64::MAX),
            Err(SramError::ArithmeticOverflow)
        );
    }

    #[test]
    fn partition_valid_and_failure_modes() {
        let limit = 4096;
        let valid = [
            SramRegion { offset: 0, size: 1024 },
            SramRegion { offset: 1024, size: 512 },
            SramRegion { offset: 2048, size: 2048 },
        ];
        assert_eq!(validate_partition(&valid, 64, limit), Ok(3584));

        // Overlapping regions
        let overlapping = [
            SramRegion { offset: 0, size: 1024 },
            SramRegion { offset: 512, size: 512 },
        ];
        assert_eq!(
            validate_partition(&overlapping, 64, limit),
            Err(SramError::OverlappingRegions {
                first_index: 0,
                second_index: 1,
            })
        );

        // Unaligned offset
        let unaligned = [SramRegion { offset: 32, size: 64 }];
        assert_eq!(
            validate_partition(&unaligned, 64, limit),
            Err(SramError::UnalignedOffset { offset: 32, align: 64 })
        );

        // Exceeds SRAM limit
        let too_large = [SramRegion { offset: 4032, size: 128 }];
        assert_eq!(
            validate_partition(&too_large, 64, limit),
            Err(SramError::CapacityExceeded {
                required: 4160,
                limit,
            })
        );

        // Overflow on region_end
        let overflow = [SramRegion { offset: u64::MAX - 63, size: 128 }];
        assert_eq!(
            validate_partition(&overflow, 64, u64::MAX),
            Err(SramError::ArithmeticOverflow)
        );
    }

    #[test]
    fn alignment_and_region_end_u64_boundaries() {
        // Largest valid power-of-two u64 alignment (2^63) and invalid neighbors
        let max_pow2 = 1u64 << 63;
        assert!(is_valid_alignment(max_pow2));
        assert!(!is_valid_alignment(max_pow2 + 1));
        assert!(!is_valid_alignment(u64::MAX));

        assert_eq!(align_up(u64::MAX, 1), Ok(u64::MAX));
        assert_eq!(align_up(0, max_pow2), Ok(0));
        assert_eq!(align_up(1, max_pow2), Ok(max_pow2));
        assert_eq!(align_up(max_pow2, max_pow2), Ok(max_pow2));
        assert_eq!(align_up(max_pow2 + 1, max_pow2), Err(SramError::ArithmeticOverflow));

        // Exact 64-byte alignment boundary near u64::MAX (2^64 - 64 is divisible by 64)
        let max_aligned_64 = u64::MAX - 63;
        assert_eq!(align_up(max_aligned_64 - 1, 64), Ok(max_aligned_64));
        assert_eq!(align_up(max_aligned_64, 64), Ok(max_aligned_64));
        assert_eq!(align_up(max_aligned_64 + 1, 64), Err(SramError::ArithmeticOverflow));

        // region_end exact u64::MAX boundary vs overflow vs zero size
        assert_eq!(
            region_end(SramRegion { offset: u64::MAX - 1, size: 1 }),
            Ok(u64::MAX)
        );
        assert_eq!(
            region_end(SramRegion { offset: u64::MAX, size: 1 }),
            Err(SramError::ArithmeticOverflow)
        );
        assert_eq!(
            region_end(SramRegion { offset: 0, size: 0 }),
            Err(SramError::ZeroSize)
        );
        assert_eq!(
            region_end(SramRegion { offset: u64::MAX, size: 0 }),
            Err(SramError::ZeroSize)
        );
    }

    #[test]
    fn disjointness_and_partition_edge_boundaries() {
        // Adjacent touching intervals are disjoint in both orders
        let left = SramRegion { offset: 0, size: 64 };
        let right = SramRegion { offset: 64, size: 64 };
        assert_eq!(regions_disjoint(left, right), Ok(true));
        assert_eq!(regions_disjoint(right, left), Ok(true));

        // 1-byte overlap, containment, and identical regions fail disjointness
        assert_eq!(
            regions_disjoint(
                SramRegion { offset: 0, size: 65 },
                SramRegion { offset: 64, size: 64 }
            ),
            Ok(false)
        );
        assert_eq!(
            regions_disjoint(
                SramRegion { offset: 0, size: 256 },
                SramRegion { offset: 64, size: 64 }
            ),
            Ok(false)
        );
        assert_eq!(regions_disjoint(left, left), Ok(false));

        // Single-element check_all_disjoint MUST fail closed on zero-size and overflow
        assert_eq!(check_all_disjoint(&[]), Ok(()));
        assert_eq!(check_all_disjoint(&[left]), Ok(()));
        assert_eq!(
            check_all_disjoint(&[SramRegion { offset: 0, size: 0 }]),
            Err(SramError::ZeroSize)
        );
        assert_eq!(
            check_all_disjoint(&[SramRegion { offset: u64::MAX, size: 1 }]),
            Err(SramError::ArithmeticOverflow)
        );

        // Empty partition with valid vs invalid alignment and zero SRAM limit
        assert_eq!(validate_partition(&[], 64, 0), Ok(0));
        assert_eq!(
            validate_partition(&[], 0, 65_536),
            Err(SramError::InvalidAlignment { align: 0 })
        );

        // Exact 64 KiB Compute Tile & 512 KiB MemTile boundary fills (including unsorted order)
        let full_compute = [
            SramRegion { offset: 32_768, size: 32_768 },
            SramRegion { offset: 0, size: 16_384 },
            SramRegion { offset: 16_384, size: 16_384 },
        ];
        assert_eq!(validate_partition(&full_compute, 64, 65_536), Ok(65_536));

        let full_mem_tile = [
            SramRegion { offset: 262_144, size: 262_144 },
            SramRegion { offset: 0, size: 262_144 },
        ];
        assert_eq!(validate_partition(&full_mem_tile, 32_768, 524_288), Ok(524_288));

        // Duplicate identical regions fitting inside limit must fail overlap check
        let dup = [left, left];
        assert_eq!(
            validate_partition(&dup, 64, 65_536),
            Err(SramError::OverlappingRegions {
                first_index: 0,
                second_index: 1,
            })
        );

        // Exact fit on next_aligned_region and cursor > limit / align_up overflow
        assert_eq!(
            next_aligned_region(65_536 - 64, 64, 64, 65_536),
            Ok((SramRegion { offset: 65_472, size: 64 }, 65_536))
        );
        assert_eq!(
            next_aligned_region(65_536 + 64, 64, 64, 65_536),
            Err(SramError::CapacityExceeded {
                required: 65_664,
                limit: 65_536,
            })
        );
        assert_eq!(
            next_aligned_region(u64::MAX, 64, 64, u64::MAX),
            Err(SramError::ArithmeticOverflow)
        );
        assert_eq!(
            next_aligned_region(0, 64, 64, 0),
            Err(SramError::CapacityExceeded {
                required: 64,
                limit: 0,
            })
        );
    }
}
