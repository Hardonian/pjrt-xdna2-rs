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

/// Checks that `regions[base_idx]` is disjoint from every subsequent region `regions[j]` (`j > base_idx`).
fn check_disjoint_after(regions: &[SramRegion], base_idx: usize) -> Result<(), SramError> {
    let a = regions[base_idx];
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
}
