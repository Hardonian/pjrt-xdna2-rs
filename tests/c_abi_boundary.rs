// SPDX-License-Identifier: Apache-2.0
//! Host C-ABI boundary tests (runnable under both `cargo test` and `cargo miri test`).
//!
//! Covers null checks, alignment checks, truncated `struct_size` prefix reads,
//! slice length overflow (`isize::MAX`), pointer aliasing / overlap, lifetime/drop
//! double-release guards, and equivalence with `xdna2-sram-kernel`.

use core::mem::{align_of, size_of};
use core::ptr;

use pjrt_xdna2_rs::c_abi::{
    buffer_init_raw, buffer_release_raw, check_byte_ranges_disjoint, checked_slice_byte_len,
    next_aligned_region_raw, pjrt_xdna2_buffer_init, pjrt_xdna2_buffer_release,
    pjrt_xdna2_next_aligned_region, pjrt_xdna2_validate_partition, pjrt_xdna2_verify_handshake,
    validate_partition_raw, verify_handshake_raw, CAbiError, PjrtApiVersionC, PjrtHandshakeArgs,
    PjrtNextRegionArgs, PjrtOwnedBufferHandle, PjrtSramPartitionArgs, PjrtSramRegionC,
    PjrtStatusCode,
};
use pjrt_xdna2_rs::sram_partition::{validate_partition, SramError, SramRegion};

#[repr(C)]
struct TruncatedPrefix {
    struct_size: usize,
}

#[repr(C, align(16))]
struct UnalignedScratch([u8; 256]);

#[test]
fn handshake_null_misaligned_truncated_and_valid() {
    // 1. Null pointer rejected fail-closed
    assert_eq!(
        unsafe { verify_handshake_raw(ptr::null()) },
        Err(CAbiError::NullPointer)
    );
    assert_eq!(
        unsafe { pjrt_xdna2_verify_handshake(ptr::null()) },
        PjrtStatusCode::InvalidArgument as i32
    );

    // 2. Misaligned pointer rejected without dereference (Miri-checked)
    let scratch = UnalignedScratch([0u8; 256]);
    let misaligned = unsafe { scratch.0.as_ptr().add(1) }.cast::<PjrtHandshakeArgs>();
    assert_eq!(
        unsafe { verify_handshake_raw(misaligned) },
        Err(CAbiError::MisalignedPointer {
            required_align: align_of::<PjrtHandshakeArgs>(),
        })
    );

    // 3. Truncated caller buffer containing ONLY `struct_size` (must not read OOB under Miri!)
    let small = TruncatedPrefix {
        struct_size: size_of::<TruncatedPrefix>(),
    };
    let small_ptr = (&small as *const TruncatedPrefix).cast::<PjrtHandshakeArgs>();
    assert_eq!(
        unsafe { verify_handshake_raw(small_ptr) },
        Err(CAbiError::StructSizeTooSmall {
            expected: size_of::<PjrtHandshakeArgs>(),
            actual: size_of::<TruncatedPrefix>(),
        })
    );

    // 4. Valid handshake succeeds
    let valid = PjrtHandshakeArgs {
        struct_size: size_of::<PjrtHandshakeArgs>(),
        host_version: PjrtApiVersionC {
            struct_size: size_of::<PjrtApiVersionC>(),
            extension_start: ptr::null_mut(),
            major_version: 0,
            minor_version: 56,
        },
        plugin_major: 0,
        plugin_min_minor: 50,
    };
    assert_eq!(
        unsafe { pjrt_xdna2_verify_handshake(&valid) },
        PjrtStatusCode::Ok as i32
    );

    // 5. Nested version struct_size too small fails closed
    let mut bad_nested = valid;
    bad_nested.host_version.struct_size = 4;
    assert_eq!(
        unsafe { pjrt_xdna2_verify_handshake(&bad_nested) },
        PjrtStatusCode::InvalidArgument as i32
    );

    // 6. Major version mismatch returns Unimplemented
    let mut bad_major = valid;
    bad_major.host_version.major_version = 99;
    assert_eq!(
        unsafe { pjrt_xdna2_verify_handshake(&bad_major) },
        PjrtStatusCode::Unimplemented as i32
    );
}

#[test]
fn validate_partition_null_empty_misaligned_overflow_and_aliasing() {
    // 1. Null args rejected
    assert_eq!(
        unsafe { pjrt_xdna2_validate_partition(ptr::null()) },
        PjrtStatusCode::InvalidArgument as i32
    );

    // 2. Truncated struct_size prefix rejected without OOB read under Miri
    let small = TruncatedPrefix {
        struct_size: size_of::<usize>(),
    };
    assert_eq!(
        unsafe { validate_partition_raw((&small as *const TruncatedPrefix).cast()) },
        Err(CAbiError::StructSizeTooSmall {
            expected: size_of::<PjrtSramPartitionArgs>(),
            actual: size_of::<usize>(),
        })
    );

    // 3. Empty slice with NULL regions pointer succeeds cleanly (no UB in from_raw_parts)
    let mut total: u64 = 999;
    let empty_args = PjrtSramPartitionArgs {
        struct_size: size_of::<PjrtSramPartitionArgs>(),
        regions: ptr::null(),
        num_regions: 0,
        align: 64,
        sram_limit: 65_536,
        out_total_bytes: &mut total,
    };
    assert_eq!(
        unsafe { pjrt_xdna2_validate_partition(&empty_args) },
        PjrtStatusCode::Ok as i32
    );
    assert_eq!(total, 0);

    // 4. Non-empty slice with NULL regions pointer fails closed
    let null_regions_args = PjrtSramPartitionArgs {
        num_regions: 1,
        ..empty_args
    };
    assert_eq!(
        unsafe { validate_partition_raw(&null_regions_args) },
        Err(CAbiError::NullPointer)
    );

    // 5. Slice byte length > isize::MAX fails closed before slice construction
    let regions = [PjrtSramRegionC {
        offset: 0,
        size: 64,
    }];
    let overflow_len = (isize::MAX as usize) / size_of::<PjrtSramRegionC>() + 1;
    assert!(checked_slice_byte_len::<PjrtSramRegionC>(overflow_len).is_err());
    let overflow_args = PjrtSramPartitionArgs {
        struct_size: size_of::<PjrtSramPartitionArgs>(),
        regions: regions.as_ptr(),
        num_regions: overflow_len,
        align: 64,
        sram_limit: 65_536,
        out_total_bytes: &mut total,
    };
    assert_eq!(
        unsafe { validate_partition_raw(&overflow_args) },
        Err(CAbiError::SliceLengthOverflow {
            len: overflow_len,
            elem_size: size_of::<PjrtSramRegionC>(),
        })
    );

    // 6. Misaligned regions pointer fails closed before dereference
    let scratch = UnalignedScratch([0u8; 256]);
    let bad_regions_ptr = unsafe { scratch.0.as_ptr().add(1) }.cast::<PjrtSramRegionC>();
    let misaligned_regions_args = PjrtSramPartitionArgs {
        struct_size: size_of::<PjrtSramPartitionArgs>(),
        regions: bad_regions_ptr,
        num_regions: 1,
        align: 64,
        sram_limit: 65_536,
        out_total_bytes: &mut total,
    };
    assert_eq!(
        unsafe { validate_partition_raw(&misaligned_regions_args) },
        Err(CAbiError::MisalignedPointer {
            required_align: align_of::<PjrtSramRegionC>(),
        })
    );

    // 7. Aliasing: out_total_bytes pointing into regions buffer is rejected before write
    let mut aliased_regions = [PjrtSramRegionC {
        offset: 0,
        size: 64,
    }];
    let aliased_out = (&mut aliased_regions[0].offset) as *mut u64;
    let aliased_args = PjrtSramPartitionArgs {
        struct_size: size_of::<PjrtSramPartitionArgs>(),
        regions: aliased_regions.as_ptr(),
        num_regions: 1,
        align: 64,
        sram_limit: 65_536,
        out_total_bytes: aliased_out,
    };
    assert_eq!(
        unsafe { validate_partition_raw(&aliased_args) },
        Err(CAbiError::AliasedPointers)
    );

    // 8. Aliasing: out_total_bytes pointing inside args struct itself is rejected
    let mut self_alias_args = PjrtSramPartitionArgs {
        struct_size: size_of::<PjrtSramPartitionArgs>(),
        regions: regions.as_ptr(),
        num_regions: 1,
        align: 64,
        sram_limit: 65_536,
        out_total_bytes: ptr::null_mut(),
    };
    self_alias_args.out_total_bytes = (&mut self_alias_args.align) as *mut u64;
    assert_eq!(
        unsafe { validate_partition_raw(&self_alias_args) },
        Err(CAbiError::AliasedPointers)
    );
}

#[test]
fn validate_partition_matches_kernel_small_and_streaming_paths() {
    // Small path (<= 64 regions, direct kernel delegation)
    let c_small = [
        PjrtSramRegionC {
            offset: 0,
            size: 1024,
        },
        PjrtSramRegionC {
            offset: 1024,
            size: 2048,
        },
        PjrtSramRegionC {
            offset: 4096,
            size: 512,
        },
    ];
    let k_small: [SramRegion; 3] = [
        c_small[0].to_kernel(),
        c_small[1].to_kernel(),
        c_small[2].to_kernel(),
    ];
    let mut out_total = 0u64;
    let args = PjrtSramPartitionArgs {
        struct_size: size_of::<PjrtSramPartitionArgs>(),
        regions: c_small.as_ptr(),
        num_regions: c_small.len(),
        align: 64,
        sram_limit: 65_536,
        out_total_bytes: &mut out_total,
    };
    assert_eq!(
        unsafe { pjrt_xdna2_validate_partition(&args) },
        PjrtStatusCode::Ok as i32
    );
    assert_eq!(Ok(out_total), validate_partition(&k_small, 64, 65_536));

    // Streaming path (> 64 regions, e.g., 72 regions on 512 KiB mem-tile)
    let mut c_large = [PjrtSramRegionC { offset: 0, size: 0 }; 72];
    let mut k_large = [SramRegion { offset: 0, size: 0 }; 72];
    for i in 0..72usize {
        let off = (i as u64) * 512;
        c_large[i] = PjrtSramRegionC {
            offset: off,
            size: 256,
        };
        k_large[i] = c_large[i].to_kernel();
    }
    let mut out_large = 0u64;
    let large_args = PjrtSramPartitionArgs {
        struct_size: size_of::<PjrtSramPartitionArgs>(),
        regions: c_large.as_ptr(),
        num_regions: c_large.len(),
        align: 64,
        sram_limit: 524_288,
        out_total_bytes: &mut out_large,
    };
    assert_eq!(
        unsafe { pjrt_xdna2_validate_partition(&large_args) },
        PjrtStatusCode::Ok as i32
    );
    assert_eq!(Ok(out_large), validate_partition(&k_large, 64, 524_288));

    // Introduce overlap in streaming path and verify exact error parity
    c_large[71] = PjrtSramRegionC {
        offset: 0,
        size: 128,
    };
    let overlap_args = PjrtSramPartitionArgs {
        regions: c_large.as_ptr(),
        ..large_args
    };
    assert_eq!(
        unsafe { validate_partition_raw(&overlap_args) },
        Err(CAbiError::Sram(SramError::OverlappingRegions {
            first_index: 0,
            second_index: 71,
        }))
    );
}

#[test]
fn next_aligned_region_aliasing_bounds_and_overflow() {
    let mut out_region = PjrtSramRegionC { offset: 0, size: 0 };
    let mut out_next: u64 = 0;

    // 1. Valid allocation
    let args = PjrtNextRegionArgs {
        struct_size: size_of::<PjrtNextRegionArgs>(),
        cursor: 100,
        size: 256,
        align: 64,
        sram_limit: 65_536,
        out_region: &mut out_region,
        out_next_cursor: &mut out_next,
    };
    assert_eq!(
        unsafe { pjrt_xdna2_next_aligned_region(&args) },
        PjrtStatusCode::Ok as i32
    );
    assert_eq!(
        out_region,
        PjrtSramRegionC {
            offset: 128,
            size: 256,
        }
    );
    assert_eq!(out_next, 384);

    // 2. Aliasing between out_region and out_next_cursor fails closed
    let mut shared = PjrtSramRegionC { offset: 0, size: 0 };
    let shared_cursor_ptr = (&mut shared.size) as *mut u64;
    let alias_args = PjrtNextRegionArgs {
        struct_size: size_of::<PjrtNextRegionArgs>(),
        cursor: 0,
        size: 64,
        align: 64,
        sram_limit: 65_536,
        out_region: &mut shared,
        out_next_cursor: shared_cursor_ptr,
    };
    assert_eq!(
        unsafe { next_aligned_region_raw(&alias_args) },
        Err(CAbiError::AliasedPointers)
    );

    // 3. Capacity exceeded maps to ResourceExhausted
    let oom_args = PjrtNextRegionArgs {
        cursor: 65_500,
        size: 128,
        ..args
    };
    assert_eq!(
        unsafe { pjrt_xdna2_next_aligned_region(&oom_args) },
        PjrtStatusCode::ResourceExhausted as i32
    );

    // 4. Overflow maps to OutOfRange
    let overflow_args = PjrtNextRegionArgs {
        cursor: u64::MAX - 16,
        size: 64,
        align: 1,
        sram_limit: u64::MAX,
        ..args
    };
    assert_eq!(
        unsafe { pjrt_xdna2_next_aligned_region(&overflow_args) },
        PjrtStatusCode::OutOfRange as i32
    );
}

#[test]
fn owned_buffer_handle_lifetime_and_double_release_guard() {
    // 1. Null and misaligned handles rejected
    assert_eq!(
        unsafe { buffer_init_raw(ptr::null_mut(), 0, 64) },
        Err(CAbiError::NullPointer)
    );
    assert_eq!(
        unsafe { buffer_release_raw(ptr::null_mut()) },
        Err(CAbiError::NullPointer)
    );

    // 2. Zero-size and overflow rejected on init
    let mut handle = PjrtOwnedBufferHandle {
        magic: 0,
        state: 0,
        offset: 0,
        size: 0,
    };
    assert_eq!(
        unsafe { pjrt_xdna2_buffer_init(&mut handle, 0, 0) },
        PjrtStatusCode::InvalidArgument as i32
    );
    assert_eq!(
        unsafe { pjrt_xdna2_buffer_init(&mut handle, u64::MAX - 8, 64) },
        PjrtStatusCode::OutOfRange as i32
    );

    // 3. Release of uninitialized / invalid-magic handle rejected
    assert_eq!(
        unsafe { pjrt_xdna2_buffer_release(&mut handle) },
        PjrtStatusCode::FailedPrecondition as i32
    );

    // 4. Valid init -> single release -> double release rejected
    assert_eq!(
        unsafe { pjrt_xdna2_buffer_init(&mut handle, 1024, 4096) },
        PjrtStatusCode::Ok as i32
    );
    assert_eq!(
        unsafe { pjrt_xdna2_buffer_release(&mut handle) },
        PjrtStatusCode::Ok as i32
    );
    assert_eq!(handle.offset, 0);
    assert_eq!(handle.size, 0);
    assert_eq!(
        unsafe { pjrt_xdna2_buffer_release(&mut handle) },
        PjrtStatusCode::FailedPrecondition as i32
    );
}

#[test]
fn byte_range_disjointness_overflow_checks() {
    assert_eq!(check_byte_ranges_disjoint(0x1000, 64, 0x1040, 64), Ok(()));
    assert_eq!(
        check_byte_ranges_disjoint(0x1000, 64, 0x103f, 64),
        Err(CAbiError::AliasedPointers)
    );
    assert_eq!(
        check_byte_ranges_disjoint(usize::MAX - 8, 16, 0x1000, 16),
        Err(CAbiError::AddressRangeOverflow)
    );
}
