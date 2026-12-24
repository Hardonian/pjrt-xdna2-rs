// SPDX-License-Identifier: Apache-2.0
//! Fail-closed PJRT C-ABI boundary shims and raw-pointer invariant guards.
//!
//! This module isolates every `unsafe` block and `extern "C"` entrypoint in the
//! root crate outside the Aeneas/Kraken-verified `xdna2-sram-kernel` crate.
//!
//! All `extern "C"` functions here are `#![no_std]`, panic-free (no unwinding
//! across FFI), strict-provenance compatible (verified under Miri), and never
//! transmute `#[repr(C)]` types to `#[repr(Rust)]` kernel types.

use core::ffi::c_void;
use core::mem::{align_of, size_of};
use core::ptr;
use core::slice;

use crate::abi_guard::{verify_pjrt_handshake, AbiGuardError, PjrtApiVersion};
use xdna2_sram_kernel::{
    check_aligned, is_valid_alignment, next_aligned_region, region_end, regions_disjoint,
    validate_partition, SramError, SramRegion,
};

/// OpenXLA PJRT-compatible numeric status codes returned across `extern "C"`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PjrtStatusCode {
    Ok = 0,
    InvalidArgument = 3,
    ResourceExhausted = 8,
    FailedPrecondition = 9,
    OutOfRange = 11,
    Unimplemented = 12,
    Internal = 13,
}

/// Structured boundary validation failure before/during C-ABI marshalling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CAbiError {
    NullPointer,
    MisalignedPointer { required_align: usize },
    StructSizeTooSmall { expected: usize, actual: usize },
    SliceLengthOverflow { len: usize, elem_size: usize },
    AddressRangeOverflow,
    AliasedPointers,
    InvalidHandleState,
    Handshake(AbiGuardError),
    Sram(SramError),
}

impl CAbiError {
    pub const fn to_status_code(self) -> PjrtStatusCode {
        match self {
            CAbiError::NullPointer
            | CAbiError::MisalignedPointer { .. }
            | CAbiError::StructSizeTooSmall { .. }
            | CAbiError::SliceLengthOverflow { .. }
            | CAbiError::AddressRangeOverflow
            | CAbiError::AliasedPointers => PjrtStatusCode::InvalidArgument,
            CAbiError::InvalidHandleState => PjrtStatusCode::FailedPrecondition,
            CAbiError::Handshake(AbiGuardError::StructSizeTooSmall { .. }) => {
                PjrtStatusCode::InvalidArgument
            }
            CAbiError::Handshake(AbiGuardError::MajorVersionMismatch { .. })
            | CAbiError::Handshake(AbiGuardError::UnsupportedMinorVersion { .. }) => {
                PjrtStatusCode::Unimplemented
            }
            CAbiError::Sram(SramError::CapacityExceeded { .. }) => {
                PjrtStatusCode::ResourceExhausted
            }
            CAbiError::Sram(SramError::ArithmeticOverflow) => PjrtStatusCode::OutOfRange,
            CAbiError::Sram(SramError::ZeroSize)
            | CAbiError::Sram(SramError::InvalidAlignment { .. })
            | CAbiError::Sram(SramError::UnalignedOffset { .. })
            | CAbiError::Sram(SramError::OverlappingRegions { .. }) => {
                PjrtStatusCode::InvalidArgument
            }
        }
    }
}

/// C-ABI representation of `PJRT_Api_Version` (OpenXLA PJRT layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PjrtApiVersionC {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub major_version: i32,
    pub minor_version: i32,
}

/// C-ABI argument struct for PJRT version & `struct_size` handshake checks.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PjrtHandshakeArgs {
    pub struct_size: usize,
    pub host_version: PjrtApiVersionC,
    pub plugin_major: i32,
    pub plugin_min_minor: i32,
}

/// C-ABI representation of a half-open SRAM byte region `[offset, offset + size)`.
///
/// Explicitly converted field-by-field to `xdna2_sram_kernel::SramRegion` rather
/// than transmuted, because `SramRegion` is `#[repr(Rust)]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PjrtSramRegionC {
    pub offset: u64,
    pub size: u64,
}

impl PjrtSramRegionC {
    #[inline]
    pub const fn to_kernel(self) -> SramRegion {
        SramRegion {
            offset: self.offset,
            size: self.size,
        }
    }

    #[inline]
    pub const fn from_kernel(region: SramRegion) -> Self {
        Self {
            offset: region.offset,
            size: region.size,
        }
    }
}

/// C-ABI argument struct for validating a full SRAM partition layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PjrtSramPartitionArgs {
    pub struct_size: usize,
    pub regions: *const PjrtSramRegionC,
    pub num_regions: usize,
    pub align: u64,
    pub sram_limit: u64,
    pub out_total_bytes: *mut u64,
}

/// C-ABI argument struct for sequential aligned SRAM region allocation.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PjrtNextRegionArgs {
    pub struct_size: usize,
    pub cursor: u64,
    pub size: u64,
    pub align: u64,
    pub sram_limit: u64,
    pub out_region: *mut PjrtSramRegionC,
    pub out_next_cursor: *mut u64,
}

const BUFFER_HANDLE_MAGIC: u32 = 0x5844_4E41; // "XDNA"
const BUFFER_STATE_LIVE: u32 = 1;
const BUFFER_STATE_RELEASED: u32 = 2;

/// C-ABI owned SRAM buffer handle with fail-closed drop/release state tracking.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PjrtOwnedBufferHandle {
    pub magic: u32,
    pub state: u32,
    pub offset: u64,
    pub size: u64,
}

/// Pure safe check for slice byte length against Rust's `isize::MAX` allocation invariant.
pub const fn checked_slice_byte_len<T>(len: usize) -> Result<usize, CAbiError> {
    let elem_size = size_of::<T>();
    match len.checked_mul(elem_size) {
        Some(total) if total <= (isize::MAX as usize) => Ok(total),
        _ => Err(CAbiError::SliceLengthOverflow { len, elem_size }),
    }
}

/// Pure safe check that two half-open address ranges `[a_addr, a_addr + a_len)`
/// and `[b_addr, b_addr + b_len)` do not overflow and do not overlap.
pub const fn check_byte_ranges_disjoint(
    a_addr: usize,
    a_len: usize,
    b_addr: usize,
    b_len: usize,
) -> Result<(), CAbiError> {
    if a_len == 0 || b_len == 0 {
        return Ok(());
    }
    let a_end = match a_addr.checked_add(a_len) {
        Some(end) => end,
        None => return Err(CAbiError::AddressRangeOverflow),
    };
    let b_end = match b_addr.checked_add(b_len) {
        Some(end) => end,
        None => return Err(CAbiError::AddressRangeOverflow),
    };
    if a_end <= b_addr || b_end <= a_addr {
        Ok(())
    } else {
        Err(CAbiError::AliasedPointers)
    }
}

/// Validates a non-null, properly aligned const pointer without dereferencing it.
pub fn check_const_ptr_meta<T>(ptr: *const T) -> Result<(), CAbiError> {
    if ptr.is_null() {
        return Err(CAbiError::NullPointer);
    }
    if !ptr.is_aligned() {
        return Err(CAbiError::MisalignedPointer {
            required_align: align_of::<T>(),
        });
    }
    if ptr.addr().checked_add(size_of::<T>()).is_none() {
        return Err(CAbiError::AddressRangeOverflow);
    }
    Ok(())
}

/// Validates a non-null, properly aligned mut pointer without dereferencing it.
pub fn check_mut_ptr_meta<T>(ptr: *mut T) -> Result<(), CAbiError> {
    if ptr.is_null() {
        return Err(CAbiError::NullPointer);
    }
    if !ptr.is_aligned() {
        return Err(CAbiError::MisalignedPointer {
            required_align: align_of::<T>(),
        });
    }
    if ptr.addr().checked_add(size_of::<T>()).is_none() {
        return Err(CAbiError::AddressRangeOverflow);
    }
    Ok(())
}

/// Reads the leading `struct_size: usize` field of a PJRT `#[repr(C)]` args struct
/// before dereferencing the full struct, preventing out-of-bounds reads on truncated
/// caller buffers from older ABI versions.
///
/// # Safety
/// - `ptr` must either be invalidly null/misaligned (which this function rejects)
///   or point to at least `size_of::<usize>()` readable, initialized bytes starting
///   with the `struct_size: usize` prefix field.
unsafe fn read_verified_struct<T>(ptr: *const T) -> Result<T, CAbiError>
where
    T: Copy,
{
    check_const_ptr_meta(ptr)?;
    // SAFETY: `T` is `#[repr(C)]` with `struct_size: usize` at offset 0.
    // `check_const_ptr_meta` verified `ptr` is non-null and aligned to `align_of::<T>()`,
    // which is >= `align_of::<usize>()` for all PJRT args structs containing `usize`.
    // Reading only the prefix `usize` first prevents OOB reads when a caller passes
    // a smaller struct from an older PJRT ABI version.
    let size_ptr = ptr.cast::<usize>();
    if !size_ptr.is_aligned() {
        return Err(CAbiError::MisalignedPointer {
            required_align: align_of::<usize>(),
        });
    }
    let actual_size = unsafe { ptr::read(size_ptr) };
    let expected_size = size_of::<T>();
    if actual_size < expected_size {
        return Err(CAbiError::StructSizeTooSmall {
            expected: expected_size,
            actual: actual_size,
        });
    }
    // SAFETY: Caller contract guarantees at least `actual_size >= size_of::<T>()`
    // readable initialized bytes at `ptr`, and `ptr` is non-null and aligned for `T`.
    Ok(unsafe { ptr::read(ptr) })
}

/// Validates raw C slice arguments `(ptr, len)` and borrows `&[T]` fail-closed.
///
/// Allows `ptr == null` iff `len == 0` (matching C/OpenXLA conventions) without
/// passing a null pointer to `core::slice::from_raw_parts`.
///
/// # Safety
/// - When `len > 0`, `[ptr, ptr.add(len))` must be valid for reads of initialized `T`
///   for the duration of `'a`, and must not be mutated during `'a`.
pub unsafe fn borrow_const_slice<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], CAbiError> {
    let byte_len = checked_slice_byte_len::<T>(len)?;
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(CAbiError::NullPointer);
    }
    if !ptr.is_aligned() {
        return Err(CAbiError::MisalignedPointer {
            required_align: align_of::<T>(),
        });
    }
    if ptr.addr().checked_add(byte_len).is_none() {
        return Err(CAbiError::AddressRangeOverflow);
    }
    // SAFETY: `len > 0`, `ptr` is non-null, aligned to `align_of::<T>()`,
    // `len * size_of::<T>() <= isize::MAX`, address range does not wrap, and
    // caller guarantees readability and immutability over `'a`.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Stack buffer capacity for direct handoff to `xdna2_sram_kernel::validate_partition`
/// without heap allocation in `#![no_std]`.
const DIRECT_KERNEL_STACK_CAP: usize = 64;

/// Validates a `&[PjrtSramRegionC]` slice using `xdna2_sram_kernel` primitives
/// with zero heap allocation and zero `repr(C)` -> `repr(Rust)` transmutation.
fn validate_c_regions(
    c_regions: &[PjrtSramRegionC],
    align: u64,
    sram_limit: u64,
) -> Result<u64, SramError> {
    if c_regions.len() <= DIRECT_KERNEL_STACK_CAP {
        let mut buf = [SramRegion { offset: 0, size: 0 }; DIRECT_KERNEL_STACK_CAP];
        let mut i = 0;
        while i < c_regions.len() {
            buf[i] = c_regions[i].to_kernel();
            i += 1;
        }
        return validate_partition(&buf[..c_regions.len()], align, sram_limit);
    }

    // Streaming fallback for > 64 regions using the exact verified kernel predicates.
    if !is_valid_alignment(align) {
        return Err(SramError::InvalidAlignment { align });
    }
    let mut total: u64 = 0;
    let mut i = 0;
    while i < c_regions.len() {
        let r = c_regions[i].to_kernel();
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

    let mut base = 0;
    while base < c_regions.len() {
        let a = c_regions[base].to_kernel();
        let mut j = base + 1;
        while j < c_regions.len() {
            let b = c_regions[j].to_kernel();
            if !regions_disjoint(a, b)? {
                return Err(SramError::OverlappingRegions {
                    first_index: base,
                    second_index: j,
                });
            }
            j += 1;
        }
        base += 1;
    }
    Ok(total)
}

/// Safe internal driver for `pjrt_xdna2_verify_handshake`.
///
/// # Safety
/// Same caller requirements as [`pjrt_xdna2_verify_handshake`].
pub unsafe fn verify_handshake_raw(args: *const PjrtHandshakeArgs) -> Result<(), CAbiError> {
    // SAFETY: Delegates prefix `struct_size` guard before reading full struct.
    let copied = unsafe { read_verified_struct(args)? };
    // Validate nested `PJRT_Api_Version` struct_size as well.
    verify_pjrt_handshake(
        size_of::<PjrtApiVersionC>(),
        copied.host_version.struct_size,
        PjrtApiVersion {
            major: copied.host_version.major_version,
            minor: copied.host_version.minor_version,
        },
        copied.plugin_major,
        copied.plugin_min_minor,
    )
    .map_err(CAbiError::Handshake)
}

/// Safe internal driver for `pjrt_xdna2_validate_partition`.
///
/// # Safety
/// Same caller requirements as [`pjrt_xdna2_validate_partition`].
pub unsafe fn validate_partition_raw(args: *const PjrtSramPartitionArgs) -> Result<(), CAbiError> {
    // SAFETY: Prefix `struct_size` validated before reading full struct.
    let copied = unsafe { read_verified_struct(args)? };
    check_mut_ptr_meta(copied.out_total_bytes)?;

    let regions_byte_len = checked_slice_byte_len::<PjrtSramRegionC>(copied.num_regions)?;
    // Aliasing checks on raw addresses BEFORE borrowing slice or writing output.
    check_byte_ranges_disjoint(
        args.addr(),
        size_of::<PjrtSramPartitionArgs>(),
        copied.out_total_bytes.addr(),
        size_of::<u64>(),
    )?;
    if copied.num_regions > 0 {
        check_byte_ranges_disjoint(
            copied.regions.addr(),
            regions_byte_len,
            copied.out_total_bytes.addr(),
            size_of::<u64>(),
        )?;
    }

    // SAFETY: Slice metadata validated and output pointer verified non-overlapping.
    let regions_slice = unsafe { borrow_const_slice(copied.regions, copied.num_regions)? };
    let total = validate_c_regions(regions_slice, copied.align, copied.sram_limit)
        .map_err(CAbiError::Sram)?;
    // End shared borrow before writing to `out_total_bytes`.
    let _ = regions_slice;

    // SAFETY: `copied.out_total_bytes` is non-null, aligned, disjoint from `args`
    // and `regions`, and caller guarantees valid writable storage for one `u64`.
    unsafe {
        ptr::write(copied.out_total_bytes, total);
    }
    Ok(())
}

/// Safe internal driver for `pjrt_xdna2_next_aligned_region`.
///
/// # Safety
/// Same caller requirements as [`pjrt_xdna2_next_aligned_region`].
pub unsafe fn next_aligned_region_raw(args: *const PjrtNextRegionArgs) -> Result<(), CAbiError> {
    // SAFETY: Prefix `struct_size` validated before reading full struct.
    let copied = unsafe { read_verified_struct(args)? };
    check_mut_ptr_meta(copied.out_region)?;
    check_mut_ptr_meta(copied.out_next_cursor)?;

    // Reject aliasing between `args`, `out_region`, and `out_next_cursor`.
    check_byte_ranges_disjoint(
        args.addr(),
        size_of::<PjrtNextRegionArgs>(),
        copied.out_region.addr(),
        size_of::<PjrtSramRegionC>(),
    )?;
    check_byte_ranges_disjoint(
        args.addr(),
        size_of::<PjrtNextRegionArgs>(),
        copied.out_next_cursor.addr(),
        size_of::<u64>(),
    )?;
    check_byte_ranges_disjoint(
        copied.out_region.addr(),
        size_of::<PjrtSramRegionC>(),
        copied.out_next_cursor.addr(),
        size_of::<u64>(),
    )?;

    let (region, next_cursor) =
        next_aligned_region(copied.cursor, copied.size, copied.align, copied.sram_limit)
            .map_err(CAbiError::Sram)?;

    // SAFETY: Both output pointers were verified non-null, aligned, and mutually
    // disjoint (and disjoint from `args`), and caller provides valid writable storage.
    unsafe {
        ptr::write(copied.out_region, PjrtSramRegionC::from_kernel(region));
        ptr::write(copied.out_next_cursor, next_cursor);
    }
    Ok(())
}

/// Safe internal driver for `pjrt_xdna2_buffer_init`.
///
/// # Safety
/// `handle` must be either null/misaligned (rejected) or point to writable storage
/// for `PjrtOwnedBufferHandle`.
pub unsafe fn buffer_init_raw(
    handle: *mut PjrtOwnedBufferHandle,
    offset: u64,
    size: u64,
) -> Result<(), CAbiError> {
    check_mut_ptr_meta(handle)?;
    // Enforce non-zero size and no offset+size overflow via verified kernel.
    region_end(SramRegion { offset, size }).map_err(CAbiError::Sram)?;
    // SAFETY: `handle` is non-null, aligned, and caller provides valid writable memory.
    unsafe {
        ptr::write(
            handle,
            PjrtOwnedBufferHandle {
                magic: BUFFER_HANDLE_MAGIC,
                state: BUFFER_STATE_LIVE,
                offset,
                size,
            },
        );
    }
    Ok(())
}

/// Safe internal driver for `pjrt_xdna2_buffer_release`.
///
/// # Safety
/// `handle` must be either null/misaligned (rejected) or point to an initialized
/// `PjrtOwnedBufferHandle` owned exclusively for the duration of this call.
pub unsafe fn buffer_release_raw(handle: *mut PjrtOwnedBufferHandle) -> Result<(), CAbiError> {
    check_mut_ptr_meta(handle)?;
    // SAFETY: `handle` is non-null, aligned, and caller guarantees exclusive access
    // to an initialized `PjrtOwnedBufferHandle`.
    let current = unsafe { ptr::read(handle) };
    if current.magic != BUFFER_HANDLE_MAGIC || current.state != BUFFER_STATE_LIVE {
        return Err(CAbiError::InvalidHandleState);
    }
    // SAFETY: Exclusive write transitions handle to `RELEASED` and zeroes payload bounds
    // to prevent stale offset reuse or double-release.
    unsafe {
        ptr::write(
            handle,
            PjrtOwnedBufferHandle {
                magic: BUFFER_HANDLE_MAGIC,
                state: BUFFER_STATE_RELEASED,
                offset: 0,
                size: 0,
            },
        );
    }
    Ok(())
}

/// `extern "C"` PJRT handshake shim. Never unwinds.
///
/// # Safety
/// If non-null and aligned, `args` must point to at least `size_of::<usize>()` readable
/// bytes (`struct_size`), and if `struct_size >= size_of::<PjrtHandshakeArgs>()`,
/// at least `size_of::<PjrtHandshakeArgs>()` initialized readable bytes.
#[no_mangle]
pub unsafe extern "C" fn pjrt_xdna2_verify_handshake(args: *const PjrtHandshakeArgs) -> i32 {
    match unsafe { verify_handshake_raw(args) } {
        Ok(()) => PjrtStatusCode::Ok as i32,
        Err(err) => err.to_status_code() as i32,
    }
}

/// `extern "C"` SRAM partition validation shim. Never unwinds.
///
/// # Safety
/// If non-null and aligned, `args` must follow the PJRT `struct_size` prefix contract,
/// `args.regions` must be readable for `args.num_regions` initialized elements when
/// `args.num_regions > 0`, and `args.out_total_bytes` must be writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn pjrt_xdna2_validate_partition(args: *const PjrtSramPartitionArgs) -> i32 {
    match unsafe { validate_partition_raw(args) } {
        Ok(()) => PjrtStatusCode::Ok as i32,
        Err(err) => err.to_status_code() as i32,
    }
}

/// `extern "C"` sequential aligned SRAM allocation shim. Never unwinds.
///
/// # Safety
/// If non-null and aligned, `args` must follow the PJRT `struct_size` prefix contract,
/// and `args.out_region` / `args.out_next_cursor` must point to valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn pjrt_xdna2_next_aligned_region(args: *const PjrtNextRegionArgs) -> i32 {
    match unsafe { next_aligned_region_raw(args) } {
        Ok(()) => PjrtStatusCode::Ok as i32,
        Err(err) => err.to_status_code() as i32,
    }
}

/// `extern "C"` owned SRAM buffer handle initialization shim. Never unwinds.
///
/// # Safety
/// If non-null and aligned, `handle` must point to writable storage for one
/// `PjrtOwnedBufferHandle`.
#[no_mangle]
pub unsafe extern "C" fn pjrt_xdna2_buffer_init(
    handle: *mut PjrtOwnedBufferHandle,
    offset: u64,
    size: u64,
) -> i32 {
    match unsafe { buffer_init_raw(handle, offset, size) } {
        Ok(()) => PjrtStatusCode::Ok as i32,
        Err(err) => err.to_status_code() as i32,
    }
}

/// `extern "C"` owned SRAM buffer handle release shim (double-release guarded). Never unwinds.
///
/// # Safety
/// If non-null and aligned, `handle` must point to an exclusively owned, initialized
/// `PjrtOwnedBufferHandle`.
#[no_mangle]
pub unsafe extern "C" fn pjrt_xdna2_buffer_release(handle: *mut PjrtOwnedBufferHandle) -> i32 {
    match unsafe { buffer_release_raw(handle) } {
        Ok(()) => PjrtStatusCode::Ok as i32,
        Err(err) => err.to_status_code() as i32,
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_verify_handshake_no_panic() {
        let expected: usize = kani::any();
        let actual: usize = kani::any();
        let major: i32 = kani::any();
        let minor: i32 = kani::any();
        let plugin_major: i32 = kani::any();
        let plugin_min_minor: i32 = kani::any();

        let res = verify_pjrt_handshake(
            expected,
            actual,
            PjrtApiVersion { major, minor },
            plugin_major,
            plugin_min_minor,
        );
        if res.is_ok() {
            assert!(actual >= expected);
            assert!(major == plugin_major);
            assert!(minor >= plugin_min_minor);
        }
    }

    #[kani::proof]
    fn kani_checked_slice_byte_len_no_overflow() {
        let len: usize = kani::any();
        if let Ok(bytes) = checked_slice_byte_len::<PjrtSramRegionC>(len) {
            assert!(bytes <= isize::MAX as usize);
            assert_eq!(bytes, len * size_of::<PjrtSramRegionC>());
        }
    }

    #[kani::proof]
    fn kani_byte_ranges_disjoint_sound() {
        let a_addr: usize = kani::any();
        let a_len: usize = kani::any();
        let b_addr: usize = kani::any();
        let b_len: usize = kani::any();

        if check_byte_ranges_disjoint(a_addr, a_len, b_addr, b_len).is_ok()
            && a_len > 0
            && b_len > 0
        {
            let a_end = a_addr.checked_add(a_len).unwrap();
            let b_end = b_addr.checked_add(b_len).unwrap();
            assert!(a_end <= b_addr || b_end <= a_addr);
        }
    }

    #[kani::proof]
    fn kani_next_aligned_region_c_abi_sound() {
        let mut out_region = PjrtSramRegionC { offset: 0, size: 0 };
        let mut out_next_cursor: u64 = 0;
        let args = PjrtNextRegionArgs {
            struct_size: size_of::<PjrtNextRegionArgs>(),
            cursor: kani::any(),
            size: kani::any(),
            align: kani::any(),
            sram_limit: kani::any(),
            out_region: &mut out_region,
            out_next_cursor: &mut out_next_cursor,
        };
        let status = unsafe { pjrt_xdna2_next_aligned_region(&args) };
        if status == PjrtStatusCode::Ok as i32 {
            assert!(is_valid_alignment(args.align));
            assert!(out_region.size == args.size && out_region.size > 0);
            assert!(out_region.offset % args.align == 0);
            assert!(out_region.offset >= args.cursor);
            assert_eq!(
                out_region.offset.checked_add(out_region.size),
                Some(out_next_cursor)
            );
            assert!(out_next_cursor <= args.sram_limit);
        }
    }

    #[kani::proof]
    fn kani_validate_partition_c_abi_bounded_4() {
        let regions: [PjrtSramRegionC; 4] = [
            PjrtSramRegionC {
                offset: kani::any(),
                size: kani::any(),
            },
            PjrtSramRegionC {
                offset: kani::any(),
                size: kani::any(),
            },
            PjrtSramRegionC {
                offset: kani::any(),
                size: kani::any(),
            },
            PjrtSramRegionC {
                offset: kani::any(),
                size: kani::any(),
            },
        ];
        let num_regions: usize = kani::any();
        kani::assume(num_regions <= 4);
        let align: u64 = kani::any();
        let sram_limit: u64 = kani::any();
        let mut out_total: u64 = 0;
        let args = PjrtSramPartitionArgs {
            struct_size: size_of::<PjrtSramPartitionArgs>(),
            regions: regions.as_ptr(),
            num_regions,
            align,
            sram_limit,
            out_total_bytes: &mut out_total,
        };
        let status = unsafe { pjrt_xdna2_validate_partition(&args) };
        if status == PjrtStatusCode::Ok as i32 {
            assert!(is_valid_alignment(align));
            assert!(out_total <= sram_limit);
            let mut i = 0;
            while i < num_regions {
                assert!(regions[i].offset % align == 0);
                assert!(regions[i].size > 0);
                let end = regions[i].offset.checked_add(regions[i].size).unwrap();
                assert!(end <= sram_limit);
                i += 1;
            }
        }
    }
}
