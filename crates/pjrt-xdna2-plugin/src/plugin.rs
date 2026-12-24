// SPDX-License-Identifier: Apache-2.0
//! Complete OpenXLA PJRT C-ABI (`GetPjrtApi`) plugin implementation for AMD XDNA 2.
//!
//! Safety & assurance properties:
//! - Every `extern "C"` entrypoint checks `args` non-null, alignment, and prefix
//!   `struct_size` BEFORE dereferencing full `*_Args` structs (no OOB reads on older ABIs).
//! - Every `extern "C"` entrypoint wraps `std` code in `catch_unwind` so Rust panics
//!   never unwind across FFI.
//! - Uses `xdna2-compiler` (`xdna2-sram-kernel` + `xdna2_conformance`) on compile,
//!   supports deterministic `mock-npu` host execution and fail-closed Ed25519 receipt
//!   verification on serialized executable deserialization.

#![allow(non_snake_case)]

use core::ffi::c_char;
use core::mem::{align_of, size_of};
use core::ptr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};

use pjrt_xdna2_rs::abi_guard::{verify_pjrt_handshake, PjrtApiVersion};
use pjrt_xdna2_rs::c_abi::{borrow_const_slice, check_const_ptr_meta, check_mut_ptr_meta};
use xdna2_compiler::stablehlo::{DType, TensorType};
use xdna2_compiler::{compile_stablehlo_to_xdna2, CompileOptions, CompiledXdna2Artifact};

use crate::mock_backend::{execute_mock_npu, TensorData};
use crate::pjrt_sys::*;
use crate::xrt_backend::{verify_xclbin_receipt_gate, XrtRunPolicy};

static PLUGIN_INITIALIZED: AtomicBool = AtomicBool::new(false);

const PLATFORM_NAME: &[u8] = b"xdna2";
const PLATFORM_VERSION: &[u8] = b"pjrt-xdna2-rs 0.2.0 (AIE2P)";
const DEVICE_KIND: &[u8] = b"AMD XDNA2 NPU";
const MEM_HOST_DDR: &[u8] = b"host_ddr";
const MEM_TILE_512K: &[u8] = b"xdna2_mem_tile_512k";
const MEM_COMPUTE_64K: &[u8] = b"xdna2_compute_tile_64k";
const SERIALIZED_MAGIC: &[u8] = b"XDNA2PJRT\x01";

// ============================================================================
// Internal Owned State Backing Opaque PJRT Handles
// ============================================================================

struct ErrorInner {
    code: PJRT_Error_Code,
    message: String,
}

struct DeviceDescInner {
    id: i32,
}

struct MemoryInner {
    id: i32,
    kind: &'static [u8],
}

struct DeviceInner {
    id: i32,
    desc: *mut PJRT_DeviceDescription,
    memories: Vec<*mut PJRT_Memory>,
}

struct ClientInner {
    devices: Vec<*mut PJRT_Device>,
    descs: Vec<*mut PJRT_DeviceDescription>,
    memories: Vec<*mut PJRT_Memory>,
    pinned_pubkey_hex: Option<String>,
}

impl Drop for ClientInner {
    fn drop(&mut self) {
        for &d in &self.devices {
            drop(unsafe { Box::from_raw(d.cast::<DeviceInner>()) });
        }
        for &desc in &self.descs {
            drop(unsafe { Box::from_raw(desc.cast::<DeviceDescInner>()) });
        }
        for &m in &self.memories {
            drop(unsafe { Box::from_raw(m.cast::<MemoryInner>()) });
        }
    }
}

struct TopologyInner {
    descriptions: Vec<*mut PJRT_DeviceDescription>,
}

impl Drop for TopologyInner {
    fn drop(&mut self) {
        for &desc in &self.descriptions {
            drop(unsafe { Box::from_raw(desc.cast::<DeviceDescInner>()) });
        }
    }
}

struct BufferInner {
    data: TensorData,
    dims: Vec<i64>,
    deleted: bool,
}

struct EventInner {
    error: Option<(PJRT_Error_Code, String)>,
}

#[derive(Clone)]
struct ExecutableInner {
    program_source: Vec<u8>,
    artifact: CompiledXdna2Artifact,
    signed_receipt_json: Option<String>,
}

struct LoadedExecutableInner {
    inner: ExecutableInner,
    deleted: bool,
}

struct SerializedExecutableInner {
    bytes: Vec<u8>,
}

// ============================================================================
// Fail-Closed C-ABI Prefix Validation & Error Construction Helpers
// ============================================================================

fn make_error(code: PJRT_Error_Code, msg: impl Into<String>) -> *mut PJRT_Error {
    let boxed = Box::new(ErrorInner {
        code,
        message: msg.into(),
    });
    Box::into_raw(boxed).cast::<PJRT_Error>()
}

/// Validates non-null, alignment, and leading `struct_size >= size_of::<T>()`
/// before returning `&mut T`.
unsafe fn validate_args_mut<'a, T>(ptr: *mut T) -> Result<&'a mut T, *mut PJRT_Error> {
    if check_mut_ptr_meta(ptr).is_err() {
        return Err(make_error(
            PJRT_Error_Code::InvalidArgument,
            "null or misaligned PJRT args pointer",
        ));
    }
    let size_ptr = ptr.cast::<usize>();
    if !size_ptr.is_aligned() {
        return Err(make_error(
            PJRT_Error_Code::InvalidArgument,
            "misaligned PJRT struct_size prefix",
        ));
    }
    // SAFETY: Caller passes a PJRT `#[repr(C)]` args struct starting with `struct_size: usize`.
    let actual_size = unsafe { ptr::read(size_ptr) };
    let expected_size = size_of::<T>();
    if verify_pjrt_handshake(
        expected_size,
        actual_size,
        PjrtApiVersion {
            major: PJRT_API_MAJOR,
            minor: PJRT_API_MINOR,
        },
        PJRT_API_MAJOR,
        PJRT_API_MINOR,
    )
    .is_err()
    {
        return Err(make_error(
            PJRT_Error_Code::InvalidArgument,
            format!("PJRT struct_size too small: expected >= {expected_size}, got {actual_size}"),
        ));
    }
    // SAFETY: `ptr` is non-null, aligned, and caller's struct_size >= size_of::<T>().
    Ok(unsafe { &mut *ptr })
}

fn guard_ffi<F>(f: F) -> *mut PJRT_Error
where
    F: FnOnce() -> Result<(), *mut PJRT_Error>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => ptr::null_mut(),
        Ok(Err(err_ptr)) => err_ptr,
        Err(_) => make_error(
            PJRT_Error_Code::Internal,
            "internal panic trapped at PJRT extern \"C\" boundary",
        ),
    }
}

fn pjrt_type_to_dtype(ty: PJRT_Buffer_Type) -> Result<DType, *mut PJRT_Error> {
    match ty {
        PJRT_Buffer_Type::S8 => Ok(DType::I8),
        PJRT_Buffer_Type::S16 => Ok(DType::I16),
        PJRT_Buffer_Type::S32 => Ok(DType::I32),
        PJRT_Buffer_Type::F16 => Ok(DType::F16),
        PJRT_Buffer_Type::F32 => Ok(DType::F32),
        PJRT_Buffer_Type::Bf16 => Ok(DType::Bf16),
        other => Err(make_error(
            PJRT_Error_Code::Unimplemented,
            format!("unsupported PJRT buffer type on XDNA 2: {other:?}"),
        )),
    }
}

fn dtype_to_pjrt_type(dt: DType) -> PJRT_Buffer_Type {
    match dt {
        DType::I8 => PJRT_Buffer_Type::S8,
        DType::I16 => PJRT_Buffer_Type::S16,
        DType::I32 => PJRT_Buffer_Type::S32,
        DType::F16 => PJRT_Buffer_Type::F16,
        DType::F32 => PJRT_Buffer_Type::F32,
        DType::Bf16 => PJRT_Buffer_Type::Bf16,
    }
}

// ============================================================================
// Executable Serialization Envelope (with optional signed Ed25519 receipt)
// ============================================================================

/// Encodes `(program_source, optional_receipt_json)` into a deterministic binary envelope:
/// `MAGIC(10) || prog_len(u32 LE) || receipt_len(u32 LE) || prog_bytes || receipt_bytes`
pub fn encode_serialized_executable(program_source: &[u8], receipt_json: Option<&str>) -> Vec<u8> {
    let receipt_bytes = receipt_json.map(str::as_bytes).unwrap_or(&[]);
    let mut out = Vec::with_capacity(
        SERIALIZED_MAGIC.len() + 8 + program_source.len() + receipt_bytes.len(),
    );
    out.extend_from_slice(SERIALIZED_MAGIC);
    out.extend_from_slice(&(program_source.len() as u32).to_le_bytes());
    out.extend_from_slice(&(receipt_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(program_source);
    out.extend_from_slice(receipt_bytes);
    out
}

pub fn decode_serialized_executable(bytes: &[u8]) -> Result<(&[u8], Option<&str>), String> {
    let header_len = SERIALIZED_MAGIC.len() + 8;
    if bytes.len() < header_len || &bytes[..SERIALIZED_MAGIC.len()] != SERIALIZED_MAGIC {
        return Err("invalid serialized XDNA2 executable magic header".into());
    }
    let off = SERIALIZED_MAGIC.len();
    let prog_len = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        as usize;
    let receipt_len =
        u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]])
            as usize;
    let total = header_len
        .checked_add(prog_len)
        .and_then(|v| v.checked_add(receipt_len))
        .ok_or_else(|| "serialized executable length overflow".to_string())?;
    if bytes.len() != total {
        return Err(format!(
            "serialized executable length mismatch: expected {total}, got {}",
            bytes.len()
        ));
    }
    let prog = &bytes[header_len..header_len + prog_len];
    let receipt = if receipt_len > 0 {
        let r_str = std::str::from_utf8(&bytes[header_len + prog_len..])
            .map_err(|_| "receipt bytes are not valid UTF-8".to_string())?;
        Some(r_str)
    } else {
        None
    };
    Ok((prog, receipt))
}

// ============================================================================
// PJRT Error Callbacks
// ============================================================================

unsafe extern "C" fn error_destroy(args: *mut PJRT_Error_Destroy_Args) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(a) = unsafe { validate_args_mut(args) } {
            if !a.error.is_null() && a.error.cast::<ErrorInner>().is_aligned() {
                drop(unsafe { Box::from_raw(a.error.cast::<ErrorInner>()) });
            }
        }
    }));
}

unsafe extern "C" fn error_message(args: *mut PJRT_Error_Message_Args) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(a) = unsafe { validate_args_mut(args) } {
            if !a.error.is_null() && a.error.cast::<ErrorInner>().is_aligned() {
                let err = unsafe { &*a.error.cast::<ErrorInner>() };
                a.message = err.message.as_ptr().cast::<c_char>();
                a.message_size = err.message.len();
            } else {
                a.message = ptr::null();
                a.message_size = 0;
            }
        }
    }));
}

unsafe extern "C" fn error_get_code(args: *mut PJRT_Error_GetCode_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.error.is_null() || !a.error.cast::<ErrorInner>().is_aligned() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null error pointer in PJRT_Error_GetCode",
            ));
        }
        let err = unsafe { &*a.error.cast::<ErrorInner>() };
        a.code = err.code;
        Ok(())
    })
}

// ============================================================================
// PJRT Plugin Callbacks
// ============================================================================

unsafe extern "C" fn plugin_initialize(
    args: *mut PJRT_Plugin_Initialize_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let _a = unsafe { validate_args_mut(args)? };
        PLUGIN_INITIALIZED.store(true, Ordering::SeqCst);
        Ok(())
    })
}

unsafe extern "C" fn plugin_attributes(
    args: *mut PJRT_Plugin_Attributes_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        a.attributes = ptr::null();
        a.num_attributes = 0;
        Ok(())
    })
}

// ============================================================================
// PJRT Client Callbacks
// ============================================================================

unsafe extern "C" fn client_create(args: *mut PJRT_Client_Create_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        // Parse optional create_options (e.g., "pinned_public_key_hex")
        let mut pinned_pubkey_hex: Option<String> = None;
        if a.num_options > 0 {
            let opts = unsafe { borrow_const_slice(a.create_options, a.num_options) }.map_err(
                |_| {
                    make_error(
                        PJRT_Error_Code::InvalidArgument,
                        "invalid create_options slice",
                    )
                },
            )?;
            for opt in opts {
                if opt.struct_size < size_of::<PJRT_NamedValue>() {
                    return Err(make_error(
                        PJRT_Error_Code::InvalidArgument,
                        "PJRT_NamedValue struct_size too small",
                    ));
                }
                let name_bytes = unsafe { borrow_const_slice(opt.name.cast::<u8>(), opt.name_size) }
                    .map_err(|_| {
                        make_error(PJRT_Error_Code::InvalidArgument, "invalid option name ptr")
                    })?;
                if name_bytes == b"pinned_public_key_hex" && opt.value_size > 0 {
                    let val_bytes = unsafe {
                        borrow_const_slice(opt.string_value.cast::<u8>(), opt.value_size)
                    }
                    .map_err(|_| {
                        make_error(PJRT_Error_Code::InvalidArgument, "invalid option value ptr")
                    })?;
                    let val_str = std::str::from_utf8(val_bytes).map_err(|_| {
                        make_error(
                            PJRT_Error_Code::InvalidArgument,
                            "pinned_public_key_hex must be UTF-8",
                        )
                    })?;
                    pinned_pubkey_hex = Some(val_str.to_string());
                }
            }
        }

        // Create 3 XDNA 2 memory spaces: host DDR, 512 KiB MemTile, 64 KiB Compute Tile.
        // Allocate via `Box::into_raw` directly so raw pointers are never invalidated by Box moves (Miri Stacked Borrows).
        let mem_ptrs = vec![
            Box::into_raw(Box::new(MemoryInner {
                id: 0,
                kind: MEM_HOST_DDR,
            }))
            .cast::<PJRT_Memory>(),
            Box::into_raw(Box::new(MemoryInner {
                id: 1,
                kind: MEM_TILE_512K,
            }))
            .cast::<PJRT_Memory>(),
            Box::into_raw(Box::new(MemoryInner {
                id: 2,
                kind: MEM_COMPUTE_64K,
            }))
            .cast::<PJRT_Memory>(),
        ];

        let desc0_ptr =
            Box::into_raw(Box::new(DeviceDescInner { id: 0 })).cast::<PJRT_DeviceDescription>();

        let dev0_ptr = Box::into_raw(Box::new(DeviceInner {
            id: 0,
            desc: desc0_ptr,
            memories: mem_ptrs.clone(),
        }))
        .cast::<PJRT_Device>();

        let client = Box::new(ClientInner {
            devices: vec![dev0_ptr],
            descs: vec![desc0_ptr],
            memories: mem_ptrs,
            pinned_pubkey_hex,
        });
        a.client = Box::into_raw(client).cast::<PJRT_Client>();
        Ok(())
    })
}

unsafe extern "C" fn client_destroy(args: *mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_mut_ptr_meta(a.client.cast::<ClientInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null or misaligned PJRT_Client",
            ));
        }
        drop(unsafe { Box::from_raw(a.client.cast::<ClientInner>()) });
        Ok(())
    })
}

unsafe extern "C" fn client_platform_name(
    args: *mut PJRT_Client_PlatformName_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.client.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Client",
            ));
        }
        a.platform_name = PLATFORM_NAME.as_ptr().cast::<c_char>();
        a.platform_name_size = PLATFORM_NAME.len();
        Ok(())
    })
}

unsafe extern "C" fn client_platform_version(
    args: *mut PJRT_Client_PlatformVersion_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.client.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Client",
            ));
        }
        a.platform_version = PLATFORM_VERSION.as_ptr().cast::<c_char>();
        a.platform_version_size = PLATFORM_VERSION.len();
        Ok(())
    })
}

unsafe extern "C" fn client_process_index(
    args: *mut PJRT_Client_ProcessIndex_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.client.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Client",
            ));
        }
        a.process_index = 0;
        Ok(())
    })
}

unsafe extern "C" fn client_devices(args: *mut PJRT_Client_Devices_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.client.cast::<ClientInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null or misaligned PJRT_Client",
            ));
        }
        let client = unsafe { &*a.client.cast::<ClientInner>() };
        a.devices = client.devices.as_ptr();
        a.num_devices = client.devices.len();
        Ok(())
    })
}

unsafe extern "C" fn client_addressable_memories(
    args: *mut PJRT_Client_AddressableMemories_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.client.cast::<ClientInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null or misaligned PJRT_Client",
            ));
        }
        let client = unsafe { &*a.client.cast::<ClientInner>() };
        a.memories = client.memories.as_ptr();
        a.num_memories = client.memories.len();
        Ok(())
    })
}

unsafe extern "C" fn client_default_device_assignment(
    args: *mut PJRT_Client_DefaultDeviceAssignment_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.client.is_null() || a.num_replicas <= 0 || a.num_partitions <= 0 {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "invalid client/replicas/partitions",
            ));
        }
        let needed = (a.num_replicas as usize)
            .checked_mul(a.num_partitions as usize)
            .ok_or_else(|| make_error(PJRT_Error_Code::OutOfRange, "assignment size overflow"))?;
        if a.default_assignment_size < needed || check_mut_ptr_meta(a.default_assignment).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "default_assignment buffer null/misaligned/too small",
            ));
        }
        for i in 0..needed {
            unsafe {
                ptr::write(a.default_assignment.add(i), 0);
            }
        }
        Ok(())
    })
}

unsafe extern "C" fn client_buffer_from_host_buffer(
    args: *mut PJRT_Client_BufferFromHostBuffer_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.client.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Client",
            ));
        }
        let dtype = pjrt_type_to_dtype(a.buffer_type)?;
        let dims_slice = unsafe { borrow_const_slice(a.dims, a.num_dims) }.map_err(|_| {
            make_error(
                PJRT_Error_Code::InvalidArgument,
                "invalid dims pointer/length",
            )
        })?;
        if dims_slice.is_empty() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "scalar (0-dim) buffer not supported",
            ));
        }
        let mut shape = Vec::with_capacity(dims_slice.len());
        for &d in dims_slice {
            if d <= 0 {
                return Err(make_error(
                    PJRT_Error_Code::InvalidArgument,
                    "tensor dimensions must be strictly positive",
                ));
            }
            shape.push(d as u64);
        }
        let ty = TensorType { shape, dtype };
        let byte_len = ty
            .byte_size()
            .map_err(|e| make_error(PJRT_Error_Code::OutOfRange, e.to_string()))?
            as usize;

        let src_bytes = unsafe { borrow_const_slice(a.data.cast::<u8>(), byte_len) }.map_err(|_| {
            make_error(
                PJRT_Error_Code::InvalidArgument,
                "null or invalid host data buffer",
            )
        })?;

        let buf = Box::new(BufferInner {
            data: TensorData {
                ty,
                bytes: src_bytes.to_vec(),
            },
            dims: dims_slice.to_vec(),
            deleted: false,
        });
        let done_ev = Box::new(EventInner { error: None });
        a.buffer = Box::into_raw(buf).cast::<PJRT_Buffer>();
        a.done_with_host_buffer = Box::into_raw(done_ev).cast::<PJRT_Event>();
        Ok(())
    })
}

unsafe extern "C" fn client_compile(args: *mut PJRT_Client_Compile_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.client.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Client",
            ));
        }
        if check_const_ptr_meta(a.program).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null or misaligned PJRT_Program",
            ));
        }
        let prog_size = unsafe { ptr::read(a.program.cast::<usize>()) };
        if prog_size < size_of::<PJRT_Program>() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "PJRT_Program struct_size too small",
            ));
        }
        let prog = unsafe { &*a.program };
        let code_bytes = unsafe { borrow_const_slice(prog.code.cast::<u8>(), prog.code_size) }
            .map_err(|_| {
                make_error(
                    PJRT_Error_Code::InvalidArgument,
                    "invalid PJRT_Program code pointer/size",
                )
            })?;

        let artifact = compile_stablehlo_to_xdna2(code_bytes, &CompileOptions::default())
            .map_err(|e| make_error(PJRT_Error_Code::InvalidArgument, e.to_string()))?;

        let loaded = Box::new(LoadedExecutableInner {
            inner: ExecutableInner {
                program_source: code_bytes.to_vec(),
                artifact,
                signed_receipt_json: None,
            },
            deleted: false,
        });
        a.executable = Box::into_raw(loaded).cast::<PJRT_LoadedExecutable>();
        Ok(())
    })
}

// ============================================================================
// Device, DeviceDescription, Memory, Topology Callbacks
// ============================================================================

unsafe extern "C" fn device_get_description(
    args: *mut PJRT_Device_GetDescription_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.device.cast::<DeviceInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Device",
            ));
        }
        let dev = unsafe { &*a.device.cast::<DeviceInner>() };
        a.device_description = dev.desc;
        Ok(())
    })
}

unsafe extern "C" fn device_is_addressable(
    args: *mut PJRT_Device_IsAddressable_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.device.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Device",
            ));
        }
        a.is_addressable = true;
        Ok(())
    })
}

unsafe extern "C" fn device_local_hardware_id(
    args: *mut PJRT_Device_LocalHardwareId_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.device.cast::<DeviceInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Device",
            ));
        }
        let dev = unsafe { &*a.device.cast::<DeviceInner>() };
        a.local_hardware_id = dev.id;
        Ok(())
    })
}

unsafe extern "C" fn device_addressable_memories(
    args: *mut PJRT_Device_AddressableMemories_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.device.cast::<DeviceInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Device",
            ));
        }
        let dev = unsafe { &*a.device.cast::<DeviceInner>() };
        a.memories = dev.memories.as_ptr();
        a.num_memories = dev.memories.len();
        Ok(())
    })
}

unsafe extern "C" fn device_default_memory(
    args: *mut PJRT_Device_DefaultMemory_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.device.cast::<DeviceInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Device",
            ));
        }
        let dev = unsafe { &*a.device.cast::<DeviceInner>() };
        a.memory = dev.memories[0];
        Ok(())
    })
}

unsafe extern "C" fn device_desc_id(
    args: *mut PJRT_DeviceDescription_Id_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.device_description.cast::<DeviceDescInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_DeviceDescription",
            ));
        }
        let desc = unsafe { &*a.device_description.cast::<DeviceDescInner>() };
        a.id = desc.id;
        Ok(())
    })
}

unsafe extern "C" fn device_desc_kind(
    args: *mut PJRT_DeviceDescription_DeviceKind_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.device_description.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_DeviceDescription",
            ));
        }
        a.device_kind = DEVICE_KIND.as_ptr().cast::<c_char>();
        a.device_kind_size = DEVICE_KIND.len();
        Ok(())
    })
}

unsafe extern "C" fn memory_id(args: *mut PJRT_Memory_Id_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.memory.cast::<MemoryInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Memory",
            ));
        }
        let mem = unsafe { &*a.memory.cast::<MemoryInner>() };
        a.id = mem.id;
        Ok(())
    })
}

unsafe extern "C" fn memory_kind(args: *mut PJRT_Memory_Kind_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.memory.cast::<MemoryInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Memory",
            ));
        }
        let mem = unsafe { &*a.memory.cast::<MemoryInner>() };
        a.kind = mem.kind.as_ptr().cast::<c_char>();
        a.kind_size = mem.kind.len();
        Ok(())
    })
}

unsafe extern "C" fn topology_create(
    args: *mut PJRT_TopologyDescription_Create_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        let ptr0 =
            Box::into_raw(Box::new(DeviceDescInner { id: 0 })).cast::<PJRT_DeviceDescription>();
        let topo = Box::new(TopologyInner {
            descriptions: vec![ptr0],
        });
        a.topology = Box::into_raw(topo).cast::<PJRT_TopologyDescription>();
        Ok(())
    })
}

unsafe extern "C" fn topology_destroy(
    args: *mut PJRT_TopologyDescription_Destroy_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_mut_ptr_meta(a.topology.cast::<TopologyInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_TopologyDescription",
            ));
        }
        drop(unsafe { Box::from_raw(a.topology.cast::<TopologyInner>()) });
        Ok(())
    })
}

unsafe extern "C" fn topology_platform_name(
    args: *mut PJRT_TopologyDescription_PlatformName_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.topology.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_TopologyDescription",
            ));
        }
        a.platform_name = PLATFORM_NAME.as_ptr().cast::<c_char>();
        a.platform_name_size = PLATFORM_NAME.len();
        Ok(())
    })
}

unsafe extern "C" fn topology_get_device_descriptions(
    args: *mut PJRT_TopologyDescription_GetDeviceDescriptions_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.topology.cast::<TopologyInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_TopologyDescription",
            ));
        }
        let topo = unsafe { &*a.topology.cast::<TopologyInner>() };
        a.descriptions = topo.descriptions.as_ptr();
        a.num_descriptions = topo.descriptions.len();
        Ok(())
    })
}

// ============================================================================
// Buffer & Event Callbacks
// ============================================================================

unsafe extern "C" fn buffer_destroy(args: *mut PJRT_Buffer_Destroy_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_mut_ptr_meta(a.buffer.cast::<BufferInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Buffer",
            ));
        }
        drop(unsafe { Box::from_raw(a.buffer.cast::<BufferInner>()) });
        Ok(())
    })
}

unsafe extern "C" fn buffer_element_type(
    args: *mut PJRT_Buffer_ElementType_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.buffer.cast::<BufferInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Buffer",
            ));
        }
        let buf = unsafe { &*a.buffer.cast::<BufferInner>() };
        a.element_type = dtype_to_pjrt_type(buf.data.ty.dtype);
        Ok(())
    })
}

unsafe extern "C" fn buffer_dimensions(args: *mut PJRT_Buffer_Dimensions_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.buffer.cast::<BufferInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Buffer",
            ));
        }
        let buf = unsafe { &*a.buffer.cast::<BufferInner>() };
        a.dims = buf.dims.as_ptr();
        a.num_dims = buf.dims.len();
        Ok(())
    })
}

unsafe extern "C" fn buffer_on_device_size(
    args: *mut PJRT_Buffer_OnDeviceSizeInBytes_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.buffer.cast::<BufferInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Buffer",
            ));
        }
        let buf = unsafe { &*a.buffer.cast::<BufferInner>() };
        a.on_device_size_in_bytes = buf.data.bytes.len();
        Ok(())
    })
}

unsafe extern "C" fn buffer_delete(args: *mut PJRT_Buffer_Delete_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_mut_ptr_meta(a.buffer.cast::<BufferInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Buffer",
            ));
        }
        let buf = unsafe { &mut *a.buffer.cast::<BufferInner>() };
        buf.deleted = true;
        buf.data.bytes.clear();
        Ok(())
    })
}

unsafe extern "C" fn buffer_is_deleted(args: *mut PJRT_Buffer_IsDeleted_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.buffer.cast::<BufferInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Buffer",
            ));
        }
        let buf = unsafe { &*a.buffer.cast::<BufferInner>() };
        a.is_deleted = buf.deleted;
        Ok(())
    })
}

unsafe extern "C" fn buffer_to_host_buffer(
    args: *mut PJRT_Buffer_ToHostBuffer_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.src.cast::<BufferInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null source PJRT_Buffer",
            ));
        }
        let buf = unsafe { &*a.src.cast::<BufferInner>() };
        if buf.deleted {
            return Err(make_error(
                PJRT_Error_Code::FailedPrecondition,
                "cannot copy from deleted PJRT_Buffer",
            ));
        }
        let needed = buf.data.bytes.len();
        if a.dst.is_null() {
            // OpenXLA PJRT convention: when dst is NULL, return required size in dst_size.
            a.dst_size = needed;
            a.event = ptr::null_mut();
            return Ok(());
        }
        if a.dst_size < needed {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                format!("destination buffer too small: need {needed}, got {}", a.dst_size),
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(buf.data.bytes.as_ptr(), a.dst.cast::<u8>(), needed);
        }
        let ev = Box::new(EventInner { error: None });
        a.event = Box::into_raw(ev).cast::<PJRT_Event>();
        Ok(())
    })
}

unsafe extern "C" fn buffer_ready_event(args: *mut PJRT_Buffer_ReadyEvent_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.buffer.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Buffer",
            ));
        }
        let ev = Box::new(EventInner { error: None });
        a.event = Box::into_raw(ev).cast::<PJRT_Event>();
        Ok(())
    })
}

unsafe extern "C" fn event_destroy(args: *mut PJRT_Event_Destroy_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_mut_ptr_meta(a.event.cast::<EventInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Event",
            ));
        }
        drop(unsafe { Box::from_raw(a.event.cast::<EventInner>()) });
        Ok(())
    })
}

unsafe extern "C" fn event_is_ready(args: *mut PJRT_Event_IsReady_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if a.event.is_null() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Event",
            ));
        }
        a.is_ready = true;
        Ok(())
    })
}

unsafe extern "C" fn event_error(args: *mut PJRT_Event_Error_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.event.cast::<EventInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Event",
            ));
        }
        let ev = unsafe { &*a.event.cast::<EventInner>() };
        if let Some((code, msg)) = &ev.error {
            return Err(make_error(*code, msg.clone()));
        }
        Ok(())
    })
}

unsafe extern "C" fn event_await(args: *mut PJRT_Event_Await_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.event.cast::<EventInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Event",
            ));
        }
        let ev = unsafe { &*a.event.cast::<EventInner>() };
        if let Some((code, msg)) = &ev.error {
            return Err(make_error(*code, msg.clone()));
        }
        Ok(())
    })
}

// ============================================================================
// Executable & LoadedExecutable Callbacks
// ============================================================================

unsafe extern "C" fn serialized_executable_deleter(ptr: *mut PJRT_SerializedExecutable) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && ptr.cast::<SerializedExecutableInner>().is_aligned() {
            drop(unsafe { Box::from_raw(ptr.cast::<SerializedExecutableInner>()) });
        }
    }));
}

unsafe extern "C" fn executable_destroy(args: *mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_mut_ptr_meta(a.executable.cast::<ExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Executable",
            ));
        }
        drop(unsafe { Box::from_raw(a.executable.cast::<ExecutableInner>()) });
        Ok(())
    })
}

unsafe extern "C" fn executable_name(args: *mut PJRT_Executable_Name_Args) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.executable.cast::<ExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Executable",
            ));
        }
        let exec = unsafe { &*a.executable.cast::<ExecutableInner>() };
        a.executable_name = exec.artifact.module.name.as_ptr().cast::<c_char>();
        a.executable_name_size = exec.artifact.module.name.len();
        Ok(())
    })
}

unsafe extern "C" fn executable_num_outputs(
    args: *mut PJRT_Executable_NumOutputs_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.executable.cast::<ExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Executable",
            ));
        }
        let exec = unsafe { &*a.executable.cast::<ExecutableInner>() };
        a.num_outputs = exec.artifact.module.outputs.len();
        Ok(())
    })
}

unsafe extern "C" fn executable_serialize(
    args: *mut PJRT_Executable_Serialize_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.executable.cast::<ExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Executable",
            ));
        }
        let exec = unsafe { &*a.executable.cast::<ExecutableInner>() };
        let encoded =
            encode_serialized_executable(&exec.program_source, exec.signed_receipt_json.as_deref());
        let holder = Box::new(SerializedExecutableInner { bytes: encoded });
        a.serialized_bytes = holder.bytes.as_ptr().cast::<c_char>();
        a.serialized_bytes_size = holder.bytes.len();
        a.serialized_executable = Box::into_raw(holder).cast::<PJRT_SerializedExecutable>();
        a.serialized_executable_deleter = Some(serialized_executable_deleter);
        Ok(())
    })
}

unsafe extern "C" fn executable_deserialize_and_load(
    args: *mut PJRT_Executable_DeserializeAndLoad_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.client.cast::<ClientInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_Client",
            ));
        }
        let client = unsafe { &*a.client.cast::<ClientInner>() };
        let raw = unsafe {
            borrow_const_slice(
                a.serialized_executable.cast::<u8>(),
                a.serialized_executable_size,
            )
        }
        .map_err(|_| {
            make_error(
                PJRT_Error_Code::InvalidArgument,
                "invalid serialized_executable pointer/length",
            )
        })?;

        let (program_source, receipt_json) = decode_serialized_executable(raw)
            .map_err(|msg| make_error(PJRT_Error_Code::InvalidArgument, msg))?;

        // Fail-closed Ed25519 receipt verification when a pinned public key OR receipt is present!
        let policy = XrtRunPolicy {
            pinned_public_key_hex: client.pinned_pubkey_hex.clone(),
            ..XrtRunPolicy::default()
        };
        verify_xclbin_receipt_gate(program_source, receipt_json, &policy)
            .map_err(|e| make_error(PJRT_Error_Code::PermissionDenied, e.to_string()))?;

        let artifact = compile_stablehlo_to_xdna2(program_source, &CompileOptions::default())
            .map_err(|e| make_error(PJRT_Error_Code::InvalidArgument, e.to_string()))?;

        let loaded = Box::new(LoadedExecutableInner {
            inner: ExecutableInner {
                program_source: program_source.to_vec(),
                artifact,
                signed_receipt_json: receipt_json.map(ToString::to_string),
            },
            deleted: false,
        });
        a.loaded_executable = Box::into_raw(loaded).cast::<PJRT_LoadedExecutable>();
        Ok(())
    })
}

unsafe extern "C" fn loaded_executable_destroy(
    args: *mut PJRT_LoadedExecutable_Destroy_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_mut_ptr_meta(a.executable.cast::<LoadedExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_LoadedExecutable",
            ));
        }
        drop(unsafe { Box::from_raw(a.executable.cast::<LoadedExecutableInner>()) });
        Ok(())
    })
}

unsafe extern "C" fn loaded_executable_get_executable(
    args: *mut PJRT_LoadedExecutable_GetExecutable_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.loaded_executable.cast::<LoadedExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_LoadedExecutable",
            ));
        }
        let loaded = unsafe { &*a.loaded_executable.cast::<LoadedExecutableInner>() };
        let cloned = Box::new(loaded.inner.clone());
        a.executable = Box::into_raw(cloned).cast::<PJRT_Executable>();
        Ok(())
    })
}

unsafe extern "C" fn loaded_executable_delete(
    args: *mut PJRT_LoadedExecutable_Delete_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_mut_ptr_meta(a.executable.cast::<LoadedExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_LoadedExecutable",
            ));
        }
        let loaded = unsafe { &mut *a.executable.cast::<LoadedExecutableInner>() };
        loaded.deleted = true;
        Ok(())
    })
}

unsafe extern "C" fn loaded_executable_is_deleted(
    args: *mut PJRT_LoadedExecutable_IsDeleted_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.executable.cast::<LoadedExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_LoadedExecutable",
            ));
        }
        let loaded = unsafe { &*a.executable.cast::<LoadedExecutableInner>() };
        a.is_deleted = loaded.deleted;
        Ok(())
    })
}

unsafe extern "C" fn loaded_executable_execute(
    args: *mut PJRT_LoadedExecutable_Execute_Args,
) -> *mut PJRT_Error {
    guard_ffi(|| {
        let a = unsafe { validate_args_mut(args)? };
        if check_const_ptr_meta(a.executable.cast::<LoadedExecutableInner>()).is_err() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null PJRT_LoadedExecutable",
            ));
        }
        let loaded = unsafe { &*a.executable.cast::<LoadedExecutableInner>() };
        if loaded.deleted {
            return Err(make_error(
                PJRT_Error_Code::FailedPrecondition,
                "cannot execute deleted PJRT_LoadedExecutable",
            ));
        }
        if a.num_devices != 1 {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                format!("expected num_devices == 1, got {}", a.num_devices),
            ));
        }

        let dev_arg_lists = unsafe { borrow_const_slice(a.argument_lists, a.num_devices) }
            .map_err(|_| make_error(PJRT_Error_Code::InvalidArgument, "invalid argument_lists"))?;
        let arg_ptrs = unsafe { borrow_const_slice(dev_arg_lists[0], a.num_args) }.map_err(|_| {
            make_error(
                PJRT_Error_Code::InvalidArgument,
                "invalid device 0 argument array",
            )
        })?;

        let mut inputs = Vec::with_capacity(arg_ptrs.len());
        for &buf_ptr in arg_ptrs {
            if check_const_ptr_meta(buf_ptr.cast::<BufferInner>()).is_err() {
                return Err(make_error(
                    PJRT_Error_Code::InvalidArgument,
                    "null or misaligned input PJRT_Buffer",
                ));
            }
            let b = unsafe { &*buf_ptr.cast::<BufferInner>() };
            if b.deleted {
                return Err(make_error(
                    PJRT_Error_Code::FailedPrecondition,
                    "input PJRT_Buffer has been deleted",
                ));
            }
            inputs.push(b.data.clone());
        }

        let outputs = execute_mock_npu(&loaded.inner.artifact, &inputs)
            .map_err(|e| make_error(PJRT_Error_Code::InvalidArgument, e.to_string()))?;

        let dev_out_lists = unsafe { borrow_const_slice(a.output_lists, a.num_devices) }
            .map_err(|_| make_error(PJRT_Error_Code::InvalidArgument, "invalid output_lists"))?;
        let out_base = dev_out_lists[0];
        if out_base.is_null() || !out_base.is_aligned() {
            return Err(make_error(
                PJRT_Error_Code::InvalidArgument,
                "null or misaligned output buffer slot array",
            ));
        }

        for (idx, out_tensor) in outputs.into_iter().enumerate() {
            let dims: Vec<i64> = out_tensor.ty.shape.iter().map(|&d| d as i64).collect();
            let boxed = Box::new(BufferInner {
                data: out_tensor,
                dims,
                deleted: false,
            });
            unsafe {
                ptr::write(out_base.add(idx), Box::into_raw(boxed).cast::<PJRT_Buffer>());
            }
        }

        if !a.device_complete_events.is_null() {
            if !a.device_complete_events.is_aligned() {
                return Err(make_error(
                    PJRT_Error_Code::InvalidArgument,
                    "misaligned device_complete_events",
                ));
            }
            let ev = Box::new(EventInner { error: None });
            unsafe {
                ptr::write(a.device_complete_events, Box::into_raw(ev).cast::<PJRT_Event>());
            }
        }

        Ok(())
    })
}

// ============================================================================
// Static PJRT_Api Table & Official Exported Symbol `GetPjrtApi`
// ============================================================================

static PJRT_API_TABLE: PJRT_Api = PJRT_Api {
    struct_size: size_of::<PJRT_Api>(),
    extension_start: ptr::null_mut(),
    pjrt_api_version: PJRT_Api_Version {
        struct_size: size_of::<PJRT_Api_Version>(),
        extension_start: ptr::null_mut(),
        major_version: PJRT_API_MAJOR,
        minor_version: PJRT_API_MINOR,
    },
    PJRT_Error_Destroy: error_destroy,
    PJRT_Error_Message: error_message,
    PJRT_Error_GetCode: error_get_code,
    PJRT_Plugin_Initialize: plugin_initialize,
    PJRT_Plugin_Attributes: plugin_attributes,
    PJRT_Client_Create: client_create,
    PJRT_Client_Destroy: client_destroy,
    PJRT_Client_PlatformName: client_platform_name,
    PJRT_Client_PlatformVersion: client_platform_version,
    PJRT_Client_ProcessIndex: client_process_index,
    PJRT_Client_Devices: client_devices,
    PJRT_Client_AddressableDevices: client_devices,
    PJRT_Client_AddressableMemories: client_addressable_memories,
    PJRT_Client_DefaultDeviceAssignment: client_default_device_assignment,
    PJRT_Client_BufferFromHostBuffer: client_buffer_from_host_buffer,
    PJRT_Client_Compile: client_compile,
    PJRT_Device_GetDescription: device_get_description,
    PJRT_Device_IsAddressable: device_is_addressable,
    PJRT_Device_LocalHardwareId: device_local_hardware_id,
    PJRT_Device_AddressableMemories: device_addressable_memories,
    PJRT_Device_DefaultMemory: device_default_memory,
    PJRT_DeviceDescription_Id: device_desc_id,
    PJRT_DeviceDescription_DeviceKind: device_desc_kind,
    PJRT_Memory_Id: memory_id,
    PJRT_Memory_Kind: memory_kind,
    PJRT_TopologyDescription_Create: topology_create,
    PJRT_TopologyDescription_Destroy: topology_destroy,
    PJRT_TopologyDescription_PlatformName: topology_platform_name,
    PJRT_TopologyDescription_GetDeviceDescriptions: topology_get_device_descriptions,
    PJRT_Buffer_Destroy: buffer_destroy,
    PJRT_Buffer_ElementType: buffer_element_type,
    PJRT_Buffer_Dimensions: buffer_dimensions,
    PJRT_Buffer_OnDeviceSizeInBytes: buffer_on_device_size,
    PJRT_Buffer_Delete: buffer_delete,
    PJRT_Buffer_IsDeleted: buffer_is_deleted,
    PJRT_Buffer_ToHostBuffer: buffer_to_host_buffer,
    PJRT_Buffer_ReadyEvent: buffer_ready_event,
    PJRT_Event_Destroy: event_destroy,
    PJRT_Event_IsReady: event_is_ready,
    PJRT_Event_Error: event_error,
    PJRT_Event_Await: event_await,
    PJRT_Executable_Destroy: executable_destroy,
    PJRT_Executable_Name: executable_name,
    PJRT_Executable_NumOutputs: executable_num_outputs,
    PJRT_Executable_Serialize: executable_serialize,
    PJRT_Executable_DeserializeAndLoad: executable_deserialize_and_load,
    PJRT_LoadedExecutable_Destroy: loaded_executable_destroy,
    PJRT_LoadedExecutable_GetExecutable: loaded_executable_get_executable,
    PJRT_LoadedExecutable_Delete: loaded_executable_delete,
    PJRT_LoadedExecutable_IsDeleted: loaded_executable_is_deleted,
    PJRT_LoadedExecutable_Execute: loaded_executable_execute,
};

/// Official OpenXLA PJRT plugin entry point exported by the shared library.
#[no_mangle]
pub extern "C" fn GetPjrtApi() -> *const PJRT_Api {
    let _ = align_of::<PJRT_Api>();
    &PJRT_API_TABLE
}

#[cfg(kani)]
mod kani_plugin_proofs {
    use super::*;

    #[kani::proof]
    fn kani_get_pjrt_api_table_valid() {
        let api_ptr = GetPjrtApi();
        assert!(!api_ptr.is_null());
        let api = unsafe { &*api_ptr };
        assert_eq!(api.struct_size, size_of::<PJRT_Api>());
        assert_eq!(api.pjrt_api_version.major_version, PJRT_API_MAJOR);
        assert_eq!(api.pjrt_api_version.minor_version, PJRT_API_MINOR);
    }

    #[kani::proof]
    fn kani_serialized_executable_decode_no_panic() {
        let buf: [u8; 24] = kani::any();
        let _ = decode_serialized_executable(&buf);
    }
}
