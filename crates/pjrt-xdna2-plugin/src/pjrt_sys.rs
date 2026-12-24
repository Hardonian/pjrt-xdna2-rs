// SPDX-License-Identifier: Apache-2.0
//! OpenXLA PJRT C-ABI `#[repr(C)]` struct and function-table definitions (v0.56).

#![allow(non_camel_case_types, non_snake_case)]

use core::ffi::{c_char, c_void};

pub const PJRT_API_MAJOR: i32 = 0;
pub const PJRT_API_MINOR: i32 = 56;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PJRT_Error_Code {
    Ok = 0,
    Cancelled = 1,
    Unknown = 2,
    InvalidArgument = 3,
    DeadlineExceeded = 4,
    NotFound = 5,
    AlreadyExists = 6,
    PermissionDenied = 7,
    ResourceExhausted = 8,
    FailedPrecondition = 9,
    Aborted = 10,
    OutOfRange = 11,
    Unimplemented = 12,
    Internal = 13,
    Unavailable = 14,
    DataLoss = 15,
    Unauthenticated = 16,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PJRT_Buffer_Type {
    Invalid = 0,
    Pred = 1,
    S8 = 2,
    S16 = 3,
    S32 = 4,
    S64 = 5,
    U8 = 6,
    U16 = 7,
    U32 = 8,
    U64 = 9,
    F16 = 10,
    F32 = 11,
    F64 = 12,
    Bf16 = 13,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PJRT_HostBufferSemantics {
    ImmutableOnlyDuringCall = 0,
    ImmutableUntilTransferCompletes = 1,
    ImmutableZeroCopy = 2,
    MutableZeroCopy = 3,
}

#[repr(C)]
pub struct PJRT_Extension_Base {
    pub struct_size: usize,
    pub ext_type: i32,
    pub next: *mut PJRT_Extension_Base,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Api_Version {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub major_version: i32,
    pub minor_version: i32,
}

#[repr(C)]
pub struct PJRT_Error {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_Client {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_Device {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_DeviceDescription {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_TopologyDescription {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_Memory {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_Buffer {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_Event {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_Executable {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_LoadedExecutable {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
pub struct PJRT_SerializedExecutable {
    pub(crate) _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_NamedValue {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub name: *const c_char,
    pub name_size: usize,
    pub value_type: i32,
    pub int64_value: i64,
    pub string_value: *const c_char,
    pub value_size: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Program {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub code: *mut c_char,
    pub code_size: usize,
    pub format: *const c_char,
    pub format_size: usize,
}

// --- Error ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Error_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *mut PJRT_Error,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Error_Message_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *const PJRT_Error,
    pub message: *const c_char,
    pub message_size: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Error_GetCode_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub error: *const PJRT_Error,
    pub code: PJRT_Error_Code,
}

// --- Plugin ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Plugin_Initialize_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Plugin_Attributes_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub attributes: *const PJRT_NamedValue,
    pub num_attributes: usize,
}

// --- Client ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_Create_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub create_options: *const PJRT_NamedValue,
    pub num_options: usize,
    pub client: *mut PJRT_Client,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_PlatformName_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub platform_name: *const c_char,
    pub platform_name_size: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_PlatformVersion_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub platform_version: *const c_char,
    pub platform_version_size: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_ProcessIndex_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub process_index: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_Devices_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub devices: *const *mut PJRT_Device,
    pub num_devices: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_AddressableMemories_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub memories: *const *mut PJRT_Memory,
    pub num_memories: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_DefaultDeviceAssignment_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub num_replicas: i32,
    pub num_partitions: i32,
    pub default_assignment_size: usize,
    pub default_assignment: *mut i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_BufferFromHostBuffer_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub data: *const c_void,
    pub buffer_type: PJRT_Buffer_Type,
    pub dims: *const i64,
    pub num_dims: usize,
    pub byte_strides: *const i64,
    pub num_byte_strides: usize,
    pub host_buffer_semantics: PJRT_HostBufferSemantics,
    pub device: *mut PJRT_Device,
    pub memory: *mut PJRT_Memory,
    pub done_with_host_buffer: *mut PJRT_Event,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_Compile_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub program: *const PJRT_Program,
    pub compile_options: *const c_char,
    pub compile_options_size: usize,
    pub executable: *mut PJRT_LoadedExecutable,
}

// --- Device & DeviceDescription ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Device_GetDescription_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub device_description: *mut PJRT_DeviceDescription,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Device_IsAddressable_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub is_addressable: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Device_LocalHardwareId_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub local_hardware_id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Device_AddressableMemories_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub memories: *const *mut PJRT_Memory,
    pub num_memories: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Device_DefaultMemory_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device: *mut PJRT_Device,
    pub memory: *mut PJRT_Memory,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_DeviceDescription_Id_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device_description: *mut PJRT_DeviceDescription,
    pub id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_DeviceDescription_DeviceKind_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub device_description: *mut PJRT_DeviceDescription,
    pub device_kind: *const c_char,
    pub device_kind_size: usize,
}

// --- Memory ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Memory_Id_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub memory: *mut PJRT_Memory,
    pub id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Memory_Kind_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub memory: *mut PJRT_Memory,
    pub kind: *const c_char,
    pub kind_size: usize,
}

// --- Topology ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TopologyDescription_Create_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub topology: *mut PJRT_TopologyDescription,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TopologyDescription_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub topology: *mut PJRT_TopologyDescription,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TopologyDescription_PlatformName_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub topology: *mut PJRT_TopologyDescription,
    pub platform_name: *const c_char,
    pub platform_name_size: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TopologyDescription_GetDeviceDescriptions_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub topology: *mut PJRT_TopologyDescription,
    pub descriptions: *const *mut PJRT_DeviceDescription,
    pub num_descriptions: usize,
}

// --- Buffer ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_ElementType_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub element_type: PJRT_Buffer_Type,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_Dimensions_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub dims: *const i64,
    pub num_dims: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_OnDeviceSizeInBytes_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub on_device_size_in_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_Delete_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_IsDeleted_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub is_deleted: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_ToHostBuffer_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub src: *mut PJRT_Buffer,
    pub dst: *mut c_void,
    pub dst_size: usize,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_ReadyEvent_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub buffer: *mut PJRT_Buffer,
    pub event: *mut PJRT_Event,
}

// --- Event ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Event_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Event_IsReady_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
    pub is_ready: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Event_Error_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Event_Await_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub event: *mut PJRT_Event,
}

// --- Executable & LoadedExecutable ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Executable_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_Executable,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Executable_Name_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_Executable,
    pub executable_name: *const c_char,
    pub executable_name_size: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Executable_NumOutputs_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_Executable,
    pub num_outputs: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Executable_Serialize_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *const PJRT_Executable,
    pub serialized_bytes: *const c_char,
    pub serialized_bytes_size: usize,
    pub serialized_executable: *mut PJRT_SerializedExecutable,
    pub serialized_executable_deleter: Option<unsafe extern "C" fn(*mut PJRT_SerializedExecutable)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Executable_DeserializeAndLoad_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub client: *mut PJRT_Client,
    pub serialized_executable: *const c_char,
    pub serialized_executable_size: usize,
    pub loaded_executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_LoadedExecutable_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_LoadedExecutable_GetExecutable_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub loaded_executable: *mut PJRT_LoadedExecutable,
    pub executable: *mut PJRT_Executable,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_LoadedExecutable_Delete_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_LoadedExecutable_IsDeleted_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
    pub is_deleted: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_LoadedExecutable_Execute_Args {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub executable: *mut PJRT_LoadedExecutable,
    pub num_devices: usize,
    pub num_args: usize,
    pub argument_lists: *const *const *mut PJRT_Buffer,
    pub output_lists: *const *mut *mut PJRT_Buffer,
    pub device_complete_events: *mut *mut PJRT_Event,
}

/// Top-level `PJRT_Api` table returned by `GetPjrtApi()`.
#[repr(C)]
pub struct PJRT_Api {
    pub struct_size: usize,
    pub extension_start: *mut PJRT_Extension_Base,
    pub pjrt_api_version: PJRT_Api_Version,

    pub PJRT_Error_Destroy: unsafe extern "C" fn(*mut PJRT_Error_Destroy_Args),
    pub PJRT_Error_Message: unsafe extern "C" fn(*mut PJRT_Error_Message_Args),
    pub PJRT_Error_GetCode: unsafe extern "C" fn(*mut PJRT_Error_GetCode_Args) -> *mut PJRT_Error,

    pub PJRT_Plugin_Initialize:
        unsafe extern "C" fn(*mut PJRT_Plugin_Initialize_Args) -> *mut PJRT_Error,
    pub PJRT_Plugin_Attributes:
        unsafe extern "C" fn(*mut PJRT_Plugin_Attributes_Args) -> *mut PJRT_Error,

    pub PJRT_Client_Create: unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> *mut PJRT_Error,
    pub PJRT_Client_Destroy: unsafe extern "C" fn(*mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error,
    pub PJRT_Client_PlatformName:
        unsafe extern "C" fn(*mut PJRT_Client_PlatformName_Args) -> *mut PJRT_Error,
    pub PJRT_Client_PlatformVersion:
        unsafe extern "C" fn(*mut PJRT_Client_PlatformVersion_Args) -> *mut PJRT_Error,
    pub PJRT_Client_ProcessIndex:
        unsafe extern "C" fn(*mut PJRT_Client_ProcessIndex_Args) -> *mut PJRT_Error,
    pub PJRT_Client_Devices: unsafe extern "C" fn(*mut PJRT_Client_Devices_Args) -> *mut PJRT_Error,
    pub PJRT_Client_AddressableDevices:
        unsafe extern "C" fn(*mut PJRT_Client_Devices_Args) -> *mut PJRT_Error,
    pub PJRT_Client_AddressableMemories:
        unsafe extern "C" fn(*mut PJRT_Client_AddressableMemories_Args) -> *mut PJRT_Error,
    pub PJRT_Client_DefaultDeviceAssignment:
        unsafe extern "C" fn(*mut PJRT_Client_DefaultDeviceAssignment_Args) -> *mut PJRT_Error,
    pub PJRT_Client_BufferFromHostBuffer:
        unsafe extern "C" fn(*mut PJRT_Client_BufferFromHostBuffer_Args) -> *mut PJRT_Error,
    pub PJRT_Client_Compile: unsafe extern "C" fn(*mut PJRT_Client_Compile_Args) -> *mut PJRT_Error,

    pub PJRT_Device_GetDescription:
        unsafe extern "C" fn(*mut PJRT_Device_GetDescription_Args) -> *mut PJRT_Error,
    pub PJRT_Device_IsAddressable:
        unsafe extern "C" fn(*mut PJRT_Device_IsAddressable_Args) -> *mut PJRT_Error,
    pub PJRT_Device_LocalHardwareId:
        unsafe extern "C" fn(*mut PJRT_Device_LocalHardwareId_Args) -> *mut PJRT_Error,
    pub PJRT_Device_AddressableMemories:
        unsafe extern "C" fn(*mut PJRT_Device_AddressableMemories_Args) -> *mut PJRT_Error,
    pub PJRT_Device_DefaultMemory:
        unsafe extern "C" fn(*mut PJRT_Device_DefaultMemory_Args) -> *mut PJRT_Error,

    pub PJRT_DeviceDescription_Id:
        unsafe extern "C" fn(*mut PJRT_DeviceDescription_Id_Args) -> *mut PJRT_Error,
    pub PJRT_DeviceDescription_DeviceKind:
        unsafe extern "C" fn(*mut PJRT_DeviceDescription_DeviceKind_Args) -> *mut PJRT_Error,

    pub PJRT_Memory_Id: unsafe extern "C" fn(*mut PJRT_Memory_Id_Args) -> *mut PJRT_Error,
    pub PJRT_Memory_Kind: unsafe extern "C" fn(*mut PJRT_Memory_Kind_Args) -> *mut PJRT_Error,

    pub PJRT_TopologyDescription_Create:
        unsafe extern "C" fn(*mut PJRT_TopologyDescription_Create_Args) -> *mut PJRT_Error,
    pub PJRT_TopologyDescription_Destroy:
        unsafe extern "C" fn(*mut PJRT_TopologyDescription_Destroy_Args) -> *mut PJRT_Error,
    pub PJRT_TopologyDescription_PlatformName:
        unsafe extern "C" fn(*mut PJRT_TopologyDescription_PlatformName_Args) -> *mut PJRT_Error,
    pub PJRT_TopologyDescription_GetDeviceDescriptions:
        unsafe extern "C" fn(*mut PJRT_TopologyDescription_GetDeviceDescriptions_Args) -> *mut PJRT_Error,

    pub PJRT_Buffer_Destroy: unsafe extern "C" fn(*mut PJRT_Buffer_Destroy_Args) -> *mut PJRT_Error,
    pub PJRT_Buffer_ElementType:
        unsafe extern "C" fn(*mut PJRT_Buffer_ElementType_Args) -> *mut PJRT_Error,
    pub PJRT_Buffer_Dimensions:
        unsafe extern "C" fn(*mut PJRT_Buffer_Dimensions_Args) -> *mut PJRT_Error,
    pub PJRT_Buffer_OnDeviceSizeInBytes:
        unsafe extern "C" fn(*mut PJRT_Buffer_OnDeviceSizeInBytes_Args) -> *mut PJRT_Error,
    pub PJRT_Buffer_Delete: unsafe extern "C" fn(*mut PJRT_Buffer_Delete_Args) -> *mut PJRT_Error,
    pub PJRT_Buffer_IsDeleted:
        unsafe extern "C" fn(*mut PJRT_Buffer_IsDeleted_Args) -> *mut PJRT_Error,
    pub PJRT_Buffer_ToHostBuffer:
        unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> *mut PJRT_Error,
    pub PJRT_Buffer_ReadyEvent:
        unsafe extern "C" fn(*mut PJRT_Buffer_ReadyEvent_Args) -> *mut PJRT_Error,

    pub PJRT_Event_Destroy: unsafe extern "C" fn(*mut PJRT_Event_Destroy_Args) -> *mut PJRT_Error,
    pub PJRT_Event_IsReady: unsafe extern "C" fn(*mut PJRT_Event_IsReady_Args) -> *mut PJRT_Error,
    pub PJRT_Event_Error: unsafe extern "C" fn(*mut PJRT_Event_Error_Args) -> *mut PJRT_Error,
    pub PJRT_Event_Await: unsafe extern "C" fn(*mut PJRT_Event_Await_Args) -> *mut PJRT_Error,

    pub PJRT_Executable_Destroy:
        unsafe extern "C" fn(*mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error,
    pub PJRT_Executable_Name:
        unsafe extern "C" fn(*mut PJRT_Executable_Name_Args) -> *mut PJRT_Error,
    pub PJRT_Executable_NumOutputs:
        unsafe extern "C" fn(*mut PJRT_Executable_NumOutputs_Args) -> *mut PJRT_Error,
    pub PJRT_Executable_Serialize:
        unsafe extern "C" fn(*mut PJRT_Executable_Serialize_Args) -> *mut PJRT_Error,
    pub PJRT_Executable_DeserializeAndLoad:
        unsafe extern "C" fn(*mut PJRT_Executable_DeserializeAndLoad_Args) -> *mut PJRT_Error,

    pub PJRT_LoadedExecutable_Destroy:
        unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error,
    pub PJRT_LoadedExecutable_GetExecutable:
        unsafe extern "C" fn(*mut PJRT_LoadedExecutable_GetExecutable_Args) -> *mut PJRT_Error,
    pub PJRT_LoadedExecutable_Delete:
        unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Delete_Args) -> *mut PJRT_Error,
    pub PJRT_LoadedExecutable_IsDeleted:
        unsafe extern "C" fn(*mut PJRT_LoadedExecutable_IsDeleted_Args) -> *mut PJRT_Error,
    pub PJRT_LoadedExecutable_Execute:
        unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Execute_Args) -> *mut PJRT_Error,
}

unsafe impl Sync for PJRT_Api {}
