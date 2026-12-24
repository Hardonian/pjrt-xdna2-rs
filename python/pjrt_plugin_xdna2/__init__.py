# SPDX-License-Identifier: Apache-2.0
"""Python OpenXLA PJRT plugin entry point and ctypes loader for `pjrt-xdna2-plugin`."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

PJRT_API_MAJOR = 0
PJRT_API_MINOR = 56


def _lib_filename() -> str:
    if sys.platform == "win32":
        return "pjrt_xdna2_plugin.dll"
    if sys.platform == "darwin":
        return "libpjrt_xdna2_plugin.dylib"
    return "libpjrt_xdna2_plugin.so"


def library_path(repo_root: Path | None = None) -> Path:
    """Locate the compiled `pjrt_xdna2_plugin` shared library."""
    env_override = os.environ.get("PJRT_XDNA2_LIBRARY_PATH")
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p

    root = repo_root or Path(__file__).resolve().parents[2]
    fname = _lib_filename()
    for profile in ("release", "debug"):
        direct = root / "target" / profile / fname
        if direct.is_file():
            return direct
        # Cargo 1.100+ build-dir layout fallback
        profile_dir = root / "target" / profile
        if profile_dir.is_dir():
            matches = sorted(
                profile_dir.rglob(fname),
                key=lambda x: x.stat().st_mtime_ns,
                reverse=True,
            )
            if matches:
                return matches[0]
    raise FileNotFoundError(
        f"Could not find {fname} under {root / 'target'}. Run `cargo build -p pjrt-xdna2-plugin --release`."
    )


def initialize() -> str:
    """JAX `jax_plugins` entry point: registers `xdna2` PJRT plugin if JAX is installed."""
    lib = str(library_path())
    try:
        import jax._src.xla_bridge as xb  # type: ignore[import-not-found]

        xb.register_plugin("xdna2", priority=500, library_path=lib, options=None)
    except ImportError:
        pass
    return lib


class PJRT_Api_Version(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("major_version", ctypes.c_int32),
        ("minor_version", ctypes.c_int32),
    ]


class PJRT_Plugin_Initialize_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
    ]


class PJRT_NamedValue(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("name", ctypes.c_char_p),
        ("name_size", ctypes.c_size_t),
        ("value_type", ctypes.c_int32),
        ("int64_value", ctypes.c_int64),
        ("string_value", ctypes.c_char_p),
        ("value_size", ctypes.c_size_t),
    ]


class PJRT_Client_Create_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("create_options", ctypes.POINTER(PJRT_NamedValue)),
        ("num_options", ctypes.c_size_t),
        ("client", ctypes.c_void_p),
    ]


class PJRT_Client_Destroy_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
    ]


class PJRT_Client_PlatformName_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("platform_name", ctypes.c_char_p),
        ("platform_name_size", ctypes.c_size_t),
    ]


class PJRT_Client_AddressableMemories_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("memories", ctypes.POINTER(ctypes.c_void_p)),
        ("num_memories", ctypes.c_size_t),
    ]


class PJRT_Memory_Kind_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("memory", ctypes.c_void_p),
        ("kind", ctypes.c_char_p),
        ("kind_size", ctypes.c_size_t),
    ]


class PJRT_Error_Destroy_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("error", ctypes.c_void_p),
    ]


class PJRT_Error_GetCode_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("error", ctypes.c_void_p),
        ("code", ctypes.c_int32),
    ]


class PJRT_Executable_DeserializeAndLoad_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("serialized_executable", ctypes.c_char_p),
        ("serialized_executable_size", ctypes.c_size_t),
        ("loaded_executable", ctypes.c_void_p),
    ]


class PJRT_LoadedExecutable_Destroy_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
    ]


FN_VOID_PTR = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
FN_ERR_PTR = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)


class PJRT_Api(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("pjrt_api_version", PJRT_Api_Version),
        ("PJRT_Error_Destroy", FN_VOID_PTR),
        ("PJRT_Error_Message", FN_VOID_PTR),
        ("PJRT_Error_GetCode", FN_ERR_PTR),
        ("PJRT_Plugin_Initialize", FN_ERR_PTR),
        ("PJRT_Plugin_Attributes", FN_ERR_PTR),
        ("PJRT_Client_Create", FN_ERR_PTR),
        ("PJRT_Client_Destroy", FN_ERR_PTR),
        ("PJRT_Client_PlatformName", FN_ERR_PTR),
        ("PJRT_Client_PlatformVersion", FN_ERR_PTR),
        ("PJRT_Client_ProcessIndex", FN_ERR_PTR),
        ("PJRT_Client_Devices", FN_ERR_PTR),
        ("PJRT_Client_AddressableDevices", FN_ERR_PTR),
        ("PJRT_Client_AddressableMemories", FN_ERR_PTR),
        ("PJRT_Client_DefaultDeviceAssignment", FN_ERR_PTR),
        ("PJRT_Client_BufferFromHostBuffer", FN_ERR_PTR),
        ("PJRT_Client_Compile", FN_ERR_PTR),
        ("PJRT_Device_GetDescription", FN_ERR_PTR),
        ("PJRT_Device_IsAddressable", FN_ERR_PTR),
        ("PJRT_Device_LocalHardwareId", FN_ERR_PTR),
        ("PJRT_Device_AddressableMemories", FN_ERR_PTR),
        ("PJRT_Device_DefaultMemory", FN_ERR_PTR),
        ("PJRT_DeviceDescription_Id", FN_ERR_PTR),
        ("PJRT_DeviceDescription_DeviceKind", FN_ERR_PTR),
        ("PJRT_Memory_Id", FN_ERR_PTR),
        ("PJRT_Memory_Kind", FN_ERR_PTR),
        ("PJRT_TopologyDescription_Create", FN_ERR_PTR),
        ("PJRT_TopologyDescription_Destroy", FN_ERR_PTR),
        ("PJRT_TopologyDescription_PlatformName", FN_ERR_PTR),
        ("PJRT_TopologyDescription_GetDeviceDescriptions", FN_ERR_PTR),
        ("PJRT_Buffer_Destroy", FN_ERR_PTR),
        ("PJRT_Buffer_ElementType", FN_ERR_PTR),
        ("PJRT_Buffer_Dimensions", FN_ERR_PTR),
        ("PJRT_Buffer_OnDeviceSizeInBytes", FN_ERR_PTR),
        ("PJRT_Buffer_Delete", FN_ERR_PTR),
        ("PJRT_Buffer_IsDeleted", FN_ERR_PTR),
        ("PJRT_Buffer_ToHostBuffer", FN_ERR_PTR),
        ("PJRT_Buffer_ReadyEvent", FN_ERR_PTR),
        ("PJRT_Event_Destroy", FN_ERR_PTR),
        ("PJRT_Event_IsReady", FN_ERR_PTR),
        ("PJRT_Event_Error", FN_ERR_PTR),
        ("PJRT_Event_Await", FN_ERR_PTR),
        ("PJRT_Executable_Destroy", FN_ERR_PTR),
        ("PJRT_Executable_Name", FN_ERR_PTR),
        ("PJRT_Executable_NumOutputs", FN_ERR_PTR),
        ("PJRT_Executable_Serialize", FN_ERR_PTR),
        ("PJRT_Executable_DeserializeAndLoad", FN_ERR_PTR),
        ("PJRT_LoadedExecutable_Destroy", FN_ERR_PTR),
        ("PJRT_LoadedExecutable_GetExecutable", FN_ERR_PTR),
        ("PJRT_LoadedExecutable_Delete", FN_ERR_PTR),
        ("PJRT_LoadedExecutable_IsDeleted", FN_ERR_PTR),
        ("PJRT_LoadedExecutable_Execute", FN_ERR_PTR),
    ]


def load_pjrt_api(repo_root: Path | None = None) -> tuple[ctypes.CDLL, PJRT_Api]:
    """Load the compiled `cdylib` and return `(cdll_handle, PJRT_Api)`."""
    path = library_path(repo_root)
    lib = ctypes.CDLL(str(path))
    lib.GetPjrtApi.restype = ctypes.POINTER(PJRT_Api)
    lib.GetPjrtApi.argtypes = []
    api_ptr = lib.GetPjrtApi()
    if not api_ptr:
        raise RuntimeError("GetPjrtApi returned NULL")
    return lib, api_ptr.contents
