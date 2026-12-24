# SPDX-License-Identifier: Apache-2.0
"""Python ctypes integration tests against the compiled `pjrt_xdna2_plugin` shared library,
including cross-language Ed25519 receipt signing (Python) -> fail-closed verification (Rust)."""

from __future__ import annotations

import ctypes
import struct
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pjrt_plugin_xdna2 as pjrt  # noqa: E402
import receipt_bind as rb  # noqa: E402

SERIALIZED_MAGIC = b"XDNA2PJRT\x01"


def _ensure_cdylib_built() -> Path:
    subprocess.check_call(
        ["cargo", "build", "-p", "pjrt-xdna2-plugin", "--release"],
        cwd=REPO_ROOT,
    )
    return pjrt.library_path(REPO_ROOT)


def _encode_serialized_executable(program_bytes: bytes, receipt_json: bytes | None) -> bytes:
    rec = receipt_json or b""
    return SERIALIZED_MAGIC + struct.pack("<II", len(program_bytes), len(rec)) + program_bytes + rec


def test_ctypes_get_pjrt_api_lifecycle_and_memories() -> None:
    lib_path = _ensure_cdylib_built()
    assert lib_path.is_file()

    _lib, api = pjrt.load_pjrt_api(REPO_ROOT)
    assert api.struct_size == ctypes.sizeof(pjrt.PJRT_Api)
    assert api.pjrt_api_version.major_version == pjrt.PJRT_API_MAJOR
    assert api.pjrt_api_version.minor_version == pjrt.PJRT_API_MINOR

    init_args = pjrt.PJRT_Plugin_Initialize_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Plugin_Initialize_Args),
        extension_start=None,
    )
    assert api.PJRT_Plugin_Initialize(ctypes.byref(init_args)) is None

    create_args = pjrt.PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_Create_Args),
        extension_start=None,
        create_options=None,
        num_options=0,
        client=None,
    )
    assert api.PJRT_Client_Create(ctypes.byref(create_args)) is None
    assert create_args.client is not None

    pname_args = pjrt.PJRT_Client_PlatformName_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_PlatformName_Args),
        extension_start=None,
        client=create_args.client,
    )
    assert api.PJRT_Client_PlatformName(ctypes.byref(pname_args)) is None
    assert ctypes.string_at(pname_args.platform_name, pname_args.platform_name_size) == b"xdna2"

    mem_args = pjrt.PJRT_Client_AddressableMemories_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_AddressableMemories_Args),
        extension_start=None,
        client=create_args.client,
    )
    assert api.PJRT_Client_AddressableMemories(ctypes.byref(mem_args)) is None
    assert mem_args.num_memories == 3
    kinds = []
    for i in range(mem_args.num_memories):
        mk = pjrt.PJRT_Memory_Kind_Args(
            struct_size=ctypes.sizeof(pjrt.PJRT_Memory_Kind_Args),
            extension_start=None,
            memory=mem_args.memories[i],
        )
        assert api.PJRT_Memory_Kind(ctypes.byref(mk)) is None
        kinds.append(ctypes.string_at(mk.kind, mk.kind_size).decode("utf-8"))
    assert kinds == ["host_ddr", "xdna2_mem_tile_512k", "xdna2_compute_tile_64k"]

    destroy_args = pjrt.PJRT_Client_Destroy_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_Destroy_Args),
        extension_start=None,
        client=create_args.client,
    )
    assert api.PJRT_Client_Destroy(ctypes.byref(destroy_args)) is None


def test_cross_language_python_ed25519_receipt_verified_in_rust_pjrt_loader(
    tmp_path: Path,
) -> None:
    """Signs a StableHLO program in Python (`cryptography` Ed25519) and verifies it inside
    the compiled Rust `PJRT_Executable_DeserializeAndLoad` C-ABI loader (pure-Rust RFC 8032)."""
    _ensure_cdylib_built()
    _lib, api = pjrt.load_pjrt_api(REPO_ROOT)

    ir_bytes = (
        b"module @signed_add {\n"
        b"  func.func @main(%a: tensor<16xf32>, %b: tensor<16xf32>) -> (tensor<16xf32>) {\n"
        b"    %0 = stablehlo.add %a, %b : tensor<16xf32>\n"
        b"    return %0 : tensor<16xf32>\n"
        b"  }\n"
        b"}\n"
    )
    prog_file = tmp_path / "signed_add.mlir"
    prog_file.write_bytes(ir_bytes)

    priv_raw, pub_raw = rb.generate_ed25519_keypair()
    pub_hex = pub_raw.hex().encode("ascii")
    rustc_info = rb.probe_rustc_info()
    git_info = rb.probe_git_info(REPO_ROOT)
    payload = rb.build_receipt_payload(
        artifact_path=prog_file,
        artifact_display_path="signed_add.mlir",
        artifact_kind="stablehlo-program",
        target_triple="aie2p-amd-xdna2",
        opt_level="2",
        rustc_info=rustc_info,
        git_info=git_info,
        align_bytes=64,
        sram_limit_bytes=65_536,
        regions=[{"offset": 0, "size": 16_384}, {"offset": 16_384, "size": 16_384}],
        kraken_panic_free_verified=True,
        miri_c_abi_verified=True,
        xdna2_hw_conformance="skipped_no_hardware",
    )
    envelope = rb.sign_receipt_payload(payload, priv_raw)
    receipt_bytes = rb.canonical_json_bytes(envelope)

    # Create PJRT client with pinned Ed25519 public key
    opt_name = b"pinned_public_key_hex"
    opt = pjrt.PJRT_NamedValue(
        struct_size=ctypes.sizeof(pjrt.PJRT_NamedValue),
        extension_start=None,
        name=opt_name,
        name_size=len(opt_name),
        value_type=0,
        int64_value=0,
        string_value=pub_hex,
        value_size=len(pub_hex),
    )
    create_args = pjrt.PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_Create_Args),
        extension_start=None,
        create_options=ctypes.pointer(opt),
        num_options=1,
        client=None,
    )
    assert api.PJRT_Client_Create(ctypes.byref(create_args)) is None
    client = create_args.client

    # 1. Valid signed envelope -> loads cleanly in Rust PJRT!
    valid_blob = _encode_serialized_executable(ir_bytes, receipt_bytes)
    deser_ok = pjrt.PJRT_Executable_DeserializeAndLoad_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Executable_DeserializeAndLoad_Args),
        extension_start=None,
        client=client,
        serialized_executable=valid_blob,
        serialized_executable_size=len(valid_blob),
        loaded_executable=None,
    )
    err = api.PJRT_Executable_DeserializeAndLoad(ctypes.byref(deser_ok))
    assert err is None
    assert deser_ok.loaded_executable is not None

    ld = pjrt.PJRT_LoadedExecutable_Destroy_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_LoadedExecutable_Destroy_Args),
        extension_start=None,
        executable=deser_ok.loaded_executable,
    )
    assert api.PJRT_LoadedExecutable_Destroy(ctypes.byref(ld)) is None

    # 2. Tamper 1 byte in StableHLO program -> MUST fail closed with PermissionDenied (7)!
    tampered_ir = ir_bytes.replace(b"@signed_add", b"@tamper_add")
    bad_blob = _encode_serialized_executable(tampered_ir, receipt_bytes)
    deser_bad = pjrt.PJRT_Executable_DeserializeAndLoad_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Executable_DeserializeAndLoad_Args),
        extension_start=None,
        client=client,
        serialized_executable=bad_blob,
        serialized_executable_size=len(bad_blob),
        loaded_executable=None,
    )
    bad_err = api.PJRT_Executable_DeserializeAndLoad(ctypes.byref(deser_bad))
    assert bad_err is not None
    code_args = pjrt.PJRT_Error_GetCode_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Error_GetCode_Args),
        extension_start=None,
        error=bad_err,
        code=0,
    )
    assert api.PJRT_Error_GetCode(ctypes.byref(code_args)) is None
    assert code_args.code == 7  # PJRT_Error_Code::PermissionDenied
    ed = pjrt.PJRT_Error_Destroy_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Error_Destroy_Args),
        extension_start=None,
        error=bad_err,
    )
    api.PJRT_Error_Destroy(ctypes.byref(ed))

    cd = pjrt.PJRT_Client_Destroy_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_Destroy_Args),
        extension_start=None,
        client=client,
    )
    assert api.PJRT_Client_Destroy(ctypes.byref(cd)) is None
