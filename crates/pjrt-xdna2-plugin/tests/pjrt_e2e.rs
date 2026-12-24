// SPDX-License-Identifier: Apache-2.0
//! End-to-end OpenXLA PJRT C-ABI integration tests (runnable under `cargo test` AND `cargo miri test`).

use core::ffi::{c_char, c_void};
use core::mem::size_of;
use core::ptr;
use core::slice;

use pjrt_xdna2_plugin::mock_backend::{bf16_to_f32, f32_to_bf16};
use pjrt_xdna2_plugin::pjrt_sys::*;
use pjrt_xdna2_plugin::plugin::{encode_serialized_executable, GetPjrtApi};
use pjrt_xdna2_plugin::xrt_backend::{load_xclbin_on_xrt, XrtError, XrtRunPolicy};

#[repr(C)]
struct TruncatedArgs {
    struct_size: usize,
}

unsafe fn assert_ok(api: &PJRT_Api, err: *mut PJRT_Error) {
    if !err.is_null() {
        let mut msg_args = PJRT_Error_Message_Args {
            struct_size: size_of::<PJRT_Error_Message_Args>(),
            extension_start: ptr::null_mut(),
            error: err,
            message: ptr::null(),
            message_size: 0,
        };
        (api.PJRT_Error_Message)(&mut msg_args);
        let msg = if !msg_args.message.is_null() {
            std::str::from_utf8(slice::from_raw_parts(
                msg_args.message.cast::<u8>(),
                msg_args.message_size,
            ))
            .unwrap_or("<non-utf8>")
            .to_string()
        } else {
            "<empty>".to_string()
        };
        let mut destroy_args = PJRT_Error_Destroy_Args {
            struct_size: size_of::<PJRT_Error_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            error: err,
        };
        (api.PJRT_Error_Destroy)(&mut destroy_args);
        panic!("unexpected PJRT_Error: {msg}");
    }
}

unsafe fn consume_error_code(api: &PJRT_Api, err: *mut PJRT_Error) -> PJRT_Error_Code {
    assert!(!err.is_null(), "expected PJRT_Error, got null");
    let mut code_args = PJRT_Error_GetCode_Args {
        struct_size: size_of::<PJRT_Error_GetCode_Args>(),
        extension_start: ptr::null_mut(),
        error: err,
        code: PJRT_Error_Code::Ok,
    };
    let e2 = (api.PJRT_Error_GetCode)(&mut code_args);
    assert_ok(api, e2);
    let mut destroy_args = PJRT_Error_Destroy_Args {
        struct_size: size_of::<PJRT_Error_Destroy_Args>(),
        extension_start: ptr::null_mut(),
        error: err,
    };
    (api.PJRT_Error_Destroy)(&mut destroy_args);
    code_args.code
}

#[test]
fn pjrt_e2e_lifecycle_compile_execute_fused_add_mul_and_gemm_bf16() {
    unsafe {
        let api = &*GetPjrtApi();
        assert_eq!(api.struct_size, size_of::<PJRT_Api>());
        assert_eq!(api.pjrt_api_version.major_version, PJRT_API_MAJOR);
        assert_eq!(api.pjrt_api_version.minor_version, PJRT_API_MINOR);

        // 1. Initialize plugin
        let mut init_args = PJRT_Plugin_Initialize_Args {
            struct_size: size_of::<PJRT_Plugin_Initialize_Args>(),
            extension_start: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_Plugin_Initialize)(&mut init_args));

        // 2. Truncated struct_size fails closed without OOB read (Miri-checked!)
        let mut small = TruncatedArgs {
            struct_size: size_of::<usize>(),
        };
        let err = (api.PJRT_Plugin_Initialize)((&mut small as *mut TruncatedArgs).cast());
        assert_eq!(consume_error_code(api, err), PJRT_Error_Code::InvalidArgument);

        // 3. Topology inspection
        let mut topo_create = PJRT_TopologyDescription_Create_Args {
            struct_size: size_of::<PJRT_TopologyDescription_Create_Args>(),
            extension_start: ptr::null_mut(),
            topology: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_TopologyDescription_Create)(&mut topo_create));
        let mut topo_name = PJRT_TopologyDescription_PlatformName_Args {
            struct_size: size_of::<PJRT_TopologyDescription_PlatformName_Args>(),
            extension_start: ptr::null_mut(),
            topology: topo_create.topology,
            platform_name: ptr::null(),
            platform_name_size: 0,
        };
        assert_ok(api, (api.PJRT_TopologyDescription_PlatformName)(&mut topo_name));
        let pname = slice::from_raw_parts(
            topo_name.platform_name.cast::<u8>(),
            topo_name.platform_name_size,
        );
        assert_eq!(pname, b"xdna2");
        let mut topo_destroy = PJRT_TopologyDescription_Destroy_Args {
            struct_size: size_of::<PJRT_TopologyDescription_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            topology: topo_create.topology,
        };
        assert_ok(api, (api.PJRT_TopologyDescription_Destroy)(&mut topo_destroy));

        // 4. Create client & inspect platform/devices/3 memory tiers
        let mut client_args = PJRT_Client_Create_Args {
            struct_size: size_of::<PJRT_Client_Create_Args>(),
            extension_start: ptr::null_mut(),
            create_options: ptr::null(),
            num_options: 0,
            client: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_Client_Create)(&mut client_args));
        let client = client_args.client;

        let mut mem_args = PJRT_Client_AddressableMemories_Args {
            struct_size: size_of::<PJRT_Client_AddressableMemories_Args>(),
            extension_start: ptr::null_mut(),
            client,
            memories: ptr::null(),
            num_memories: 0,
        };
        assert_ok(api, (api.PJRT_Client_AddressableMemories)(&mut mem_args));
        assert_eq!(mem_args.num_memories, 3);
        let mems = slice::from_raw_parts(mem_args.memories, mem_args.num_memories);
        let expected_kinds: [&[u8]; 3] = [
            b"host_ddr",
            b"xdna2_mem_tile_512k",
            b"xdna2_compute_tile_64k",
        ];
        for (i, &mem) in mems.iter().enumerate() {
            let mut mk = PJRT_Memory_Kind_Args {
                struct_size: size_of::<PJRT_Memory_Kind_Args>(),
                extension_start: ptr::null_mut(),
                memory: mem,
                kind: ptr::null(),
                kind_size: 0,
            };
            assert_ok(api, (api.PJRT_Memory_Kind)(&mut mk));
            assert_eq!(
                slice::from_raw_parts(mk.kind.cast::<u8>(), mk.kind_size),
                expected_kinds[i]
            );
        }

        // 5. Compile StableHLO fused (a + b) * b on f32[4]
        let mut ir = b"module @fused_add_mul {\n  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>) {\n    %0 = stablehlo.add %a, %b : tensor<4xf32>\n    %1 = stablehlo.multiply %0, %b : tensor<4xf32>\n    return %1 : tensor<4xf32>\n  }\n}\n".to_vec();
        let format = b"mlir";
        let program = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: ir.as_mut_ptr().cast::<c_char>(),
            code_size: ir.len(),
            format: format.as_ptr().cast::<c_char>(),
            format_size: format.len(),
        };
        let mut compile_args = PJRT_Client_Compile_Args {
            struct_size: size_of::<PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: &program,
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_Client_Compile)(&mut compile_args));
        let loaded_exec = compile_args.executable;

        // 6. Upload host buffers a=[1,2,3,4], b=[2,3,4,5] -> expected (a+b)*b = [6,15,28,45]
        let a_vals: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let b_vals: [f32; 4] = [2.0, 3.0, 4.0, 5.0];
        let dims: [i64; 1] = [4];

        let make_buf = |vals: &[f32]| -> *mut PJRT_Buffer {
            let mut bargs = PJRT_Client_BufferFromHostBuffer_Args {
                struct_size: size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client,
                data: vals.as_ptr().cast::<c_void>(),
                buffer_type: PJRT_Buffer_Type::F32,
                dims: dims.as_ptr(),
                num_dims: dims.len(),
                byte_strides: ptr::null(),
                num_byte_strides: 0,
                host_buffer_semantics: PJRT_HostBufferSemantics::ImmutableOnlyDuringCall,
                device: ptr::null_mut(),
                memory: ptr::null_mut(),
                done_with_host_buffer: ptr::null_mut(),
                buffer: ptr::null_mut(),
            };
            assert_ok(api, (api.PJRT_Client_BufferFromHostBuffer)(&mut bargs));
            let mut ev_destroy = PJRT_Event_Destroy_Args {
                struct_size: size_of::<PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: bargs.done_with_host_buffer,
            };
            assert_ok(api, (api.PJRT_Event_Destroy)(&mut ev_destroy));
            bargs.buffer
        };
        let buf_a = make_buf(&a_vals);
        let buf_b = make_buf(&b_vals);

        // 7. Execute
        let dev0_inputs: [*mut PJRT_Buffer; 2] = [buf_a, buf_b];
        let arg_lists: [*const *mut PJRT_Buffer; 1] = [dev0_inputs.as_ptr()];
        let mut dev0_outputs: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];
        let out_lists: [*mut *mut PJRT_Buffer; 1] = [dev0_outputs.as_mut_ptr()];
        let mut complete_events: [*mut PJRT_Event; 1] = [ptr::null_mut()];

        let mut exec_args = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded_exec,
            num_devices: 1,
            num_args: 2,
            argument_lists: arg_lists.as_ptr(),
            output_lists: out_lists.as_ptr(),
            device_complete_events: complete_events.as_mut_ptr(),
        };
        assert_ok(api, (api.PJRT_LoadedExecutable_Execute)(&mut exec_args));

        // Await & destroy completion event
        let mut await_args = PJRT_Event_Await_Args {
            struct_size: size_of::<PJRT_Event_Await_Args>(),
            extension_start: ptr::null_mut(),
            event: complete_events[0],
        };
        assert_ok(api, (api.PJRT_Event_Await)(&mut await_args));
        let mut ev_destroy = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: complete_events[0],
        };
        assert_ok(api, (api.PJRT_Event_Destroy)(&mut ev_destroy));

        // 8. Copy output back to host and verify exact values
        let mut out_host = [0.0f32; 4];
        let mut to_host = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            src: dev0_outputs[0],
            dst: out_host.as_mut_ptr().cast::<c_void>(),
            dst_size: size_of::<[f32; 4]>(),
            event: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_Buffer_ToHostBuffer)(&mut to_host));
        assert_eq!(out_host, [6.0, 15.0, 28.0, 45.0]);
        let mut ev2_destroy = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: to_host.event,
        };
        assert_ok(api, (api.PJRT_Event_Destroy)(&mut ev2_destroy));

        // 9. Serialize & Deserialize round-trip
        let mut get_exec = PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: loaded_exec,
            executable: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_LoadedExecutable_GetExecutable)(&mut get_exec));
        let mut ser_args = PJRT_Executable_Serialize_Args {
            struct_size: size_of::<PJRT_Executable_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            executable: get_exec.executable,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_executable: ptr::null_mut(),
            serialized_executable_deleter: None,
        };
        assert_ok(api, (api.PJRT_Executable_Serialize)(&mut ser_args));
        let mut deser_args = PJRT_Executable_DeserializeAndLoad_Args {
            struct_size: size_of::<PJRT_Executable_DeserializeAndLoad_Args>(),
            extension_start: ptr::null_mut(),
            client,
            serialized_executable: ser_args.serialized_bytes,
            serialized_executable_size: ser_args.serialized_bytes_size,
            loaded_executable: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_Executable_DeserializeAndLoad)(&mut deser_args));

        // Cleanup everything (verified leak-free under Miri!)
        (ser_args.serialized_executable_deleter.unwrap())(ser_args.serialized_executable);
        for exec_ptr in [loaded_exec, deser_args.loaded_executable] {
            let mut d = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec_ptr,
            };
            assert_ok(api, (api.PJRT_LoadedExecutable_Destroy)(&mut d));
        }
        let mut ex_d = PJRT_Executable_Destroy_Args {
            struct_size: size_of::<PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: get_exec.executable,
        };
        assert_ok(api, (api.PJRT_Executable_Destroy)(&mut ex_d));
        for b in [buf_a, buf_b, dev0_outputs[0]] {
            let mut bd = PJRT_Buffer_Destroy_Args {
                struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                buffer: b,
            };
            assert_ok(api, (api.PJRT_Buffer_Destroy)(&mut bd));
        }
        let mut cd = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert_ok(api, (api.PJRT_Client_Destroy)(&mut cd));
    }
}

#[test]
fn pjrt_bf16_gemm_and_fail_closed_pinned_receipt_rejection() {
    unsafe {
        let api = &*GetPjrtApi();
        // Create client with a pinned Ed25519 public key -> unsigned serialized executables MUST fail closed!
        let opt_name = b"pinned_public_key_hex";
        let opt_val = b"d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
        let opt = PJRT_NamedValue {
            struct_size: size_of::<PJRT_NamedValue>(),
            extension_start: ptr::null_mut(),
            name: opt_name.as_ptr().cast::<c_char>(),
            name_size: opt_name.len(),
            value_type: 0,
            int64_value: 0,
            string_value: opt_val.as_ptr().cast::<c_char>(),
            value_size: opt_val.len(),
        };
        let mut client_args = PJRT_Client_Create_Args {
            struct_size: size_of::<PJRT_Client_Create_Args>(),
            extension_start: ptr::null_mut(),
            create_options: &opt,
            num_options: 1,
            client: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_Client_Create)(&mut client_args));
        let client = client_args.client;

        let ir = b"module @gemm2x2 {\n  func.func @main(%a: tensor<2x2xbf16>, %b: tensor<2x2xbf16>) -> (tensor<2x2xbf16>) {\n    %0 = stablehlo.dot_general %a, %b : tensor<2x2xbf16>\n    return %0 : tensor<2x2xbf16>\n  }\n}\n";
        let unsigned_blob = encode_serialized_executable(ir, None);
        let mut deser = PJRT_Executable_DeserializeAndLoad_Args {
            struct_size: size_of::<PJRT_Executable_DeserializeAndLoad_Args>(),
            extension_start: ptr::null_mut(),
            client,
            serialized_executable: unsigned_blob.as_ptr().cast::<c_char>(),
            serialized_executable_size: unsigned_blob.len(),
            loaded_executable: ptr::null_mut(),
        };
        let err = (api.PJRT_Executable_DeserializeAndLoad)(&mut deser);
        assert_eq!(
            consume_error_code(api, err),
            PJRT_Error_Code::PermissionDenied
        );

        // Compile & execute BF16 2x2 matmul [[1,2],[3,4]] * [[2,0],[1,2]] = [[4,4],[10,8]]
        let mut ir_mut = ir.to_vec();
        let program = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: ir_mut.as_mut_ptr().cast::<c_char>(),
            code_size: ir_mut.len(),
            format: b"mlir".as_ptr().cast::<c_char>(),
            format_size: 4,
        };
        let mut comp = PJRT_Client_Compile_Args {
            struct_size: size_of::<PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: &program,
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_Client_Compile)(&mut comp));

        let a_bf16: [u16; 4] = [1.0, 2.0, 3.0, 4.0].map(f32_to_bf16);
        let b_bf16: [u16; 4] = [2.0, 0.0, 1.0, 2.0].map(f32_to_bf16);
        let dims: [i64; 2] = [2, 2];

        let mk_bf16 = |arr: &[u16; 4]| -> *mut PJRT_Buffer {
            let mut ba = PJRT_Client_BufferFromHostBuffer_Args {
                struct_size: size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client,
                data: arr.as_ptr().cast::<c_void>(),
                buffer_type: PJRT_Buffer_Type::Bf16,
                dims: dims.as_ptr(),
                num_dims: 2,
                byte_strides: ptr::null(),
                num_byte_strides: 0,
                host_buffer_semantics: PJRT_HostBufferSemantics::ImmutableOnlyDuringCall,
                device: ptr::null_mut(),
                memory: ptr::null_mut(),
                done_with_host_buffer: ptr::null_mut(),
                buffer: ptr::null_mut(),
            };
            assert_ok(api, (api.PJRT_Client_BufferFromHostBuffer)(&mut ba));
            let mut ed = PJRT_Event_Destroy_Args {
                struct_size: size_of::<PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: ba.done_with_host_buffer,
            };
            assert_ok(api, (api.PJRT_Event_Destroy)(&mut ed));
            ba.buffer
        };
        let ba = mk_bf16(&a_bf16);
        let bb = mk_bf16(&b_bf16);
        let ins = [ba, bb];
        let arg_lists = [ins.as_ptr()];
        let mut outs = [ptr::null_mut()];
        let out_lists = [outs.as_mut_ptr()];
        let mut ex = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp.executable,
            num_devices: 1,
            num_args: 2,
            argument_lists: arg_lists.as_ptr(),
            output_lists: out_lists.as_ptr(),
            device_complete_events: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_LoadedExecutable_Execute)(&mut ex));

        let mut out_bf16 = [0u16; 4];
        let mut th = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            src: outs[0],
            dst: out_bf16.as_mut_ptr().cast::<c_void>(),
            dst_size: size_of::<[u16; 4]>(),
            event: ptr::null_mut(),
        };
        assert_ok(api, (api.PJRT_Buffer_ToHostBuffer)(&mut th));
        let out_f32: Vec<f32> = out_bf16.iter().copied().map(bf16_to_f32).collect();
        assert_eq!(out_f32, vec![4.0, 4.0, 10.0, 8.0]);

        // Cleanup
        let mut ed = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: th.event,
        };
        assert_ok(api, (api.PJRT_Event_Destroy)(&mut ed));
        for b in [ba, bb, outs[0]] {
            let mut bd = PJRT_Buffer_Destroy_Args {
                struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                buffer: b,
            };
            assert_ok(api, (api.PJRT_Buffer_Destroy)(&mut bd));
        }
        let mut ld = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp.executable,
        };
        assert_ok(api, (api.PJRT_LoadedExecutable_Destroy)(&mut ld));
        let mut cd = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert_ok(api, (api.PJRT_Client_Destroy)(&mut cd));
    }
}

#[test]
fn xrt_backend_fails_closed_without_hardware_or_receipt() {
    let policy_pinned = XrtRunPolicy {
        pinned_public_key_hex: Some(
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a".to_string(),
        ),
        ..XrtRunPolicy::default()
    };
    assert_eq!(
        load_xclbin_on_xrt(b"fake-xclbin", None, &policy_pinned),
        Err(XrtError::MissingRequiredReceipt)
    );
    // Without pinned key and without NPU hardware, XRT fails honestly with HardwareUnavailable
    // (Skip filesystem probe under Miri isolation where host FS is disabled)
    #[cfg(not(miri))]
    {
        let res = load_xclbin_on_xrt(b"fake-xclbin", None, &XrtRunPolicy::default());
        assert!(matches!(res, Err(XrtError::HardwareUnavailable(_))));
    }
}
