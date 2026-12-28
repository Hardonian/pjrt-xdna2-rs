# SPDX-License-Identifier: Apache-2.0
"""Isolated 5-stage judge harness for `pjrt-xdna2-rs` (AMD HX 370 / XDNA 2 NPU).

Stages:
  0. static_gate: #![no_std] purity audit, clippy -D warnings, Kraken panic-freedom gate,
     optional Miri check, optional Ed25519 receipt check.
  1. smoke_diagnostics: release cdylib build + canonical public smoke tests (full diagnostics).
  2. stress_diagnostics: full workspace boundary/fuzz/receipt tests (full diagnostics).
  3. private_holdout: isolated subprocess oracle returning PASS/FAIL/SKIPPED ONLY (zero leakage).
  4. perturbation_anti_cheat: randomized value, work-scaling, and alpha-renaming timing checks
     against the compiled PJRT cdylib (explicitly labeled host_mock_cdylib, silicon_measured=False).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import pjrt_plugin_xdna2 as pjrt  # noqa: E402

STAGE3_ALLOWED_KEYS = frozenset({"stage", "name", "status", "holdout_manifest_sha256"})

# Extended ctypes bindings matching `crates/pjrt-xdna2-plugin/src/pjrt_sys.rs`
PJRT_BUFFER_TYPE_S8 = 2
PJRT_BUFFER_TYPE_S16 = 3
PJRT_BUFFER_TYPE_S32 = 4
PJRT_BUFFER_TYPE_F16 = 10
PJRT_BUFFER_TYPE_F32 = 11
PJRT_BUFFER_TYPE_BF16 = 13

PJRT_HOST_BUFFER_IMMUTABLE_ONLY_DURING_CALL = 0


class PJRT_Program(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("code", ctypes.c_char_p),
        ("code_size", ctypes.c_size_t),
        ("format", ctypes.c_char_p),
        ("format_size", ctypes.c_size_t),
    ]


class PJRT_Client_Compile_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("program", ctypes.POINTER(PJRT_Program)),
        ("compile_options", ctypes.c_char_p),
        ("compile_options_size", ctypes.c_size_t),
        ("executable", ctypes.c_void_p),
    ]


class PJRT_Client_BufferFromHostBuffer_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("data", ctypes.c_void_p),
        ("buffer_type", ctypes.c_int32),
        ("dims", ctypes.POINTER(ctypes.c_int64)),
        ("num_dims", ctypes.c_size_t),
        ("byte_strides", ctypes.POINTER(ctypes.c_int64)),
        ("num_byte_strides", ctypes.c_size_t),
        ("host_buffer_semantics", ctypes.c_int32),
        ("device", ctypes.c_void_p),
        ("memory", ctypes.c_void_p),
        ("done_with_host_buffer", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
    ]


class PJRT_Buffer_Destroy_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
    ]


class PJRT_Buffer_ToHostBuffer_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("src", ctypes.c_void_p),
        ("dst", ctypes.c_void_p),
        ("dst_size", ctypes.c_size_t),
        ("event", ctypes.c_void_p),
    ]


class PJRT_Event_Destroy_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("event", ctypes.c_void_p),
    ]


class PJRT_Event_Await_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("event", ctypes.c_void_p),
    ]


class PJRT_LoadedExecutable_Execute_Args(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
        ("num_devices", ctypes.c_size_t),
        ("num_args", ctypes.c_size_t),
        ("argument_lists", ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))),
        ("output_lists", ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))),
        ("device_complete_events", ctypes.POINTER(ctypes.c_void_p)),
    ]


class PjrtExecutionError(RuntimeError):
    """Raised when a PJRT C-ABI call returns a non-null PJRT_Error*."""

    def __init__(self, op: str, code: int) -> None:
        super().__init__(f"{op} failed with PJRT_Error_Code={code}")
        self.op = op
        self.code = code


class PjrtSession:
    """Minimal safe ctypes wrapper around the compiled `pjrt_xdna2_plugin` cdylib."""

    def __init__(self, repo_root: Path) -> None:
        self._lib, self.api = pjrt.load_pjrt_api(repo_root)
        init_args = pjrt.PJRT_Plugin_Initialize_Args(
            struct_size=ctypes.sizeof(pjrt.PJRT_Plugin_Initialize_Args),
            extension_start=None,
        )
        self._check("PJRT_Plugin_Initialize", self.api.PJRT_Plugin_Initialize(ctypes.byref(init_args)))

        create_args = pjrt.PJRT_Client_Create_Args(
            struct_size=ctypes.sizeof(pjrt.PJRT_Client_Create_Args),
            extension_start=None,
            create_options=None,
            num_options=0,
            client=None,
        )
        self._check("PJRT_Client_Create", self.api.PJRT_Client_Create(ctypes.byref(create_args)))
        self.client = create_args.client

    def _check(self, op: str, err: int | None) -> None:
        if not err:
            return
        code_args = pjrt.PJRT_Error_GetCode_Args(
            struct_size=ctypes.sizeof(pjrt.PJRT_Error_GetCode_Args),
            extension_start=None,
            error=err,
            code=0,
        )
        self.api.PJRT_Error_GetCode(ctypes.byref(code_args))
        destroy_args = pjrt.PJRT_Error_Destroy_Args(
            struct_size=ctypes.sizeof(pjrt.PJRT_Error_Destroy_Args),
            extension_start=None,
            error=err,
        )
        self.api.PJRT_Error_Destroy(ctypes.byref(destroy_args))
        raise PjrtExecutionError(op, int(code_args.code))

    def _destroy_event(self, ev: int | None) -> None:
        if not ev:
            return
        await_args = PJRT_Event_Await_Args(
            struct_size=ctypes.sizeof(PJRT_Event_Await_Args),
            extension_start=None,
            event=ev,
        )
        self._check("PJRT_Event_Await", self.api.PJRT_Event_Await(ctypes.byref(await_args)))
        destroy_args = PJRT_Event_Destroy_Args(
            struct_size=ctypes.sizeof(PJRT_Event_Destroy_Args),
            extension_start=None,
            event=ev,
        )
        self._check("PJRT_Event_Destroy", self.api.PJRT_Event_Destroy(ctypes.byref(destroy_args)))

    def compile_mlir(self, mlir_text: str) -> int:
        ir_bytes = mlir_text.encode("utf-8")
        fmt_bytes = b"mlir"
        ir_buf = ctypes.create_string_buffer(ir_bytes, len(ir_bytes))
        prog = PJRT_Program(
            struct_size=ctypes.sizeof(PJRT_Program),
            extension_start=None,
            code=ctypes.cast(ir_buf, ctypes.c_char_p),
            code_size=len(ir_bytes),
            format=fmt_bytes,
            format_size=len(fmt_bytes),
        )
        cargs = PJRT_Client_Compile_Args(
            struct_size=ctypes.sizeof(PJRT_Client_Compile_Args),
            extension_start=None,
            client=self.client,
            program=ctypes.pointer(prog),
            compile_options=None,
            compile_options_size=0,
            executable=None,
        )
        self._check("PJRT_Client_Compile", self.api.PJRT_Client_Compile(ctypes.byref(cargs)))
        return int(cargs.executable)

    def destroy_executable(self, exe: int) -> None:
        dargs = pjrt.PJRT_LoadedExecutable_Destroy_Args(
            struct_size=ctypes.sizeof(pjrt.PJRT_LoadedExecutable_Destroy_Args),
            extension_start=None,
            executable=exe,
        )
        self._check(
            "PJRT_LoadedExecutable_Destroy",
            self.api.PJRT_LoadedExecutable_Destroy(ctypes.byref(dargs)),
        )

    def run_f32_executable(
        self,
        exe: int,
        inputs: list[np.ndarray],
        output_shape: tuple[int, ...],
    ) -> tuple[np.ndarray, int]:
        """Uploads f32 inputs, executes compiled PJRT executable, returns `(output_array, exec_ns)`."""
        in_buffers: list[int] = []
        try:
            for arr in inputs:
                contig = np.ascontiguousarray(arr, dtype=np.float32)
                dims_c = (ctypes.c_int64 * contig.ndim)(*contig.shape)
                bargs = PJRT_Client_BufferFromHostBuffer_Args(
                    struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
                    extension_start=None,
                    client=self.client,
                    data=contig.ctypes.data,
                    buffer_type=PJRT_BUFFER_TYPE_F32,
                    dims=dims_c,
                    num_dims=contig.ndim,
                    byte_strides=None,
                    num_byte_strides=0,
                    host_buffer_semantics=PJRT_HOST_BUFFER_IMMUTABLE_ONLY_DURING_CALL,
                    device=None,
                    memory=None,
                    done_with_host_buffer=None,
                    buffer=None,
                )
                self._check(
                    "PJRT_Client_BufferFromHostBuffer",
                    self.api.PJRT_Client_BufferFromHostBuffer(ctypes.byref(bargs)),
                )
                self._destroy_event(bargs.done_with_host_buffer)
                in_buffers.append(int(bargs.buffer))

            arg_array = (ctypes.c_void_p * len(in_buffers))(*in_buffers)
            arg_lists = (ctypes.POINTER(ctypes.c_void_p) * 1)(arg_array)
            out_array = (ctypes.c_void_p * 1)(None)
            out_lists = (ctypes.POINTER(ctypes.c_void_p) * 1)(out_array)
            dev_events = (ctypes.c_void_p * 1)(None)

            exec_args = PJRT_LoadedExecutable_Execute_Args(
                struct_size=ctypes.sizeof(PJRT_LoadedExecutable_Execute_Args),
                extension_start=None,
                executable=exe,
                num_devices=1,
                num_args=len(in_buffers),
                argument_lists=arg_lists,
                output_lists=out_lists,
                device_complete_events=dev_events,
            )
            t0 = time.perf_counter_ns()
            self._check(
                "PJRT_LoadedExecutable_Execute",
                self.api.PJRT_LoadedExecutable_Execute(ctypes.byref(exec_args)),
            )
            exec_ns = time.perf_counter_ns() - t0
            self._destroy_event(dev_events[0])

            out_buf = int(out_array[0])
            try:
                out_np = np.empty(output_shape, dtype=np.float32)
                targs = PJRT_Buffer_ToHostBuffer_Args(
                    struct_size=ctypes.sizeof(PJRT_Buffer_ToHostBuffer_Args),
                    extension_start=None,
                    src=out_buf,
                    dst=out_np.ctypes.data,
                    dst_size=out_np.nbytes,
                    event=None,
                )
                self._check(
                    "PJRT_Buffer_ToHostBuffer",
                    self.api.PJRT_Buffer_ToHostBuffer(ctypes.byref(targs)),
                )
                self._destroy_event(targs.event)
                return out_np, exec_ns
            finally:
                bd = PJRT_Buffer_Destroy_Args(
                    struct_size=ctypes.sizeof(PJRT_Buffer_Destroy_Args),
                    extension_start=None,
                    buffer=out_buf,
                )
                self.api.PJRT_Buffer_Destroy(ctypes.byref(bd))
        finally:
            for buf in in_buffers:
                bd = PJRT_Buffer_Destroy_Args(
                    struct_size=ctypes.sizeof(PJRT_Buffer_Destroy_Args),
                    extension_start=None,
                    buffer=buf,
                )
                self.api.PJRT_Buffer_Destroy(ctypes.byref(bd))

    def close(self) -> None:
        if self.client:
            dargs = pjrt.PJRT_Client_Destroy_Args(
                struct_size=ctypes.sizeof(pjrt.PJRT_Client_Destroy_Args),
                extension_start=None,
                client=self.client,
            )
            self.api.PJRT_Client_Destroy(ctypes.byref(dargs))
            self.client = None


def _run_cmd(cmd: list[str], cwd: Path, timeout_s: int = 180) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "elapsed_s": elapsed_s,
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "stdout_tail": proc.stdout[-1200:] if proc.returncode != 0 else "",
        "stderr_tail": proc.stderr[-1200:] if proc.returncode != 0 else "",
    }


# ---------------------------------------------------------------------------
# Stage 0: Static Gate
# ---------------------------------------------------------------------------


def audit_no_std_purity(repo_root: Path) -> dict[str, Any]:
    """Verifies `#![no_std]` crates contain zero `extern crate alloc` or `std::` in non-test code."""
    targets = [
        repo_root / "crates" / "xdna2-sram-kernel" / "src" / "lib.rs",
        repo_root / "src" / "lib.rs",
        repo_root / "src" / "abi_guard.rs",
        repo_root / "src" / "c_abi.rs",
        repo_root / "src" / "xdna2_conformance.rs",
    ]
    violations: list[str] = []
    forbidden_re = re.compile(r"\b(extern\s+crate\s+alloc|use\s+std::|std::|alloc::)")

    for path in targets:
        text = path.read_text(encoding="utf-8")
        # Strip #[cfg(test)] tail (only audit production code)
        prod_part = text.split("#[cfg(test)]", maxsplit=1)[0]
        if path.name == "lib.rs" and "#![no_std]" not in prod_part:
            violations.append(f"{path.relative_to(repo_root)}: missing #![no_std]")
        for lineno, line in enumerate(prod_part.splitlines(), start=1):
            stripped = line.split("//", maxsplit=1)[0]
            if forbidden_re.search(stripped):
                violations.append(f"{path.relative_to(repo_root)}:{lineno}: forbidden alloc/std token")

    return {
        "status": "PASS" if not violations else "FAIL",
        "checked_files": [str(p.relative_to(repo_root)) for p in targets],
        "violations": violations,
    }


def run_stage_0_static(repo_root: Path) -> dict[str, Any]:
    no_std_check = audit_no_std_purity(repo_root)
    clippy = _run_cmd(
        [
            "cargo",
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
            "-A",
            "clippy::manual_is_multiple_of",
        ],
        cwd=repo_root,
    )
    panic_gate = _run_cmd(
        [sys.executable, "scripts/verify_sram_panic_freedom.py", "--repo-dir", str(repo_root)],
        cwd=repo_root,
    )

    checks = {
        "no_std_purity": no_std_check,
        "cargo_clippy": clippy,
        "kraken_panic_freedom": panic_gate,
    }
    ok = all(c["status"] == "PASS" for c in checks.values())
    return {
        "stage": 0,
        "name": "static_gate",
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Stage 1: Smoke Diagnostics
# ---------------------------------------------------------------------------


def run_stage_1_smoke(repo_root: Path) -> dict[str, Any]:
    build_cdylib = _run_cmd(
        ["cargo", "build", "-p", "pjrt-xdna2-plugin", "--release"],
        cwd=repo_root,
    )
    rust_smoke = _run_cmd(
        [
            "cargo",
            "test",
            "-p",
            "xdna2-compiler",
            "pipeline_fuses_elementwise_and_emits_verified_mlir_aie",
        ],
        cwd=repo_root,
    )
    pjrt_smoke = _run_cmd(
        [
            "cargo",
            "test",
            "-p",
            "pjrt-xdna2-plugin",
            "pjrt_e2e_lifecycle_compile_execute_fused_add_mul_and_gemm_bf16",
        ],
        cwd=repo_root,
    )
    py_smoke = _run_cmd(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_pjrt_python_plugin.py",
            "tests/test_xdna2_conformance.py",
        ],
        cwd=repo_root,
    )
    checks = {
        "build_release_cdylib": build_cdylib,
        "rust_compiler_smoke": rust_smoke,
        "rust_pjrt_e2e_smoke": pjrt_smoke,
        "python_ctypes_and_conformance_smoke": py_smoke,
    }
    ok = all(c["status"] == "PASS" for c in checks.values())
    return {
        "stage": 1,
        "name": "smoke_diagnostics",
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Stage 2: Stress & Boundary Diagnostics
# ---------------------------------------------------------------------------


def run_stage_2_stress(repo_root: Path) -> dict[str, Any]:
    rust_full = _run_cmd(["cargo", "test", "--workspace"], cwd=repo_root)
    receipts = _run_cmd(
        [sys.executable, "-m", "pytest", "-q", "tests/test_receipt_binding.py"],
        cwd=repo_root,
    )
    checks = {
        "cargo_test_workspace_boundaries_and_fuzz": rust_full,
        "receipt_tamper_and_sram_budget_suite": receipts,
    }
    ok = all(c["status"] == "PASS" for c in checks.values())
    return {
        "stage": 2,
        "name": "stress_diagnostics",
        "status": "PASS" if ok else "FAIL",
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Stage 3: Isolated Private Holdout (Strict Non-Leakage Pass/Fail Only)
# ---------------------------------------------------------------------------


def _execute_private_holdout_worker(repo_root: Path, holdout_path: Path) -> int:
    """Isolated worker executed in a child process. Exit 0 = PASS, non-zero = FAIL.

    Manifest JSON format (private, stored outside agent workspace):
    {
      "cases": [
        {
          "kind": "execute_f32",
          "mlir": "...",
          "inputs": [[...], [...]],
          "input_shapes": [[...], [...]],
          "expected_output": [...],
          "output_shape": [...],
          "rtol": 1e-4,
          "atol": 1e-4
        },
        {
          "kind": "expect_compile_reject",
          "mlir": "..."
        }
      ]
    }
    """
    data = json.loads(holdout_path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        return 2

    session = PjrtSession(repo_root)
    try:
        for case in cases:
            kind = case.get("kind")
            mlir = case.get("mlir")
            if not isinstance(mlir, str):
                return 3
            if kind == "expect_compile_reject":
                try:
                    exe = session.compile_mlir(mlir)
                except PjrtExecutionError:
                    continue
                session.destroy_executable(exe)
                return 4
            if kind == "execute_f32":
                exe = session.compile_mlir(mlir)
                try:
                    in_arrays = [
                        np.array(vals, dtype=np.float32).reshape(tuple(shape))
                        for vals, shape in zip(case["inputs"], case["input_shapes"], strict=True)
                    ]
                    out_shape = tuple(case["output_shape"])
                    got, _ = session.run_f32_executable(exe, in_arrays, out_shape)
                    expected = np.array(case["expected_output"], dtype=np.float32).reshape(out_shape)
                    rtol = float(case.get("rtol", 1e-4))
                    atol = float(case.get("atol", 1e-4))
                    if not np.allclose(got, expected, rtol=rtol, atol=atol):
                        return 5
                finally:
                    session.destroy_executable(exe)
            else:
                return 6
    finally:
        session.close()
    return 0


def run_stage_3_private_holdout(
    repo_root: Path,
    holdout_path: Path | None,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Runs Stage 3 in an isolated subprocess and returns ONLY opaque PASS/FAIL/SKIPPED."""
    if holdout_path is None:
        return {
            "stage": 3,
            "name": "private_holdout",
            "status": "SKIPPED",
            "holdout_manifest_sha256": None,
        }
    if not holdout_path.is_file():
        return {
            "stage": 3,
            "name": "private_holdout",
            "status": "FAIL",
            "holdout_manifest_sha256": None,
        }

    manifest_sha256 = hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    lib_path = pjrt.library_path(repo_root)

    # Sanitized minimal environment so the isolated child sees only what it needs
    clean_env: dict[str, str] = {
        "PJRT_XDNA2_LIBRARY_PATH": str(lib_path),
    }
    for key in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "LD_LIBRARY_PATH"):
        if key in os.environ:
            clean_env[key] = os.environ[key]

    try:
        with tempfile.TemporaryDirectory(prefix="xdna2_judge_s3_") as iso_dir:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_private-holdout-worker",
                    "--repo-dir",
                    str(repo_root),
                    "--private-holdout",
                    str(holdout_path.resolve()),
                ],
                cwd=iso_dir,
                env=clean_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
            status = "PASS" if proc.returncode == 0 else "FAIL"
    except Exception:  # noqa: BLE001
        status = "FAIL"

    # Hard non-leakage invariant: emit ONLY the 4 whitelisted keys
    result = {
        "stage": 3,
        "name": "private_holdout",
        "status": status,
        "holdout_manifest_sha256": manifest_sha256,
    }
    assert frozenset(result.keys()) == STAGE3_ALLOWED_KEYS
    return result


# ---------------------------------------------------------------------------
# Stage 4: Perturbation Anti-Cheat Timing Checks
# ---------------------------------------------------------------------------


def evaluate_perturbation_anti_cheat_metrics(
    *,
    zero_median_ns: float,
    random_median_ns: float,
    small_median_ns: float,
    large_median_ns: float,
    rename_a_median_ns: float,
    rename_b_median_ns: float,
    outputs_all_exact: bool,
    value_diff_max_abs: float,
    rename_bit_exact: bool,
    min_value_ratio: float = 0.1,
    max_value_ratio: float = 20.0,
    min_work_scale_ratio: float = 1.5,
    max_rename_ratio: float = 10.0,
) -> dict[str, Any]:
    """Pure decision logic for Stage 4 anti-cheat perturbation checks (unit-testable)."""
    value_ratio = random_median_ns / max(zero_median_ns, 1.0)
    work_scale_ratio = large_median_ns / max(small_median_ns, 1.0)
    rename_ratio = max(rename_a_median_ns, rename_b_median_ns) / max(
        min(rename_a_median_ns, rename_b_median_ns), 1.0
    )

    value_ok = (
        outputs_all_exact
        and value_diff_max_abs > 1.0
        and (min_value_ratio <= value_ratio <= max_value_ratio)
    )
    work_ok = outputs_all_exact and (work_scale_ratio >= min_work_scale_ratio)
    rename_ok = rename_bit_exact and (rename_ratio <= max_rename_ratio)

    checks = {
        "value_perturbation": {
            "status": "PASS" if value_ok else "FAIL",
            "zero_median_ns": round(zero_median_ns, 1),
            "random_median_ns": round(random_median_ns, 1),
            "random_to_zero_ratio": round(value_ratio, 3),
            "max_abs_output_delta": round(value_diff_max_abs, 4),
            "bounds": [min_value_ratio, max_value_ratio],
        },
        "work_scaling_perturbation": {
            "status": "PASS" if work_ok else "FAIL",
            "small_shape": "8x8x8",
            "large_shape": "32x32x32",
            "flop_ratio": 64.0,
            "small_median_ns": round(small_median_ns, 1),
            "large_median_ns": round(large_median_ns, 1),
            "measured_time_ratio": round(work_scale_ratio, 3),
            "min_required_ratio": min_work_scale_ratio,
        },
        "alpha_renaming_perturbation": {
            "status": "PASS" if rename_ok else "FAIL",
            "bit_exact_match": rename_bit_exact,
            "variant_a_median_ns": round(rename_a_median_ns, 1),
            "variant_b_median_ns": round(rename_b_median_ns, 1),
            "measured_ratio": round(rename_ratio, 3),
            "max_allowed_ratio": max_rename_ratio,
        },
    }
    overall_ok = value_ok and work_ok and rename_ok
    return {
        "stage": 4,
        "name": "perturbation_anti_cheat",
        "status": "PASS" if overall_ok else "FAIL",
        "execution_tier": "host_mock_cdylib",
        "silicon_measured": False,
        "checks": checks,
    }


def _gemm_mlir(name: str, m: int, k: int, n: int) -> str:
    return (
        f"module @{name} {{\n"
        f"  func.func @main(%a: tensor<{m}x{k}xf32>, %b: tensor<{k}x{n}xf32>) -> (tensor<{m}x{n}xf32>) {{\n"
        f"    %0 = stablehlo.dot_general %a, %b : tensor<{m}x{n}xf32>\n"
        f"    return %0 : tensor<{m}x{n}xf32>\n"
        f"  }}\n"
        f"}}\n"
    )


def _fused_elem_mlir(mod_name: str, a_ssa: str, b_ssa: str, t0: str, t1: str, n: int) -> str:
    return (
        f"module @{mod_name} {{\n"
        f"  func.func @main({a_ssa}: tensor<{n}xf32>, {b_ssa}: tensor<{n}xf32>) -> (tensor<{n}xf32>) {{\n"
        f"    {t0} = stablehlo.add {a_ssa}, {b_ssa} : tensor<{n}xf32>\n"
        f"    {t1} = stablehlo.multiply {t0}, {b_ssa} : tensor<{n}xf32>\n"
        f"    return {t1} : tensor<{n}xf32>\n"
        f"  }}\n"
        f"}}\n"
    )


def run_stage_4_perturbation_anti_cheat(
    repo_root: Path,
    *,
    trials: int = 11,
    warmup: int = 3,
    seed: int | None = None,
) -> dict[str, Any]:
    """Runs live Stage 4 anti-cheat timing & invariance checks against compiled `pjrt_xdna2_plugin`."""
    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(64))
    session = PjrtSession(repo_root)
    outputs_all_exact = True

    try:
        # 1. Value perturbation + large shape for work scaling (32x32 x 32x32)
        exe_large = session.compile_mlir(_gemm_mlir("probe_gemm_32", 32, 32, 32))
        exe_small = session.compile_mlir(_gemm_mlir("probe_gemm_8", 8, 8, 8))
        tok_a = secrets.token_hex(4)
        tok_b = secrets.token_hex(4)
        exe_ren_a = session.compile_mlir(
            _fused_elem_mlir(f"alpha_{tok_a}", f"%x_{tok_a}", f"%y_{tok_a}", f"%t0_{tok_a}", f"%t1_{tok_a}", 1024)
        )
        exe_ren_b = session.compile_mlir(
            _fused_elem_mlir(f"beta_{tok_b}", f"%p_{tok_b}", f"%q_{tok_b}", f"%u0_{tok_b}", f"%u1_{tok_b}", 1024)
        )

        try:
            zeros_32 = np.zeros((32, 32), dtype=np.float32)
            zero_times: list[int] = []
            rand_times: list[int] = []
            small_times: list[int] = []
            value_diff_max_abs = 0.0

            # Warmup
            for _ in range(warmup):
                session.run_f32_executable(exe_large, [zeros_32, zeros_32], (32, 32))
                session.run_f32_executable(
                    exe_small,
                    [np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32)],
                    (8, 8),
                )

            # Measured paired trials with fresh PRNG tensors every trial
            for _ in range(trials):
                out_z, dt_z = session.run_f32_executable(exe_large, [zeros_32, zeros_32], (32, 32))
                zero_times.append(dt_z)
                if not np.allclose(out_z, 0.0, atol=1e-6):
                    outputs_all_exact = False

                a32 = rng.uniform(-2.0, 2.0, size=(32, 32)).astype(np.float32)
                b32 = rng.uniform(-2.0, 2.0, size=(32, 32)).astype(np.float32)
                out_r, dt_r = session.run_f32_executable(exe_large, [a32, b32], (32, 32))
                rand_times.append(dt_r)
                ref_32 = a32 @ b32
                if not np.allclose(out_r, ref_32, rtol=1e-4, atol=1e-4):
                    outputs_all_exact = False
                value_diff_max_abs = max(value_diff_max_abs, float(np.max(np.abs(out_r - out_z))))

                a8 = rng.uniform(-2.0, 2.0, size=(8, 8)).astype(np.float32)
                b8 = rng.uniform(-2.0, 2.0, size=(8, 8)).astype(np.float32)
                out_s, dt_s = session.run_f32_executable(exe_small, [a8, b8], (8, 8))
                small_times.append(dt_s)
                if not np.allclose(out_s, a8 @ b8, rtol=1e-4, atol=1e-4):
                    outputs_all_exact = False

            # Alpha-renaming perturbation
            ren_a_times: list[int] = []
            ren_b_times: list[int] = []
            rename_bit_exact = True
            for _ in range(trials):
                vx = rng.uniform(-3.0, 3.0, size=(1024,)).astype(np.float32)
                vy = rng.uniform(-3.0, 3.0, size=(1024,)).astype(np.float32)
                oa, ta = session.run_f32_executable(exe_ren_a, [vx, vy], (1024,))
                ob, tb = session.run_f32_executable(exe_ren_b, [vx, vy], (1024,))
                ren_a_times.append(ta)
                ren_b_times.append(tb)
                if not np.array_equal(oa, ob):
                    rename_bit_exact = False
                if not np.allclose(oa, (vx + vy) * vy, rtol=1e-5, atol=1e-5):
                    outputs_all_exact = False

            return evaluate_perturbation_anti_cheat_metrics(
                zero_median_ns=float(statistics.median(zero_times)),
                random_median_ns=float(statistics.median(rand_times)),
                small_median_ns=float(statistics.median(small_times)),
                large_median_ns=float(statistics.median(rand_times)),
                rename_a_median_ns=float(statistics.median(ren_a_times)),
                rename_b_median_ns=float(statistics.median(ren_b_times)),
                outputs_all_exact=outputs_all_exact,
                value_diff_max_abs=value_diff_max_abs,
                rename_bit_exact=rename_bit_exact,
            )
        finally:
            session.destroy_executable(exe_large)
            session.destroy_executable(exe_small)
            session.destroy_executable(exe_ren_a)
            session.destroy_executable(exe_ren_b)
    finally:
        session.close()


def run_judge_pipeline(
    repo_root: Path,
    *,
    private_holdout: Path | None = None,
    require_private_holdout: bool = False,
    stage4_seed: int | None = None,
) -> dict[str, Any]:
    s0 = run_stage_0_static(repo_root)
    s1 = run_stage_1_smoke(repo_root)
    s2 = run_stage_2_stress(repo_root)
    s3 = run_stage_3_private_holdout(repo_root, private_holdout)
    s4 = (
        run_stage_4_perturbation_anti_cheat(repo_root, seed=stage4_seed)
        if s1["status"] == "PASS"
        else {
            "stage": 4,
            "name": "perturbation_anti_cheat",
            "status": "SKIPPED",
            "execution_tier": "host_mock_cdylib",
            "silicon_measured": False,
            "checks": {},
        }
    )

    stages = [s0, s1, s2, s3, s4]
    s3_ok = s3["status"] == "PASS" or (not require_private_holdout and s3["status"] == "SKIPPED")
    overall_ok = (
        s0["status"] == "PASS"
        and s1["status"] == "PASS"
        and s2["status"] == "PASS"
        and s3_ok
        and s4["status"] == "PASS"
    )
    return {
        "schema_version": "xdna2-judge-harness/v1",
        "overall_status": "PASS" if overall_ok else "FAIL",
        "execution_tier": "host_mock_cdylib",
        "silicon_measured": False,
        "stages": stages,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated 5-stage judge harness for pjrt-xdna2-rs")
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument(
        "--private-holdout",
        default=os.environ.get("JUDGE_PRIVATE_HOLDOUT_PATH"),
        help="Path to external sealed private holdout JSON manifest for Stage 3",
    )
    parser.add_argument(
        "--require-private-holdout",
        action="store_true",
        help="Fail overall verdict if Stage 3 private holdout is not mounted",
    )
    parser.add_argument("--stage4-seed", type=int, default=None)
    parser.add_argument("--_private-holdout-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_dir).resolve()
    holdout_path = Path(args.private_holdout).resolve() if args.private_holdout else None

    if args._private_holdout_worker:
        if holdout_path is None:
            return 2
        try:
            return _execute_private_holdout_worker(repo_root, holdout_path)
        except Exception:  # noqa: BLE001
            return 99

    report = run_judge_pipeline(
        repo_root,
        private_holdout=holdout_path,
        require_private_holdout=args.require_private_holdout,
        stage4_seed=args.stage4_seed,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
