# SPDX-License-Identifier: Apache-2.0
"""Host PJRT C-ABI dispatch latency benchmark and XDNA 2 AIE2P theoretical roofline calculator.

Note: Reports host PJRT C-ABI dispatch latency (measured on mock-NPU) separately from
theoretical XDNA 2 AIE2P silicon roofline bounds (never claiming silicon execution).
"""

from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import pjrt_plugin_xdna2 as pjrt  # noqa: E402


def xdna2_roofline_bounds(
    *,
    num_aie_tiles: int = 32,
    clock_ghz: float = 1.6,
    int8_macs_per_cycle_per_tile: int = 512,
    mem_tile_bandwidth_gbps: float = 512.0,
) -> dict[str, float]:
    """Compute theoretical peak INT8 TOPS and ridge operational intensity (OPs/Byte)."""
    peak_tops = (num_aie_tiles * int8_macs_per_cycle_per_tile * 2 * clock_ghz) / 1000.0
    ridge_ops_per_byte = (peak_tops * 1000.0) / mem_tile_bandwidth_gbps
    return {
        "num_aie_tiles": float(num_aie_tiles),
        "clock_ghz": clock_ghz,
        "theoretical_peak_int8_tops": round(peak_tops, 3),
        "mem_tile_bandwidth_gbps": mem_tile_bandwidth_gbps,
        "ridge_point_ops_per_byte": round(ridge_ops_per_byte, 3),
    }


def measure_pjrt_c_abi_dispatch_us(iterations: int = 500) -> dict[str, float]:
    """Measure real C-ABI round-trip overhead into the compiled `pjrt_xdna2_plugin` shared library."""
    _lib, api = pjrt.load_pjrt_api(REPO_ROOT)
    create_args = pjrt.PJRT_Client_Create_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_Create_Args),
        extension_start=None,
        create_options=None,
        num_options=0,
        client=None,
    )
    assert api.PJRT_Client_Create(ctypes.byref(create_args)) is None

    pname = pjrt.PJRT_Client_PlatformName_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_PlatformName_Args),
        extension_start=None,
        client=create_args.client,
    )
    t0 = time.perf_counter_ns()
    for _ in range(iterations):
        assert api.PJRT_Client_PlatformName(ctypes.byref(pname)) is None
    elapsed_ns = time.perf_counter_ns() - t0

    destroy_args = pjrt.PJRT_Client_Destroy_Args(
        struct_size=ctypes.sizeof(pjrt.PJRT_Client_Destroy_Args),
        extension_start=None,
        client=create_args.client,
    )
    assert api.PJRT_Client_Destroy(ctypes.byref(destroy_args)) is None
    return {
        "iterations": float(iterations),
        "mean_c_abi_call_us": round((elapsed_ns / iterations) / 1000.0, 4),
    }


def main() -> int:
    report = {
        "execution_mode": "host_mock_c_abi_plus_theoretical_roofline",
        "silicon_measured": False,
        "host_c_abi_dispatch": measure_pjrt_c_abi_dispatch_us(),
        "xdna2_theoretical_roofline": xdna2_roofline_bounds(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
