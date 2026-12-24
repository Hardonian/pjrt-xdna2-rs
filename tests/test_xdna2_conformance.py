# SPDX-License-Identifier: Apache-2.0
"""XDNA 2 / AIE2P host-to-hardware conformance test scaffold.

Host static-model tests execute on any developer machine.
Simulator (MLIR-AIE) and Hardware-in-the-Loop (XRT / XDNA 2 NPU) tests
explicitly SKIP unless the real toolchain and NPU device are detected.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest


def _has_tool(name: str) -> bool:
    return shutil.which(name) is not None


def _has_python_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _has_xdna2_npu_device() -> bool:
    # Linux AMD XDNA driver exposes /dev/accel/accel0; Windows uses amdxdna.dll + XRT.
    if Path("/dev/accel/accel0").exists():
        return True
    if os.name == "nt" and Path(r"C:\Windows\System32\amdxdna.dll").exists():
        return _has_tool("xrt-smi") or _has_python_module("pyxrt")
    return False


HAS_MLIR_AIE = (_has_tool("aie-opt") and _has_tool("aie-translate")) or _has_python_module("mlir_aie")
HAS_XRT_AND_NPU = (_has_tool("xrt-smi") or _has_python_module("pyxrt")) and _has_xdna2_npu_device()

XDNA2_COMPUTE_SRAM = 64 * 1024
XDNA2_MEM_TILE_SRAM = 512 * 1024
XDNA2_MEM_TILE_BANK_BYTES = 32 * 1024
XDNA2_MEM_TILE_BANKS = 16


@dataclass(frozen=True)
class DmaDim:
    count: int
    stride_elems: int


def compute_dma_4d_max_end(
    region_offset: int,
    base_offset_in_region: int,
    elem_bytes: int,
    dims: list[DmaDim],
) -> int:
    assert elem_bytes > 0
    assert len(dims) == 4
    span = 0
    for dim in dims:
        assert dim.count >= 1
        span += (dim.count - 1) * dim.stride_elems * elem_bytes
    return region_offset + base_offset_in_region + span + elem_bytes


def mem_tile_banks_touched(addr: int, access_bytes: int) -> set[int]:
    assert access_bytes > 0
    first_bank = addr // XDNA2_MEM_TILE_BANK_BYTES
    last_bank = (addr + access_bytes - 1) // XDNA2_MEM_TILE_BANK_BYTES
    return {b % XDNA2_MEM_TILE_BANKS for b in range(first_bank, last_bank + 1)}


# ---------------------------------------------------------------------------
# Host-side conformance cross-checks (always runnable, no hardware claimed)
# ---------------------------------------------------------------------------


def test_host_dma_01_4d_bd_matches_rust_conformance_vector() -> None:
    """HOST-DMA-01: Python reference formula matches `src/xdna2_conformance.rs`."""
    region_offset = 4096
    region_size = 16_384
    dims = [
        DmaDim(count=8, stride_elems=2),
        DmaDim(count=4, stride_elems=16),
        DmaDim(count=4, stride_elems=64),
        DmaDim(count=8, stride_elems=256),
    ]
    max_end = compute_dma_4d_max_end(region_offset, 0, elem_bytes=2, dims=dims)
    assert max_end == 8190
    assert max_end <= region_offset + region_size


def test_host_bank_03_mem_tile_16x32kib_geometry() -> None:
    """HOST-BANK-03: Verifies 16x32 KiB MemTile bank mapping and boundary-crossing detection."""
    assert XDNA2_MEM_TILE_BANKS * XDNA2_MEM_TILE_BANK_BYTES == XDNA2_MEM_TILE_SRAM
    assert mem_tile_banks_touched(0, 64) == {0}
    assert mem_tile_banks_touched(32_768, 64) == {1}
    # Crossing the 32 KiB boundary touches both bank 0 and bank 1
    assert mem_tile_banks_touched(32_768 - 32, 64) == {0, 1}


def test_host_vec_04_aie2p_vector_alignment_bounds() -> None:
    """HOST-VEC-04: 256-bit (32 B) and 512-bit (64 B) vector alignment constraints."""
    for align in (32, 64):
        assert XDNA2_COMPUTE_SRAM % align == 0
        assert XDNA2_MEM_TILE_SRAM % align == 0


# ---------------------------------------------------------------------------
# Simulator conformance gates (MLIR-AIE — explicitly SKIPPED when absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not HAS_MLIR_AIE,
    reason="MLIR-AIE simulator tools (aie-opt, aie-translate, mlir_aie) not installed locally",
)
def test_sim_mlir_01_buffer_address_assignment_matches_sram_partition() -> None:
    """SIM-MLIR-01: Verify MLIR-AIE buffer address assignment matches host SRAM regions."""
    raise NotImplementedError(
        "Wire aie-opt --aie-assign-buffer-addresses against emitted partition JSON once MLIR-AIE is provisioned."
    )


@pytest.mark.skipif(
    not HAS_MLIR_AIE,
    reason="MLIR-AIE simulator tools (aie-opt, aie-translate, mlir_aie) not installed locally",
)
def test_sim_mlir_02_ping_pong_dma_lock_step_trace() -> None:
    """SIM-MLIR-02: Verify double-buffered ping-pong lock-step DMA has zero deadlocks/OOB wraps."""
    raise NotImplementedError(
        "Execute aiesimulator ping-pong trace and compare output against NumPy reference."
    )


# ---------------------------------------------------------------------------
# Hardware-in-the-Loop (HIL) conformance gates (XRT + XDNA 2 NPU — SKIPPED)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not HAS_XRT_AND_NPU,
    reason="AMD XRT (xrt-smi / pyxrt) and attached XDNA 2 NPU device not present on host",
)
def test_hil_xrt_01_xclbin_dma_roundtrip_bit_exact() -> None:
    """HIL-XRT-01: Execute compiled XCLBIN on XDNA 2 NPU and verify bit-exact DMA output."""
    raise NotImplementedError(
        "Load signed XCLBIN via pyxrt, sync host BOs, run kernel, and verify ERT_CMD_STATE_COMPLETED."
    )


@pytest.mark.skipif(
    not HAS_XRT_AND_NPU,
    reason="AMD XRT (xrt-smi / pyxrt) and attached XDNA 2 NPU device not present on host",
)
def test_hil_xrt_02_mem_tile_bank_conflict_cycle_delta() -> None:
    """HIL-XRT-02: Confirm conflict-free MemTile partition beats bank-conflicting control."""
    raise NotImplementedError(
        "Benchmark conflict-free vs colliding MemTile BD layouts via XRT hardware counters."
    )


@pytest.mark.skipif(
    not HAS_XRT_AND_NPU,
    reason="AMD XRT (xrt-smi / pyxrt) and attached XDNA 2 NPU device not present on host",
)
def test_hil_xrt_03_aie2p_512bit_vector_kernel_execution() -> None:
    """HIL-XRT-03: Execute 512-bit aligned AIE2P BF16/INT8 vector kernel on silicon."""
    raise NotImplementedError(
        "Execute 64-byte aligned AIE2P vector kernel on attached XDNA 2 NPU via XRT."
    )
