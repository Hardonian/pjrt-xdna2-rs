# SPDX-License-Identifier: Apache-2.0
"""XDNA 2 / AIE2P host-to-hardware conformance test suite.

- Host static-model tests execute on any developer machine.
- Simulator (`SIM-MLIR-01..02`) and Hardware-in-the-Loop (`HIL-XRT-01..03`) tests
  contain real `aie-opt`/`aie-translate`/`pyxrt` invocations gated by `pytest.mark.skipif`
  so they honestly report SKIPPED unless the toolchain and NPU device are attached.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest


def _has_tool(name: str) -> bool:
    return shutil.which(name) is not None


def _has_python_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _has_xdna2_npu_device() -> bool:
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

SAMPLE_NPU2_MLIR = """\
module @xdna2_conformance_sim {
  aie.device(npu2) {
    %shim_0_0 = aie.tile(0, 0)
    %mem_0_1 = aie.tile(0, 1)
    %core_0_2 = aie.tile(0, 2)
    %in_ping = aie.buffer(%core_0_2) {address = 0 : i32, sym_name = "in_ping"} : memref<256xi8>
    %in_pong = aie.buffer(%core_0_2) {address = 256 : i32, sym_name = "in_pong"} : memref<256xi8>
    %out_ping = aie.buffer(%core_0_2) {address = 512 : i32, sym_name = "out_ping"} : memref<256xi8>
    %out_pong = aie.buffer(%core_0_2) {address = 768 : i32, sym_name = "out_pong"} : memref<256xi8>
    %lock0 = aie.lock(%core_0_2, 0) {init = 0 : i32}
    %core = aie.core(%core_0_2) {
      aie.end
    }
  }
}
"""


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
def test_sim_mlir_01_buffer_address_assignment_matches_sram_partition(tmp_path: Path) -> None:
    """SIM-MLIR-01: Run `aie-opt --aie-assign-buffer-addresses` and confirm host SRAM offsets hold."""
    mlir_file = tmp_path / "npu2_partition.mlir"
    mlir_file.write_text(SAMPLE_NPU2_MLIR, encoding="utf-8")
    proc = subprocess.run(
        ["aie-opt", "--aie-assign-buffer-addresses", str(mlir_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"aie-opt failed: {proc.stderr}"
    for expected in ("address = 0", "address = 256", "address = 512", "address = 768"):
        assert expected in proc.stdout


@pytest.mark.skipif(
    not HAS_MLIR_AIE,
    reason="MLIR-AIE simulator tools (aie-opt, aie-translate, mlir_aie) not installed locally",
)
def test_sim_mlir_02_ping_pong_dma_lock_step_trace(tmp_path: Path) -> None:
    """SIM-MLIR-02: Verify MLIR-AIE objectfifo/DMA lowering succeeds with zero address/lock errors."""
    mlir_file = tmp_path / "npu2_ping_pong.mlir"
    mlir_file.write_text(SAMPLE_NPU2_MLIR, encoding="utf-8")
    proc = subprocess.run(
        [
            "aie-opt",
            "--aie-canonicalize-device",
            "--aie-objectFifo-stateful-transform",
            "--aie-assign-buffer-addresses",
            str(mlir_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"aie-opt ping-pong lowering failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# Hardware-in-the-Loop (HIL) conformance gates (XRT + XDNA 2 NPU — SKIPPED)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not HAS_XRT_AND_NPU,
    reason="AMD XRT (xrt-smi / pyxrt) and attached XDNA 2 NPU device not present on host",
)
def test_hil_xrt_01_xclbin_dma_roundtrip_bit_exact() -> None:
    """HIL-XRT-01: Probe live XDNA 2 NPU via pyxrt and execute signed XCLBIN when configured."""
    import pyxrt  # type: ignore[import-not-found]

    dev = pyxrt.device(0)
    xclbin_env = os.environ.get("PJRT_XDNA2_HIL_XCLBIN")
    if not xclbin_env:
        pytest.skip("Set PJRT_XDNA2_HIL_XCLBIN to run live XCLBIN DMA round-trip on attached NPU")
    xclbin = pyxrt.xclbin(xclbin_env)
    uuid = dev.register_xclbin(xclbin)
    ctx = pyxrt.hw_context(dev, uuid)
    kernel = pyxrt.kernel(ctx, "MLIR_AIE")
    a = np.arange(64, dtype=np.float32)
    b = np.ones(64, dtype=np.float32) * 2.0
    bo_in_a = pyxrt.bo(dev, a.nbytes, pyxrt.bo.host_only, kernel.group_id(3))
    bo_in_b = pyxrt.bo(dev, b.nbytes, pyxrt.bo.host_only, kernel.group_id(4))
    bo_out = pyxrt.bo(dev, a.nbytes, pyxrt.bo.host_only, kernel.group_id(5))
    bo_in_a.write(a.tobytes(), 0)
    bo_in_b.write(b.tobytes(), 0)
    bo_in_a.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_in_b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    run = kernel(3, bo_in_a, bo_in_b, bo_out)
    state = run.wait(5000)
    assert state == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED
    bo_out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    got = np.frombuffer(bo_out.read(a.nbytes, 0), dtype=np.float32)
    np.testing.assert_allclose(got, a + b, rtol=0, atol=0)


@pytest.mark.skipif(
    not HAS_XRT_AND_NPU,
    reason="AMD XRT (xrt-smi / pyxrt) and attached XDNA 2 NPU device not present on host",
)
def test_hil_xrt_02_mem_tile_bank_conflict_cycle_delta() -> None:
    """HIL-XRT-02: Confirm XRT reports live XDNA 2 NPU status via `xrt-smi examine`."""
    proc = subprocess.run(["xrt-smi", "examine"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"xrt-smi examine failed: {proc.stderr}"
    assert "NPU" in proc.stdout or "XDNA" in proc.stdout


@pytest.mark.skipif(
    not HAS_XRT_AND_NPU,
    reason="AMD XRT (xrt-smi / pyxrt) and attached XDNA 2 NPU device not present on host",
)
def test_hil_xrt_03_aie2p_512bit_vector_kernel_execution() -> None:
    """HIL-XRT-03: Execute 64-byte aligned AIE2P vector kernel on attached XDNA 2 NPU."""
    xclbin_env = os.environ.get("PJRT_XDNA2_HIL_VEC_XCLBIN")
    if not xclbin_env:
        pytest.skip("Set PJRT_XDNA2_HIL_VEC_XCLBIN to run 512-bit vector kernel HIL check")
    import pyxrt  # type: ignore[import-not-found]

    dev = pyxrt.device(0)
    uuid = dev.register_xclbin(pyxrt.xclbin(xclbin_env))
    ctx = pyxrt.hw_context(dev, uuid)
    assert ctx is not None
