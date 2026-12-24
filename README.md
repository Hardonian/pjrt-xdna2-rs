<!-- SPDX-License-Identifier: Apache-2.0 -->
# pjrt-xdna2-rs

**Formally grounded OpenXLA PJRT plugin, StableHLO-to-MLIR-AIE compiler, and `#![no_std]` verified SRAM partitioning kernel for AMD XDNA 2 (AIE2P) NPUs.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-no__std%20Core%20%2B%20cdylib-orange.svg)](#workspace-architecture)
[![PJRT C-ABI](https://img.shields.io/badge/OpenXLA%20PJRT-v0.56%20C--ABI-brightgreen.svg)](#openxla-pjrt-c-abi-plugin)
[![Miri Strict Provenance](https://img.shields.io/badge/Miri-Strict%20Provenance%20Verified-success.svg)](#multi-layer-assurance-stack)
[![Signed Receipts](https://img.shields.io/badge/Provenance-Canonical%20JSON%20%2B%20Ed25519-informational.svg)](#signed-receipt-to-artifact-binding)

> **Suggested GitHub Repo Description:**
> `Formally grounded OpenXLA PJRT plugin, StableHLO→MLIR-AIE compiler, and verified no_std SRAM kernel for AMD XDNA 2 (AIE2P) NPUs — Miri/Kani C-ABI guards, Aeneas/Kraken Lean 4 specs, and Ed25519 artifact receipts.`

---

## Why `pjrt-xdna2-rs`?

Running ML workloads on tile-based NPUs like **AMD XDNA 2 (Ryzen AI 300 / AIE2P)** fails silently in ways GPUs rarely do: a single misaligned vector lane, overlapping 64 KiB compute-tile buffer, 4D DMA stride overrun, MemTile bank collision, or truncated C-ABI struct can corrupt silicon memory or hang the NPU.

`pjrt-xdna2-rs` builds an **end-to-end, fail-closed Rust stack** with zero external Rust crate dependencies, combining:

1. **Isolated `#![no_std]` `#![forbid(unsafe_code)]` SRAM Kernel (`xdna2-sram-kernel`)** — pure checked integer arithmetic that compiles with **zero calls, zero panics, zero unwinding, and zero `.data`/`.bss`**, engineered for dual formal verification via **Aeneas (MIR → Lean 4)** and **Kraken (x86-64 / AArch64 assembly → Lean 4)**.
2. **Miri & Kani-Hardened OpenXLA PJRT `cdylib` (`pjrt-xdna2-plugin`)** — full `GetPjrtApi()` v0.56 C-ABI plugin exposing 3-tier XDNA 2 memory spaces (`host_ddr`, `xdna2_mem_tile_512k`, `xdna2_compute_tile_64k`), prefix `struct_size` validation before full dereference, strict-provenance pointer/aliasing guards, `catch_unwind` FFI isolation, a deterministic `mock-npu` backend, and an AMD XRT runtime adapter.
3. **6-Pass StableHLO → XDNA 2 Compiler (`xdna2-compiler`)** — StableHLO parsing, elementwise fusion (`add`, `multiply`, `dot_general` GEMM, `rms_norm`), DDR → 512 KiB MemTile → 64 KiB Compute Tile tiling, verified SRAM & 16-bank conflict-free placement, 4D DMA BD & ping-pong lock-step scheduling, and deterministic MLIR-AIE (`aie.device(npu2)`) + AIE2P C++ vector kernel emission.
4. **End-to-End Ed25519 Receipt-to-Artifact Binding** — deterministic canonical JSON + domain-separated RFC 8032 Ed25519 signing (`scripts/receipt_bind.py`) verified natively in **pure Rust inside `PJRT_Executable_DeserializeAndLoad`** (fail-closed if artifact SHA-256, `rustc` version, target triple, git commit, SRAM budget, or signature is tampered).

---

## Workspace Architecture

```mermaid
flowchart TB
    JAX["JAX / OpenXLA Host (C++ / Python jax_plugins)"]
    ABI["crates/pjrt-xdna2-plugin (cdylib: GetPjrtApi v0.56)<br/>Prefix struct_size • Miri Strict Provenance • catch_unwind • Ed25519 Loader Gate"]
    COMP["crates/xdna2-compiler (6-Pass Lowering)<br/>StableHLO → Fusion → Tiling → Verified SRAM → 4D DMA/Locks → MLIR-AIE + AIE2P C++"]
    CONF["src/xdna2_conformance.rs (#![no_std])<br/>4D DMA BD Bounds • Ping-Pong Lifetimes • 16×32 KiB MemTile Banks • 256b/512b Vectors"]
    KERN["crates/xdna2-sram-kernel (#![no_std], #![forbid(unsafe_code)])<br/>0 calls • 0 panics • 0 unwinds • Aeneas (MIR→Lean 4) & Kraken (ASM→Lean 4)"]
    MOCK["Deterministic Mock-NPU Backend<br/>Host E2E F32 / BF16 / I32 / I8 Execution"]
    XRT["AMD XRT / XDNA 2 Runtime Adapter<br/>Fail-Closed Receipt Gate • BO Sync • Timeout/Reset Policy"]

    JAX --> ABI
    ABI --> COMP
    ABI --> MOCK
    ABI --> XRT
    COMP --> CONF
    COMP --> KERN
    CONF --> KERN
```

### Crate & Directory Layout

| Path | Role | `no_std` / Safety |
| --- | --- | --- |
| [`crates/xdna2-sram-kernel`](crates/xdna2-sram-kernel/src/lib.rs) | Pure SRAM alignment, capacity, and pairwise disjointness kernel | `#![no_std]`, `#![forbid(unsafe_code)]`, 0 panic/unwind branches |
| [`src/abi_guard.rs`](src/abi_guard.rs) & [`src/c_abi.rs`](src/c_abi.rs) | Fail-closed PJRT C-ABI boundary checks, `extern "C"` shims & Kani harnesses | `#![no_std]`, Miri strict-provenance verified |
| [`src/xdna2_conformance.rs`](src/xdna2_conformance.rs) | XDNA 2 / AIE2P 4D DMA BD, buffer lifetime, MemTile bank & vector validators | `#![no_std]`, checked arithmetic |
| [`crates/xdna2-compiler`](crates/xdna2-compiler/src/lib.rs) | 6-pass StableHLO → MLIR-AIE compiler + pure-Rust SHA-256/SHA-512/Ed25519 verifier | Zero external Rust dependencies |
| [`crates/pjrt-xdna2-plugin`](crates/pjrt-xdna2-plugin/src/lib.rs) | OpenXLA `GetPjrtApi` `cdylib` plugin (`mock-npu` + XRT backend) | Panic-trapped FFI, Miri leak-free |
| [`python/pjrt_plugin_xdna2`](python/pjrt_plugin_xdna2/__init__.py) | `jax_plugins` Python entry point & `ctypes` FFI loader (`pyproject.toml`) | Cross-tested with compiled `cdylib` |
| [`scripts/`](scripts/) | `receipt_bind.py`, `verify_sram_panic_freedom.py`, `benchmark_roofline.py` | Canonical JSON + Ed25519 + `llvm-objdump` |
| [`verification/`](verification/) | Isolated [`aeneas/`](verification/aeneas/README.md), [`kraken/`](verification/kraken/README.md), [`c-abi/`](verification/c-abi/README.md), [`xdna2-conformance/`](verification/xdna2-conformance/README.md), [`receipts/`](verification/receipts/README.md) | Independent toolchains & specs |

---

## Multi-Layer Assurance Stack

We maintain strict epistemic hygiene: **every claim below states exactly what runs today versus what requires CI/Linux toolchains or attached XDNA 2 silicon.**

| Assurance Layer | Tool / Gate | Scope | Status |
| --- | --- | --- | --- |
| **Rust Unit & E2E Tests** | `cargo test --workspace` | All 4 crates, StableHLO passes, RFC 8032 Ed25519 vectors, PJRT F32/BF16 E2E, deterministic property fuzzing | **PASS** (24 tests) |
| **Strict Memory & Aliasing** | `MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" cargo +nightly miri test --workspace` | All C-ABI shims, `GetPjrtApi` lifecycle, truncated `struct_size`, null/misaligned/aliased pointers, zero leaks | **PASS** (24 tests) |
| **Kraken Panic-Freedom Pre-Gate** | `python scripts/verify_sram_panic_freedom.py` | Emitted `xdna2-sram-kernel` `-C opt-level=2` object: `.data=0`, `.bss=0`, `0` `call`/`ud2`/panic/unwind ops | **PASS** (`0` violations) |
| **Cross-Language Ed25519 Receipts** | `pytest tests/test_pjrt_python_plugin.py tests/test_receipt_binding.py` | Python `cryptography` Ed25519 signing → pure-Rust RFC 8032 verification inside `pjrt_xdna2_plugin` `cdylib` | **PASS** (15 host tests) |
| **Bounded Model Checking (Kani)** | `cargo kani --workspace --default-unwind 8` | 7 staged `#[cfg(kani)]` harnesses in `src/c_abi.rs` & `plugin.rs` | **CI-Ready** (`kani` on Linux CI) |
| **Aeneas Formal MIR Proofs** | `verification/aeneas/extract_and_check.sh` | 6 Lean 4 theorems over `crates/xdna2-sram-kernel` (`Spec.lean`, `lakefile.lean`) | **CI-Ready** (requires `charon`/`aeneas`/`lake`) |
| **Kraken Machine-Code Proofs** | `verification/kraken/emit_linux_elf.sh` + `Spec.lean` | Linux ELF `x86_64` & `aarch64` `BitVec 64` proofs closing the LLVM codegen gap | **CI-Ready** (requires Linux ELF targets + Kraken) |
| **MLIR-AIE Simulator (`SIM-MLIR-01..02`)** | `pytest tests/test_xdna2_conformance.py` | `aie-opt --aie-assign-buffer-addresses` & ping-pong ObjectFIFO lowering | **Auto-Skipped** (requires `aie-opt` / `mlir-aie`) |
| **XDNA 2 Silicon HIL (`HIL-XRT-01..03`)** | `pytest tests/test_xdna2_conformance.py` | Live `pyxrt` / `xrt-smi` XCLBIN execution, MemTile conflict cycle delta, 512b vector GEMM | **Auto-Skipped** (requires XRT + XDNA 2 NPU) |

---

## Quickstart

### 1. Build, Test, Clippy & Release `cdylib`

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings -A clippy::manual_is_multiple_of
cargo build -p pjrt-xdna2-plugin --release
```

### 2. Run Miri Strict-Provenance Verification

```sh
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly miri test --workspace
```

### 3. Audit SRAM Kernel Panic-Freedom (Kraken Pre-Gate)

```sh
python scripts/verify_sram_panic_freedom.py
```

### 4. Run Python `ctypes` PJRT Plugin, Receipt Binding & Conformance Suite

```sh
python -m pip install pytest cryptography numpy
python -m pytest -v -rs \
  tests/test_pjrt_python_plugin.py \
  tests/test_receipt_binding.py \
  tests/test_xdna2_conformance.py
```

### 5. Measure Host C-ABI Dispatch Overhead & XDNA 2 Roofline Bounds

```sh
python scripts/benchmark_roofline.py
```

---

## Signed Receipt-to-Artifact Binding

Every compiled artifact (`.o`, `.so`/`.dll`, `.xclbin`) can be cryptographically bound to its exact SHA-256, `rustc` toolchain metadata, target triple (`x86_64` / `aarch64` / `aie2p`), git commit SHA, validated SRAM budget, and compilation-chain digests (`stablehlo_sha256`, `mlir_aie_sha256`, `conformance_digest_sha256`):

```sh
python scripts/receipt_bind.py keygen --private-key target/ed25519.key --public-key target/ed25519.pub

python scripts/receipt_bind.py sign \
  --artifact target/release/pjrt_xdna2_plugin.dll \
  --kind pjrt-plugin \
  --target-triple x86_64-pc-windows-gnullvm \
  --sram-align 64 \
  --sram-limit 65536 \
  --regions '[{"offset":0,"size":16384},{"offset":16384,"size":49152}]' \
  --private-key target/ed25519.key \
  --kraken-panic-free --miri-c-abi \
  --output target/plugin.receipt.json

python scripts/receipt_bind.py verify \
  --receipt target/plugin.receipt.json \
  --artifact target/release/pjrt_xdna2_plugin.dll \
  --expected-public-key-file target/ed25519.pub
```

When a PJRT client is created with option `pinned_public_key_hex`, `PJRT_Executable_DeserializeAndLoad` verifies the embedded Ed25519 receipt in pure Rust and fails closed (`PJRT_Error_Code::PermissionDenied`) on any unsigned or tampered payload.

---

## OpenXLA PJRT C-ABI Plugin

`pjrt-xdna2-plugin` exports `GetPjrtApi() -> *const PJRT_Api` (OpenXLA PJRT v0.56) and registers the `xdna2` platform via [`pyproject.toml`](pyproject.toml) (`[project.entry-points."jax_plugins"]`):

- **Platform:** `"xdna2"` (`AMD XDNA2 NPU`)
- **Memory Spaces:** `host_ddr`, `xdna2_mem_tile_512k` (`16 × 32 KiB` banks), `xdna2_compute_tile_64k` (`8 × 8 KiB` banks)
- **Supported Lowered Ops:** `stablehlo.add`, `stablehlo.multiply` (fused elementwise), `stablehlo.dot_general` (rank-2 GEMM), `stablehlo.rms_norm` across `bf16`, `f16`, `i8`, `i16`, `i32`, `f32`.

---

## Attribution & License

Licensed under **Apache-2.0**. See [`ATTRIBUTION.md`](ATTRIBUTION.md) for OpenXLA PJRT and StableHLO attribution.
