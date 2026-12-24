<!-- SPDX-License-Identifier: Apache-2.0 -->
# Host PJRT C-ABI Boundary Audit & Panic-Freedom Verification

This document records the assurance boundary outside [`verification/aeneas/`](../aeneas/README.md) and [`verification/kraken/`](../kraken/README.md) for the host-side `unsafe` PJRT C-ABI shims (`src/c_abi.rs`) and confirms panic-freedom of the isolated SRAM partitioning kernel (`crates/xdna2-sram-kernel`).

---

## 1. Complete `unsafe` & `extern "C"` Inventory

| Location | Kind | Exact Invariants Enforced | Verification Gate |
|---|---|---|---|
| `crates/xdna2-sram-kernel/src/lib.rs` | `#![forbid(unsafe_code)]` | Zero `unsafe`, zero FFI, checked arithmetic, zero panic/unwind branches at `-C opt-level=2` | Aeneas (MIR) + Kraken (ASM) + `scripts/verify_sram_panic_freedom.py` |
| `src/abi_guard.rs` | Safe Rust | `struct_size >= expected`, exact major version, `minor >= min_supported` | `cargo test`, `cargo miri test`, Kani `kani_verify_handshake_no_panic` |
| `src/c_abi.rs::read_verified_struct` | `unsafe fn` | Non-null, `ptr.is_aligned()`, address range non-wrapping, **prefix `struct_size: usize` read first** before reading full `#[repr(C)]` struct (no OOB read on older smaller caller buffers) | Miri (`tests/c_abi_boundary.rs::handshake_null_misaligned_truncated_and_valid`) |
| `src/c_abi.rs::borrow_const_slice` | `unsafe fn` | `len == 0` returns `&[]` without passing NULL to `slice::from_raw_parts`; for `len > 0`: non-null, `ptr.is_aligned()`, `len * size_of::<T>() <= isize::MAX`, non-wrapping address range | Miri (`validate_partition_null_empty_misaligned_overflow_and_aliasing`), Kani `kani_checked_slice_byte_len_no_overflow` |
| `src/c_abi.rs::pjrt_xdna2_verify_handshake` | `unsafe extern "C"` | Prefix `struct_size` check on outer & nested `PjrtApiVersionC`, fail-closed status code (`i32`), zero unwinding | Miri + Kani |
| `src/c_abi.rs::pjrt_xdna2_validate_partition` | `unsafe extern "C"` | Prefix `struct_size`, output pointer null/alignment/non-aliasing against `args` and `regions`, slice validity, **field-by-field conversion** (`PjrtSramRegionC` -> `SramRegion`, never transmuting `repr(C)` to `repr(Rust)`), shared borrow ended before `ptr::write`, zero unwinding | Miri + Kani `kani_validate_partition_c_abi_bounded_4` |
| `src/c_abi.rs::pjrt_xdna2_next_aligned_region` | `unsafe extern "C"` | Prefix `struct_size`, both output pointers null/alignment checked and mutually disjoint (and disjoint from `args`), delegates to `xdna2_sram_kernel::next_aligned_region`, zero unwinding | Miri + Kani `kani_next_aligned_region_c_abi_sound` |
| `src/c_abi.rs::pjrt_xdna2_buffer_init` / `pjrt_xdna2_buffer_release` | `unsafe extern "C"` | Null & alignment check, non-zero & overflow-checked region via `region_end`, magic tag + `LIVE -> RELEASED` state machine preventing double-release / uninitialized drop, zeroes bounds on release, zero unwinding | Miri (`owned_buffer_handle_lifetime_and_double_release_guard`) |

---

## 2. Boundary Invariant Checklist

Every `extern "C"` entrypoint in `src/c_abi.rs` enforces all six C-ABI safety classes:

1. **Nullability:** All non-optional pointers (`args`, output pointers, handles, and `regions` when `num_regions > 0`) are rejected with `PjrtStatusCode::InvalidArgument` (`3`). `regions == NULL` with `num_regions == 0` returns an empty slice `&[]` safely without invoking `core::slice::from_raw_parts(NULL, 0)`.
2. **Alignment:** Checked via `ptr.is_aligned()` (strict-provenance clean under Miri) before any read or write.
3. **Aliasing:** `check_byte_ranges_disjoint` verifies non-overlap between input structs/slices and every `&mut` output destination before creating references or calling `ptr::write`.
4. **Slice Length & Integer Overflow:** `checked_slice_byte_len::<T>` checks `len.checked_mul(size_of::<T>()) <= Some(isize::MAX as usize)` and `ptr.addr().checked_add(byte_len).is_some()`.
5. **Layout & Lifetime / Drop Safety:** `PjrtSramRegionC` (`#[repr(C)]`) is never transmuted to `xdna2_sram_kernel::SramRegion` (`#[repr(Rust)]`). `PjrtOwnedBufferHandle` enforces single-release ownership (`LIVE -> RELEASED`) and rejects invalid magic or double-release with `FailedPrecondition` (`9`).
6. **Panic & Unwind Freedom:** Root crate and SRAM kernel are `#![no_std]` with checked arithmetic throughout; no `unwrap()`/`expect()`/unchecked indexing exists in `src/c_abi.rs` or `src/abi_guard.rs`.

---

## 3. Runnable Verification Commands

### Miri (Local Nightly & CI)

```sh
cargo +nightly-x86_64-pc-windows-msvc miri test --workspace
# Linux CI:
cargo +nightly miri test --workspace
```

Recommended Miri flags for strict provenance and aliasing checks:

```sh
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly miri test --workspace
```

### Kani (CI-Ready Bounded Model Checking Spec)

`cargo-kani` is not installed on the local Windows workstation (Linux/WSL or CI runner recommended). Five bounded harnesses are staged under `#[cfg(kani)]` in `src/c_abi.rs`:

- `kani_verify_handshake_no_panic`
- `kani_checked_slice_byte_len_no_overflow`
- `kani_byte_ranges_disjoint_sound`
- `kani_next_aligned_region_c_abi_sound`
- `kani_validate_partition_c_abi_bounded_4`

Run in CI once `kani` is provisioned:

```sh
cargo kani --lib --tests --default-unwind 8
```

### Isolated SRAM Kernel Panic-Freedom Audit (Kraken Pre-Gate)

```sh
python scripts/verify_sram_panic_freedom.py
```

Compiles `crates/xdna2-sram-kernel` at `--release -- --emit=asm,obj -C opt-level=2` and verifies:
- `.data` size == `0`, `.bss` size == `0`
- Zero `call`, `ud2`, `panic`, `unwind`, or `__C_specific_handler` instructions in all `.text` sections
- Exact presence of all three Kraken target symbols (`next_aligned_region`, `check_all_disjoint`, `validate_partition`).
