<!-- SPDX-License-Identifier: Apache-2.0 -->
# Kraken Assembly -> Lean 4 Verification Pilot (`xdna2-sram-kernel`)

This directory defines an isolated, optional **second verification gate** using **Kraken** (x86-64 & AArch64 machine code / assembly -> Lean 4) for the pure `#![no_std]` `#![forbid(unsafe_code)]` SRAM partitioning kernel in [`crates/xdna2-sram-kernel`](../../crates/xdna2-sram-kernel/src/lib.rs).

While [`verification/aeneas/`](../aeneas/README.md) verifies the Rust MIR semantics via Charon -> Aeneas -> Lean 4, this Kraken pilot closes the **`rustc`/LLVM codegen trust gap** by verifying the emitted optimized machine code directly against the same mathematical SRAM safety theorems.

---

## Scope & Strict Isolation Policy

- **In scope (Rust):** Exclusively `crates/xdna2-sram-kernel` (`#![no_std]`, `#![forbid(unsafe_code)]`, pure integer arithmetic, zero mutable globals).
- **Out of scope:** All `unsafe` PJRT C-ABI glue (`src/`), DMA/NPU runtime code, and any other repositories.
- **Toolchain isolation (Aeneas & Lean 4.36.0):**
  - `verification/aeneas/` pins its own Lean toolchain in [`verification/aeneas/lean-toolchain`](../aeneas/lean-toolchain) (`leanprover/lean4:v4.14.0`) to match Charon/Aeneas.
  - `verification/kraken/` MUST maintain its own independent `verification/kraken/lean-toolchain` and `lakefile` once Kraken is provisioned, keeping it completely decoupled from both `verification/aeneas/` and any host/global **Lean 4.36.0** toolchain.
  - Never modify global `elan` defaults or cross-import Lean packages between `verification/aeneas/` and `verification/kraken/`.
  - Generated assembly, object files, and lifted Lean modules belong under `verification/kraken/generated/` (ephemeral / gitignored when active).

---

## Local Toolchain Probe (2026-12-24)

Observed on the local Windows x86-64 development host (no toolchains were force-installed):

| Tool / Target | Status | Details |
|---|---|---|
| `rustc` / `cargo` | Available | `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1 (3acc79c0c 2026-11-05)` |
| `llvm-objdump` / `objdump` | Available | `llvm-mingw-20260616-ucrt-x86_64` |
| `x86_64-pc-windows-gnullvm` | Installed | Host target used for baseline x86-64 `-C opt-level=2` inspection |
| `x86_64-unknown-linux-gnu` | Not installed | Required for Linux ELF x64 Kraken runs (install in CI/container) |
| `aarch64-unknown-linux-gnu` | Not installed | Required for Linux ELF AArch64 Kraken runs (install in CI/container) |
| `aarch64-linux-gnu-objdump` | Not installed | Optional; `llvm-objdump` supports AArch64 disassembly once ELF `.o` is built |
| `kraken` / `lean` / `lake` | Not installed | Run in isolated Linux CI/Docker environment with Kraken's pinned Lean version |

---

## Emitted Assembly Profile (`-C opt-level=2`)

Emitted with:

```sh
cargo rustc -p xdna2-sram-kernel --release -- --emit=asm,obj -C opt-level=2
```

At `-C opt-level=2`, `rustc`/LLVM inlines all smaller helpers (`is_valid_alignment`, `region_end`, `align_up`, `check_aligned`, `regions_disjoint`) and emits **three self-contained leaf symbols** in the object file (`coff-x86-64`, `.data` = 0 bytes, `.bss` = 0 bytes):

| Pilot Stage | Rust Function | Mangled Symbol (`rustc 1.100.1`) | Instructions | Code Size | Unique Mnemonics | Loops | External Calls |
|---|---|---|---:|---:|---:|---|---:|
| **Stage 1 (Primary Pilot)** | `xdna2_sram_kernel::next_aligned_region` | `_RNvCsdrzKqHIHuKj_17xdna2_sram_kernel19next_aligned_region` | **49** | `0xa4` (164 B) | 18 | None (DAG) | 0 |
| **Stage 2 (Disjointness)** | `xdna2_sram_kernel::check_all_disjoint` | `_RNvCsdrzKqHIHuKj_17xdna2_sram_kernel18check_all_disjoint` | **89** | `0x10f` (271 B) | 24 | 2-level slice scan | 0 |
| **Stage 3 (Full Gate)** | `xdna2_sram_kernel::validate_partition` | `_RNvCsdrzKqHIHuKj_17xdna2_sram_kernel18validate_partition` | **137** | `0x1d5` (469 B) | 27 | 1-pass + 2-level scan | 0 |

### Primary Pilot Selection

- **Smallest branch-light pilot target:** `xdna2_sram_kernel::next_aligned_region` (**49 instructions**, zero loops, pure integer DAG). It is the ideal first Kraken lifting target to validate `sret` memory modeling, power-of-two alignment bit-tricks, checked addition carry flags (`jb`/`jae`), and capacity bounds without loop invariants.
- **Full end-to-end single-symbol target:** `xdna2_sram_kernel::validate_partition` (**137 instructions**, still inside the 50–150 instruction envelope). Because LLVM inlines `check_all_disjoint`, `check_aligned`, `region_end`, and `is_valid_alignment`, proving this single symbol discharges all four SRAM invariants (alignment, disjointness, capacity, no overflow) with zero interprocedural call obligations.

### Kraken Dec 2026 x64 / AArch64 Scope Compliance

Audited via `llvm-objdump -h`, `llvm-objdump -t`, and `llvm-objdump -d --demangle` on the emitted object:

- **Zero SIMD / AVX / AVX-512 / FPU:** All three symbols use strictly 64-bit/32-bit/8-bit general-purpose integer instructions.
  - `next_aligned_region` mnemonics (18): `addq`, `andq`, `cmpq`, `jae`, `jb`, `jbe`, `je`, `jmp`, `leaq`, `movl`, `movq`, `popq`, `pushq`, `retq`, `subq`, `testq`, `xorl`, `xorq`.
  - `validate_partition` mnemonics (27): adds `incq`, `ja`, `jne`, `movb`, `movzbl`, `nop`, `orb`, `setb`, `sete`, `setne`, `shlq`, `testb`.
  - Notably, LLVM strength-reduces `value % align` to `andq %rdx, %r11` (after proving `align` is a power of two via `(align ^ (align - 1)) > (align - 1)`), so not even an integer `divq` is emitted.
- **Zero mutable globals:** `.data` = `0x0`, `.bss` = `0x0`, no `.rodata` references.
- **Zero external calls:** `0` `call` instructions and `0` relocations in `.text$*` sections.
- **Zero syscalls, traps, or fault handlers:** No `syscall`, `int`, `ud2`, or panic-formatting paths.

---

## ABI Register Preconditions & Postconditions

> **Note on Rust ABI (`extern "Rust"`):** `xdna2-sram-kernel` uses default `extern "Rust"` layouts (including enum niche optimization) to remain untouched for Aeneas. Kraken proofs must either pin the exact `rustc` version/layout verified below or wrap these functions in an optional `#![no_std]` `#[repr(C)]` `extern "C"` shim in a future step without touching `unsafe` PJRT C-ABI code.

### 1. `next_aligned_region(cursor: u64, size: u64, align: u64, sram_limit: u64) -> Result<(SramRegion, u64), SramError>`

Because `Result<(SramRegion, u64), SramError>` is 32 bytes, it is returned via a caller-allocated hidden `sret` buffer (`out_ptr`).

| Parameter | Win64 COFF (Verified) | SysV AMD64 (`x86_64-unknown-linux-gnu`) | AAPCS64 (`aarch64-unknown-linux-gnu`) |
|---|---|---|---|
| `out_ptr` (`sret`, 32 B, 8-byte aligned) | `rcx` (returned in `rax`) | `rdi` (returned in `rax`) | `x8` |
| `cursor: u64` | `rdx` | `rsi` | `x0` |
| `size: u64` | `r8` | `rdx` | `x1` |
| `align: u64` | `r9` | `rcx` | `x2` |
| `sram_limit: u64` | `[rsp_entry + 40]` (`48(%rsp)` after `push %rsi`) | `r8` | `x3` |

**Preconditions:**
- `out_ptr` points to 32 bytes of valid, writable, 8-byte-aligned memory disjoint from the stack frame `[rsp_entry - 16, rsp_entry + 48)`.
- `rsp_entry % 16 == 8` on x86-64 (`sp % 16 == 0` on AArch64) with a valid return address at `[rsp_entry]` (`x30` on AArch64).

**Postconditions (verified against `rustc 1.100.1` Win64 emission):**
- `rax == out_ptr` (x86-64); `rsp == rsp_entry`; all callee-saved registers (`rsi` touched and restored; `rbx, rbp, rdi, r12–r15` untouched on Win64) are preserved; memory outside `[out_ptr, out_ptr + 32)` and red-zone/stack scratch is unchanged.
- `sret` layout at `out_ptr`:
  - `Ok((SramRegion { offset, size }, end))`:
    - `[out_ptr + 0] = 0` (`Ok` tag)
    - `[out_ptr + 8] = offset`
    - `[out_ptr + 16] = size`
    - `[out_ptr + 24] = end`
  - `Err(ZeroSize)`: `[out_ptr + 0] = 1`, `[out_ptr + 8] = 0`
  - `Err(InvalidAlignment { align })`: `[out_ptr + 0] = 1`, `[out_ptr + 8] = 1`, `[out_ptr + 16] = align`
  - `Err(ArithmeticOverflow)`: `[out_ptr + 0] = 1`, `[out_ptr + 8] = 3`
  - `Err(CapacityExceeded { required, limit })`: `[out_ptr + 0] = 1`, `[out_ptr + 8] = 4`, `[out_ptr + 16] = required`, `[out_ptr + 24] = limit`

### 2. `validate_partition(regions: &[SramRegion], align: u64, sram_limit: u64) -> Result<u64, SramError>`

`Result<u64, SramError>` is 24 bytes (niche-packed: `Ok` discriminant is `0xffff_ffff_ffff_ffff`, `Err` tags are `0..=5`) and returned via `sret`.

| Parameter | Win64 COFF (Verified) | SysV AMD64 (`x86_64-unknown-linux-gnu`) | AAPCS64 (`aarch64-unknown-linux-gnu`) |
|---|---|---|---|
| `out_ptr` (`sret`, 24 B, 8-byte aligned) | `rcx` (returned in `rax`) | `rdi` (returned in `rax`) | `x8` |
| `regions.ptr: *const SramRegion` | `rdx` | `rsi` | `x0` |
| `regions.len: usize` | `r8` | `rdx` | `x1` |
| `align: u64` | `r9` | `rcx` | `x2` |
| `sram_limit: u64` | `[rsp_entry + 40]` (`112(%rsp)` after 9 pushes) | `r8` | `x3` |

**Preconditions:**
- `regions.len * 16 <= isize::MAX` (no address wrap in `shlq $4`) and `[regions.ptr, regions.ptr + regions.len * 16)` is valid, readable, 8-byte-aligned memory of `{ offset: u64, size: u64 }` pairs.
- `[out_ptr, out_ptr + 24)` is valid, writable, 8-byte-aligned memory disjoint from `regions` and the stack frame.

**Postconditions (verified against `rustc 1.100.1` Win64 emission):**
- `rax == out_ptr` (x86-64); `rsp == rsp_entry`; callee-saved registers (`rbx, rbp, rdi, rsi, r12–r15`) preserved; `regions` slice is read-only (unmodified).
- `sret` layout at `out_ptr`:
  - `Ok(total)`: `[out_ptr + 0] = 0xffff_ffff_ffff_ffff` (`-1`), `[out_ptr + 8] = total`
  - `Err(ZeroSize)`: `[out_ptr + 0] = 0`
  - `Err(InvalidAlignment { align })`: `[out_ptr + 0] = 1`, `[out_ptr + 8] = align`
  - `Err(UnalignedOffset { offset, align })`: `[out_ptr + 0] = 2`, `[out_ptr + 8] = offset`, `[out_ptr + 16] = align`
  - `Err(ArithmeticOverflow)`: `[out_ptr + 0] = 3`
  - `Err(CapacityExceeded { required, limit })`: `[out_ptr + 0] = 4`, `[out_ptr + 8] = required`, `[out_ptr + 16] = limit`
  - `Err(OverlappingRegions { first_index, second_index })`: `[out_ptr + 0] = 5`, `[out_ptr + 8] = first_index`, `[out_ptr + 16] = second_index`

---

## Target Lean 4 Machine-Code Theorems

Each theorem below mirrors the mathematical specification in [`verification/aeneas/Spec.lean`](../aeneas/Spec.lean) at the lifted machine-state level (over `BitVec 64` -> `Nat`):

1. **Alignment (`mod = 0`)**
   - **`next_aligned_region_aligned`**: When `[out_ptr + 0] = 0`, `align.toNat > 0`, `(align &&& (align - 1)) = 0`, `offset.toNat % align.toNat = 0`, `cursor.toNat ≤ offset.toNat`, and `offset.toNat - cursor.toNat < align.toNat`.
   - **`validate_partition_aligned`**: When `[out_ptr + 0] = -1`, `∀ i < len, regions[i].offset.toNat % align.toNat = 0`.
2. **No `u64` Overflow**
   - **`next_aligned_region_no_overflow`**: When `[out_ptr + 0] = 0`, `size.toNat > 0`, `offset.toNat + size.toNat = end.toNat`, and `offset.toNat + size.toNat ≤ 2^64 - 1`.
   - **`validate_partition_no_overflow`**: When `[out_ptr + 0] = -1`, `∀ i < len, regions[i].size.toNat > 0 ∧ regions[i].offset.toNat + regions[i].size.toNat ≤ 2^64 - 1`, and `sumSizes ≤ 2^64 - 1`.
3. **Capacity Bound (`total ≤ sram_limit`)**
   - **`next_aligned_region_capacity`**: When `[out_ptr + 0] = 0`, `end.toNat ≤ sram_limit.toNat`.
   - **`validate_partition_capacity`**: When `[out_ptr + 0] = -1`, `∀ i < len, regions[i].offset.toNat + regions[i].size.toNat ≤ sram_limit.toNat`, and `total.toNat = sumSizes ∧ total.toNat ≤ sram_limit.toNat`.
4. **Pairwise Disjointness**
   - **`check_all_disjoint_spec` / `validate_partition_disjoint`**: When returning `Ok`, `∀ i j, i < j → j < len → regions[i].offset.toNat + regions[i].size.toNat ≤ regions[j].offset.toNat ∨ regions[j].offset.toNat + regions[j].size.toNat ≤ regions[i].offset.toNat`.

---

## Reproducible Linux Cross-Target Emission (CI / Container)

Once `x86_64-unknown-linux-gnu` and/or `aarch64-unknown-linux-gnu` targets and Kraken are installed in an isolated CI environment:

```sh
# Emit Linux ELF x86-64 object & assembly for Kraken lifting
cargo rustc -p xdna2-sram-kernel --release \
  --target x86_64-unknown-linux-gnu \
  -- --emit=asm,obj -C opt-level=2

# Emit Linux ELF AArch64 object & assembly for Kraken lifting
cargo rustc -p xdna2-sram-kernel --release \
  --target aarch64-unknown-linux-gnu \
  -- --emit=asm,obj -C opt-level=2
```

Then lift the single target symbol (`next_aligned_region` first, followed by `check_all_disjoint` and `validate_partition`) into `verification/kraken/generated/` and discharge the four theorem families in Lean 4 using Kraken's pinned `verification/kraken/lean-toolchain`.
