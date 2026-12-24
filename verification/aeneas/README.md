<!-- SPDX-License-Identifier: Apache-2.0 -->
# Aeneas -> Lean 4 Verification Spec (`xdna2-sram-kernel`)

This directory isolates the formal verification pipeline and Lean 4 theorem specifications for the pure safe `#![no_std]` SRAM partitioning kernel in [`crates/xdna2-sram-kernel`](../../crates/xdna2-sram-kernel/src/lib.rs).

## Isolation Policy

- **Rust scope:** Only `crates/xdna2-sram-kernel` is translated by Charon/Aeneas. Any `unsafe` PJRT C-ABI code in the root crate or external repositories is strictly excluded.
- **Lean toolchain isolation:** `verification/aeneas/lean-toolchain` is scoped exclusively to this directory. Update it to match the exact `backends/lean/lean-toolchain` pinned by your installed Aeneas revision without touching global or other-repo Lean toolchains.

## Extraction Pipeline

Run from `verification/aeneas/` once `charon` and `aeneas` are installed (e.g., via Nix flake or local build):

```sh
mkdir -p generated
charon cargo --preset=aeneas \
  --manifest-path ../../crates/xdna2-sram-kernel/Cargo.toml \
  --dest-file generated/xdna2_sram_kernel.llbc

aeneas -backend lean \
  -dest generated \
  generated/xdna2_sram_kernel.llbc
```

## Target Lean 4 Theorems

Full theorem signatures are recorded in [`Spec.lean`](./Spec.lean):

| # | Target Theorem | Rust Entry Point | Property Proved |
|---|----------------|------------------|-----------------|
| 1 | `align_up_spec` | `align_up` | `res % align = 0`, `value <= res`, `res - value < align`, no `u64` overflow |
| 2 | `region_end_no_overflow` | `region_end` | `r.size > 0`, exact mathematical sum `r.offset + r.size = end <= u64::MAX` |
| 3 | `regions_disjoint_spec` | `regions_disjoint` | Half-open intervals `[a.offset, a.offset + a.size)` and `[b.offset, b.offset + b.size)` do not overlap |
| 4 | `check_all_disjoint_spec` | `check_all_disjoint` | Pairwise non-overlapping ranges for all `i < j < regions.len()` |
| 5 | `next_aligned_region_spec` | `next_aligned_region` | Alignment `mod = 0`, monotonic cursor, `end <= sram_limit`, no overflow |
| 6 | `validate_partition_spec` | `validate_partition` | All regions aligned (`offset % align = 0`), pairwise disjoint, every `end <= sram_limit`, `total <= sram_limit`, zero arithmetic overflow |
