-- SPDX-License-Identifier: Apache-2.0
-- Machine-code (BitVec 64) theorem specifications for Kraken-lifted `xdna2-sram-kernel`.
-- Scoped strictly to `verification/kraken/` with its own isolated `lean-toolchain`.

namespace Xdna2SramKernel.KrakenSpec

/-- Machine-level half-open non-overlap predicate over 64-bit unsigned words. -/
def NonOverlappingBV (offA sizeA offB sizeB : BitVec 64) : Prop :=
  offA.toNat + sizeA.toNat ≤ offB.toNat ∨ offB.toNat + sizeB.toNat ≤ offA.toNat

/-- Power-of-two alignment predicate over `BitVec 64`. -/
def IsValidAlignBV (align : BitVec 64) : Prop :=
  align.toNat > 0 ∧ (align &&& (align - 1#64)) = 0#64

/-- Machine-code postcondition for Stage 1 pilot (`next_aligned_region`, 49 x86-64 ops):
    When `[out_ptr + 0] = 0` (`Ok`), output `(offset, size, next_cursor)` satisfies
    alignment, monotonicity, zero `u64` wraparound, and `next_cursor ≤ sram_limit`. -/
def NextAlignedRegionPost
    (cursor size align sram_limit offset out_size next_cursor : BitVec 64) : Prop :=
  IsValidAlignBV align ∧
  out_size = size ∧
  size.toNat > 0 ∧
  offset.toNat % align.toNat = 0 ∧
  cursor.toNat ≤ offset.toNat ∧
  offset.toNat - cursor.toNat < align.toNat ∧
  offset.toNat + size.toNat = next_cursor.toNat ∧
  offset.toNat + size.toNat ≤ (2 ^ 64 - 1) ∧
  next_cursor.toNat ≤ sram_limit.toNat

/-- Machine-code postcondition for Stage 3 full gate (`validate_partition`, 137 x86-64 ops):
    When `[out_ptr + 0] = 0xffff_ffff_ffff_ffff` (`Ok(total)`), every region in the input
    slice is aligned, non-zero, non-overflowing, within `sram_limit`, pairwise disjoint,
    and `total` equals the exact sum of sizes `≤ sram_limit`. -/
def ValidatePartitionPost
    (regions : List (BitVec 64 × BitVec 64))
    (align sram_limit total : BitVec 64) : Prop :=
  IsValidAlignBV align ∧
  (∀ r ∈ regions,
    r.2.toNat > 0 ∧
    r.1.toNat % align.toNat = 0 ∧
    r.1.toNat + r.2.toNat ≤ (2 ^ 64 - 1) ∧
    r.1.toNat + r.2.toNat ≤ sram_limit.toNat) ∧
  (∀ i j, (hi : i < regions.length) → (hj : j < regions.length) → i < j →
    NonOverlappingBV (regions.get ⟨i, hi⟩).1 (regions.get ⟨i, hi⟩).2
                     (regions.get ⟨j, hj⟩).1 (regions.get ⟨j, hj⟩).2) ∧
  total.toNat = (regions.map (fun r => r.2.toNat)).foldl (· + ·) 0 ∧
  total.toNat ≤ sram_limit.toNat

end Xdna2SramKernel.KrakenSpec
