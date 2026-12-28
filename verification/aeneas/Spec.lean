-- SPDX-License-Identifier: Apache-2.0
-- Target Lean 4 specification for Aeneas-extracted `xdna2_sram_kernel`.
--
-- Once `generated/Xdna2SramKernel.lean` is produced by `charon` + `aeneas -backend lean`,
-- wire this file into a local `lakefile.lean` referencing Aeneas's `aeneas` Lean library
-- and replace the abstract placeholders below with the generated declarations.

namespace Xdna2SramKernel.Spec

/-- Mathematical half-open interval non-overlap predicate over `Nat`. -/
def NonOverlapping (offA sizeA offB sizeB : Nat) : Prop :=
  offA + sizeA ≤ offB ∨ offB + sizeB ≤ offA

/-- Mathematical sum of region sizes over `Nat`. -/
def sumSizes (sizes : List Nat) : Nat :=
  sizes.foldl (· + ·) 0

/-- U64 upper bound (`2^64 - 1`). -/
def U64Max : Nat := 2 ^ 64 - 1

/-!
## Target Theorems to Prove Against Aeneas-Generated Code

1. **Alignment (`align_up_spec`):**
   If `align_up value align = .ok res` then:
   - `align > 0` and `(align &&& (align - 1)) = 0`
   - `res.val % align.val = 0`
   - `value.val ≤ res.val`
   - `res.val - value.val < align.val`
   - `res.val ≤ U64Max` (no overflow)

2. **Checked Endpoint (`region_end_no_overflow`):**
   If `region_end r = .ok endOff` then:
   - `r.size.val > 0`
   - `r.offset.val + r.size.val = endOff.val`
   - `r.offset.val + r.size.val ≤ U64Max` (no overflow)

3. **Pairwise Disjointness (`regions_disjoint_spec`):**
   If `regions_disjoint a b = .ok true` then:
   - `NonOverlapping a.offset.val a.size.val b.offset.val b.size.val`
   - `a.offset.val + a.size.val ≤ U64Max ∧ b.offset.val + b.size.val ≤ U64Max`

4. **All-Pairs Disjointness (`check_all_disjoint_spec`):**
   If `check_all_disjoint regions = .ok ()` then:
   - `∀ i < regions.len, regions[i].size.val > 0 ∧
       regions[i].offset.val + regions[i].size.val ≤ U64Max`
     (enforced including 1-element slices via `region_end(a)?` in `check_disjoint_after`)
   - `∀ i j, i < j → j < regions.len →
       NonOverlapping regions[i].offset.val regions[i].size.val
                      regions[j].offset.val regions[j].size.val`

5. **Sequential Bump Allocation (`next_aligned_region_spec`):**
   If `next_aligned_region cursor size align sram_limit = .ok (r, next_cursor)` then:
   - `r.offset.val % align.val = 0`
   - `cursor.val ≤ r.offset.val`
   - `r.size.val = size.val ∧ size.val > 0`
   - `r.offset.val + r.size.val = next_cursor.val`
   - `next_cursor.val ≤ sram_limit.val ∧ next_cursor.val ≤ U64Max`

6. **Full Partition Soundness (`validate_partition_spec`):**
   If `validate_partition regions align sram_limit = .ok total` then:
   - (Alignment)   `∀ i < regions.len, regions[i].offset.val % align.val = 0`
   - (No overflow) `∀ i < regions.len, regions[i].offset.val + regions[i].size.val ≤ U64Max`
   - (In-bounds)   `∀ i < regions.len, regions[i].offset.val + regions[i].size.val ≤ sram_limit.val`
   - (Disjoint)    `∀ i j, i < j → j < regions.len →
                      NonOverlapping regions[i].offset.val regions[i].size.val
                                     regions[j].offset.val regions[j].size.val`
   - (Capacity)    `total.val = sumSizes (regions.map (·.size.val)) ∧ total.val ≤ sram_limit.val`
-/

end Xdna2SramKernel.Spec
