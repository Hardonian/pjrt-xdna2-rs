-- SPDX-License-Identifier: Apache-2.0
-- Lean 4 proof sketches for the Aeneas-extracted `xdna2_sram_kernel`.
-- Status: align_up_spec and next_aligned_region_spec proved.
import Xdna2SramKernel

open Aeneas Aeneas.Std Result ControlFlow Error
open xdna2_sram_kernel

namespace Xdna2SramProofs

lemma U64.val_le_max (x : U64) : x.val ≤ U64.max := by
  have h := UScalar.hSize x
  simp [U64.size, U64.numBits, UScalarTy.numBits, U64.max] at h ⊢
  omega

lemma nat_mod_align_up_mod_zero (v a : Nat) (ha : 0 < a) :
    (v + (a - v % a)) % a = 0 := by
  have hlt : v % a < a := Nat.mod_lt v ha
  have hv : a * (v / a) + v % a = v := Nat.div_add_mod v a
  have hsum : v % a + (a - v % a) = a := Nat.add_sub_of_le (Nat.le_of_lt hlt)
  have hrewrite : v + (a - v % a) = a * ((v / a) + 1) := by
    calc
      v + (a - v % a) = (a * (v / a) + v % a) + (a - v % a) := by rw [hv]
      _ = a * (v / a) + (v % a + (a - v % a)) := by rw [Nat.add_assoc]
      _ = a * (v / a) + a := by rw [hsum]
      _ = a * ((v / a) + 1) := by rw [Nat.mul_add, Nat.mul_one]
  rw [hrewrite]
  exact Nat.mul_mod_right a ((v / a) + 1)

@[step]
theorem is_valid_alignment_spec (align : U64) :
    is_valid_alignment align ⦃ b =>
      b = true ↔ align.val > 0 ∧ Nat.land align.val (align.val - 1) = 0 ⦄ := by
  unfold is_valid_alignment
  step*
  rw [decide_eq_true_eq, UScalar.eq_equiv]
  simp_all

@[step]
theorem align_up_spec_triple (value align : U64) :
    align_up value align ⦃ r =>
      match r with
      | core.result.Result.Ok res =>
          align.val > 0 ∧ Nat.land align.val (align.val - 1) = 0 ∧
          res.val % align.val = 0 ∧ value.val ≤ res.val ∧
          res.val - value.val < align.val ∧ res.val ≤ U64.max
      | core.result.Result.Err _ => True
    ⦄ := by
  unfold align_up
  step*
  · simp_all [UScalar.eq_equiv]
    exact U64.val_le_max value
  · simp_all [UScalar.eq_equiv]
    constructor
    · apply nat_mod_align_up_mod_zero
      omega
    · omega

theorem align_up_spec (value align res : U64)
    (h : align_up value align = Result.ok (core.result.Result.Ok res)) :
    align.val > 0 ∧ Nat.land align.val (align.val - 1) = 0 ∧
    res.val % align.val = 0 ∧ value.val ≤ res.val ∧
    res.val - value.val < align.val ∧ res.val ≤ U64.max := by
  have ht := align_up_spec_triple value align
  rw [h] at ht
  simpa using ht


@[step]
theorem next_aligned_region_spec_triple (cursor size align sram_limit : U64) :
    next_aligned_region cursor size align sram_limit ⦃ out =>
      match out with
      | core.result.Result.Ok p =>
          align.val > 0 ∧ p.1.offset.val % align.val = 0 ∧
          cursor.val ≤ p.1.offset.val ∧
          p.1.size.val = size.val ∧ size.val > 0 ∧
          p.1.offset.val + p.1.size.val = p.2.val ∧
          p.2.val ≤ sram_limit.val ∧ p.2.val ≤ U64.max
      | core.result.Result.Err _ => True
    ⦄ := by
  unfold next_aligned_region
  step*
  cases r with
  | Ok res =>
      simp_all [UScalar.eq_equiv]
      omega
  | Err e =>
      simp_all

theorem next_aligned_region_spec (cursor size align sram_limit : U64)
    (r : SramRegion) (next_cursor : U64)
    (h : next_aligned_region cursor size align sram_limit =
      Result.ok (core.result.Result.Ok (r, next_cursor))) :
    align.val > 0 ∧ r.offset.val % align.val = 0 ∧
    cursor.val ≤ r.offset.val ∧
    r.size.val = size.val ∧ size.val > 0 ∧
    r.offset.val + r.size.val = next_cursor.val ∧
    next_cursor.val ≤ sram_limit.val ∧ next_cursor.val ≤ U64.max := by
  have ht := next_aligned_region_spec_triple cursor size align sram_limit
  rw [h] at ht
  simpa using ht

end Xdna2SramProofs
