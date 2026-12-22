/-
VeriTile.Triton.Math.RealDomain

Domains of the partial real operations in the mathematical specifications.

Mathlib's real division, square root and logarithm are total: `x / 0 = 0`,
`Real.sqrt x = 0` for `x < 0` and `Real.log 0 = 0`. A specification formula
has its usual meaning only where each such operation is applied inside its
domain, and the kernel semantics gives an infinity or NaN outside it, so a
correctness proof needs the domain. These lemmas state those domains for
the formulas the examples use: the denominator of a mean or variance is a positive sample count, a sum of
exponentials over a nonempty index set is positive, and the LayerNorm
denominator `sqrt (variance + ε)` is positive for `ε > 0`.
-/

import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset

namespace VeriTile.Triton.RealDomain

/-- A sum of exponentials over a nonempty index set is positive, so its
reciprocal, quotient and logarithm have their usual meaning. -/
theorem sum_exp_pos {n : Nat} (hn : 0 < n) (f : Fin n → ℝ) :
    0 < ∑ j, Real.exp (f j) :=
  Finset.sum_pos (fun j _ => Real.exp_pos (f j)) ⟨⟨0, hn⟩, Finset.mem_univ _⟩

/-- A sample count of a nonempty sample is a nonzero real. -/
theorem count_ne_zero {N : Nat} (hN : 0 < N) : (N : ℝ) ≠ 0 :=
  Nat.cast_ne_zero.mpr hN.ne'

/-- An index of a sample shows that the sample is nonempty. -/
theorem count_pos_of_index {N : Nat} (i : Fin N) : 0 < N :=
  Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt

/-- The population mean of a nonempty sample is the value whose `N` copies
sum to the sample's total. For `N = 0` the quotient is Mathlib's `0 / 0 = 0`
and has no such meaning. -/
theorem count_mul_mean {N : Nat} (hN : 0 < N) (xs : Fin N → ℝ) :
    (N : ℝ) * ((∑ j, xs j) / N) = ∑ j, xs j :=
  mul_div_cancel₀ _ (count_ne_zero hN)

/-- The population variance is nonnegative. -/
theorem variance_nonneg {N : Nat} (xs : Fin N → ℝ) (μ : ℝ) :
    0 ≤ (∑ j, (xs j - μ) ^ 2) / N :=
  div_nonneg (Finset.sum_nonneg fun j _ => sq_nonneg (xs j - μ)) (Nat.cast_nonneg N)

/-- The population variance of a nonempty sample times its count is the sum
of squared deviations. -/
theorem count_mul_variance {N : Nat} (hN : 0 < N) (xs : Fin N → ℝ) (μ : ℝ) :
    (N : ℝ) * ((∑ j, (xs j - μ) ^ 2) / N) = ∑ j, (xs j - μ) ^ 2 :=
  mul_div_cancel₀ _ (count_ne_zero hN)

/-- With `ε > 0`, the LayerNorm denominator is positive: the variance is
nonnegative, so `variance + ε > 0` and its square root is positive. -/
theorem sqrt_variance_add_pos {N : Nat} (xs : Fin N → ℝ) (μ : ℝ) {ε : ℝ} (hε : 0 < ε) :
    0 < (∑ j, (xs j - μ) ^ 2) / N + ε ∧ 0 < Real.sqrt ((∑ j, (xs j - μ) ^ 2) / N + ε) := by
  have h : 0 < (∑ j, (xs j - μ) ^ 2) / N + ε :=
    add_pos_of_nonneg_of_pos (variance_nonneg xs μ) hε
  exact ⟨h, Real.sqrt_pos.mpr h⟩

end VeriTile.Triton.RealDomain
