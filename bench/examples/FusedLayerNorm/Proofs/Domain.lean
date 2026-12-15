import VeriTile.Triton.Math.RealDomain

/-! The domain of the LayerNorm formula. An output index `i : Fin N` makes
the row nonempty, so the mean and the variance divide by a nonzero count.
The variance is nonnegative, so for `ε > 0` the square root takes a positive
argument and the normalizing quotient has a positive denominator. -/

namespace VeriTile.Bench.Examples.FusedLayerNormCorrect
open VeriTile.Triton

theorem layernorm_domain {N : Nat} (xs : Fin N → ℝ) {ε : ℝ} (hε : 0 < ε) (i : Fin N) :
    let μ := (∑ j, xs j) / N
    let variance := (∑ j, (xs j - μ) ^ 2) / N
    (N : ℝ) ≠ 0 ∧ 0 < variance + ε ∧ 0 < Real.sqrt (variance + ε) :=
  ⟨RealDomain.count_ne_zero (RealDomain.count_pos_of_index i),
    RealDomain.sqrt_variance_add_pos xs _ hε⟩

end VeriTile.Bench.Examples.FusedLayerNormCorrect
