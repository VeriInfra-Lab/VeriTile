import bench.examples.OnlineSoftmax.Proofs.Real
import VeriTile.Triton.Math.RealDomain

/-! Domains of the online softmax formulas. Every public statement takes a
nonempty row (`0 < N` or `0 < B`). The batch statement divides by
`(onlineSoftmaxL xs B).unbotD 0`; by the recurrence identity this is the real
sum of `exp (xs i - max)`, not the `⊥`-default of `unbotD`, and it is
positive. The pointer statements divide by a sum of exponentials over the
nonempty row, which is positive. No further input condition is needed. -/

namespace VeriTile.Bench.Examples.OnlineSoftmax
open VeriTile.Triton VeriTile.Triton.TiledSoftmax

theorem batch_denominator_domain {B : Nat} (hB : 0 < B) (xs : Fin B → ℝ) :
    onlineSoftmaxL xs B = (((onlineSoftmaxL xs B).unbotD 0 : ℝ) : WithBot ℝ) ∧
    0 < (onlineSoftmaxL xs B).unbotD 0 := by
  rw [(online_softmax_recurrence_eq_batch hB xs).2]
  exact ⟨rfl, RealDomain.sum_exp_pos hB _⟩

theorem output_denominator_domain {N : Nat} (hN : 0 < N) (xs : Fin N → ℝ) :
    0 < ∑ j, Real.exp (xs j - tileMax hN xs) :=
  RealDomain.sum_exp_pos hN _

end VeriTile.Bench.Examples.OnlineSoftmax
