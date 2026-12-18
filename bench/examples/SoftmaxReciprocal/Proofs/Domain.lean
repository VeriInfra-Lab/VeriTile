import VeriTile.Triton.Math.RealDomain

/-! The domain of the softmax formula `exp (xs i) / ∑ j, exp (xs j)`. The
public statements take a nonempty row (`0 < B`), and a sum of exponentials
over a nonempty row is positive, so the quotient has a positive denominator.
No further input condition is needed. -/

namespace VeriTile.Bench.Examples.SoftmaxReciprocalCorrect

theorem softmax_domain {B : Nat} (hB : 0 < B) (xs : Fin B → ℝ) :
    0 < ∑ j, Real.exp (xs j) :=
  VeriTile.Triton.RealDomain.sum_exp_pos hB xs

end VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
