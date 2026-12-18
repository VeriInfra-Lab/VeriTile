import VeriTile.Triton.Math.RealDomain

/-! The domain of `log (∑ i, exp (xs i))`. The public statements take a
nonempty row (`0 < B`), and a sum of exponentials over a nonempty row is
positive, so the logarithm takes a positive argument for every real input. -/

namespace VeriTile.Bench.Examples.StableLogSumExpCorrect

theorem logsumexp_domain {B : Nat} (hB : 0 < B) (xs : Fin B → ℝ) :
    0 < ∑ i, Real.exp (xs i) :=
  VeriTile.Triton.RealDomain.sum_exp_pos hB xs

end VeriTile.Bench.Examples.StableLogSumExpCorrect
