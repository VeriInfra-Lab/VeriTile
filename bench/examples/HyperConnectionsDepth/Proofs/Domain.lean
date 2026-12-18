import VeriTile.Triton.Math.Sinkhorn

/-! Domains of the HyperConnectionsDepth formulas. Both divide logits by the
temperature, so `tau ≠ 0`; no sign of `tau` is required. The matrix formulas
run log-domain Sinkhorn iterations, whose row and column updates take
logarithms of sums over the stream dimensions. Triton's `tl.arange(0, S)` and
`tl.arange(0, T)` in the source require both dimensions to be positive, and
then every such sum is positive. -/

namespace VeriTile.Bench.Examples.HyperConnectionsDepth

/-- With `tau ≠ 0` the scalar formula's quotient is a genuine division. -/
theorem scalar_domain {tau : ℝ} (hτ : tau ≠ 0) (h : ℝ) : h / tau * tau = h :=
  div_mul_cancel₀ h hτ

end VeriTile.Bench.Examples.HyperConnectionsDepth

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
open VeriTile Triton LogSinkhorn

/-- The domain of the matrix formula: `h_post` logits form a `T × S` matrix. -/
theorem matrix_domain {S T : Nat} (hS : 0 < S) (hT : 0 < T) {tau : ℝ} (hτ : tau ≠ 0)
    (iters : Nat) (logits : Fin T → Fin S → ℝ) :
    let zτ := fun i j => logits i j / tau
    (∀ i j, zτ i j * tau = logits i j) ∧
    (∀ k < iters,
      (∀ i, 0 < ∑ j, Real.exp (zτ i j + (realIterates zτ k).2 j)) ∧
      (∀ j, 0 < ∑ i, Real.exp (zτ i j + (realRow zτ (realIterates zτ k).2) i))) ∧
    iterates (scale (ofReal logits) tau) iters =
      (vecOfReal (realIterates zτ iters).1, vecOfReal (realIterates zτ iters).2) :=
  scaled_domain logits hτ hT hS iters

end VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
