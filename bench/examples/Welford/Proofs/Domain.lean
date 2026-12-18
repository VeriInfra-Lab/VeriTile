import bench.examples.Welford.IO
import bench.examples.Welford.Proofs.Real
import VeriTile.Triton.Math.RealDomain

/-! The execution results behind the public Welford statements, and the domain
of their statistics.

The kernels write `(∑ xs) / N` and `(∑ (xs - mean)²) / N` for every `N`,
including `N = 0`, where Mathlib's `0 / 0 = 0` gives `(0, 0)`. Those values are
the population mean and variance only for a nonempty sample; `RealCorrect.lean`
states them under `0 < N` and keeps the empty row as a separate program fact. -/

namespace VeriTile.Bench.Examples.WelfordCorrect
open VeriTile.Bench.Examples.Welford.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt onlineWelfordLoopBody)
open scoped VeriTile.Triton.KernelIO₁ₓ₂

/-- The two-pass kernel writes the quotients for every row length. -/
theorem twopass_welford_total (N stride : Nat) (hBlock : N.isPowerOfTwo) (hBlock' : N ≤ 1048576)
    (hWord : N < 2^64) :
    twopassIO N stride ⊨ fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) := by
  have halg : (twopassIO N stride).kernel.toAlgKernel =
      (twopassMathKernel "x" "mean" "var" N stride).toAlgKernel := rfl
  refine KernelIO₁ₓ₂.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact twopass_flattenOk "x" "mean" "var" N stride
  · intro bounds s hx hm hv _
    rw [halg]; exact twopass_traceSafe "x" "mean" "var" N stride s bounds hx hm hv
  · intro s xs hx
    rw [halg]
    obtain ⟨t, he, hm, hv, hf⟩ := twopass_region_run N stride hBlock hBlock' hWord s xs hx
    refine ⟨t, he, ?_, ?_, ?_⟩
    · intro i
      have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simpa [hi, twoPassMean] using hm
    · intro i
      have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simpa [hi, twoPassS, twoPassMean] using hv
    · intro r o hm hv _
      apply hf r o
      · rcases hm with h | h
        · exact Or.inl h
        · exact Or.inr (h ⟨0, Nat.zero_lt_one⟩)
      · rcases hv with h | h
        · exact Or.inl h
        · exact Or.inr (h ⟨0, Nat.zero_lt_one⟩)

/-- The online kernel writes the same quotients for every row length. -/
theorem online_welford_total (N stride : Nat) (hWord : N < 2^64) :
    onlineIO N stride ⊨ fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) := by
  have halg : (onlineIO N stride).kernel.toAlgKernel =
      (onlineMathKernel "x" "mean" "var" N stride).toAlgKernel := rfl
  refine KernelIO₁ₓ₂.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact online_flattenOk "x" "mean" "var" N stride
  · intro bounds s hx hm hv _
    rw [halg]; exact online_traceSafe "x" "mean" "var" N stride s bounds hx hm hv
  · intro s xs hx
    rw [halg]
    obtain ⟨t, he, hm, hv, hf⟩ := online_region_run N stride hWord s xs hx
    refine ⟨t, he, ?_, ?_, ?_⟩
    · intro i
      have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simpa [hi, twoPassMean] using hm
    · intro i
      have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simpa [hi, twoPassS, twoPassMean] using hv
    · intro r o hm hv _
      apply hf r o
      · rcases hm with h | h
        · exact Or.inl h
        · exact Or.inr (h ⟨0, Nat.zero_lt_one⟩)
      · rcases hv with h | h
        · exact Or.inl h
        · exact Or.inr (h ⟨0, Nat.zero_lt_one⟩)

/-- On a nonempty row the two quotients are the population statistics: the
count is a nonzero divisor, `N` copies of the mean sum to the total, and `N`
times the variance is the sum of squared deviations. -/
theorem welford_domain {N : Nat} (hN : 0 < N) (xs : Fin N → ℝ) :
    (N : ℝ) ≠ 0 ∧
    (N : ℝ) * ((∑ i, xs i) / N) = ∑ i, xs i ∧
    (N : ℝ) * ((∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N) = ∑ i, (xs i - (∑ j, xs j) / N) ^ 2 :=
  ⟨RealDomain.count_ne_zero hN, RealDomain.count_mul_mean hN xs,
    RealDomain.count_mul_variance hN xs _⟩

end VeriTile.Bench.Examples.WelfordCorrect
