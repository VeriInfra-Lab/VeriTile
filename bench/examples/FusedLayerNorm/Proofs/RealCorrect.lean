import bench.examples.FusedLayerNorm.IO
import bench.examples.FusedLayerNorm.Kernels
import bench.examples.FusedLayerNorm.Proofs.Real
import bench.examples.FusedLayerNorm.Proofs.Domain
import bench.examples.Welford.Proofs.Real
import VeriTile.Meta.StatementAudit

/-! Lemmas over the reals about the sources in Kernels.lean, with mathematical
integers. They are steps towards the correctness theorems in
../TritonCorrect.lean, which use Triton's integers and include memory safety.
Execution and memory lemmas are in Real.lean. Numerical casts are interpreted
over the reals. -/

namespace VeriTile.Bench.Examples.FusedLayerNormCorrect
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt onlineWelfordLoopBody)
open WelfordCorrect (stepStmt_assign_inv welfordLoop_traceSafe welfordBody_pid_preserved)
open scoped VeriTile.Triton.KernelIO₃

/-- LayerNorm of each row. An output index makes the row nonempty, so the
mean and variance divide by `N ≠ 0`; `0 < ε` makes `variance + ε` positive,
so the square root and the quotient are inside their domains
(`layernorm_domain`). -/
theorem two_pass_layernorm_correct (N stride : Nat) (hBlock : BlockSize N) (ε : ℝ)
    (hε : 0 < ε) :
    Spec.Real (twoPassIO N stride ε ⊨ fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i) := by
  have _domain := fun (xs : Fin N → ℝ) i => layernorm_domain xs hε i
  have halg : (twoPassIO N stride ε).kernel.toAlgKernel =
      (twoPassMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel := by
    rfl
  refine KernelIO₃.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact twoPass_flattenOk "x" "gamma" "beta" "y" N stride ε
  · intro bounds s hx hg hb hy _
    rw [halg]
    simp only [twoPassIO, Nat.zero_add] at hg hb
    exact twoPass_traceSafe "x" "gamma" "beta" "y" N stride ε s bounds hx hg hb hy
  · intro s xs gs bs hx hg hb
    rw [halg]
    simp only [twoPassIO, Nat.zero_add] at hg hb
    obtain ⟨t, he, hv, hf⟩ := twoPass_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) (hε := hε) N stride hBlock.lt_word ε s xs gs bs hx hg hb
    refine ⟨t, he, ?_, ?_⟩
    · simpa [twoPassMean, twoPassS] using! hv
    · intro r o hmiss _; exact hf r o hmiss

/-- LayerNorm of each row. An output index makes the row nonempty, so the
mean and variance divide by `N ≠ 0`; `0 < ε` makes `variance + ε` positive,
so the square root and the quotient are inside their domains
(`layernorm_domain`). Without the sign condition the output cells hold the
kernel's own expression, an infinity or NaN included
(`fused_region_cells`, `fused_region_negative`). -/
theorem fused_layernorm_correct (N stride : Nat) (hBlock : BlockSize N) (ε : ℝ)
    (hε : 0 < ε) :
    Spec.Real (fusedIO N stride ε ⊨ fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i) := by
  have _domain := fun (xs : Fin N → ℝ) i => layernorm_domain xs hε i
  have halg : (fusedIO N stride ε).kernel.toAlgKernel =
      (fusedMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel := by
    rfl
  refine KernelIO₃.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact fused_flattenOk "x" "gamma" "beta" "y" N stride ε
  · intro bounds s hx hg hb hy _
    rw [halg]
    simp only [fusedIO, Nat.zero_add] at hg hb
    exact fused_traceSafe "x" "gamma" "beta" "y" N stride ε s bounds hx hg hb hy
  · intro s xs gs bs hx hg hb
    rw [halg]
    simp only [fusedIO, Nat.zero_add] at hg hb
    obtain ⟨t, he, hv, hf⟩ := fused_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) (hε := hε) N stride hBlock.lt_word ε s xs gs bs hx hg hb
    refine ⟨t, he, ?_, ?_⟩
    · simpa [twoPassMean, twoPassS] using! hv
    · intro r o hmiss _; exact hf r o hmiss

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedLayerNormCorrect
