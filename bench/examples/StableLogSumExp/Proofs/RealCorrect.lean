import bench.examples.StableLogSumExp.IO
import bench.examples.StableLogSumExp.Kernels
import bench.examples.StableLogSumExp.Proofs.Real
import bench.examples.StableLogSumExp.Proofs.Domain
import VeriTile.Meta.StatementAudit

/-! Lemmas over the reals about the direct reference and the conditional
optimization, with mathematical integers. They are steps towards the
correctness theorems in ../TritonCorrect.lean, which use Triton's integers and
include memory safety. Both sources are in Kernels.lean and retain their bf16
store; their mathematical interpretation erases dtype. Auxiliary lemmas are in
Real.lean. The row is nonempty (`0 < B`), so the logarithm takes a positive
exponential sum (`logsumexp_domain` in Domain.lean). -/

namespace VeriTile.Bench.Examples.StableLogSumExpCorrect
open VeriTile.Bench.Examples.StableLogSumExp.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

open VeriTile.Triton (BlockSize)

theorem direct_logsumexp_correct (B : Nat) (hBlock : BlockSize B) :
    Spec.Real (directIO B ⊨ fun xs _ => Real.log (∑ i, Real.exp (xs i))) := by
  have halg : (directIO B).kernel.toAlgKernel = (directMathKernel "x" "y" B).toAlgKernel := by
    simp [directIO, ComputeKernel.toAlgKernel, direct_projection]
  refine KernelIO₁.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact direct_flattenOk "x" "y" B
  · intro bounds s hx hy _
    rw [halg]; exact direct_traceSafe "x" "y" B hBlock.pos bounds s hx hy
  · intro s xs hx
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := direct_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) B hBlock.pos s xs hx
    exact ⟨s1, he, hv, fun r o hmiss _ => hf r o hmiss⟩

/-- Both conditional rewrites preserve log-sum-exp over the reals. -/
theorem optimized_logsumexp_correct (B : Nat) (hBlock : BlockSize B) :
    Spec.Real (optimizedIO B ⊨ fun xs _ => Real.log (∑ i, Real.exp (xs i))) := by
  refine KernelIO₁.Implements.intro _ (candidate_flattenOk "x" "y" B) ?_ ?_
  · intro bounds s hx hy _
    exact candidate_traceSafe "x" "y" B hBlock.pos bounds s hx hy
  · intro s xs hx
    obtain ⟨t, ht, hv, hf⟩ := candidate_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) B hBlock.pos s xs hx
    exact ⟨t, ht, hv, fun r o ho _ => hf r o ho⟩

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.StableLogSumExpCorrect
