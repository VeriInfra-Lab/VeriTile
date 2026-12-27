import bench.examples.SoftmaxReciprocal.IO
import bench.examples.SoftmaxReciprocal.Kernels
import bench.examples.SoftmaxReciprocal.Proofs.Real
import bench.examples.SoftmaxReciprocal.Proofs.Domain
import VeriTile.Triton
import VeriTile.Examples.Common
import VeriTile.Triton.Math.Softmax
import VeriTile.Meta.StatementAudit

/-! Lemmas over the reals about the sources in Kernels.lean, with mathematical
integers. They are steps towards the correctness theorems in
../TritonCorrect.lean, which use Triton's integers and include memory safety.
Execution and memory lemmas are in Real.lean. Numerical casts are interpreted
over the reals. The row is nonempty (`0 < B`), so the exponential sum dividing
each output is positive (`softmax_domain` in Domain.lean). -/

namespace VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
open VeriTile.Bench.Examples.SoftmaxReciprocal.Kernels
open VeriTile Triton Triton.TiledSoftmax
open scoped VeriTile.Triton.KernelIO₁

open VeriTile.Triton (BlockSize)

theorem softmax_div_correct (B : Nat) (hBlock : BlockSize B) :
    Spec.Real (divIO B ⊨ fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  have halg : (divIO B).kernel.toAlgKernel = (divMathKernel "x" "y" B).toAlgKernel := by
    simp [divIO, ComputeKernel.toAlgKernel, div_projection]
  refine KernelIO₁.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact div_flattenOk "x" "y" B
  · intro bounds s hx hy _
    rw [halg]; exact div_traceSafe "x" "y" B hBlock.pos bounds s hx hy
  · intro s xs hx
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := div_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) B hBlock.pos s xs hx
    exact ⟨s1, he, hv, fun r o hmiss _ => hf r o hmiss⟩

theorem softmax_reciprocal_correct (B : Nat) (hBlock : BlockSize B) :
    Spec.Real (recipIO B ⊨ fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  have halg : (recipIO B).kernel.toAlgKernel = (recipMathKernel "x" "y" B).toAlgKernel := by
    simp [recipIO, ComputeKernel.toAlgKernel, recip_projection]
  refine KernelIO₁.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact recip_flattenOk "x" "y" B
  · intro bounds s hx hy _
    rw [halg]; exact recip_traceSafe "x" "y" B hBlock.pos bounds s hx hy
  · intro s xs hx
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := recip_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) B hBlock.pos s xs hx
    exact ⟨s1, he, hv, fun r o hmiss _ => hf r o hmiss⟩

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
