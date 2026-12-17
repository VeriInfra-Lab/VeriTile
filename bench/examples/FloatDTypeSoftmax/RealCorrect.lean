import bench.examples.FloatDTypeSoftmax.IO
import bench.examples.FloatDTypeSoftmax.Kernels
import bench.examples.FloatDTypeSoftmax.Proofs.Real
import bench.examples.FloatDTypeSoftmax.Proofs.Domain
import VeriTile.Triton
import VeriTile.Examples.Common
import VeriTile.Triton.Math.Softmax
import VeriTile.Meta.StatementAudit

/-! Real correctness of the sources in Kernels.lean.
IO contracts and mathematical formulas are stated below; execution and memory
lemmas are in Proofs/Real.lean. Numerical casts are interpreted over the reals.
The row is nonempty (`0 < B`), so the exponential sum dividing each output is
positive (`softmax_domain` in Proofs/Domain.lean). -/

namespace VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect
open VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels
open VeriTile Triton Triton.TiledSoftmax
open scoped VeriTile.Triton.KernelIO₁

specification float_softmax_div_correct (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B) :
    Spec.Real (divIO B ⊨ fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  refine KernelIO₁.Implements.intro _ ?_ ?_ ?_
  · exact div_flattenOk "x" "y" B
  · intro bounds s hx hy _
    exact div_traceSafe "x" "y" B hB bounds s hx hy
  · intro s xs hx
    obtain ⟨s1, he, hv, hf⟩ := div_region_run (hBlock := hBlock) (hBlock' := hBlock') B hB s xs hx
    exact ⟨s1, he, hv, fun r o hmiss _ => hf r o hmiss⟩

specification float_softmax_recip_correct (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B) :
    Spec.Real (recipIO B ⊨ fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  refine KernelIO₁.Implements.intro _ ?_ ?_ ?_
  · exact recip_flattenOk "x" "y" B
  · intro bounds s hx hy _
    exact recip_traceSafe "x" "y" B hB bounds s hx hy
  · intro s xs hx
    obtain ⟨s1, he, hv, hf⟩ := recip_region_run (hBlock := hBlock) (hBlock' := hBlock') B hB s xs hx
    exact ⟨s1, he, hv, fun r o hmiss _ => hf r o hmiss⟩

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect
