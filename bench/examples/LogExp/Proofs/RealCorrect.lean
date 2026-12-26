import bench.examples.LogExp.IO
import bench.examples.LogExp.Kernels
import bench.examples.LogExp.Proofs.Real
import VeriTile.Triton.Memory.KernelSpec.Basic
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.TritonSpec

/-! Lemmas over the reals about the sources in Kernels.lean, with mathematical
integers. They are steps towards the correctness theorems in
../TritonCorrect.lean, which use Triton's integers and include memory safety.
Execution and memory lemmas are in Real.lean. Numerical casts are interpreted
over the reals. -/

noncomputable section

namespace VeriTile.Bench.Examples.LogExp.Correct
open Triton
open scoped VeriTile.Triton.KernelIO₁

set_option maxHeartbeats 1600000

open VeriTile.Triton (BlockSize)

/-- The original log-exp source implements the identity function over ℝ. -/
theorem original_correct (xReg yReg : RegionName) (B : Nat) (hBlock : BlockSize B) :
    Spec.Real (originalIO xReg yReg B ⊨ fun xs i => xs i) := by
  refine KernelIO₁.Implements.intro _ (original_flattenOk xReg yReg B) ?_ ?_
  · intro bounds s hx hy _
    exact original_traceSafe xReg yReg B bounds s hx hy
  · intro s xs hx
    obtain ⟨t, ht, hv, hf⟩ := original_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) xReg yReg B s xs hx
    exact ⟨t, ht, hv, fun r o ho _ => hf r o ho⟩

/-- The piecewise candidate implements the same identity function over ℝ. -/
theorem optimized_correct (xReg yReg : RegionName) (B : Nat) (hBlock : BlockSize B) :
    Spec.Real (optimizedIO xReg yReg B ⊨ fun xs i => xs i) := by
  refine KernelIO₁.Implements.intro _ (optimized_flattenOk xReg yReg B) ?_ ?_
  · intro bounds s hx hy _
    exact optimized_traceSafe xReg yReg B bounds s hx hy
  · intro s xs hx
    obtain ⟨t, ht, hv, hf⟩ := optimized_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) xReg yReg B s xs hx
    exact ⟨t, ht, hv, fun r o ho _ => hf r o ho⟩

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.LogExp.Correct
