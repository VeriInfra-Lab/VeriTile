import bench.examples.RowWiseMax.IO
import bench.examples.RowWiseMax.Kernels
import bench.examples.RowWiseMax.Proofs.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import VeriTile.Triton.Core
import VeriTile.Triton.Semantics
import VeriTile.Triton.Float
import VeriTile.Triton.DSL
import VeriTile.Triton.Math.Reduction
import VeriTile.Triton.Memory.KernelSpec
import VeriTile.Examples.Common
import VeriTile.Meta.Specification
import VeriTile.Meta.StatementAudit

/-! Lemmas over the reals about the sources in Kernels.lean, with mathematical
integers. They are steps towards the correctness theorems in
../TritonCorrect.lean, which use Triton's integers and include memory safety.
Execution and memory lemmas are in Real.lean. Numerical casts are interpreted
over the reals. -/

namespace VeriTile.Bench.Examples.RowWiseMax
open VeriTile.Bench.Examples.RowWiseMax.Kernels
open VeriTile.Triton
open VeriTile.Triton.KernelIO₁ (Implements)
open scoped VeriTile.Triton.KernelIO₁

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType
open VeriTile.Examples

/-- The original kernel computes the maximum of a nonempty input row. -/
theorem rowWiseMax_correctness (nCol B : Nat) (hBlock : BlockSize B) :
    Spec.Real (rowWiseMaxIO nCol B ⊨ fun xs _ => Triton.TiledReduction.tileMax hBlock.pos xs) := by
  refine KernelIO₁.Implements.intro _ ?_ ?_ ?_
  · exact rowWiseMax_flattenOk ⟨"x"⟩ ⟨"y"⟩ nCol B
  · intro bounds s h1 h2 _
    exact rowWiseMax_traceSafe ⟨"x"⟩ ⟨"y"⟩ nCol B bounds s h1 h2
  · intro s₀ xs hx
    obtain ⟨s1, hexec, hval, hframe⟩ := rowWiseMax_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) nCol B hBlock.pos s₀ xs hx
    -- scratch is empty, so its frame side condition is vacuous
    exact ⟨s1, hexec, hval, fun r o hout _ => hframe r o hout⟩

section Optimized

set_option maxHeartbeats 1600000

/-- The optimized source computes the same mathematical row reduction. -/
theorem rowWiseMax_inlined_correctness (nCol B : Nat) (hBlock : BlockSize B) :
    Spec.Real (inlinedIO nCol B ⊨ fun xs _ => Triton.TiledReduction.tileMax hBlock.pos xs) := by
  refine KernelIO₁.Implements.intro _ ?_ ?_ ?_
  · exact inlined_flattenOk nCol B
  · intro bounds s hx hy _
    exact inlined_traceSafe nCol B hBlock bounds s hx hy
  · intro s xs hx
    obtain ⟨t, he, hv, hf⟩ := inlined_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) nCol B hBlock.pos s xs hx
    exact ⟨t, he, hv, fun r o hmiss _ => hf r o hmiss⟩

#axiomsClean rowWiseMax_inlined_correctness

end Optimized

#axiomsClean rowWiseMax_correctness
#axiomsClean rowWiseMax_correct

end VeriTile.Bench.Examples.RowWiseMax
