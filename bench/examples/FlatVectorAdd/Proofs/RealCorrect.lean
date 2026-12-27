import bench.examples.FlatVectorAdd.IO
import bench.examples.FlatVectorAdd.Kernels
import bench.examples.FlatVectorAdd.Proofs.Real
import VeriTile.Triton
import VeriTile.Triton.Memory.Flatten
import VeriTile.Examples.Common
import VeriTile.Meta.StatementAudit

/-! Lemmas over the reals about the sources in Kernels.lean, with mathematical
integers. They are steps towards the correctness theorems in
../TritonCorrect.lean, which use Triton's integers and include memory safety.
Execution and memory lemmas are in Real.lean. Numerical casts are interpreted
over the reals. -/

namespace VeriTile.Bench.Examples.FlatVectorAdd
open VeriTile.Bench.Examples.FlatVectorAdd.Kernels

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

open VeriTile.Triton
open VeriTile.Triton.MaskedKernelIO₂ (Implements)
open scoped VeriTile.Triton.MaskedKernelIO₂
open VeriTile.Examples (observeAt)

/-- Pointwise addition on active lanes, with successful execution and memory framing. -/
theorem add_kernel_masked_correctness (B n : Nat) (hBlock : BlockSize B) :
    Spec.Real (addMaskedIO B n ⊨ fun xs ys i => xs i + ys i) := by
  refine MaskedKernelIO₂.Implements.intro _ ?_ ?_ ?_
  · exact addKernelMasked_flattenOk ⟨"x"⟩ ⟨"y"⟩ ⟨"out"⟩ B n
  · intro bounds s h1 h2 h3 _
    exact addKernelMasked_traceSafe ⟨"x"⟩ ⟨"y"⟩ ⟨"out"⟩ B n bounds s h1 h2 h3
  · intro s₀ xs ys hx hy
    obtain ⟨s1, hexec, hval, hframe⟩ :=
      addKernelMasked_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) B n hBlock.pos s₀ xs ys hx hy
    -- scratch is empty, so its frame side condition is vacuous
    exact ⟨s1, hexec, hval, fun r o hout _ => hframe r o hout⟩

section Optimized

set_option maxHeartbeats 5000000

attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

/-- The optimized implementation computes the same independent real formula. -/
theorem add_kernel_masked_optimized_correctness (B n : Nat) (hBlock : BlockSize B) :
    Spec.Real (optimizedIO B n ⊨ fun xs ys i => xs i + ys i) := by
  refine MaskedKernelIO₂.Implements.intro _
    ?_ ?_ ?_
  · exact optimized_flattenOk B n
  · intro bounds s h1 h2 h3 _
    exact optimized_traceSafe B n bounds s h1 h2 h3
  · intro s xs ys hx hy
    change ∃ s1, exec (optimizedKernel n B).toAlgKernel s = some s1 ∧ _
    rw [optimized_exec]
    obtain ⟨s1, he, hv, hf⟩ := addKernelMasked_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) B n hBlock.pos s xs ys hx hy
    exact ⟨s1, he, hv, fun r o hmiss _ => hf r o hmiss⟩

#axiomsClean add_kernel_masked_optimized_correctness

end Optimized

#axiomsClean add_kernel_masked_correct
#axiomsClean add_kernel_masked_correctness

end VeriTile.Bench.Examples.FlatVectorAdd
