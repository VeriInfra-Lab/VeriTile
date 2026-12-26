import bench.examples.FusedSwiglu.IO
import bench.examples.FusedSwiglu.Kernels
import bench.examples.FusedSwiglu.Proofs.Real
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import VeriTile.Triton
import VeriTile.Meta.StatementAudit

/-! Lemmas over the reals about the sources in Kernels.lean, with mathematical
integers. They are steps towards the correctness theorems in
../TritonCorrect.lean, which use Triton's integers and include memory safety.
Execution and memory lemmas are in Real.lean. Numerical casts are interpreted
over the reals. -/

namespace VeriTile.Bench.Examples.FusedSwigluCorrect
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.MaskedKernelIO₂

open VeriTile.Triton (BlockSize)

theorem fused_swiglu_correct (n B : Nat) (hBlock : BlockSize B) :
    Spec.Real (fusedIO n B ⊨ fun xs ys i => (xs i * Real.sigmoid (xs i)) * ys i) := by
  have halg : (fusedIO n B).kernel.toAlgKernel =
      (swiglu_fused_math "x" "y" "out" n B).toAlgKernel := by
    simp [fusedIO, ComputeKernel.toAlgKernel, fused_projection]
  refine MaskedKernelIO₂.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact fused_flattenOk "x" "y" "out" n B
  · intro bounds s hx hy ho hsc
    rw [halg]
    exact fused_traceSafe "x" "y" "out" n B bounds s hx hy ho
  · intro s xs ys hx hy
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := fused_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) n B s xs ys hx hy
    exact ⟨s1, he, hv, fun r o hmiss _ => hf r o hmiss⟩

theorem unfused_swiglu_correct (n B : Nat) (hBlock : BlockSize B) :
    Spec.Real (unfusedIO n B ⊨ fun xs ys i => (xs i * Real.sigmoid (xs i)) * ys i) := by
  have halg : (unfusedIO n B).kernel.toAlgKernel =
      (swiglu_unfused_math "x" "y" "s" "out" n B).toAlgKernel := by
    simp [unfusedIO, ComputeKernel.toAlgKernel, unfused_projection]
  refine MaskedKernelIO₂.Implements.intro _ ?_ ?_ ?_
  · rw [halg]; exact unfused_flattenOk "x" "y" "s" "out" n B
  · intro bounds s hx hy ho hsc
    rw [halg]
    exact unfused_traceSafe "x" "y" "s" "out" n B bounds s hx hy (hsc ("s", fun pid => pid * B) (by simp [unfusedIO])) ho
  · intro s xs ys hx hy
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := unfused_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) n B s xs ys hx hy
    refine ⟨s1, he, hv, ?_⟩
    intro r o hmiss hsc
    apply hf r o hmiss
    by_cases hr : r = "s"
    · exact Or.inr (hsc ("s", fun pid => pid * B) (by simp [unfusedIO]) hr)
    · exact Or.inl hr

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedSwigluCorrect
