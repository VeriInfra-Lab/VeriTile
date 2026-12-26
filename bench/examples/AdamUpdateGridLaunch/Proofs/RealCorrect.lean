import bench.examples.AdamUpdateGridLaunch.IO
import bench.examples.AdamUpdateGridLaunch.Kernels
import bench.examples.AdamUpdateGridLaunch.Proofs.Real
import VeriTile.Examples.Common
import VeriTile.Triton.Core
import VeriTile.Triton.Semantics
import VeriTile.Triton.Float
import VeriTile.Triton.DSL
import VeriTile.Triton.Math.Optimizer
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.KernelSpec
import VeriTile.Meta.Specification
import VeriTile.Meta.StatementAudit

/-! Lemmas over the reals about the sources in Kernels.lean, with mathematical
integers. They are steps towards the correctness theorems in
../TritonCorrect.lean, which use Triton's integers and include memory safety.
Execution and memory lemmas are in Real.lean. Numerical casts are interpreted
over the reals. -/

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch
open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

open VeriTile.Examples
open VeriTile.Triton

set_option maxHeartbeats 5000000

open scoped VeriTile.Triton.MaskedKernelIO₃ₓ₂

/-- Each active lane implements the Lion parameter and momentum formulas on the original inputs. -/
theorem adam_update_correctness (lr wd beta1 beta2 : ℝ) (n B : Nat) (hBlock : BlockSize B) :
    Spec.Real (adamIO lr wd beta1 beta2 n B ⊨ fun p grad expAvg =>
      (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
       fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2)) := by
  refine MaskedKernelIO₃ₓ₂.Implements.intro _
    (by simp [adamIO]) (by simp [adamIO]) ?_ ?_ ?_
  · exact update_fn_kernel_flattenOk ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
      lr wd beta1 beta2 n B
  · intro bounds s h1 h2 h3 _ _
    exact update_fn_kernel_traceSafe ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
      lr wd beta1 beta2 n B bounds s h1 h2 h3
  · intro s₀ xs ys zs hx hy hz
    exact update_fn_kernel_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) lr wd beta1 beta2 n B s₀ xs ys zs hx hy hz

section Optimized

set_option maxHeartbeats 5000000

attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

/-- The optimized implementation computes the same independent real formula. -/
theorem adam_update_optimized_correctness (lr wd beta1 beta2 : ℝ) (n B : Nat) (hBlock : BlockSize B) :
    Spec.Real (optimizedIO lr wd beta1 beta2 n B ⊨ fun p grad expAvg =>
      (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
       fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2)) := by
  refine MaskedKernelIO₃ₓ₂.Implements.intro _
    (by simp [optimizedIO, adamIO]) (by simp [optimizedIO, adamIO]) ?_ ?_ ?_
  · exact optimized_flattenOk lr wd beta1 beta2 n B
  · intro bounds s h1 h2 h3 _ _
    exact optimized_traceSafe lr wd beta1 beta2 n B bounds s h1 h2 h3
  · intro s xs ys zs hx hy hz
    change ∃ s1, exec (optimizedKernel lr wd beta1 beta2 n B).toAlgKernel s = some s1 ∧ _
    rw [optimized_exec]
    exact update_fn_kernel_region_run (hBlock := hBlock.pow) (hBlock' := hBlock.le) lr wd beta1 beta2 n B s xs ys zs hx hy hz

#axiomsClean adam_update_optimized_correctness

end Optimized

#axiomsClean adam_update_correctness

end VeriTile.Bench.Examples.AdamUpdateGridLaunch
