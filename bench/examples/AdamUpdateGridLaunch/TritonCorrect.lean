import bench.examples.AdamUpdateGridLaunch.RealCorrect
import bench.examples.AdamUpdateGridLaunch.Proofs.NoOverflow

/-! AdamUpdateGridLaunch on Triton 3.7.1: every standard launch computes the update,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). Both follow from
the real correctness theorems and freedom from integer overflow. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch
open VeriTile Triton
open scoped VeriTile.Triton.MaskedKernelIO₃ₓ₂

/-- The in-place parameter and momentum update. -/
specification adam_update_triton (lr wd beta1 beta2 : ℝ) (n B : Nat) (M : TritonConfig) :
    adamIO lr wd beta1 beta2 n B ⊨[M] fun p grad expAvg =>
      (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
       fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) :=
  MaskedKernelIO₃ₓ₂.Implements.toTriton (fun _ h => adam_update_correctness lr wd beta1 beta2 n B (adam_standard h).1)
    (adam_noOverflow lr wd beta1 beta2 n B) M

/-- The kernel with commuted sums. -/
specification adam_update_optimized_triton (lr wd beta1 beta2 : ℝ) (n B : Nat) (M : TritonConfig) :
    optimizedIO lr wd beta1 beta2 n B ⊨[M] fun p grad expAvg =>
      (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
       fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) :=
  MaskedKernelIO₃ₓ₂.Implements.toTriton (fun _ h => adam_update_optimized_correctness lr wd beta1 beta2 n B (optimized_standard h).1)
    (optimized_noOverflow lr wd beta1 beta2 n B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.AdamUpdateGridLaunch
