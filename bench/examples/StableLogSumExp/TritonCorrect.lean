import bench.examples.StableLogSumExp.RealCorrect
import bench.examples.StableLogSumExp.Proofs.NoOverflow

/-! StableLogSumExp on Triton 3.7.1: every standard launch computes log-sum-exp,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). Both follow from
the real correctness theorems and freedom from integer overflow. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.StableLogSumExpCorrect
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- The direct formula. -/
specification direct_logsumexp_triton (B : Nat) (M : TritonConfig) :
    directIO B ⊨[M] fun xs _ => Real.log (∑ i, Real.exp (xs i)) :=
  KernelIO₁.Implements.toTriton (fun _ h => direct_logsumexp_correct B (direct_standard h).1)
    (direct_noOverflow B) M

/-- The guarded kernel. -/
specification optimized_logsumexp_triton (B : Nat) (M : TritonConfig) :
    optimizedIO B ⊨[M] fun xs _ => Real.log (∑ i, Real.exp (xs i)) :=
  KernelIO₁.Implements.toTriton (fun _ h => optimized_logsumexp_correct B (optimized_standard h).1)
    (optimized_noOverflow B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.StableLogSumExpCorrect
