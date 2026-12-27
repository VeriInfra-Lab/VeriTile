import bench.examples.SoftmaxStable.Proofs.RealCorrect
import bench.examples.SoftmaxStable.Proofs.NoOverflow

/-! SoftmaxStable on Triton 3.7.1: every standard launch computes the softmax,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). The statements
include memory safety. They follow from the lemmas over mathematical integers
in Proofs/RealCorrect.lean and from `io.RunsSafely` in Proofs/NoOverflow.lean.
The floating-point rounding is not part of them. -/

namespace VeriTile.Bench.Examples.SoftmaxStableCorrect
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- `exp x / sum (exp x)`. -/
specification naive_softmax_triton (B : Nat) (M : TritonConfig) :
    naiveIO B ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.Implements.toTriton (fun _ h => naive_softmax_correct B (naive_standard h).1)
    (naive_runsSafely B) M

/-- The same function with the row maximum subtracted first. -/
specification stable_softmax_triton (B : Nat) (M : TritonConfig) :
    stableIO B ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.Implements.toTriton (fun _ h => stable_softmax_correct B (stable_standard h).1)
    (stable_runsSafely B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.SoftmaxStableCorrect
