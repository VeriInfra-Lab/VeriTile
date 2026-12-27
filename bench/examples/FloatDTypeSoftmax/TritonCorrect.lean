import bench.examples.FloatDTypeSoftmax.Proofs.RealCorrect
import bench.examples.FloatDTypeSoftmax.Proofs.NoOverflow

/-! FloatDTypeSoftmax on Triton 3.7.1: every standard launch computes softmax,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). The statements
include memory safety. They follow from the lemmas over mathematical integers
in Proofs/RealCorrect.lean and from `io.RunsSafely` in Proofs/NoOverflow.lean.
The floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect
open VeriTile Triton Triton.TiledSoftmax
open scoped VeriTile.Triton.KernelIO₁

/-- Softmax by division. -/
specification float_softmax_div_triton (B : Nat) (M : TritonConfig) :
    divIO B ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.Implements.toTriton (fun _ h => float_softmax_div_correct B (div_standard h).1)
    (div_runsSafely B) M

/-- Softmax by the reciprocal of the sum. -/
specification float_softmax_recip_triton (B : Nat) (M : TritonConfig) :
    recipIO B ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.Implements.toTriton (fun _ h => float_softmax_recip_correct B (recip_standard h).1)
    (recip_runsSafely B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect
