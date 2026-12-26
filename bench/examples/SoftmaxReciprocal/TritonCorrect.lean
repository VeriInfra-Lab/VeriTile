import bench.examples.SoftmaxReciprocal.RealCorrect
import bench.examples.SoftmaxReciprocal.Proofs.NoOverflow

/-! SoftmaxReciprocal on Triton 3.7.1: every standard launch computes softmax,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). Both follow from
the real correctness theorems and freedom from integer overflow. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
open VeriTile Triton Triton.TiledSoftmax
open scoped VeriTile.Triton.KernelIO₁

/-- Softmax by division. -/
specification softmax_div_triton (B : Nat) (M : TritonConfig) :
    divIO B ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.Implements.toTriton (fun _ h => softmax_div_correct B (div_standard h).1)
    (div_noOverflow B) M

/-- Softmax by the reciprocal of the sum. -/
specification softmax_reciprocal_triton (B : Nat) (M : TritonConfig) :
    recipIO B ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.Implements.toTriton (fun _ h => softmax_reciprocal_correct B (recip_standard h).1)
    (recip_noOverflow B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
