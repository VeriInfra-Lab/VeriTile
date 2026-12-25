import bench.examples.OnlineSoftmax.RealCorrect
import bench.examples.OnlineSoftmax.Proofs.NoOverflow

/-! OnlineSoftmax on Triton 3.7.1: every standard launch computes the softmax,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). The statements
follow from the real correctness theorems and freedom from integer overflow.
The floating-point rounding is not part of them. -/

noncomputable section

namespace VeriTile.Bench.Examples.OnlineSoftmax
open VeriTile Triton Triton.TiledSoftmax
open VeriTile.Examples
open scoped VeriTile.Triton.KernelIO₁

/-- The batch softmax, against the online recurrence. -/
specification online_softmax_triton (B : Nat) (M : TritonConfig) :
    batchSoftmaxIO B ⊨[M] fun xs i =>
      Real.exp (xs i - (onlineSoftmaxM xs B).unbotD 0) / (onlineSoftmaxL xs B).unbotD 0 :=
  KernelIO₁.Implements.toTriton
    (fun _ h => online_softmax_correctness B (batch_standard h).1) (batch_noOverflow B) M

/-- The online softmax: one loop over the row, then the output. -/
specification online_softmax_flat_triton (N : Nat) (hN : 0 < N) (M : TritonConfig) :
    onlineSoftmaxIO N ⊨[M] fun xs i =>
      Real.exp (xs i - tileMax hN xs) / ∑ j, Real.exp (xs j - tileMax hN xs) :=
  KernelIO₁.Implements.toTriton (io := onlineSoftmaxIO N)
    (f := fun xs i => Real.exp (xs i - tileMax hN xs) / ∑ j, Real.exp (xs j - tileMax hN xs))
    (fun _ h => online_softmax_flat_correctness N (online_standard h).1) (online_noOverflow N) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.OnlineSoftmax
