import bench.examples.Welford.Proofs.RealCorrect
import bench.examples.Welford.Proofs.NoOverflow

/-! Welford on Triton 3.7.1: every standard launch computes the mean and the
variance, with Triton's integers and `debug` off or on (`io ⊨[M] f`). The
statements include memory safety. They follow from the lemmas over mathematical
integers in Proofs/RealCorrect.lean and from `io.RunsSafely` in
Proofs/NoOverflow.lean. The floating-point rounding is not part of them. -/

namespace VeriTile.Bench.Examples.WelfordCorrect
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁ₓ₂

/-- Two passes over the row. -/
specification twopass_welford_triton (N stride : Nat) (M : TritonConfig) :
    twopassIO N stride ⊨[M] fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) :=
  KernelIO₁ₓ₂.Implements.toTriton
    (fun _ h => twopass_welford_correct N stride (twopass_standard h).1)
    (twopass_runsSafely N stride) M

/-- Welford's recurrence, one element at a time. -/
specification online_welford_triton (N stride : Nat) (hN : 0 < N) (M : TritonConfig) :
    onlineIO N stride ⊨[M] fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) :=
  KernelIO₁ₓ₂.Implements.toTriton
    (fun _ h => online_welford_correct N stride (by have := online_standard h; omega) hN)
    (online_runsSafely N stride) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.WelfordCorrect
