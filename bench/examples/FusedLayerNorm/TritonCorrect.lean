import bench.examples.FusedLayerNorm.RealCorrect
import bench.examples.FusedLayerNorm.Proofs.NoOverflow

/-! FusedLayerNorm on Triton 3.7.1: every standard launch computes the layer
norm, with Triton's integers and `debug` off or on (`io ⊨[M] f`). The
statements follow from the real correctness theorems and freedom from integer
overflow. The floating-point rounding is not part of them. -/

namespace VeriTile.Bench.Examples.FusedLayerNormCorrect
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₃

/-- Mean and variance by two passes. -/
specification two_pass_layernorm_triton (N stride : Nat) (ε : ℝ) (hε : 0 < ε) (M : TritonConfig) :
    twoPassIO N stride ε ⊨[M] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  KernelIO₃.Implements.toTriton
    (fun _ h => two_pass_layernorm_correct N stride (twoPass_standard h).1 ε hε)
    (twoPass_noOverflow N stride ε) M

/-- Mean and variance by Welford's recurrence. -/
specification fused_layernorm_triton (N stride : Nat) (ε : ℝ) (hε : 0 < ε) (M : TritonConfig) :
    fusedIO N stride ε ⊨[M] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  KernelIO₃.Implements.toTriton
    (fun _ h => fused_layernorm_correct N stride (fused_standard h).1 ε hε)
    (fused_noOverflow N stride ε) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedLayerNormCorrect
