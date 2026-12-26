import bench.examples.FusedSiLU.Proofs.RealCorrect
import bench.examples.FusedSiLU.Proofs.NoOverflow

/-! FusedSiLU on Triton 3.7.1: every standard launch computes the gated SiLU
residual, with Triton's integers and `debug` off or on (`io ⊨[M] f`). The
statements include memory safety. They follow from the lemmas over mathematical
integers in Proofs/RealCorrect.lean and from `io.RunsSafely` in
Proofs/NoOverflow.lean. The floating-point rounding is not part of these
statements. -/

namespace VeriTile.Bench.Examples.FusedSiLUCorrect
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₃

/-- The fused kernel. -/
specification fused_silu_triton (B : Nat) (M : TritonConfig) :
    fusedIO B ⊨[M] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  KernelIO₃.Implements.toTriton (fun _ h => fused_silu_correct B (fused_standard h).1)
    (fused_runsSafely B) M

/-- The three kernels in sequence, through the buffers `z` and `silu`. -/
specification unfused_silu_triton (B : Nat) (M : TritonConfig) :
    unfusedIO B ⊨[M] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  KernelIO₃.Implements.toTriton (fun _ h => unfused_silu_correct B (unfused_standard h).1)
    (unfused_runsSafely B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedSiLUCorrect
