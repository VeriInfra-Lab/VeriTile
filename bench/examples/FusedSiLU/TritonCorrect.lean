import bench.examples.FusedSiLU.RealCorrect
import bench.examples.FusedSiLU.Proofs.NoOverflow

/-! FusedSiLU on Triton 3.7.1: every standard launch computes the gated SiLU residual,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). Both follow from
the real correctness theorems and freedom from integer overflow. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.FusedSiLUCorrect
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₃

/-- The fused kernel. -/
specification fused_silu_triton (B : Nat) (M : TritonConfig) :
    fusedIO B ⊨[M] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  KernelIO₃.Implements.toTriton (fun _ h => fused_silu_correct B (fused_standard h).1)
    (fused_noOverflow B) M

/-- The three kernels in sequence, through the buffers `z` and `silu`. -/
specification unfused_silu_triton (B : Nat) (M : TritonConfig) :
    unfusedIO B ⊨[M] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  KernelIO₃.Implements.toTriton (fun _ h => unfused_silu_correct B (unfused_standard h).1)
    (unfused_noOverflow B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedSiLUCorrect
