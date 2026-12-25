import bench.examples.FusedSwiglu.RealCorrect
import bench.examples.FusedSwiglu.Proofs.NoOverflow

/-! FusedSwiglu on Triton 3.7.1: every standard launch computes the SwiGLU product,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). Both follow from
the real correctness theorems and freedom from integer overflow. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.FusedSwigluCorrect
open VeriTile Triton
open scoped VeriTile.Triton.MaskedKernelIO₂

/-- The fused kernel. -/
specification fused_swiglu_triton (n B : Nat) (M : TritonConfig) :
    fusedIO n B ⊨[M] fun xs ys i => (xs i * Real.sigmoid (xs i)) * ys i :=
  MaskedKernelIO₂.Implements.toTriton (fun _ h => fused_swiglu_correct n B (fused_standard h).1)
    (fused_noOverflow n B) M

/-- The two kernels in sequence, through the buffer `s`. -/
specification unfused_swiglu_triton (n B : Nat) (M : TritonConfig) :
    unfusedIO n B ⊨[M] fun xs ys i => (xs i * Real.sigmoid (xs i)) * ys i :=
  MaskedKernelIO₂.Implements.toTriton (fun _ h => unfused_swiglu_correct n B (unfused_standard h).1)
    (unfused_noOverflow n B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedSwigluCorrect
