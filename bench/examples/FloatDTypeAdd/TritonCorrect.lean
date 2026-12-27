import bench.examples.FloatDTypeAdd.Proofs.RealCorrect
import bench.examples.FloatDTypeAdd.Proofs.NoOverflow

/-! FloatDTypeAdd on Triton 3.7.1: every standard launch computes the sum, with
Triton's integers and `debug` off or on (`io ⊨[M] f`). The statements include
memory safety. They follow from the lemmas over mathematical integers in
Proofs/RealCorrect.lean and from `io.RunsSafely` in Proofs/NoOverflow.lean. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.FloatDTypeAddCorrect
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₂

/-- `x + y` on every lane. -/
specification float_add_triton (B : Nat) (M : TritonConfig) :
    floatAddIO B ⊨[M] fun xs ys i => xs i + ys i :=
  KernelIO₂.Implements.toTriton (fun _ h => float_add_correctness B (float_add_standard h).1)
    (float_add_runsSafely B) M

/-- The commuted kernel, `y + x`. -/
specification float_add_optimized_triton (B : Nat) (M : TritonConfig) :
    optimizedIO B ⊨[M] fun xs ys i => xs i + ys i :=
  KernelIO₂.Implements.toTriton (fun _ h => float_add_optimized_correctness B (optimized_standard h).1)
    (optimized_runsSafely B) M

#guard_msgs (drop info) in
#stmtSurfaceSubset float_add_optimized_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  optimizedIO, VeriTile.Triton.KernelIO₂.ImplementsOn, VeriTile.Triton.KernelIO₂.StandardLaunch,
  VeriTile.Triton.KernelIO₂.B]

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FloatDTypeAddCorrect
