import bench.examples.VectorAdd.Proofs.RealCorrect
import bench.examples.VectorAdd.Proofs.NoOverflow

/-! VectorAdd on Triton 3.7.1: every standard launch computes the sum, with
Triton's integers and `debug` off or on (`io ⊨[M] f`). The statements include
memory safety. They follow from the lemmas over mathematical integers in
Proofs/RealCorrect.lean and from `io.RunsSafely` in Proofs/NoOverflow.lean. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.VectorAdd
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₂

/-- `x + y` on every lane. -/
specification add_kernel_triton (B : Nat) (M : TritonConfig) :
    addIO B ⊨[M] fun xs ys i => xs i + ys i :=
  KernelIO₂.Implements.toTriton (fun _ h => add_kernel_correctness B (add_standard h).1)
    (add_runsSafely B) M

#guard_msgs (drop info) in
#stmtSurfaceSubset add_kernel_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig, addIO,
  VeriTile.Triton.KernelIO₂.ImplementsOn, VeriTile.Triton.KernelIO₂.StandardLaunch,
  VeriTile.Triton.KernelIO₂.B]

/-- The commuted kernel, `y + x`. -/
specification add_kernel_optimized_triton (B : Nat) (M : TritonConfig) :
    optimizedIO B ⊨[M] fun xs ys i => xs i + ys i :=
  KernelIO₂.Implements.toTriton (fun _ h => add_kernel_optimized_correctness B (optimized_standard h).1)
    (optimized_runsSafely B) M

#guard_msgs (drop info) in
#stmtSurfaceSubset add_kernel_optimized_triton ⊆ [VeriTile.Spec.Triton,
  VeriTile.Triton.TritonConfig, optimizedIO, VeriTile.Triton.KernelIO₂.ImplementsOn,
  VeriTile.Triton.KernelIO₂.StandardLaunch, VeriTile.Triton.KernelIO₂.B]

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.VectorAdd
