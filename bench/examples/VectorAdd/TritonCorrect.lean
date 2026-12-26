import bench.examples.VectorAdd.RealCorrect
import bench.examples.VectorAdd.Proofs.NoOverflow

/-! VectorAdd on Triton 3.7.1: every standard launch computes the sum,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). Both follow from
the real correctness theorems and freedom from integer overflow. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.VectorAdd
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₂

/-- `x + y` on every lane. -/
specification add_kernel_triton (B : Nat) (M : TritonConfig) :
    addIO B ⊨[M] fun xs ys i => xs i + ys i :=
  KernelIO₂.Implements.toTriton (fun _ h => add_kernel_correctness B (add_standard h).1)
    (add_noOverflow B) M

/-- The commuted kernel, `y + x`. -/
specification add_kernel_optimized_triton (B : Nat) (M : TritonConfig) :
    optimizedIO B ⊨[M] fun xs ys i => xs i + ys i :=
  KernelIO₂.Implements.toTriton (fun _ h => add_kernel_optimized_correctness B (optimized_standard h).1)
    (optimized_noOverflow B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.VectorAdd
