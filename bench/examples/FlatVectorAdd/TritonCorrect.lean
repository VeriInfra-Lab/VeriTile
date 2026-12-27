import bench.examples.FlatVectorAdd.Proofs.RealCorrect
import bench.examples.FlatVectorAdd.Proofs.NoOverflow

/-! FlatVectorAdd on Triton 3.7.1: every standard launch computes the sum, with
Triton's integers and `debug` off or on (`io ⊨[M] f`). The statements include
memory safety. They follow from the lemmas over mathematical integers in
Proofs/RealCorrect.lean and from `io.RunsSafely` in Proofs/NoOverflow.lean. The
fp32 rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.FlatVectorAdd
open VeriTile Triton
open scoped VeriTile.Triton.MaskedKernelIO₂

/-- `x + y` on the active lanes. -/
specification flat_add_triton (B n : Nat) (M : TritonConfig) :
    addMaskedIO B n ⊨[M] fun xs ys i => xs i + ys i :=
  MaskedKernelIO₂.Implements.toTriton (fun _ h => add_kernel_masked_correctness B n (standard_facts h).1)
    (add_runsSafely B n) M

#guard_msgs (drop info) in
#stmtSurfaceSubset flat_add_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  addMaskedIO, VeriTile.Triton.MaskedKernelIO₂.ImplementsOn,
  VeriTile.Triton.MaskedKernelIO₂.StandardLaunch, VeriTile.Triton.MaskedKernelIO₂.B]

/-- The commuted kernel, `y + x`. -/
specification flat_add_commuted_triton (B n : Nat) (M : TritonConfig) :
    optimizedIO B n ⊨[M] fun xs ys i => xs i + ys i :=
  MaskedKernelIO₂.Implements.toTriton (fun _ h => add_kernel_masked_optimized_correctness B n (optimized_standard_facts h).1)
    (optimized_runsSafely B n) M

#guard_msgs (drop info) in
#stmtSurfaceSubset flat_add_commuted_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  optimizedIO, VeriTile.Triton.MaskedKernelIO₂.ImplementsOn,
  VeriTile.Triton.MaskedKernelIO₂.StandardLaunch, VeriTile.Triton.MaskedKernelIO₂.B]

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FlatVectorAdd
