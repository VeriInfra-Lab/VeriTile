import bench.examples.RowWiseSum.Proofs.RealCorrect
import bench.examples.RowWiseSum.Proofs.NoOverflow

/-! RowWiseSum on Triton 3.7.1: every standard launch computes the row sum,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). The statements
include memory safety. They follow from the lemmas over mathematical integers
in Proofs/RealCorrect.lean and from `io.RunsSafely` in Proofs/NoOverflow.lean.
The fp32 rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.RowWiseSum
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- The sum of the program's row. -/
specification rowWiseSum_triton (nCol B : Nat) (M : TritonConfig) :
    rowWiseSumIO nCol B ⊨[M] fun xs _ => ∑ k, xs k :=
  KernelIO₁.Implements.toTriton (fun _ h => rowWiseSum_correctness nCol B (standard_facts h).1)
    (rowWiseSum_runsSafely nCol B) M

#guard_msgs (drop info) in
#stmtSurfaceSubset rowWiseSum_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  rowWiseSumIO, VeriTile.Triton.KernelIO₁.ImplementsOn, VeriTile.Triton.KernelIO₁.StandardLaunch,
  VeriTile.Triton.KernelIO₁.Bin, VeriTile.Triton.KernelIO₁.Bout, Finset.sum, Finset.univ]

/-- The kernel that reads the row in reverse. -/
specification rowWiseSum_reversed_triton (nCol B : Nat) (M : TritonConfig) :
    reversedIO nCol B ⊨[M] fun xs _ => ∑ k, xs k :=
  KernelIO₁.Implements.toTriton (fun _ h => rowWiseSum_reversed_correctness nCol B (reversed_standard_facts h).1)
    (reversed_runsSafely nCol B) M

#guard_msgs (drop info) in
#stmtSurfaceSubset rowWiseSum_reversed_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  reversedIO, VeriTile.Triton.KernelIO₁.ImplementsOn, VeriTile.Triton.KernelIO₁.StandardLaunch,
  VeriTile.Triton.KernelIO₁.Bin, VeriTile.Triton.KernelIO₁.Bout, Finset.sum, Finset.univ]

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.RowWiseSum
