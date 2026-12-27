import bench.examples.RowWiseMax.Proofs.RealCorrect
import bench.examples.RowWiseMax.Proofs.NoOverflow

/-! RowWiseMax on Triton 3.7.1: every standard launch computes the row maximum,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). The statements
include memory safety. They follow from the lemmas over mathematical integers
in Proofs/RealCorrect.lean and from `io.RunsSafely` in Proofs/NoOverflow.lean.
The floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.RowWiseMax
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- The maximum of the program's row, which is nonempty. -/
specification rowWiseMax_triton (nCol B : Nat) (hB : 0 < B) (M : TritonConfig) :
    rowWiseMaxIO nCol B ⊨[M] fun xs _ => TiledReduction.tileMax hB xs :=
  KernelIO₁.Implements.toTriton (io := rowWiseMaxIO nCol B)
    (f := fun xs _ => TiledReduction.tileMax hB xs)
    (fun _ h => rowWiseMax_correctness nCol B (rowWiseMax_standard h).1)
    (rowWiseMax_runsSafely nCol B) M

#guard_msgs (drop info) in
#stmtSurfaceSubset rowWiseMax_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  rowWiseMaxIO, VeriTile.Triton.KernelIO₁.ImplementsOn, VeriTile.Triton.KernelIO₁.StandardLaunch,
  VeriTile.Triton.KernelIO₁.Bin, VeriTile.Triton.KernelIO₁.Bout,
  VeriTile.Triton.TiledReduction.tileMax]

/-- The kernel with the load written inside the reduction. -/
specification rowWiseMax_inlined_triton (nCol B : Nat) (hB : 0 < B) (M : TritonConfig) :
    inlinedIO nCol B ⊨[M] fun xs _ => TiledReduction.tileMax hB xs :=
  KernelIO₁.Implements.toTriton (io := inlinedIO nCol B)
    (f := fun xs _ => TiledReduction.tileMax hB xs)
    (fun _ h => rowWiseMax_inlined_correctness nCol B (inlined_standard h).1)
    (inlined_runsSafely nCol B) M

#guard_msgs (drop info) in
#stmtSurfaceSubset rowWiseMax_inlined_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  inlinedIO, VeriTile.Triton.KernelIO₁.ImplementsOn, VeriTile.Triton.KernelIO₁.StandardLaunch,
  VeriTile.Triton.KernelIO₁.Bin, VeriTile.Triton.KernelIO₁.Bout,
  VeriTile.Triton.TiledReduction.tileMax]

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.RowWiseMax
