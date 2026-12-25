import bench.examples.RowWiseSum.RealCorrect
import bench.examples.RowWiseSum.Proofs.NoOverflow

/-! RowWiseSum on Triton 3.7.1: every standard launch computes the row sum,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). Both follow from
the real correctness theorems and freedom from integer overflow. The fp32
rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.RowWiseSum
open VeriTile Triton
open scoped VeriTile.Triton.Standard.KernelIO₁

/-- The sum of the program's row. -/
specification rowWiseSum_triton (nCol B : Nat) (M : TritonConfig) :
    rowWiseSumIO nCol B ⊨[M] fun xs _ => ∑ k, xs k :=
  KernelIO₁.Implements.toTriton (fun _ h => rowWiseSum_correctness nCol B (standard_facts h).1)
    (rowWiseSum_noOverflow nCol B) M

/-- The kernel that reads the row in reverse. -/
specification rowWiseSum_reversed_triton (nCol B : Nat) (M : TritonConfig) :
    reversedIO nCol B ⊨[M] fun xs _ => ∑ k, xs k :=
  KernelIO₁.Implements.toTriton (fun _ h => rowWiseSum_reversed_correctness nCol B (reversed_standard_facts h).1)
    (reversed_noOverflow nCol B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.RowWiseSum
