import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.RowWiseSum.IO
import bench.examples.RowWiseSum.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.RowWiseSum.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.RowWiseSum.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (nCol B : Nat) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "x"⟩]
  outputs := [⟨.real, [1], "y"⟩]
  scratch := []
  buffers := ["x", "y"]
  read := fun _ _ j => pid * nCol + TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun _ _ j => pid + TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun _ _ j => pid + TileShape.linearIndex _ j
  scratchMask := fun _ _ j => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The mathematical conditions on the sizes, not a numerical rewrite guard.
What Triton asks of the sizes is part of the standard launch.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (nCol B : Nat) (pid : Nat) (_vals : (io α nCol B pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (nCol B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io Triton.Ext nCol B) (IO.FP.admissible nCol B) where
  launches := fun pid _ => [.at (row_wise_sumKernel "x" "y" nCol B) pid]
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext nCol B) (IO.FP.admissible nCol B) where
  launches := fun pid _ => [.at (row_wise_sum_reversedKernel "x" "y" nCol B) pid]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original nCol B ≡[M, R] candidate nCol B

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem nCol B M R
end

end
end VeriTile.Bench.Examples.RowWiseSum.RoundedFP
