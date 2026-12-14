import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.RowWiseMax.IO
import bench.examples.RowWiseMax.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.RowWiseMax.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.RowWiseMax.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (nCol B : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "x"⟩]
  outputs := [⟨.real, [1], "y"⟩]
  scratch := []
  buffers := ["x", "y"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ j => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- Valid shape/metadata contract, not a numerical rewrite guard.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (nCol B : Nat) (_vals : (io α nCol B).Inputs) : Prop :=
  0 < B
end IO.FP

section
variable (nCol B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext nCol B) (IO.FP.admissible nCol B) where
  launches := fun _ => [.single (row_wise_maxKernel "x" "y" nCol B)]
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext nCol B) (IO.FP.admissible nCol B) where
  launches := fun _ => [.single (row_wise_max_inlinedKernel "x" "y" nCol B)]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original nCol B ≡[R] candidate nCol B

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem nCol B R
end

end
end VeriTile.Bench.Examples.RowWiseMax.RoundedFP
