import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.OnlineSoftmax.IO
import bench.examples.OnlineSoftmax.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.OnlineSoftmax.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.OnlineSoftmax.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (N : Nat) : ProgramIO α α where
  inputs := [⟨.real, [N], "x"⟩]
  outputs := [⟨.real, [N], "y"⟩]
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
def admissible {α : Type} (N : Nat) (_vals : (io α N).Inputs) : Prop :=
  0 < N
end IO.FP

section
variable (N : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext N) (IO.FP.admissible N) where
  launches := fun _ => [.single (batchSoftmaxKernel "x" "y" N)]
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext N) (IO.FP.admissible N) where
  launches := fun _ => [.single (onlineSoftmaxKernel "x" "y" N)]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original N ≡[R] candidate N

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem N R
end

end
end VeriTile.Bench.Examples.OnlineSoftmax.RoundedFP
