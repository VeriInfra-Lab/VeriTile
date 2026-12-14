import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.FusedSwiglu.IO
import bench.examples.FusedSwiglu.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.FusedSwiglu.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (n B : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "X"⟩, ⟨.real, [B], "Y"⟩]
  outputs := [⟨.bf16, [B], "OUT"⟩]
  scratch := [⟨.bf16, [B], "S"⟩]
  buffers := ["X", "Y", "OUT", "S"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ j => TileShape.linearIndex _ j < n
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ j => TileShape.linearIndex _ j < n
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ j => TileShape.linearIndex _ j < n
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- Valid shape/metadata contract, not a numerical rewrite guard.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (n B : Nat) (_vals : (io α n B).Inputs) : Prop :=
  True
end IO.FP

section
variable (n B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext n B) (IO.FP.admissible n B) where
  launches := fun _ => [.single (swiglu_unfused "X" "Y" "S" "OUT" n B)]
  outputPrecision := [.bf16]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext n B) (IO.FP.admissible n B) where
  launches := fun _ => [.single (swiglu_fusedKernel "X" "Y" "OUT" n B)]
  outputPrecision := [.bf16]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original n B ≡[R] candidate n B

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem n B R
end

end
end VeriTile.Bench.Examples.FusedSwiglu.RoundedFP
