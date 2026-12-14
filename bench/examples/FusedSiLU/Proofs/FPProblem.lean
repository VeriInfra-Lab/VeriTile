import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.FusedSiLU.IO
import bench.examples.FusedSiLU.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.FusedSiLU.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.FusedSiLU.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (B : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "x"⟩, ⟨.real, [B], "gate"⟩, ⟨.real, [B], "residual"⟩]
  outputs := [⟨.bf16, [B], "out"⟩]
  scratch := [⟨.real, [B], "z"⟩, ⟨.real, [B], "silu"⟩]
  buffers := ["x", "gate", "residual", "out", "z", "silu"]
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
def admissible {α : Type} (B : Nat) (_vals : (io α B).Inputs) : Prop :=
  True
end IO.FP

section
variable (B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext B) (IO.FP.admissible B) where
  launches := fun _ => [.single (unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B)]
  outputPrecision := [.bf16]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext B) (IO.FP.admissible B) where
  launches := fun _ => [.single (fused_siluKernel "x" "gate" "residual" "out" B)]
  outputPrecision := [.bf16]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original B ≡[R] candidate B

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem B R
end

end
end VeriTile.Bench.Examples.FusedSiLU.RoundedFP
