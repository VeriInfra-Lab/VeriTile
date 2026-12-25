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
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (n B : Nat) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "X"⟩, ⟨.real, [B], "Y"⟩]
  outputs := [⟨.bf16, [B], "OUT"⟩]
  scratch := [⟨.bf16, [B], "S"⟩]
  buffers := ["X", "Y", "OUT", "S"]
  read := fun _ _ j => pid * B + TileShape.linearIndex _ j
  inputMask := fun _ _ j => pid * B + TileShape.linearIndex _ j < n
  write := fun _ _ j => pid * B + TileShape.linearIndex _ j
  outputMask := fun _ _ j => pid * B + TileShape.linearIndex _ j < n
  scratchWrite := fun _ _ j => pid * B + TileShape.linearIndex _ j
  scratchMask := fun _ _ j => pid * B + TileShape.linearIndex _ j < n
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The mathematical conditions on the sizes, not a numerical rewrite guard.
What Triton asks of the sizes is part of the standard launch.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (n B : Nat) (pid : Nat) (_vals : (io α n B pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (n B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io Triton.Ext n B) (IO.FP.admissible n B) where
  launches := fun pid _ => [.at (swiglu_unfused "X" "Y" "S" "OUT" n B) pid]
  outputPrecision := [.bf16]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext n B) (IO.FP.admissible n B) where
  launches := fun pid _ => [.at (swiglu_fusedKernel "X" "Y" "OUT" n B) pid]
  outputPrecision := [.bf16]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original n B ≡[M, R] candidate n B

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem n B M R
end

end
end VeriTile.Bench.Examples.FusedSwiglu.RoundedFP
