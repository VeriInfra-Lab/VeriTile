import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.FusedLayerNorm.IO
import bench.examples.FusedLayerNorm.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (N stride : Nat) (ε : ℝ) : ProgramIO α α where
  inputs := [⟨.real, [N], "x"⟩, ⟨.real, [N], "gamma"⟩, ⟨.real, [N], "beta"⟩]
  outputs := [⟨.bf16, [N], "y"⟩]
  scratch := []
  buffers := ["x", "gamma", "beta", "y"]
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
`N < 2^64` is the source's `tl.full((), N, tl.uint64)` count range, the same
`hWord` that RealCorrect assumes. The bound on floating inputs is supplied
separately by StandardInputs. -/
def admissible {α : Type} (N stride : Nat) (ε : ℝ) (_vals : (io α N stride ε).Inputs) : Prop :=
  0 < N ∧ N < 2^64
end IO.FP

section
variable (N stride : Nat) (ε : ℝ)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext N stride ε) (IO.FP.admissible N stride ε) where
  launches := fun _ => [.single (twoPassLayerNormKernel "x" "gamma" "beta" "y" N stride ε)]
  outputPrecision := [.bf16]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext N stride ε) (IO.FP.admissible N stride ε) where
  launches := fun _ => [.single (fusedLayerNormKernel "x" "gamma" "beta" "y" N stride ε)]
  outputPrecision := [.bf16]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original N stride ε ≡[R] candidate N stride ε

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem N stride ε R
end

end
end VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
