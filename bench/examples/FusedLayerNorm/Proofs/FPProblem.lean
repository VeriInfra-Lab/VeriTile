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
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (N stride : Nat) (ε : ℝ) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [N], "x"⟩, ⟨.real, [N], "gamma"⟩, ⟨.real, [N], "beta"⟩]
  outputs := [⟨.bf16, [N], "y"⟩]
  scratch := []
  buffers := ["x", "gamma", "beta", "y"]
  read := fun i _ j => (if i.val = 0 then pid * stride else 0) + TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun _ _ j => pid * stride + TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun _ _ j => pid * stride + TileShape.linearIndex _ j
  scratchMask := fun _ _ j => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The mathematical conditions on the sizes, not a numerical rewrite guard.
What Triton asks of the sizes is part of the standard launch.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (N stride : Nat) (ε : ℝ) (pid : Nat) (_vals : (io α N stride ε pid).Inputs) : Prop :=
  0 < N
end IO.FP

section
variable (N stride : Nat) (ε : ℝ)

def original : RoundedKernelPair.Program (IO.FP.io Triton.Ext N stride ε) (IO.FP.admissible N stride ε) where
  launches := fun pid _ => [.at (twoPassLayerNormKernel "x" "gamma" "beta" "y" N stride ε) pid]
  outputPrecision := [.bf16]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext N stride ε) (IO.FP.admissible N stride ε) where
  launches := fun pid _ => [.at (fusedLayerNormKernel "x" "gamma" "beta" "y" N stride ε) pid]
  outputPrecision := [.bf16]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original N stride ε ≡[M, R] candidate N stride ε

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem N stride ε M R
end

end
end VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
