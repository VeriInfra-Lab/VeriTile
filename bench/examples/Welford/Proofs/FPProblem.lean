import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.Welford.IO
import bench.examples.Welford.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.Welford.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.Welford.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (N stride : Nat) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [N], "x"⟩]
  outputs := [⟨.bf16, [1], "mean"⟩, ⟨.bf16, [1], "variance"⟩]
  scratch := []
  buffers := ["x", "mean", "variance"]
  read := fun _ _ j => pid * stride + TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ j => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The mathematical conditions on the sizes, not a numerical rewrite guard.
What Triton asks of the sizes is part of the standard launch.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (N stride : Nat) (pid : Nat) (_vals : (io α N stride pid).Inputs) : Prop :=
  0 < N
end IO.FP

section
variable (N stride : Nat)

def original : RoundedKernelPair.Program (IO.FP.io Triton.Ext N stride) (IO.FP.admissible N stride) where
  launches := fun pid _ => [.at (twopassWelfordKernel "x" "mean" "variance" N stride) pid]
  outputPrecision := [.bf16, .bf16]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext N stride) (IO.FP.admissible N stride) where
  launches := fun pid _ => [.at (onlineWelfordKernel "x" "mean" "variance" N stride) pid]
  outputPrecision := [.bf16, .bf16]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original N stride ≡[M, R] candidate N stride

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem N stride M R
end

end
end VeriTile.Bench.Examples.Welford.RoundedFP
