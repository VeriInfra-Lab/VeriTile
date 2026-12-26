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
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (B : Nat) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "x"⟩, ⟨.real, [B], "gate"⟩, ⟨.real, [B], "residual"⟩]
  outputs := [⟨.bf16, [B], "out"⟩]
  scratch := [⟨.real, [B], "z"⟩, ⟨.real, [B], "silu"⟩]
  buffers := ["x", "gate", "residual", "out", "z", "silu"]
  read := fun _ _ j => pid * B + TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun _ _ j => pid * B + TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun _ _ j => pid * B + TileShape.linearIndex _ j
  scratchMask := fun _ _ j => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The mathematical conditions on the sizes, not a numerical rewrite guard.
What Triton asks of the sizes is part of the standard launch.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (B : Nat) (pid : Nat) (_vals : (io α B pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io Triton.Ext B) (IO.FP.admissible B) where
  launches := fun pid _ => [.at (unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B) pid]
  outputPrecision := [.bf16]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext B) (IO.FP.admissible B) where
  launches := fun pid _ => [.at (fused_siluKernel "x" "gate" "residual" "out" B) pid]
  outputPrecision := [.bf16]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original B ≡[M, R] candidate B

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem B M R
end

end
end VeriTile.Bench.Examples.FusedSiLU.RoundedFP
