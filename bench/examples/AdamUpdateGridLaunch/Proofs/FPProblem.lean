import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.AdamUpdateGridLaunch.IO
import bench.examples.AdamUpdateGridLaunch.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (lr wd beta1 beta2 : ℝ) (n B : Nat) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], "p"⟩, ⟨.real, [B], "grad"⟩, ⟨.real, [B], "exp_avg"⟩]
  outputs := [⟨.real, [B], "p"⟩, ⟨.real, [B], "exp_avg"⟩]
  scratch := []
  buffers := ["p", "grad", "exp_avg"]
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
def admissible {α : Type} (lr wd beta1 beta2 : ℝ) (n B : Nat) (pid : Nat) (_vals : (io α lr wd beta1 beta2 n B pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (lr wd beta1 beta2 : ℝ) (n B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io Triton.Ext lr wd beta1 beta2 n B) (IO.FP.admissible lr wd beta1 beta2 n B) where
  launches := fun pid _ => [.at (originalKernel lr wd beta1 beta2 n B) pid]
  outputPrecision := [.real, .real]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext lr wd beta1 beta2 n B) (IO.FP.admissible lr wd beta1 beta2 n B) where
  launches := fun pid _ => [.at (optimizedKernel lr wd beta1 beta2 n B) pid]
  outputPrecision := [.real, .real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original lr wd beta1 beta2 n B ≡[M, R] candidate lr wd beta1 beta2 n B

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem lr wd beta1 beta2 n B M R
end

end
end VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP
