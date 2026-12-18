import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.HyperConnectionsWidth.IO
import bench.examples.HyperConnectionsWidth.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (tau : ℝ) : ProgramIO α α where
  inputs := [⟨.real, [1], "res"⟩, ⟨.real, [1], "h_res"⟩, ⟨.real, [1], "h_pre"⟩]
  outputs := [⟨.real, [1], "res_mix"⟩, ⟨.real, [1], "branch_in"⟩]
  scratch := []
  buffers := ["res", "h_res", "h_pre", "res_mix", "branch_in"]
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
def admissible {α : Type} (tau : ℝ) (_vals : (io α tau).Inputs) : Prop :=
  True
end IO.FP

section
variable (tau : ℝ)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext tau) (IO.FP.admissible tau) where
  launches := fun _ => [.single (originalKernel tau)]
  outputPrecision := [.real, .real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext tau) (IO.FP.admissible tau) where
  launches := fun _ => [.single (optimizedKernel tau)]
  outputPrecision := [.real, .real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original tau ≡[R] candidate tau

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem tau R
end

end
end VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP.Matrix
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (S T D numIters : Nat) (tau : ℝ) : ProgramIO α α where
  inputs := [⟨.real, [S * D], "res"⟩, ⟨.real, [S * S], "h_res"⟩, ⟨.real, [S * T], "h_pre"⟩]
  outputs := [⟨.real, [S * D], "res_mix"⟩, ⟨.real, [T * D], "branch_in"⟩]
  scratch := []
  buffers := ["res", "h_res", "h_pre", "res_mix", "branch_in"]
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
def admissible {α : Type} (S T D numIters : Nat) (tau : ℝ) (_vals : (io α S T D numIters tau).Inputs) : Prop :=
  True
end IO.FP

section
variable (S T D numIters : Nat) (tau : ℝ)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext S T D numIters tau) (IO.FP.admissible S T D numIters tau) where
  launches := fun _ => [.single (matrixOriginal S T D numIters tau)]
  outputPrecision := [.real, .real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext S T D numIters tau) (IO.FP.admissible S T D numIters tau) where
  launches := fun _ => [.single (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D numIters tau)]
  outputPrecision := [.real, .real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original S T D numIters tau ≡[R] candidate S T D numIters tau

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem S T D numIters tau R
end

end
end VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP.Matrix
