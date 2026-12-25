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
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (tau : ℝ) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [1], "res"⟩, ⟨.real, [1], "h_res"⟩, ⟨.real, [1], "h_pre"⟩]
  outputs := [⟨.real, [1], "res_mix"⟩, ⟨.real, [1], "branch_in"⟩]
  scratch := []
  buffers := ["res", "h_res", "h_pre", "res_mix", "branch_in"]
  read := fun i _ j => (if i.val = 0 then pid else 0) + TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun _ _ j => pid + TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun _ _ j => pid + TileShape.linearIndex _ j
  scratchMask := fun _ _ j => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The mathematical conditions on the sizes, not a numerical rewrite guard.
What Triton asks of the sizes is part of the standard launch.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (tau : ℝ) (pid : Nat) (_vals : (io α tau pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (tau : ℝ)

def original : RoundedKernelPair.Program (IO.FP.io Triton.Ext tau) (IO.FP.admissible tau) where
  launches := fun pid _ => [.at (originalKernel tau) pid]
  outputPrecision := [.real, .real]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext tau) (IO.FP.admissible tau) where
  launches := fun pid _ => [.at (optimizedKernel tau) pid]
  outputPrecision := [.real, .real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original tau ≡[M, R] candidate tau

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem tau M R
end

end
end VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP.Matrix
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (S T D numIters : Nat) (tau : ℝ) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [S * D], "res"⟩, ⟨.real, [S * S], "h_res"⟩, ⟨.real, [S * T], "h_pre"⟩]
  outputs := [⟨.real, [S * D], "res_mix"⟩, ⟨.real, [T * D], "branch_in"⟩]
  scratch := []
  buffers := ["res", "h_res", "h_pre", "res_mix", "branch_in"]
  read := fun i _ j => (if i.val = 0 then pid * (S * D) else 0) + TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun i _ j => (if i.val = 0 then pid * (S * D) else pid * (T * D)) + TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun i _ j => (if i.val = 0 then pid * (S * D) else pid * (T * D)) + TileShape.linearIndex _ j
  scratchMask := fun _ _ j => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The mathematical conditions on the sizes, not a numerical rewrite guard.
What Triton asks of the sizes is part of the standard launch.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (S T D numIters : Nat) (tau : ℝ) (pid : Nat) (_vals : (io α S T D numIters tau pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (S T D numIters : Nat) (tau : ℝ)

def original : RoundedKernelPair.Program (IO.FP.io Triton.Ext S T D numIters tau) (IO.FP.admissible S T D numIters tau) where
  launches := fun pid _ => [.at (matrixOriginal S T D numIters tau) pid]
  outputPrecision := [.real, .real]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext S T D numIters tau) (IO.FP.admissible S T D numIters tau) where
  launches := fun pid _ => [.at (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D numIters tau) pid]
  outputPrecision := [.real, .real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original S T D numIters tau ≡[M, R] candidate S T D numIters tau

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem S T D numIters tau M R
end

end
end VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP.Matrix
