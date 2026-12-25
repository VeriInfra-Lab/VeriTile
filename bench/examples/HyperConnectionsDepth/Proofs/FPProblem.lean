import VeriTile.Triton.Float.Rounded.StrictBridge
import bench.examples.HyperConnectionsDepth.IO
import bench.examples.HyperConnectionsDepth.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (tau : ℝ) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [1], "res_mix"⟩, ⟨.real, [1], "branch_out"⟩, ⟨.real, [1], "h_post"⟩]
  outputs := [⟨.real, [1], "out"⟩]
  scratch := []
  buffers := ["res_mix", "branch_out", "h_post", "out"]
  read := fun i _ j => (if i.val = 2 then 0 else pid) + TileShape.linearIndex _ j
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
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext tau) (IO.FP.admissible tau) where
  launches := fun pid _ => [.at (optimizedKernel tau) pid]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original tau ≡[M, R] candidate tau

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem tau M R
end

end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows of the program with id `pid`.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (S T D numIters : Nat) (tau : ℝ) (pid : Nat) : ProgramIO α α where
  inputs := [⟨.real, [S * D], "res_mix"⟩, ⟨.real, [T * D], "branch_out"⟩, ⟨.real, [T * S], "h_post"⟩]
  outputs := [⟨.real, [S * D], "out"⟩]
  scratch := []
  buffers := ["res_mix", "branch_out", "h_post", "out"]
  read := fun i _ j => (if i.val = 0 then pid * (S * D) else if i.val = 1 then pid * (T * D) else 0) + TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun _ _ j => pid * (S * D) + TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun _ _ j => pid * (S * D) + TileShape.linearIndex _ j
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
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io Triton.Ext S T D numIters tau) (IO.FP.admissible S T D numIters tau) where
  launches := fun pid _ => [.at (matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D numIters tau) pid]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  original S T D numIters tau ≡[M, R] candidate S T D numIters tau

abbrev inequivalenceProblem (M : TritonConfig) (R : Rules) : Prop :=
  ¬ equivalenceProblem S T D numIters tau M R
end

end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
