import bench.examples.HyperConnectionsDepth.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! HyperConnectionsDepth: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

specification equivalence (tau : ℝ) (R : Rules) : original tau ≡[R] candidate tau :=
  equivalence_proof tau R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

/-- The matrix sizes satisfy Triton's launch condition (`MatrixShapes`). -/
specification equivalence (S T D I : Nat) (tau : ℝ) (hShape : MatrixCorrect.MatrixShapes S T D)
    (R : Rules) : original S T D I tau ≡[R] candidate S T D I tau :=
  equivalence_proof S T D I tau hShape R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.HyperConnectionsDepth.RoundedFP.Matrix
