import bench.examples.HyperConnectionsWidth.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! HyperConnectionsWidth: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

specification equivalence (tau : ℝ) (R : Rules) : original tau ≡[R] candidate tau :=
  equivalence_proof tau R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP
