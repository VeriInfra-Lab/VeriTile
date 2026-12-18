import bench.examples.SoftmaxStable.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! SoftmaxStable: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.SoftmaxStable.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

refutation inequivalence (R : Rules) : original 1 ≡[R] candidate 1 :=
  inequivalence_proof R

#axiomsClean inequivalence
end
end VeriTile.Bench.Examples.SoftmaxStable.RoundedFP
