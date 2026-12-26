import bench.examples.FloatDTypeSoftmax.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! FloatDTypeSoftmax: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.FloatDTypeSoftmax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

refutation inequivalence (M : TritonConfig) (R : Rules) : original 2 ≡[M, R] candidate 2 :=
  inequivalence_proof M R

#axiomsClean inequivalence
end
end VeriTile.Bench.Examples.FloatDTypeSoftmax.RoundedFP
