import bench.examples.FusedLayerNorm.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! FusedLayerNorm: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

specification equivalence (N stride : Nat) (ε : ℝ) (R : Rules) :
    original N stride ε ≡[R] candidate N stride ε :=
  equivalence_proof N stride ε R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
