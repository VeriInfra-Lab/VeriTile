import bench.examples.Welford.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! Welford: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.Welford.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

open VeriTile.Triton (BlockSize)

specification equivalence (N stride : Nat) (M : TritonConfig) (R : Rules) :
    original N stride ≡[M, R] candidate N stride :=
  equivalence_proof N stride M R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.Welford.RoundedFP
