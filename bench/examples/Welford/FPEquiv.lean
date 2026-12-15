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

specification equivalence (N stride : Nat) (hBlock : N.isPowerOfTwo) (hBlock' : N ≤ 1048576) (R : Rules) :
    original N stride ≡[R] candidate N stride :=
  equivalence_proof (hBlock := hBlock) (hBlock' := hBlock') N stride R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.Welford.RoundedFP
