import bench.examples.AdamUpdateGridLaunch.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! AdamUpdateGridLaunch: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

specification equivalence (lr wd b1 b2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (R : Rules) :
    original lr wd b1 b2 n B ≡[R] candidate lr wd b1 b2 n B :=
  equivalence_proof (hBlock := hBlock) (hBlock' := hBlock') lr wd b1 b2 n B R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP
