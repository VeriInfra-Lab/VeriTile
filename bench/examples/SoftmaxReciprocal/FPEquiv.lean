import bench.examples.SoftmaxReciprocal.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! SoftmaxReciprocal: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

open VeriTile.Triton (BlockSize)

/-- The public result handles all denominator constructors, rather than
requiring every valid reduction tree to have a finite nonzero sum. -/
specification equivalence (B : Nat) (hBlock : BlockSize B) (R : Rules) : original B ≡[R] candidate B :=
  equivalence_proof (hBlock := hBlock.pow) (hBlock' := hBlock.le) B R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP
