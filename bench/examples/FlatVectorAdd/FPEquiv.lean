import bench.examples.FlatVectorAdd.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! FlatVectorAdd: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.FlatVectorAdd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

/-- The bound input cells are not needed for this rewrite: commutation holds on all Ext values,
including non-finite values and inactive lanes. The actual stores and frame are proved above. -/
specification equivalence (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (R : Rules) : original n B ≡[R] candidate n B :=
  equivalence_proof (hBlock := hBlock) (hBlock' := hBlock') n B R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.FlatVectorAdd.RoundedFP
