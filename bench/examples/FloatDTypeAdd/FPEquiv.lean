import bench.examples.FloatDTypeAdd.Proofs.FPProof
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.TritonSpec

/-! FloatDTypeAdd: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.FloatDTypeAdd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

open VeriTile.Triton (BlockSize)

/-- The bound input cells are not needed for this rewrite: commutation holds on all Ext values,
including non-finite values and inactive lanes. The actual stores and frame are proved above. -/
specification equivalence (B : Nat) (hBlock : BlockSize B) (R : Rules) : original B ≡[R] candidate B :=
  equivalence_proof (hBlock := hBlock.pow) (hBlock' := hBlock.le) B R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.FloatDTypeAdd.RoundedFP
