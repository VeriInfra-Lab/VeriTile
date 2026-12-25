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

open VeriTile.Triton (BlockSize)

/-- The row length is a valid Triton block: a power of two of at most 2^20. -/
specification equivalence (N stride : Nat) (hBlock : BlockSize N)
    (ε : ℝ) (R : Rules) :
    original N stride ε ≡[R] candidate N stride ε :=
  equivalence_proof N stride hBlock.pow hBlock.le ε R

#axiomsClean equivalence
end
end VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
