import bench.examples.RowWiseSum.Proofs.FPProof
import VeriTile.Meta.StatementAudit

/-! RowWiseSum: the public floating-point statement in the rounded-real semantics.

Every primitive is its exact function followed by one rounding; the statement
quantifies over every rounding that admits the rule table `R`. The problem
is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. -/

namespace VeriTile.Bench.Examples.RowWiseSum.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

/-- Conditional full public judgment. The added premise is not part of the
    published problem and is not asserted for all StandardInputs. -/
theorem conditional_equivalence (n B : Nat) (M : TritonConfig) (R : Rules)
    (ready : ∀ r : Rounding, AdmitsTable r → ∀ plans pid vals,
      IO.FP.admissible n B pid vals → StandardInputs (IO.FP.io Ext n B pid) vals →
      ∀ initial : State Ext, (IO.FP.io Ext n B pid).InputCells vals initial →
        reductionGuards r plans B (fun j => (initial.mem "x" (pid * n + j.val)).read .real)) :
    original n B ≡[M, R] candidate n B :=
  conditional_equivalence_proof n B M R ready

#axiomsClean conditional_equivalence
end
end VeriTile.Bench.Examples.RowWiseSum.RoundedFP
