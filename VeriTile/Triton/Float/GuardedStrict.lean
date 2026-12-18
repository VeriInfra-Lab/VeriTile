import VeriTile.Triton.Float.GuardedSemantics
import VeriTile.Triton.Float.StrictBackend

/-! The operand domain of the software fp32 profile. A derivation has no step
that needs no evidence: every arithmetic rewrite, commutation included, is an
admitted row of the rule table. -/
namespace VeriTile.Triton.FP.Guarded
open Structural

def strictDomain : Domain (FP.Value .fp32)
  | .finite, x => x.toRat?.isSome = true
  | .nonzero, x => ∃ q, x.toRat? = some q ∧ q ≠ 0
  | .positive, x => ∃ q, x.toRat? = some q ∧ 0 < q

end VeriTile.Triton.FP.Guarded
