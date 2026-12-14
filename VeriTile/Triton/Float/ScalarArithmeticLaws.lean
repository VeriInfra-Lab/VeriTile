import VeriTile.Triton.Float.ScalarArithmetic

/-! Arithmetic laws derived from the currently selected scalar candidates.
Availability is checked at each use below. The candidate catalog itself can
still compile if a report removes a relation required by these derivations. -/
namespace VeriTile.Triton.FP.ScalarArithmetic
open Structural Guarded

section StrictLaws
variable {α : Type} [Inhabited α] {R : Spec.Assumptions GuardedFragment}
  (M : Algebra α) (D : Domain α) (hM : Models R M D) (s : State α)
include hM s

end StrictLaws

section Laws
variable {α : Type} [Inhabited α] (R : Rules) (M : Algebra α) (D : Domain α)
  (hM : Models R.assumptions M D) (s : State α)
include R hM s

end Laws

end VeriTile.Triton.FP.ScalarArithmetic
