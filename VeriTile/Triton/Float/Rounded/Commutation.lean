import VeriTile.Triton.Float.Rounded.Core

/-! Commutation holds for every rounding.

Addition and multiplication commute under every rounding, from the axioms of
`Rounding` alone. This is a fact about the rounded-real model: it discharges
the commutation rows when showing that a rounding admits the rule table. In
a derivation, commutation is an admitted row like every other rule. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural FP.Guarded FP.ScalarArithmetic
open Classical
noncomputable section

/-- The two commutation rules. -/
def isCommutation : Atom → Bool
  | .addCommute | .mulCommute => true
  | _ => false

/-- Each commutation rule holds on guarded operands under every rounding. -/
theorem commutation_of_axioms (r : Rounding) (atom : Atom) (commutes : isCommutation atom = true)
    (a b c : Ext) (inputs : Inputs (guards r) a b c atom) (plans : Plans) :
    leftValue (algebraOf r plans) a b c atom = rightValue (algebraOf r plans) a b c atom := by
  cases atom <;> simp only [isCommutation, Bool.false_eq_true] at commutes
  all_goals
    simp only [Inputs, guards] at inputs
    obtain ⟨⟨a, -, rfl⟩, ⟨b, -, rfl⟩⟩ := inputs
    simp [leftValue, rightValue, FP.ScalarArithmetic.add, FP.ScalarArithmetic.mul, algebraOf,
      Rounding.apply, binaryExact, Ext.add, Ext.mul, _root_.add_comm, _root_.mul_comm]

/-- A rounding admits the table as soon as the remaining rows hold for it. -/
theorem admits_of_reported (r : Rounding)
    (reported : ∀ atom : Atom, isCommutation atom = false → atom.report?.isSome = true →
      ∀ a b c, Inputs (guards r) a b c atom → ∀ plans,
        leftValue (algebraOf r plans) a b c atom = rightValue (algebraOf r plans) a b c atom) :
    Admits r := by
  intro atom available a b c inputs plans
  by_cases commutes : isCommutation atom = true
  · exact commutation_of_axioms r atom commutes a b c inputs plans
  · exact reported atom (Bool.eq_false_iff.mpr commutes) available a b c inputs plans

end

#axiomsClean commutation_of_axioms
#axiomsClean admits_of_reported

end VeriTile.Bench.RoundedExt
