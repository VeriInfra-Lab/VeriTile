import VeriTile.Triton.Float.Rounded.Core

/-! Which rules need no evidence.

A rule of the table is *strict* when it is used without a two-gates row. This
module proves that every strict rule holds for every rounding, from the axioms
of `Rounding` alone. The rounding that does not round is one such rounding, so
a strict rule is in particular an identity of real arithmetic, and it cannot
contradict an admitted rule such as associativity.

The theorem is the gate on `Atom.isStrict`: marking a rule strict that the
axioms do not prove makes this module fail to compile. In particular no rule
about ordinary fp32 division is strict (`div.full` is only known within its
error bound), and `a * 1 = a` is not, because no axiom puts the literal 1 on
the grid; both are admitted rows instead. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural FP.Guarded FP.ScalarArithmetic
open Classical
noncomputable section

/-- Every strict rule holds on guarded operands under every rounding. -/
theorem strict_of_axioms (r : Rounding) (atom : Atom) (strict : atom.isStrict = true)
    (a b c : Ext) (inputs : Inputs (guards r) a b c atom) (plans : Plans) :
    leftValue (algebraOf r plans) a b c atom = rightValue (algebraOf r plans) a b c atom := by
  cases atom <;> simp only [Atom.isStrict, Bool.false_eq_true] at strict
  all_goals
    simp only [Inputs, guards] at inputs
    obtain ⟨⟨a, -, rfl⟩, ⟨b, -, rfl⟩⟩ := inputs
    simp [leftValue, rightValue, FP.ScalarArithmetic.add, FP.ScalarArithmetic.mul, algebraOf,
      Rounding.apply, binaryExact, Ext.add, Ext.mul, _root_.add_comm, _root_.mul_comm]

/-- A rounding admits the table as soon as the rules that carry a two-gates
row hold for it: the strict ones are not hypotheses. -/
theorem admits_of_reported (r : Rounding)
    (reported : ∀ atom : Atom, atom.isStrict = false → atom.report?.isSome = true →
      ∀ a b c, Inputs (guards r) a b c atom → ∀ plans,
        leftValue (algebraOf r plans) a b c atom = rightValue (algebraOf r plans) a b c atom) :
    Admits r := by
  intro atom available a b c inputs plans
  by_cases strict : atom.isStrict = true
  · exact strict_of_axioms r atom strict a b c inputs plans
  · have notStrict : atom.isStrict = false := Bool.eq_false_iff.mpr strict
    refine reported atom notStrict ?_ a b c inputs plans
    simpa only [Atom.Available, notStrict, Bool.false_or] using available

/-- Every rounding gives a lawful algebra: the laws a derivation may use
without evidence (`Guarded.Lawful`) are consequences of the rounding axioms.
A certified step is stated over every lawful algebra, so it holds for every
rounding. -/
theorem lawful (r : Rounding) (plans : Plans) : Lawful (algebraOf r plans) (guards r) where
  add_comm a b ha hb := by
    obtain ⟨a, -, rfl⟩ := ha
    obtain ⟨b, -, rfl⟩ := hb
    simp [algebraOf, binaryExact, Ext.add, _root_.add_comm]
  mul_comm a b ha hb := by
    obtain ⟨a, -, rfl⟩ := ha
    obtain ⟨b, -, rfl⟩ := hb
    simp [algebraOf, binaryExact, Ext.mul, _root_.mul_comm]
  mul_comm_fp32 a b ha hb := by
    obtain ⟨a, -, rfl⟩ := ha
    obtain ⟨b, -, rfl⟩ := hb
    simp [algebraOf, binaryExact, Ext.mul, _root_.mul_comm]

end

#axiomsClean lawful
#axiomsClean strict_of_axioms
#axiomsClean admits_of_reported

end VeriTile.Bench.RoundedExt
