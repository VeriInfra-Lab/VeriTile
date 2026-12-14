import VeriTile.Triton.Float.ScalarArithmeticLaws
import VeriTile.Meta.StatementAudit

/-! Multiplication commutation for actual `.fp32` operands and output.
It is admitted through the `MUL-COMMUTE` row of the report, whose input,
computation and output are all fp32; the typed fragments are bound to that
row and carry their own validation premise.
-/
namespace VeriTile.Triton.FP.TypedScalarArithmetic
open Structural Guarded
open scoped VeriTile.Spec

def guards : List OperandGuard := [⟨"a", .finite⟩, ⟨"b", .finite⟩]
def lhs : GuardedFragment := ⟨guards,
  [.assign .fp32 [] "out" (.alg
    (.mul .fp32 .nil (.ref .fp32 [] "a") (.ref .fp32 [] "b")))], .fp32, some .fp32⟩
def rhs : GuardedFragment := ⟨guards,
  [.assign .fp32 [] "out" (.alg
    (.mul .fp32 .nil (.ref .fp32 [] "b") (.ref .fp32 [] "a")))], .fp32, some .fp32⟩

/-- The accepted `MUL-COMMUTE` row. -/
def row : ReportedScalarRule := ScalarArithmetic.report .mulCommute (by decide)

/-- The typed fragments bound to that row. -/
def entry : Spec.RuleEntry GuardedFragment := row.report.bind [lhs] [rhs]

structure Rules where
  scalar : ScalarArithmetic.Rules
  typedValidated : Spec.EvidenceValidated entry.rule entry.evidence

def Rules.assumptions (R : Rules) : Spec.Assumptions GuardedFragment :=
  R.scalar.assumptions ++ [entry]
instance : CoeOut Rules (Spec.Assumptions GuardedFragment) := ⟨Rules.assumptions⟩

theorem include_derivation {A B : Spec.Assumptions GuardedFragment}
    (subset : ∀ e ∈ A, e ∈ B) {left right : List GuardedFragment}
    (h : Spec.Derivation A left right) : Spec.Derivation B left right := by
  induction h with
  | refl code => exact .refl code
  | atom e he ha => exact .atom e (subset e he) ha
  | symm _ ih => exact .symm ih
  | trans _ _ ih₁ ih₂ => exact .trans ih₁ ih₂
  | frame pre post _ ih => exact .frame pre post ih

theorem scalar_models {α : Type} [Inhabited α] (R : Rules)
    (M : Algebra α) (D : Domain α) (hM : Models R.assumptions M D) :
    Models R.scalar.assumptions M D :=
  ⟨hM.1, fun lhs rhs h => hM.2 lhs rhs
    (include_derivation (fun _ member => List.mem_append_left _ member) h)⟩

/-- The typed commutation is the admitted entry. -/
theorem admitted (R : Rules) : Spec.Derivation R.assumptions [lhs] [rhs] :=
  .atom entry (List.mem_append_right _ (List.mem_singleton.mpr rfl))
    (row.report.admit _ _ R.typedValidated)

/-- The typed output is observed directly. No cast injectivity, real-channel
law, or desired whole-program equality is a premise. -/
theorem mul_comm_of {α : Type} [Inhabited α] {R : Spec.Assumptions GuardedFragment}
    (M : Algebra α) (D : Domain α) (hM : Models R M D)
    (derived : Spec.Derivation R [lhs] [rhs])
    (_s : State α) (a b : α) (ha : D .finite a) (hb : D .finite b) :
    M.binary (some .fp32) .fp32 .mul a b =
      M.binary (some .fp32) .fp32 .mul b a := by
  let t := ((wordBase M).setReg "a" .fp32 [] (fun _ => a)).setReg "b" .fp32 [] (fun _ => b)
  have ht : WordState M t :=
    wordBase_two M "a" "b" .fp32 .fp32 a b (wordValue_fp32 (hM.word ha))
      (wordValue_fp32 (hM.word hb))
  have hd : TypedScalarDomain D .fp32 guards t := by
    intro g hg
    simp only [guards, List.mem_cons, List.not_mem_nil, or_false] at hg
    rcases hg with rfl | rfl
    · exact ⟨fun _ => a, by simp [t, State.setReg], ha⟩
    · exact ⟨fun _ => b, by simp [t, State.setReg], hb⟩
  have h := hM.2 lhs rhs derived t ht hd hd
  simp only [lhs, rhs, run, step, evalExpr, evalOp_unfold,
    numeric, State.setReg_same, t] at h
  simp [scalarOutput, State.setReg, toFloat] at h
  exact congrFun h PUnit.unit

theorem mul_comm {α : Type} [Inhabited α] (R : Rules)
    (M : Algebra α) (D : Domain α) (hM : Models R.assumptions M D)
    (s : State α) (a b : α) (ha : D .finite a) (hb : D .finite b) :
    M.binary (some .fp32) .fp32 .mul a b =
      M.binary (some .fp32) .fp32 .mul b a :=
  mul_comm_of M D hM (admitted R) s a b ha hb

#axiomsClean admitted
#axiomsClean mul_comm_of
#axiomsClean mul_comm
#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Triton.FP.TypedScalarArithmetic
