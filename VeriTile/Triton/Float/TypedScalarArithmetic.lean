import VeriTile.Triton.Float.ScalarArithmeticLaws
import VeriTile.Meta.StatementAudit

/-! Strict multiplication commutation for actual `.fp32` operands and output.
The fixed software theory certifies this typed execution directly; no coherence
between `.real` and `.fp32` channels and no new experimental binding is assumed.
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

structure Rules where
  scalar : ScalarArithmetic.Rules

def Rules.assumptions (R : Rules) : Spec.Assumptions GuardedFragment :=
  R.scalar.assumptions
instance : CoeOut Rules (Spec.Assumptions GuardedFragment) := ⟨Rules.assumptions⟩

theorem include_derivation {A B : Spec.Assumptions GuardedFragment}
    (subset : ∀ e ∈ A, e ∈ B) {left right : List GuardedFragment}
    (h : Spec.Derivation A left right) : Spec.Derivation B left right := by
  induction h with
  | refl code => exact .refl code
  | atom e he ha => exact .atom e (subset e he) ha
  | strict certificate => exact .strict certificate
  | symm _ ih => exact .symm ih
  | trans _ _ ih₁ ih₂ => exact .trans ih₁ ih₂
  | frame pre post _ ih => exact .frame pre post ih

theorem scalar_models {α : Type} [Inhabited α] (R : Rules)
    (M : Algebra α) (D : Domain α) (hM : Models R.assumptions M D) :
    Models R.scalar.assumptions M D := hM

#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Triton.FP.TypedScalarArithmetic
