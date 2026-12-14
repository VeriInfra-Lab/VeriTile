import VeriTile.Triton.Float.GuardedSemantics
import VeriTile.Triton.Float.StrictBackend
import Mathlib.Data.List.Forall2

/-! A step of a derivation that needs no evidence.

Such a step must hold for every legal rounding, so it is stated over every
algebra that satisfies `Lawful`: the laws the rounding axioms prove
(`Rounded.lawful`). A software model of IEEE arithmetic is one such algebra
(`lawful_strict`) and nothing more: a fact that holds only for IEEE rounding,
such as a large number absorbing a small one, is not a certificate, and so
cannot be combined with an admitted rule such as associativity. -/
namespace VeriTile.Triton.FP.Guarded
open Structural

def strictDomain : Domain (FP.Value .fp32)
  | .finite, x => x.toRat?.isSome = true
  | .nonzero, x => ∃ q, x.toRat? = some q ∧ q ≠ 0
  | .positive, x => ∃ q, x.toRat? = some q ∧ 0 < q

/-- The laws of fp32 arithmetic that hold for every rounding: each operation
is its exact function followed by one rounding, and the exact `+` and `*`
commute. -/
structure Lawful {α : Type} (M : Algebra α) (D : Domain α) : Prop where
  add_comm : ∀ a b, D .finite a → D .finite b →
    M.binary (some .fp32) .real .add a b = M.binary (some .fp32) .real .add b a
  mul_comm : ∀ a b, D .finite a → D .finite b →
    M.binary (some .fp32) .real .mul a b = M.binary (some .fp32) .real .mul b a
  mul_comm_fp32 : ∀ a b, D .finite a → D .finite b →
    M.binary (some .fp32) .fp32 .mul a b = M.binary (some .fp32) .fp32 .mul b a

/-- Preserve guards, channel and default precision, then compare the scalar
observations of the two fragments, including failure, in every lawful
algebra. -/
def StrictFragmentSound (lhs rhs : GuardedFragment) : Prop :=
  (lhs.dtype, lhs.guards, lhs.defaultPrecision) =
    (rhs.dtype, rhs.guards, rhs.defaultPrecision) ∧
  ∀ (α : Type) [Inhabited α] (M : Algebra α) (D : Domain α), Lawful M D →
    ∀ s : State α, TypedScalarDomain D lhs.dtype lhs.guards s →
    (run (fragmentAlgebra lhs M) lhs.code s).map
        (fun t => scalarOutput lhs.dtype t) =
      (run (fragmentAlgebra rhs M) rhs.code s).map
        (fun t => scalarOutput rhs.dtype t)

theorem StrictFragmentSound.refl (f : GuardedFragment) : StrictFragmentSound f f :=
  ⟨rfl, fun _ _ _ _ _ _ _ => rfl⟩

theorem StrictFragmentSound.symm {lhs rhs : GuardedFragment}
    (h : StrictFragmentSound lhs rhs) : StrictFragmentSound rhs lhs := by
  refine ⟨h.1.symm, fun α _ M D law s hd => ?_⟩
  have dtype : lhs.dtype = rhs.dtype := congrArg Prod.fst h.1
  have guards : lhs.guards = rhs.guards := congrArg (fun p => p.2.1) h.1
  exact (h.2 α M D law s (by simpa only [dtype, guards] using hd)).symm

theorem StrictFragmentSound.trans {lhs middle rhs : GuardedFragment}
    (h₁ : StrictFragmentSound lhs middle) (h₂ : StrictFragmentSound middle rhs) :
    StrictFragmentSound lhs rhs := by
  refine ⟨h₁.1.trans h₂.1, fun α _ M D law s hd => ?_⟩
  have dtype : lhs.dtype = middle.dtype := congrArg Prod.fst h₁.1
  have guards : lhs.guards = middle.guards := congrArg (fun p => p.2.1) h₁.1
  exact (h₁.2 α M D law s hd).trans (h₂.2 α M D law s (by simpa only [← dtype, ← guards] using hd))

/-- This named instance is fixed in every guarded public program view and in
`Models`; public equivalence statements cannot substitute another theory. -/
instance fp32Theory : Spec.StatementTheory GuardedFragment where
  modelID := "VeriTile.rounded-real/laws-of-every-rounding"
  Certified := List.Forall₂ StrictFragmentSound

theorem strict_derivation (R : Spec.Assumptions GuardedFragment)
    {lhs rhs : GuardedFragment} (certificate : StrictFragmentSound lhs rhs) :
    @Spec.Derivation GuardedFragment fp32Theory R [lhs] [rhs] :=
  .strict (.cons certificate .nil)

/-- With no empirical atoms, every derived list equality still has an actual
execution certificate in the fixed software profile. -/
theorem certified_of_empty {lhs rhs : List GuardedFragment}
    (h : @Spec.Derivation GuardedFragment fp32Theory [] lhs rhs) :
    List.Forall₂ StrictFragmentSound lhs rhs := by
  have reflexive (xs : List GuardedFragment) : List.Forall₂ StrictFragmentSound xs xs := by
    induction xs with
    | nil => exact .nil
    | cons x xs ih => exact .cons (StrictFragmentSound.refl x) ih
  have chain {xs ys zs : List GuardedFragment}
      (h₁ : List.Forall₂ StrictFragmentSound xs ys)
      (h₂ : List.Forall₂ StrictFragmentSound ys zs) :
      List.Forall₂ StrictFragmentSound xs zs := by
    induction h₁ generalizing zs with
    | nil => exact h₂
    | cons head _ ih =>
      cases h₂ with
      | cons head' tail => exact .cons (head.trans head') (ih tail)
  induction h with
  | refl xs => exact reflexive xs
  | atom e he _ => simp at he
  | symm _ ih => exact ih.flip.imp (fun _ _ sound => StrictFragmentSound.symm sound)
  | trans _ _ ih₁ ih₂ => exact chain ih₁ ih₂
  | frame pre post _ ih =>
    exact List.rel_append (List.rel_append (reflexive pre) ih) (reflexive post)
  | strict certificate => exact certificate

/-- The software IEEE profile is one lawful algebra. It is a model of the
laws, not a source of further ones. -/
theorem lawful_strict (rest : Algebra (FP.Value .fp32)) :
    Lawful (Software.strictFP32 rest) strictDomain where
  add_comm a b _ _ := by
    simp [Software.strictFP32, Software.scalarFP32, Software.fp32Context,
      ScalarOpsLaws.add_comm .ieeeValue a b]
  mul_comm a b _ _ := by
    simp [Software.strictFP32, Software.scalarFP32, Software.fp32Context,
      ScalarOpsLaws.mul_comm .ieeeValue a b]
  mul_comm_fp32 a b _ _ := by
    simp [Software.strictFP32, Software.scalarFP32, Software.fp32Context,
      ScalarOpsLaws.mul_comm .ieeeValue a b]

end VeriTile.Triton.FP.Guarded
