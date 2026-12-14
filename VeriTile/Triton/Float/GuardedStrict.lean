import VeriTile.Triton.Float.GuardedSemantics

/-! The statement theory of guarded floating-point fragments.

A derivation has no certified step: every numerical step is a rule of the
table, and a rule is free of evidence only when the rounding axioms prove it
(`Rounded.strict_of_axioms`). No software model of IEEE arithmetic certifies a
step, so a fact that holds only for IEEE rounding cannot enter a derivation
beside an admitted rule. -/
namespace VeriTile.Triton.FP.Guarded
open Structural

/-- This named instance is fixed in every guarded public program view; public
equivalence statements cannot substitute another theory. -/
instance fp32Theory : Spec.StatementTheory GuardedFragment where
  modelID := "VeriTile.rounded-real/no-certified-step"
  Certified := fun _ _ => False

end VeriTile.Triton.FP.Guarded
