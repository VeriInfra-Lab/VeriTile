import VeriTile.Triton.Core.Ast

/-! What the condition of a kernel looks like in its term (`Typing/Condition.lean`). -/

open Lean

namespace VeriTile.Triton

/-- Whether the types of a kernel are accepted for its constants, `accepted`. `P` says the same of the constants,
and `h` proves it. Only `P` is computed. -/
@[reducible] def typesAccepted (accepted P : Prop) [Decidable P] (_ : accepted ↔ P) : Bool := decide P

@[simp ↓] theorem typesAccepted_eq (accepted P : Prop) [Decidable P] (h : accepted ↔ P) : typesAccepted accepted P h = decide P := rfl

theorem typesAccepted_iff {accepted P : Prop} [Decidable P] {h : accepted ↔ P} : typesAccepted accepted P h = Bool.true ↔ accepted := by
  simp [h]

/-- The data of the kernel is long: only what it says is shown. -/
@[app_unexpander typesAccepted] def unexpandTypesAccepted : PrettyPrinter.Unexpander
  | `($f $_ $P $_) => `($f $P)
  | _ => throw ()

/-- A part of the condition of a kernel that the DSL found itself. It is not compared with `check`: `reason` says why. -/
@[reducible, simp] def conditionNotFromCheck (_reason : String) (s : ComputeStmt) : ComputeStmt := s

end VeriTile.Triton
