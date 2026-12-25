import VeriTile.Triton.Float.Structural
import VeriTile.Meta.StatementAudit

/-! Pointer decrement is discrete address arithmetic. It preserves the region,
broadcasts the stride and propagates missing registers; no FP atom is used.
A pointer carries a signed offset: stepping below its tensor gives a pointer
value, as in Triton, and only an access through it checks the address. -/
namespace FPReversePointerTests
open VeriTile.Triton FP.Structural
variable {α : Type} [Inhabited α]

private def pointers : Op .ptr [4] :=
  .ptrAdd .scalarL (.ptrBase ("data" : RegionName)) (.add .nat .scalarR (.arange 4) (.constNat 64))

theorem two_reverse_steps (M : Algebra α) (p : Option ComputeDType) (s : State α) :
    FP.Structural.evalOp M p
      (.ptrSub .scalarR (.ptrSub .scalarR pointers (.constNat 16)) (.constNat 16)) s =
      some (fun i : TileIndex [4] => (("data" : RegionName), ((32 + i.1.val : Nat) : Int))) := by
  simp only [evalOp_unfold, pointers, Option.bind, bind, pure, bop, numeric, Region.cast]
  congr 1
  funext i
  dsimp [bop, Broadcast.leftIndex, Broadcast.rightIndex]
  congr 1
  omega

/-- Stepping below the tensor keeps the exact signed offset. -/
theorem offset_below_tensor (M : Algebra α) (s : State α) :
    FP.Structural.evalOp M none (.ptrSub .nil (.ptrBase ("data" : RegionName)) (.constNat 16)) s =
      some (fun _ => (("data" : RegionName), (-16 : Int))) := rfl

theorem missing_pointer_fails (M : Algebra α) (s : State α)
    (h : s.regs .ptr [4] "p" = none) :
    FP.Structural.evalOp M none
      (.ptrSub .scalarR (.ref .ptr [4] "p") (.constNat 16)) s = none := by
  simp [FP.Structural.evalOp, h]

theorem missing_stride_fails (M : Algebra α) (s : State α)
    (h : s.regs .nat [] "stride" = none) :
    FP.Structural.evalOp M none (.ptrSub .scalarR pointers (.ref .nat [] "stride")) s = none := by
  simp [FP.Structural.evalOp, pointers, h]

#guard_msgs (drop info) in
#auditModuleAxioms
end FPReversePointerTests
