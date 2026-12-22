import VeriTile.Triton.Float.EvalOpR
import VeriTile.Meta.StatementAudit

/-! The mathematical projection of the true floating absolute-value node is
compatible with the historical Real comparison/subtraction expression.
This statement concerns `Ext`, not signed-zero or NaN bit behavior. -/
namespace VeriTile.Triton

private theorem absExt_projection (x : Ext) :
    x.abs =
      if ComparableDType.lt .real x (Ext.fin 0) then Ext.realSub (Ext.fin 0) x else x :=
  Ext.abs_eq_ite x

/-- The new abs node preserves the old mathematical meaning on every nonempty shape
and state, including infinities, NaN and failed operand evaluations. -/
theorem evalOp_abs_real_projection {n : Nat} {tail : TileShape} (a : Op .real (n :: tail)) (s : BlockState) :
    evalOp (.absFloat .real a) s =
      evalOp (.where (.lt .real .scalarR a (.const 0))
        (.sub .real .scalarL (.const 0) a) a) s := by
  conv_lhs => rw [evalOp.eq_def]
  cases h : evalOp a s with
  | none => simp [evalOp, FloatDType.toTileDType, h, Option.bind]
  | some v =>
    simp only [evalOp, FloatDType.toTileDType, h, Option.bind_none, Option.bind_some, bind, Option.bind]
    congr 1
    congr 1
    funext i
    exact absExt_projection (v.data i)

#axiomsClean evalOp_abs_real_projection
end VeriTile.Triton
