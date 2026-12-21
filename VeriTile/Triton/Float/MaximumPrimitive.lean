import VeriTile.Triton.Float.Structural
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Semantics.EvalOp
import VeriTile.Triton.Float.EvalOpR
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton

/-- The old mathematical maximum is the real projection of the floating
primitive. This lemma is deliberately about the mathematical interpreter;
it imposes no comparison/select law on an arbitrary floating backend. -/
theorem evalOp_maximumFloat_real (bc : Broadcast a b out)
    (x : Op .real a) (y : Op .real b) (s : BlockState) :
    evalOp (.maximumFloat .real bc x y) s = evalOp (.max2 bc x y) s := by
  simp only [evalOp, FloatDType.toExt, FloatDType.ofExt]
  rfl

/-- All physical floating formats project to the same real maximum, retaining
both operand projections and their broadcasting. -/
theorem eraseDType_maximumFloat (dtype : FloatDType) (bc : Broadcast a b out)
    (x : Op dtype.toTileDType a) (y : Op dtype.toTileDType b) :
    HEq (Op.maximumFloat dtype bc x y).eraseDType
      (Op.max2 bc
        (cast (congrArg (fun d => Op d a) (eraseDType_float dtype)) x.eraseDType)
        (cast (congrArg (fun d => Op d b) (eraseDType_float dtype)) y.eraseDType)) := by
  cases dtype <;> rw [Op.eraseDType.eq_def] <;> rfl

/-- Compatibility with the former mathematical comparison/select lowering.
The right operand must hold no NaN: the selection would keep it, and the
maximum ignores it. -/
theorem evalOp_maximumFloat_real_select (bc : Broadcast a b out)
    (x : Op .real a) (y : Op .real b) (s : BlockState)
    (hy : ∀ vy, evalOp y s = some vy → ∀ i, vy.data i ≠ Ext.nan) :
    evalOp (.maximumFloat .real bc x y) s =
      evalOp (.where (.gt .real bc x y)
        (.remap out (Broadcast.leftIndex bc) x)
        (.remap out (Broadcast.rightIndex bc) y)) s := by
  rw [evalOp_maximumFloat_real]
  cases hx : evalOp x s with
  | none => simp [evalOp, hx]
  | some vx =>
      cases hyv : evalOp y s with
      | none => simp [evalOp, hx, hyv]
      | some vy =>
          simp only [evalOp, hx, hyv, Option.bind_some, bind, Option.bind, Tile.bop, Tile.cop,
            Tile.select, Tile.remap, ComparableDType.gt]
          congr 1
          congr 1
          funext i
          exact Ext.max_eq_ite_lt (hy vy hyv _)


/-- The rounding-model interpreter has the same mathematical max projection;
its operand evaluation still uses the supplied rounding model. -/
theorem evalOpR_maximumFloat_real (R : MachineModel) (bc : Broadcast a b out)
    (x : Op .real a) (y : Op .real b) (s : BlockState) :
    evalOpR R (.maximumFloat .real bc x y) s = evalOpR R (.max2 bc x y) s := by
  simp only [evalOpR, FloatDType.toExt, FloatDType.ofExt]
  rfl

/-- Compatibility with the former mathematical comparison/select lowering.
The right operand must hold no NaN. -/
theorem evalOpR_maximumFloat_real_select (R : MachineModel) (bc : Broadcast a b out)
    (x : Op .real a) (y : Op .real b) (s : BlockState)
    (hy : ∀ vy, evalOpR R y s = some vy → ∀ i, vy.data i ≠ Ext.nan) :
    evalOpR R (.maximumFloat .real bc x y) s =
      evalOpR R (.where (.gt .real bc x y)
        (.remap out (Broadcast.leftIndex bc) x)
        (.remap out (Broadcast.rightIndex bc) y)) s := by
  rw [evalOpR_maximumFloat_real]
  cases hx : evalOpR R x s with
  | none => simp [evalOpR, hx]
  | some vx =>
      cases hyv : evalOpR R y s with
      | none => simp [evalOpR, hx, hyv]
      | some vy =>
          simp only [evalOpR, hx, hyv, Option.bind_some, bind, Option.bind, Tile.bop, Tile.cop,
            Tile.select, Tile.remap, ComparableDType.gt]
          congr 1
          congr 1
          funext i
          exact Ext.max_eq_ite_lt (hy vy hyv _)


namespace FP.Structural
/-- The floating interpretation passes the actual dtype and precision to
`floatMaximum`: the backend maximum at that type, or at bf16 and fp16 the fp32
maximum between two casts. Neither ordering nor finiteness is a premise. -/
theorem evalOp_maximumFloat {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (dtype : FloatDType) (bc : Broadcast a b out)
    (x : Op dtype.toTileDType a) (y : Op dtype.toTileDType b) (s : State α) :
    evalOp M p (.maximumFloat dtype bc x y) s = (do
      let vx ← evalOp M p x s
      let vy ← evalOp M p y s
      pure (bop (fun u v => ofFloat dtype (floatMaximum M p dtype
        (toFloat dtype u) (toFloat dtype v))) bc vx vy)) := by
  rw [evalOp_unfold]
end FP.Structural

#axiomsClean evalOp_maximumFloat_real
#axiomsClean eraseDType_maximumFloat
#axiomsClean evalOp_maximumFloat_real_select
#axiomsClean evalOpR_maximumFloat_real
#axiomsClean evalOpR_maximumFloat_real_select
#axiomsClean FP.Structural.evalOp_maximumFloat
end VeriTile.Triton
