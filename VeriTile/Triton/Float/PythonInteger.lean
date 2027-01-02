import VeriTile.Triton.Core.PythonInteger
import VeriTile.Triton.Semantics.EvalOp
import VeriTile.Triton.Float.EvalOpR
import VeriTile.Meta.StatementAudit

/-! `Op.pythonDiv` and `Op.pythonMod` compute `Int.fdiv` and `Int.fmod`, in the
exact evaluator and in every machine model. -/
namespace VeriTile.Triton

theorem IntegerExpr.fdiv_formula (x y : Int) :
    (if y < 0 then (0 - x) / (0 - y) else x / y) = x.fdiv y := by
  by_cases h : y < 0
  · rw [ite_eq_left h, zero_sub, zero_sub, ← Int.fdiv_eq_ediv_of_nonneg _ (by omega), Int.neg_fdiv_neg]
  · rw [ite_eq_right h, Int.fdiv_eq_ediv_of_nonneg _ (by omega)]

theorem eval_pythonDiv (a b : Op .int []) (s : BlockState) (x y : Int)
    (ha : evalOp a s = some (Tile.scalar x)) (hb : evalOp b s = some (Tile.scalar y)) :
    evalOp (Op.pythonDiv a b) s = some (Tile.scalar (x.fdiv y)) := by
  rw [← IntegerExpr.fdiv_formula x y]
  by_cases h : y < 0 <;>
    simp only [Op.pythonDiv, evalOp, ha, hb, h, bind, pure, Option.bind_some, Tile.scalar, Tile.bop, Tile.cop,
      NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt, decide_true, decide_false, ite_true,
      ite_false, Bool.false_eq_true]

theorem eval_pythonMod (a b : Op .int []) (s : BlockState) (x y : Int)
    (ha : evalOp a s = some (Tile.scalar x)) (hb : evalOp b s = some (Tile.scalar y)) :
    evalOp (Op.pythonMod a b) s = some (Tile.scalar (x.fmod y)) := by
  simp only [Op.pythonMod, evalOp, eval_pythonDiv a b s x y ha hb, ha, hb, bind, Option.bind_some,
    Tile.scalar, Tile.bop, NumericDType.sub, NumericDType.mul, Int.fmod_def]

theorem evalOpR_pythonDiv (R : MachineModel) (a b : Op .int []) (s : BlockState) (x y : Int)
    (ha : evalOpR R a s = some (Tile.scalar x)) (hb : evalOpR R b s = some (Tile.scalar y)) :
    evalOpR R (Op.pythonDiv a b) s = some (Tile.scalar (x.fdiv y)) := by
  rw [← IntegerExpr.fdiv_formula x y]
  by_cases h : y < 0 <;>
    simp only [Op.pythonDiv, evalOpR, ha, hb, h, bind, pure, Option.bind_some, Tile.scalar, Tile.bop, Tile.cop,
      NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt, decide_true, decide_false, ite_true,
      ite_false, Bool.false_eq_true]

theorem evalOpR_pythonMod (R : MachineModel) (a b : Op .int []) (s : BlockState) (x y : Int)
    (ha : evalOpR R a s = some (Tile.scalar x)) (hb : evalOpR R b s = some (Tile.scalar y)) :
    evalOpR R (Op.pythonMod a b) s = some (Tile.scalar (x.fmod y)) := by
  simp only [Op.pythonMod, evalOpR, evalOpR_pythonDiv R a b s x y ha hb, ha, hb, bind, Option.bind_some,
    Tile.scalar, Tile.bop, NumericDType.sub, NumericDType.mul, Int.fmod_def]

#axiomsClean eval_pythonDiv
#axiomsClean eval_pythonMod
#axiomsClean evalOpR_pythonDiv
#axiomsClean evalOpR_pythonMod
end VeriTile.Triton
