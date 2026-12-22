import VeriTile.Triton.Semantics

/-! Real pointwise rewrites. These use real arithmetic only and are never
imported by the FP equivalence specifications. -/
namespace VeriTile.Triton.MatrixRewrite
set_option maxHeartbeats 1600000

private theorem real_add_comm (a b : Ext) : Ext.realAdd a b = Ext.realAdd b a := by
  exact Ext.add_comm' a b

private theorem transfer (before after : List Stmt) (lhs rhs : Stmt) (s t : BlockState)
    (hs : ∀ u, stepStmt lhs u = stepStmt rhs u)
    (h : stepStmts (before ++ lhs :: after) s = some t) :
    stepStmts (before ++ rhs :: after) s = some t := by
  obtain ⟨u, hu, ht⟩ := stepStmts.append_some_iff.mp h
  apply stepStmts.append_some_iff.mpr
  refine ⟨u, hu, ?_⟩
  simpa only [stepStmts, hs u] using ht

private theorem eval_add (a b : Op .real [S, D]) (s : BlockState) :
    evalOp (.add .real (.consSame (.consSame .nil)) a b) s =
      ((evalOp a s).bind fun va => (evalOp b s).bind fun vb =>
        some (Tile.bop Ext.realAdd (.consSame (.consSame .nil)) va vb)) := by
  simp only [evalOp_add]
  rfl

private theorem eval_div (a : Op .real [S, D]) (tau : ℝ) (s : BlockState) :
    evalOp (.div .real .scalarR a (.const tau)) s =
      ((evalOp a s).bind fun va =>
        some (Tile.bop Ext.realDiv .scalarR va (Tile.scalar (tau : Ext)))) := by
  simp only [evalOp_div, evalOp_const]
  rfl

private theorem eval_mul_rcp (a : Op .real [S, D]) (tau : ℝ) (s : BlockState) :
    evalOp (.mul .real .scalarR a (.div .real .nil (.const 1) (.const tau))) s =
      ((evalOp a s).bind fun va =>
        some (Tile.bop Ext.realMul .scalarR va
          (Tile.scalar (Ext.realDiv (Ext.fin 1) (Ext.fin tau))))) := by
  simp only [evalOp_mul, evalOp_div, evalOp_const]
  rfl

theorem add_commute (before after : List Stmt) (out : String)
    (a b : Op .real [S, D]) (s t : BlockState)
    (h : stepStmts (before ++ .assign .real [S, D] out
      (.add .real (.consSame (.consSame .nil)) a b) :: after) s = some t) :
    stepStmts (before ++ .assign .real [S, D] out
      (.add .real (.consSame (.consSame .nil)) b a) :: after) s = some t := by
  apply transfer before after _ _ s t (fun u => ?_) h
  simp only [stepStmt, eval_add]
  cases ha : evalOp a u <;> cases hb : evalOp b u
  all_goals simp only [Option.bind_none, Option.bind_some]
  rename_i va vb
  congr 2
  ext i
  exact real_add_comm _ _

theorem div_mul_rcp (before after : List Stmt) (out : String)
    (a : Op .real [S, D]) (tau : ℝ) (s t : BlockState)
    (h : stepStmts (before ++ .assign .real [S, D] out
      (.div .real .scalarR a (.const tau)) :: after) s = some t) :
    stepStmts (before ++ .assign .real [S, D] out
      (.mul .real .scalarR a (.div .real .nil (.const 1) (.const tau))) :: after) s = some t := by
  apply transfer before after _ _ s t (fun u => ?_) h
  simp only [stepStmt, eval_div, eval_mul_rcp]
  cases ha : evalOp a u
  · rfl
  rename_i va
  simp only [Option.bind_some]
  congr 2
  ext i
  exact Ext.realDiv_eq_mul_rcp _ _

end VeriTile.Triton.MatrixRewrite
