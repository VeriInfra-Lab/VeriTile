import VeriTile.Triton.DSL
import VeriTile.Triton.Semantics.Integer
import VeriTile.Triton.Semantics.Step
import VeriTile.Triton.Float.Integer
import VeriTile.Meta.StatementAudit

/-! Runtime integer `//` and `%` use C truncation. The tests exercise the
frontend, both execution interfaces, signs, broadcast and missing registers.
One kernel, in the internal form, takes constexpr arithmetic as a Lean term.
All integers here are mathematical Int. A zero divisor has no value, and the
kernel states that the least int32 value divided by -1 has none either; `exec`
keeps that quotient. No floating rule is assumed. -/
namespace RuntimeIntegerDivisionTests
open VeriTile.Triton

/-- A signed divisor, which exists only when nonzero. -/
abbrev nonzero (d : Op .int []) : Op .int [] := .intRequire (.ne .int .nil d (.constInt 0)) d

/-- A quotient that the type holds. -/
abbrev inInt32 (q : Op .int []) : Op .int [] := .intFit ⟨IntType.i32, FitKind.undefined⟩ q

def runtime (x y : Int) : ComputeKernel := triton {
  numerator = x
  denominator = y
  quotient = numerator // denominator
  remainder = numerator % denominator
}

theorem runtime_lowering (x y : Int) : (runtime x y).surfaceBody = [
    .assign .int [] "numerator" (.alg (.intFit ⟨IntType.i32, FitKind.undefined⟩ (.constInt x))),
    .assign .int [] "denominator" (.alg (.intFit ⟨IntType.i32, FitKind.undefined⟩ (.constInt y))),
    .assign .int [] "quotient" (.alg (inInt32 (Op.truncDiv .nil
      (.ref .int [] "numerator") (nonzero (.ref .int [] "denominator"))))),
    .assign .int [] "remainder" (.alg (.intRequire
      (.ge .int .nil
        (inInt32 (Op.truncDiv .nil (.ref .int [] "numerator") (.ref .int [] "denominator")))
        (Op.truncDiv .nil (.ref .int [] "numerator") (.ref .int [] "denominator")))
      (Op.truncMod .nil
        (.ref .int [] "numerator") (nonzero (.ref .int [] "denominator")))))] := rfl

noncomputable def realResults (k : ComputeKernel) (s : BlockState) :=
  (k.toAlgorithm?.toOption.bind (fun a => VeriTile.Triton.exec a s)).map
    (fun t => (t.regs .int [] "quotient", t.regs .int [] "remainder"))

theorem real_runtime (x y : Int) (hy : y ≠ 0) (s : BlockState) :
    realResults (runtime x y) s =
      some (some (Tile.scalar (x.tdiv y)), some (Tile.scalar (x.tmod y))) := by
  simp only [shapes, realResults, runtime, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, Except.toOption, bind, Option.bind_some, VeriTile.Triton.exec]
  simp only [stepStmts, stepStmt, evalOp, eval_truncDiv, eval_truncMod]
  simp [BlockState.setReg, Tile.bop, Tile.scalar, -Tile.scalar_eta,
    TileShape.allIndices, Tile.cop, ComparableDType.ne, hy]

noncomputable def fpResults {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (k : ComputeKernel) (s : FP.Structural.State α) :=
  (FP.Structural.exec M k s).map
    (fun t => (t.regs .int [] "quotient", t.regs .int [] "remainder"))

theorem eval_inInt32 {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) [M.ExactInt]
    (p : Option ComputeDType) (q : Op .int []) (s : FP.Structural.State α) :
    FP.Structural.evalOp M p (inInt32 q) s = FP.Structural.evalOp M p q s := by
  simp [FP.Structural.evalOp]

theorem eval_intRequire {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (p : Option ComputeDType) (c : Op .bool []) (q : Op .int []) (s : FP.Structural.State α) :
    FP.Structural.evalOp M p (.intRequire c q) s = (do
      let c ← FP.Structural.evalOp M p c s
      let q ← FP.Structural.evalOp M p q s
      if c PUnit.unit then some q else none) := by
  simp [FP.Structural.evalOp]

/-- `exec` keeps the quotient, which is itself. -/
theorem eval_fits {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) [M.ExactInt]
    (p : Option ComputeDType) (q : Op .int []) (s : FP.Structural.State α) :
    FP.Structural.evalOp M p (.ge .int .nil (inInt32 q) q) s =
      (FP.Structural.evalOp M p q s).map fun _ _ => Bool.true := by
  cases h : FP.Structural.evalOp M p q s <;> simp [FP.Structural.evalOp, FP.Structural.numericLe, h]
  funext i
  exact decide_eq_true (Int.le_refl _)

theorem fp_runtime {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) [M.ExactInt]
    (x y : Int) (hy : y ≠ 0) (s : FP.Structural.State α) :
    fpResults M (runtime x y) s =
      some (some (fun _ => x.tdiv y), some (fun _ => x.tmod y)) := by
  simp only [shapes, fpResults, runtime, FP.Structural.exec, FP.Structural.run,
    FP.Structural.step, FP.Structural.evalExpr, eval_fits, eval_inInt32, eval_intRequire,
    FP.Structural.eval_truncDiv, FP.Structural.eval_truncMod]
  simp [FP.Structural.evalOp, FP.Structural.State.setReg, FP.Structural.numericEq,
    FP.Structural.bop, hy]
  constructor <;> rfl

theorem negative_dividend (s : BlockState) :
    realResults (runtime (-7) 3) s =
      some (some (Tile.scalar (-2)), some (Tile.scalar (-1))) := by
  exact real_runtime (-7) 3 (by decide) s

theorem negative_divisor (s : BlockState) :
    realResults (runtime 7 (-3)) s =
      some (some (Tile.scalar (-2)), some (Tile.scalar 1)) := by
  exact real_runtime 7 (-3) (by decide) s

theorem both_negative (s : BlockState) :
    realResults (runtime (-7) (-3)) s =
      some (some (Tile.scalar 2), some (Tile.scalar (-1))) := by
  exact real_runtime (-7) (-3) (by decide) s

theorem exact_multiple (s : BlockState) :
    realResults (runtime (-6) 3) s =
      some (some (Tile.scalar (-2)), some (Tile.scalar 0)) := by
  exact real_runtime (-6) 3 (by decide) s

def constexpr : ComputeKernel := lowered_triton {
  quotient = $((Int.fdiv (-7) 3 : Int))
  remainder = $((Int.fmod (-7) 3 : Int))
}

theorem constexpr_floor_lowering : constexpr.surfaceBody = [
    .assign .int [] "quotient" (.alg (.intFit ⟨IntType.i32, FitKind.undefined⟩ (.constInt (-3)))),
    .assign .int [] "remainder" (.alg (.intFit ⟨IntType.i32, FitKind.undefined⟩ (.constInt 2)))] := rfl

-- Signed context propagates through the quotient to the subtraction.
def windowBound : ComputeKernel := triton {
  quotient = ((tl.program_id(0) - 7) // 3) + 0
}

theorem signed_context_lowering : windowBound.surfaceBody = [
    .assign .int [] "quotient" (.alg (.intFit IntType.i32 (.add .int .nil
      (Op.truncDiv .nil
        (.intFit IntType.i32 (.sub .int .nil (.castNatToInt (.programId 0)) (.castNatToInt (.constNat 7))))
        (.constInt 3))
      (.constInt 0))))] := rfl

def natural : ComputeKernel := triton {
  quotient = tl.program_id(0) // 3
  remainder = tl.program_id(0) % 3
}

theorem natural_lowering_unchanged : natural.surfaceBody = [
    .assign .nat [] "quotient" (.alg (.floorDiv .nat .nil (.programId 0) (.constNat 3))),
    .assign .nat [] "remainder" (.alg (.mod .nat .nil (.programId 0) (.constNat 3)))] := rfl

/-- Existing execution proofs unfold the interpreter directly. Transparent AST
constructors must preserve that path, without needing new integer lemmas. -/
theorem natural_execution_unfolds {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) [M.ExactInt]
    (s : FP.Structural.State α) :
    (FP.Structural.exec M natural s).map
      (fun t => (t.regs .nat [] "quotient", t.regs .nat [] "remainder")) =
      some (some (fun _ => s.pids 0 / 3), some (fun _ => s.pids 0 % 3)) := by
  simp [natural, FP.Structural.exec, FP.Structural.run, FP.Structural.step,
    FP.Structural.evalExpr, FP.Structural.evalOp_unfold,
    FP.Structural.State.setReg, FP.Structural.integralFloorDiv, FP.Structural.integralMod]
  constructor <;> rfl

theorem signed_execution_unfolds {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) [M.ExactInt]
    (s : FP.Structural.State α) :
    fpResults M (runtime (-7) 3) s =
      some (some (fun _ => (-2 : Int)), some (fun _ => (-1 : Int))) := by
  simp [fpResults, runtime, FP.Structural.exec, FP.Structural.run, FP.Structural.step,
    FP.Structural.evalExpr, FP.Structural.evalOp_unfold, FP.Structural.State.setReg,
    FP.Structural.numeric, FP.Structural.numericLt, FP.Structural.numericLe, FP.Structural.integralFloorDiv,
    FP.Structural.bop, FP.Structural.numericEq, TileShape.allIndices]
  funext i
  cases i
  rfl

theorem broadcast_values {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) [M.ExactInt]
    (p : Option ComputeDType) (s : FP.Structural.State α) (n : Nat) (y : Int)
    (x : FP.Structural.Values α .int [n]) (h : s.regs .int [n] "x" = some x) :
    FP.Structural.evalOp M p
      (Op.truncDiv .scalarR (.ref .int [n] "x") (.constInt y)) s =
        some (fun i => (x i).tdiv y) ∧
    FP.Structural.evalOp M p
      (Op.truncMod .scalarR (.ref .int [n] "x") (.constInt y)) s =
        some (fun i => (x i).tmod y) := by
  rw [FP.Structural.eval_truncDiv, FP.Structural.eval_truncMod]
  simp [FP.Structural.evalOp, h]
  constructor <;> rfl

theorem missing_operand {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) [M.ExactInt]
    (p : Option ComputeDType) (s : FP.Structural.State α)
    (h : s.regs .int [] "missing" = none) :
    FP.Structural.evalOp M p
      (Op.truncDiv .nil (.ref .int [] "missing") (.constInt 3)) s = none ∧
    FP.Structural.evalOp M p
      (Op.truncMod .nil (.constInt (-7)) (.ref .int [] "missing")) s = none := by
  rw [FP.Structural.eval_truncDiv, FP.Structural.eval_truncMod]
  simp [FP.Structural.evalOp, h]

#guard_msgs (drop info) in
#auditModuleAxioms
end RuntimeIntegerDivisionTests
