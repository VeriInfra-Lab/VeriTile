import VeriTile.Triton.Float.RewriteTactics
import VeriTile.Meta.StatementAudit

/-! A rule rewrites the body of a `while` loop under the guards of the
iterations that the loop reaches; the condition itself is not rewritten. -/
namespace FPWhileRewriteTests
open VeriTile Triton FP.Structural FP.ProfiledRewrite
open scoped VeriTile.Spec

private def x : Op .real [] := .ref .real [] "x"
private def one : Op .real [] := .const 1
private def positive : Op .bool [] := .gt .int .nil (.ref .int [] "i") (.constInt 0)
private def body (swapped : Bool) : List ComputeStmt :=
  [.assign .real [] "x" (.alg
    (if swapped then .add .real .nil one x else .add .real .nil x one)),
   .assign .int [] "i" (.alg (.sub .int .nil (.ref .int [] "i") (.constInt 1)))]
private def site : Site := .whileLoop [] positive (body false) (.add [] [] x one)
private def program (swapped : Bool) : Program where
  kernel := .mk [] [] [.whileLoop positive (body swapped)]
  domain := [site]

theorem while_equiv (R : FP.ScalarArithmetic.Rules) : program false ≡[R] program true := by
  split_equiv
  all_goals solve_fp

/-- info: FP assumptions used by while_equiv:
---
info:   add_commute -/
#guard_msgs in
#print_fp_assumptions while_equiv

set_option linter.unusedVariables false in
example (R : FP.ScalarArithmetic.Rules) : True := by
  -- No guard for the iterations.
  fail_if_success
    have : ({ program false with domain := [] } : Program) ≡[R]
        ({ program true with domain := [] } : Program) := by
      split_equiv
      all_goals solve_fp
  -- A guard for the first iteration alone.
  fail_if_success
    have : ({ program false with domain := [.add [] [] x one] } : Program) ≡[R]
        ({ program true with domain := [.add [] [] x one] } : Program) := by
      split_equiv
      all_goals solve_fp
  trivial

end FPWhileRewriteTests
