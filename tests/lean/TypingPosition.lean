import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-! The types of the walk at the places where the lowering is (`DSL/Typing/Position.lean`), and the
comparison with the types that the lowering guesses (`DSL/Typing/Report.lean`). -/

open Lean VeriTile.Triton VeriTile.Triton.DSL

namespace VeriTile.Tests.TypingPosition
open Types Walk

private def held (type : TTy) : Family Slot := .one (.held { type, constexpr := Bool.true })

/-- A kernel with the pointers `X : *fp32`, `D : *fp64`, `I : *i32`, a run-time integer `r` and a constant `A`. -/
private def start : Walk.Position :=
  let a : TTy := .py (.int (.unknown (.name `A .natural)))
  .start {} [(`X, held (.ptr .fp32)), (`D, held (.ptr .fp64)), (`I, held (.ptr .int32)), (`r, held (.tensor .int32)), (`A, held a)] []

/-- What `typeOf` answers for `e`, the types of all cases in the order of their names. -/
private def answer (p : Position?) (e : TSyntax `tritonExpr) : String :=
  match do (← p).typeOf e with
  | .error reason => "no answer: " ++ reason
  | .ok types =>
      let texts := types.results.map fun
        | .ok type => type.describe
        | .error failure => "error: " ++ failure.error.message
      " | ".intercalate (texts.qsort (· < ·)).toList

private def after (p : Position?) (st : TSyntax `tritonStmt) (written : List Name) : Position? := do
  (← p).visit st written |>.after

private def expect (p : Position?) (e : TSyntax `tritonExpr) (types : String) : MacroM Unit := do
  let found := answer p e
  unless found == types do Macro.throwError s!"{e.raw.reprint.getD ""}: {found}, not {types}"

-- The two values of a choice, for each value of the condition.
run_cmd Elab.Command.liftTermElabM <| Elab.liftMacroM do
  let p := after (.ok start) (← `(tritonStmt| x = tl.load(X))) [`x]
  expect p (← `(tritonExpr| tl.load(I) * r if A > 1 else tl.load(X))) "fp32 | int32"
  expect p (← `(tritonExpr| 1e-50 if A > 1 else x / 3)) "fp32 | the Python float 1e-50"
  let p := after p (← `(tritonStmt| b0 = -float("inf"))) [`b0]
  expect p (← `(tritonExpr| b0)) "fp32"
  expect p (← `(tritonExpr| x if x > b0 else b0)) "fp32"

-- The `dtype=` that the lowering writes on a load does not count.
run_cmd Elab.Command.liftTermElabM <| Elab.liftMacroM do
  expect (.ok start) (← `(tritonExpr| tl.load(X, dtype=tl.float32) + 1)) "fp32"
  expect (.ok start) (← `(tritonExpr| tl.load(X, dtype=tl.int32))) "fp32"

-- Nor do a condition of the kernel and the form in which the lowering converts a number.
run_cmd Elab.Command.liftTermElabM <| Elab.liftMacroM do
  let p := after (.ok start) (← `(tritonStmt| for i in range(0, 4) { tl.__required(A > 1) x = i })) [`i, `x]
  expect p (← `(tritonExpr| r)) "int32"
  expect p (← `(tritonExpr| (1).to(tl.int64))) "int64"

-- In an arm the condition is known, and after the `if` it is not.
run_cmd Elab.Command.liftTermElabM <| Elab.liftMacroM do
  let st ← `(tritonStmt| if A > 1 { y = tl.load(I) } else { y = tl.load(X) })
  let visited := start.visit st [`y]
  let first := start.suite visited st.raw (Visited.arm Bool.true)
  let choice ← `(tritonExpr| tl.load(I) if A > 1 else tl.load(X))
  expect first choice "int32"
  expect (start.suite visited st.raw (Visited.arm Bool.false)) choice "fp32"
  expect (start.under (← `(tritonExpr| A > 1)) Bool.false) choice "fp32"
  expect first (← `(tritonExpr| y)) "no answer: the walk has an error here: `y` is not defined"
  expect visited.after (← `(tritonExpr| y)) "fp32 | int32"
  expect visited.after choice "fp32 | int32"

-- In a loop the types are those of the body, also of a loop in it.
run_cmd Elab.Command.liftTermElabM <| Elab.liftMacroM do
  let inner ← `(tritonStmt| for j in range(0, 3) { x = x + tl.load(X + j) })
  let outer ← `(tritonStmt| for i in range(0, 4) { y = x * 2 $inner:tritonStmt })
  let p ← match after (.ok start) (← `(tritonStmt| x = tl.load(X))) [`x] with
    | .ok p => pure p
    | .error reason => Macro.throwError reason
  let body := p.suite (p.visit outer [`i, `y, `x]) outer.raw Visited.loopBody
  expect body (← `(tritonExpr| x + i)) "fp32"
  expect body (← `(tritonExpr| i)) "int32"
  let .ok q := body | Macro.throwError "no body"
  expect (q.suite (q.visit inner [`j, `x]) inner.raw Visited.loopBody) (← `(tritonExpr| x * j)) "fp32"

-- A form that the walk does not know is a reason, also for what reads the name later.
run_cmd Elab.Command.liftTermElabM <| Elab.liftMacroM do
  let p := after (.ok start) (← `(tritonStmt| z = tl.no_such_function(r))) [`z]
  let found := answer p (← `(tritonExpr| z + 1))
  unless found.startsWith "no answer: " && (found.splitOn "statement before").length > 1 do Macro.throwError found
  expect p (← `(tritonExpr| r + 1)) "int32"

/-! The comparison changes no kernel. -/

def plain (X I : RegionName) (A : Nat) (w : Int) : ComputeKernel := triton (X : *fp32, I : *i32, W : i64 := w) {
  x = tl.load(X) * W
  y = tl.load(I) * 2 if A > 1 else tl.load(I)
  tl.store(X, x + y)
}

open Elab Command in
elab "report_in_file " command:command : command => do
  let (handle, file) ← IO.FS.createTempFile
  withScope (fun scope => { scope with opts := triton.typeReport.set scope.opts file.toString }) (elabCommand command)
  let report ← handle.readToEnd
  IO.FS.removeFile file
  unless (report.splitOn "\tcount\tagree\tvalue\t").length > 1 && (report.splitOn "\tdiffers\tinteger\t").length == 1 do
    throwError "not the report of a kernel without differences: {report}"

report_in_file
def reported (X I : RegionName) (A : Nat) (w : Int) : ComputeKernel := triton (X : *fp32, I : *i32, W : i64 := w) {
  x = tl.load(X) * W
  y = tl.load(I) * 2 if A > 1 else tl.load(I)
  tl.store(X, x + y)
}

example : reported = plain := rfl

end VeriTile.Tests.TypingPosition
