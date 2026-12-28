import VeriTile.Triton.DSL.Inference
import VeriTile.Triton.DSL.RangeForms

/-! `return` before the end of a kernel.

Triton 3.7.1 compiles the statements of a suite up to its `return` and the
statements after the `if` or the loop around it as written: a variable must be
defined, with one type, on every path (`visit_compound_statement`,
`visit_if_top_level`). Where `needsCheck` holds, the kernel is expanded and
elaborated once in that reading, under `checkKey`, and the result is dropped.

The kernel that runs is made of paths instead: a path that returns ends, and
one that goes on holds the statements after its `if`. `paths` counts them. -/
namespace VeriTile.Triton.DSL.Returns
open Lean

private def word (raw : Syntax) : String := if raw.isAtom then raw.getAtomVal.trimAscii.toString else ""

private def isSuite (args : Array Syntax) (i : Nat) : Bool := i > 0 && word args[i-1]! == "{"

def isReturn (raw : Syntax) : Bool := raw.getKind == ``tritonReturn

/-- Whether a `return` ends the kernel in some run of the statement. One inside
a `for` or `while` loop does not count: Triton rejects it, and the expansion of
the loop reports it. -/
partial def ends (raw : Syntax) : Bool :=
  let loop := ["for", "tl.for", "while", "tl.while"].contains (word (raw.getArg 0)) &&
    (RangeForms.staticLoop? raw).isNone
  isReturn raw || (!loop && raw.getArgs.any ends)

/-- The statements of a suite that Triton compiles: those before its `return`. -/
def untilReturn (statements : List (TSyntax `tritonStmt)) : List (TSyntax `tritonStmt) :=
  statements.takeWhile (!isReturn ·.raw)

/-- The condition of an `if` statement and its two suites. -/
def ifParts? (st : TSyntax `tritonStmt) :
    MacroM (Option (TSyntax `tritonExpr × List (TSyntax `tritonStmt) × List (TSyntax `tritonStmt))) := do
  unless ["if", "tl.if"].contains (word (st.raw.getArg 0)) do return none
  match (⟨← Inference.normalizeControlFlow st.raw⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| if $c:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* })
  | `(tritonStmt| tl.if $c:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* }) =>
      return some (c, yes.toList, no.toList)
  | `(tritonStmt| if $c:tritonExpr { $yes:tritonStmt* })
  | `(tritonStmt| tl.if $c:tritonExpr { $yes:tritonStmt* }) => return some (c, yes.toList, [])
  | _ => return none

/-- An `if` with a `return` on some of its paths repeats the statements after it
on each path that goes on. This many paths are written out. -/
def maxPaths : Nat := 1024

/-- How many paths the statements have, where what follows them has `after`.
An index that is a number in an iteration decides the conditions on it. -/
partial def paths (statements : List (TSyntax `tritonStmt)) (after : Nat) : MacroM Nat := do
  match statements with
  | [] => return after
  | st :: rest =>
      if isReturn st.raw then return 1
      unless ends st.raw do return ← paths rest after
      let after ← paths rest after
      if let some (c, yes, no) ← ifParts? st then
        match literalTruth? ⟨← foldPythonLiterals c.raw⟩ with
        | some Bool.true => return ← paths yes after
        | some Bool.false => return ← paths no after
        | none => return (← paths yes after) + (← paths no after)
      let some (i, bounds, body) := RangeForms.staticLoop? st.raw | return after
      let some values ← RangeForms.staticValues? bounds | return after
      let mut after := after
      for value in values.reverse do
        if after > maxPaths then return after
        let body ← body.mapM fun st =>
          return (⟨← RangeForms.replaceIndex i.getId value st.raw⟩ : TSyntax `tritonStmt)
        after ← paths body.toList after
      return after

/-- The iterations of a `tl.static_range` loop with a `return` in it. -/
def unroll? (st : TSyntax `tritonStmt) : MacroM (Option (List (TSyntax `tritonStmt))) := do
  let symbolic {α : Type} : MacroM α := Macro.throwErrorAt st "`return` inside a `tl.static_range` loop: the loop is unrolled when the kernel \
        is read, so its count must be a number"
  if word (st.raw.getArg 0) == "tl.static_range" then symbolic
  let some (i, bounds, body) := RangeForms.staticLoop? st.raw | return none
  let some values ← RangeForms.staticValues? bounds | symbolic
  if values.length > RangeForms.maxIterations then
    Macro.throwErrorAt st s!"`return` inside a `tl.static_range` loop: at most {RangeForms.maxIterations} \
      iterations are unrolled"
  return some (← RangeForms.iterations i values body).toList

/-- The entry of the environment in the expansion that checks the program as it
is written. -/
def checkKey : String := "the statements are checked as written"

/-- Whether the paths of the kernel hide statements that Triton compiles: with a
`return` other than a plain `if c { return }` under a runtime condition. -/
def needsCheck (statements : List (TSyntax `tritonStmt)) : MacroM Bool :=
  statements.anyM fun st => do
    unless ends st.raw && !isReturn st.raw do return Bool.false
    let some (c, [only], []) ← ifParts? st | return Bool.true
    return !isReturn only.raw || (literalTruth? c).isSome

/-- Whether no path through the statements goes on after them. -/
partial def leaves (statements : List (TSyntax `tritonStmt)) : MacroM Bool :=
  statements.anyM fun st => do
    if isReturn st.raw then return Bool.true
    unless ends st.raw do return Bool.false
    let some (_, yes, no) ← ifParts? st | return Bool.false
    return (← leaves yes) && (← leaves no)

end VeriTile.Triton.DSL.Returns
