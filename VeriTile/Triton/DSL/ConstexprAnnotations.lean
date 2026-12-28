import VeriTile.Triton.DSL.Syntax

/-! `name: tl.constexpr = value`, in a handwritten and in a pasted body.

`visit_AnnAssign` of Triton 3.7.1 rejects the annotation where the name is
already defined, by an argument, by a statement before it or by the loop around
it. It visits the body of a `tl.static_range` loop once for each index. -/
namespace VeriTile.Triton.DSL.ConstexprAnnotations
open Lean

private def text (raw : Syntax) : String := match raw with
  | .atom _ value => value.trimAscii.toString
  | _ => ""

/-- The name that `raw` annotates as a constexpr. -/
def annotated? (raw : Syntax) : Option Name :=
  if raw.getKind != ``tritonAnnAssign || !raw[2].isIdent then none
  else if [`tl.constexpr, `triton.language.constexpr].contains raw[2].getId.eraseMacroScopes then
    some raw[0].getId.eraseMacroScopes
  else none

private def suites (raw : Syntax) : List (Array Syntax) :=
  let args := raw.getArgs
  (List.range args.size).filterMap fun i =>
    if i > 0 && text args[i-1]! == "{" && text (args[i+1]?.getD .missing) == "}" then some args[i]!.getArgs else none

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes] else raw.getArgs.toList.flatMap identifiers

/-- The names that a statement assigns outside its suites: its targets, or the
index of a loop. -/
private def targets (raw : Syntax) : List Name :=
  let args := raw.getArgs
  if args.any fun arg => text arg == "{" then
    if args.size > 1 && args[1]!.isIdent then [args[1]!.getId.eraseMacroScopes] else []
  else match args.findIdx? fun arg => ["=", ":=", "+=", "-=", "*=", "/=", ">>="].contains (text arg) with
    | some n => if raw.getKind == ``tritonAnnAssign then [raw[0].getId.eraseMacroScopes]
        else (args.toList.take n).flatMap identifiers
    | none => []

private partial def assigned (raw : Syntax) : List Name :=
  targets raw ++ (suites raw).flatMap fun suite => suite.toList.flatMap assigned

/-- The names that the suites of `raw` annotate. -/
partial def nested (raw : Syntax) : List Name :=
  (suites raw).flatMap fun suite => suite.toList.flatMap fun st => (annotated? st).toList ++ nested st

/-- The names that a statement reads before it assigns them. -/
private def reads (raw : Syntax) : List Name :=
  let args := raw.getArgs
  if args.any fun arg => text arg == "{" then identifiers raw
  else match args.findIdx? fun arg => ["=", ":="].contains (text arg) with
    | some n => (args.toList.drop n).flatMap identifiers
    | none => identifiers raw

/-- Reject an annotation of a defined name in `stmts`. `defined` are the names
defined before them, and `runtime` the arguments that have no value when the
kernel is compiled. -/
partial def check (defined runtime : List Name) (stmts : Array Syntax) : MacroM Unit := do
  let mut defined := defined
  -- The names that a suite before this statement annotates.
  let mut inner : List Name := []
  for st in stmts do
    if let some name := inner.find? (reads st).contains then
      Macro.throwErrorAt st s!"`{name}` is annotated as a constexpr inside a block and read after it; \
        the DSL keeps such a constexpr in its block, so drop the annotation"
    if let some name := annotated? st then
      if defined.contains name then
        Macro.throwErrorAt st s!"`{name}` is already defined; Triton rejects a constexpr annotation there"
      if let some read := (reads st).find? runtime.contains then
        Macro.throwErrorAt st[4] s!"`{read}` is not known when the kernel is compiled, and the value of a constexpr \
          must be; drop the annotation"
    let static := (identifiers st).contains `tl.static_range || st.getArgs.any fun arg => (text arg).startsWith "tl.static_range"
    if static then
      if let some name := (nested st).head? then
        Macro.throwErrorAt st s!"`{name}` is annotated as a constexpr in a `tl.static_range` loop; Triton defines it \
          again for each index and rejects that. Drop the annotation"
    for suite in suites st do check (targets st ++ defined) runtime suite
    inner := (nested st ++ inner).filter (!(targets st).contains ·)
    defined := (assigned st).filter (!(nested st).contains ·) ++ defined

end VeriTile.Triton.DSL.ConstexprAnnotations
