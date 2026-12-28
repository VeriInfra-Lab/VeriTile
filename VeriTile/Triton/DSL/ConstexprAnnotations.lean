import VeriTile.Triton.DSL.Syntax

/-! `name: tl.constexpr = value`, in a handwritten and in a pasted body.

Which names have such an annotation, and what its value may read. That the name
is not defined already is checked by `SourceBinding.checkConstexprs`. -/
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
    if args.size > 1 && ["for", "tl.for", "tl.static_range"].contains (text args[0]!) && args[1]!.isIdent then
      [args[1]!.getId.eraseMacroScopes] else []
  else match args.findIdx? fun arg => ["=", ":=", "+=", "-=", "*=", "/=", ">>="].contains (text arg) with
    | some n => if raw.getKind == ``tritonAnnAssign then [raw[0].getId.eraseMacroScopes]
        else (args.toList.take n).flatMap identifiers
    | none => []

/-- The names that the suites of `raw` annotate. -/
partial def nested (raw : Syntax) : List Name :=
  (suites raw).flatMap fun suite => suite.toList.flatMap fun st => (annotated? st).toList ++ nested st

/-- The names that a statement reads before it assigns them: a suite can bind a
name for itself first. -/
private partial def reads (raw : Syntax) : List Name :=
  let args := raw.getArgs
  if args.any fun arg => text arg == "{" then
    let own := targets raw
    let head := (List.range args.size).flatMap fun i =>
      if (i == 1 && !own.isEmpty) || (i > 0 && text args[i-1]! == "{") then [] else identifiers args[i]!
    head ++ (suites raw).flatMap fun suite => (suite.foldl (init := (([] : List Name), own)) fun (found, bound) st =>
      (found ++ (reads st).filter (!bound.contains ·), targets st ++ bound)).1
  else match args.findIdx? fun arg => ["=", ":="].contains (text arg) with
    | some n => (args.toList.drop n).flatMap identifiers
    | none => identifiers raw

/-- Reject a constexpr whose value an argument of the call gives, and one that a
block annotates and a later statement reads. `runtime` are the arguments that
have no value when the kernel is compiled. -/
partial def check (runtime : List Name) (stmts : Array Syntax) : MacroM Unit := do
  -- The names that a suite before this statement annotates.
  let mut inner : List Name := []
  for st in stmts do
    if let some name := inner.find? (reads st).contains then
      Macro.throwErrorAt st s!"`{name}` is annotated as a constexpr inside a block and read after it; \
        the DSL keeps such a constexpr in its block, so drop the annotation"
    if (annotated? st).isSome then
      if let some read := (reads st).find? runtime.contains then
        Macro.throwErrorAt st[4] s!"`{read}` is not known when the kernel is compiled, and the value of a constexpr \
          must be; drop the annotation"
    for suite in suites st do check runtime suite
    inner := (nested st ++ inner).filter (!(targets st).contains ·)

end VeriTile.Triton.DSL.ConstexprAnnotations
