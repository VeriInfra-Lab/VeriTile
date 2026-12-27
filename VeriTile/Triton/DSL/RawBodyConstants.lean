import VeriTile.Triton.DSL.SourceDType

/-! Compile-time integer aliases in a pasted body. Only declared constexpr
arguments and earlier aliases are accepted. Runtime values are never folded. -/
namespace VeriTile.Triton.DSL.RawBodyConstants
open Lean

private partial def expression (constants : List Name) (value : TSyntax `tritonExpr) : MacroM (TSyntax `term) := withRef value do
  match value with
  | `(tritonExpr| $n:num) => `(term| ($n:num : Nat))
  | `(tritonExpr| $name:ident) =>
    unless constants.contains name.getId.eraseMacroScopes do
      Macro.throwErrorAt name s!"`{name.getId.eraseMacroScopes}` is not known when the kernel is compiled, and the value of a constexpr must be; drop the annotation"
    `(term| ($name:ident : Nat))
  | `(tritonExpr| ($value:tritonExpr)) => expression constants value
  | `(tritonExpr| $left:tritonExpr + $right:tritonExpr) =>
    let left ← expression constants left
    let right ← expression constants right
    `(term| $left + $right)
  | `(tritonExpr| $left:tritonExpr * $right:tritonExpr) =>
    let left ← expression constants left
    let right ← expression constants right
    `(term| $left * $right)
  | `(tritonExpr| $left:tritonExpr // $right:tritonExpr) =>
    let left ← expression constants left
    let right ← expression constants right
    `(term| $left / $right)
  | `(tritonExpr| $left:tritonExpr % $right:tritonExpr) =>
    let left ← expression constants left
    let right ← expression constants right
    `(term| $left % $right)
  | _ => Macro.throwErrorAt value "the value of a constexpr is made of integers and constexpr names with `+`, `*`, `//` and `%`; drop the annotation"

private partial def rejectNestedBinding (raw : Syntax) : MacroM Unit := withRef raw do
  if let `(tritonStmt| $_:ident : tl.constexpr = $_:tritonExpr) := raw then
    Macro.throwErrorAt raw "integer constexpr binding under runtime control flow"
  for arg in raw.getArgs do rejectNestedBinding arg

private def checkRuntime (bound : List Name) (raw : Syntax) : MacroM Unit := do
  rejectNestedBinding raw
  if let some name := (Constants.assignedNames raw).find? fun name => bound.contains name.eraseMacroScopes then
    Macro.throwErrorAt raw s!"`{name}` is a constexpr of the kernel, and this statement assigns it"

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes]
  else raw.getArgs.toList.flatMap identifiers

private def futureAliases (body : List (TSyntax `tritonStmt)) : List Name :=
  body.filterMap fun stmt => match stmt with
    | `(tritonStmt| $name:ident : tl.constexpr = $_:tritonExpr) => some name.getId.eraseMacroScopes
    | _ => none

/-- The aliases are Lean lets outside the kernel IR, like the source's
compile-time bindings. The body quotation itself remains unchanged on disk. -/
partial def prepare (constants aliases : List Name) (body : List (TSyntax `tritonStmt)) :
    MacroM (List (Ident × TSyntax `term) × List (TSyntax `tritonStmt)) := do
  match body with
  | [] => return ([],[])
  | stmt :: tail =>
    match stmt with
    | `(tritonStmt| $name:ident : tl.constexpr = $value:tritonExpr) =>
      let key := name.getId.eraseMacroScopes
      if (constants++aliases).contains key then Macro.throwErrorAt name "duplicate integer constexpr binding"
      let value ← expression (constants++aliases) value
      let (bindings,tail) ← prepare constants (key::aliases) tail
      return ((name,value)::bindings,tail)
    | _ =>
      checkRuntime (constants++aliases) stmt.raw
      if (identifiers stmt.raw).any (futureAliases tail).contains then
        Macro.throwErrorAt stmt "integer constexpr alias used before its binding"
      let (bindings,tail) ← prepare constants aliases tail
      return (bindings,stmt::tail)
end VeriTile.Triton.DSL.RawBodyConstants
