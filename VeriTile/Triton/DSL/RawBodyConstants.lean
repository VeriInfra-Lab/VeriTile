import VeriTile.Triton.DSL.SourceDType
import VeriTile.Triton.DSL.ConstexprAnnotations
import VeriTile.Triton.DSL.JitArguments

/-! Compile-time integer aliases in a pasted body, made of the constexpr
arguments and earlier aliases. The expansion of the kernel replaces the others,
an alias inside a block and one of another value, by their values. Runtime
values are never folded. -/
namespace VeriTile.Triton.DSL.RawBodyConstants
open Lean

/-- The natural number that `value` is, made of integers and constexpr names. -/
private partial def expression (constants : List Name) (value : TSyntax `tritonExpr) : OptionT MacroM (TSyntax `term) := do
  match value with
  | `(tritonExpr| $n:num) => `(term| ($n:num : Nat))
  | `(tritonExpr| $name:ident) =>
    unless constants.contains name.getId.eraseMacroScopes do failure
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
  | _ => failure

private def checkRuntime (bound : List Name) (raw : Syntax) : MacroM Unit := do
  if let some name := (Constants.assignedNames raw).find? fun name => bound.contains name.eraseMacroScopes then
    Macro.throwErrorAt raw s!"`{name}` is a constexpr of the kernel, and this statement assigns it"

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes]
  else raw.getArgs.toList.flatMap identifiers

private def futureAliases (body : List (TSyntax `tritonStmt)) : List Name :=
  body.filterMap fun stmt => ConstexprAnnotations.annotated? stmt.raw

/-- The aliases are Lean lets outside the kernel IR, like the source's
compile-time bindings. The value stays in the body for the check of the types. An annotation that is no natural number of constexpr
names stays in the body, and so does one of a name that a block annotates too. One of a
name that has a value already stays as well, and the walk of the types rejects it.
`arguments` are the names that have one before the body. -/
def prepare (constants aliases arguments : List Name) (body : List (TSyntax `tritonStmt)) :
    MacroM (List (Ident × TSyntax `term) × List (TSyntax `tritonStmt)) := do
  let blocks := body.flatMap fun stmt => ConstexprAnnotations.nested stmt.raw
  -- A constexpr argument that the body assigns has another name here.
  let isConstant (name : Name) : Bool :=
    constants.any fun c => c == name || c == .mkSimple ((SourceBinding.argumentName name).toString (escape := Bool.false))
  let rec go (aliases defined : List Name) :
      List (TSyntax `tritonStmt) → MacroM (List (Ident × TSyntax `term) × List (TSyntax `tritonStmt))
    | [] => return ([],[])
    | stmt :: tail => do
      if let `(tritonStmt| $name:ident : tl.constexpr = $value:tritonExpr) := stmt then
        let key := name.getId.eraseMacroScopes
        let evaluated ← withRef stmt `(tritonStmt| tl.evaluated $value:tritonExpr)
        if JitArguments.unreadPrefix.isPrefixOf key.toString then
          let (bindings,tail) ← go aliases defined tail
          return (bindings,evaluated::tail)
        if (defined ++ aliases).contains key || isConstant key then
          let (bindings,tail) ← go aliases defined tail
          return (bindings,stmt::tail)
        if !blocks.contains key then
          if let some value := ← (expression (constants++aliases) value).run then
            let (bindings,tail) ← go (key::aliases) defined tail
            return ((name,value)::bindings,evaluated::tail)
      checkRuntime (constants++aliases) stmt.raw
      let defined := (Constants.assignedNames stmt.raw).map (·.eraseMacroScopes) ++ defined
      let later := (futureAliases tail).filter fun name => !(blocks ++ defined).contains name
      if let some name := (identifiers stmt.raw).find? later.contains then
        Macro.throwErrorAt stmt s!"`{name}` is read before the statement that defines it"
      let (bindings,tail) ← go aliases defined tail
      return (bindings,stmt::tail)
  go aliases arguments body
end VeriTile.Triton.DSL.RawBodyConstants
