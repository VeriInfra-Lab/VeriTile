import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.Core.Types

/-! Pointer element dtypes are compile-time metadata. Specialize a source
dtype test before elaborating the branch-local register types. The complete
source quotation remains the input; every selected branch retains its suffix. -/
namespace VeriTile.Triton.DSL.RawBodyDTypeControl
open Lean

private def dtypeTerm? (bindings : List (String × TSyntax `term))
    (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `term)) := do
  match e with
  | `(tritonExpr| tl.float16) => return some (← `(FloatDType.fp16))
  | `(tritonExpr| tl.bfloat16) => return some (← `(FloatDType.bf16))
  | `(tritonExpr| tl.float32) => return some (← `(FloatDType.fp32))
  | `(tritonExpr| tl.float64) => return some (← `(FloatDType.real))
  | `(tritonExpr| tl.float8e4nv) => return some (← `(FloatDType.f8e4))
  | `(tritonExpr| tl.float8e5) => return some (← `(FloatDType.f8e5))
  | _ => pure ()
  let `(tritonExpr| $id:ident) := e | return none
  let name := id.getId.eraseMacroScopes.toString
  for suffix in [".dtype.element_ty", ".type.element_ty"] do
    if name.endsWith suffix then
      let pointer := (name.dropEnd suffix.length).toString
      return (bindings.find? (·.1 == pointer)).map (·.2)
  match name with
  | "tl.float16" => return some (← `(FloatDType.fp16))
  | "tl.bfloat16" => return some (← `(FloatDType.bf16))
  | "tl.float32" => return some (← `(FloatDType.fp32))
  | "tl.float64" => return some (← `(FloatDType.real))
  | "tl.float8e4nv" => return some (← `(FloatDType.f8e4))
  | "tl.float8e5" => return some (← `(FloatDType.f8e5))
  | _ => return none

/-- The names that a statement assigns or binds as a loop index, with those of
the statements inside it. -/
private partial def assignedNames (statement : Syntax) : List String := Id.run do
  let args := statement.getArgs
  let word (i : Nat) : String := match args[i]? with
    | some arg => if arg.isAtom then arg.getAtomVal.trimAscii.toString else ""
    | none => ""
  let mut names := []
  if args[0]?.any (·.isIdent) then
    let left := args.toList.takeWhile fun arg => !(arg.isAtom && arg.getAtomVal.trimAscii.toString.endsWith "=")
    if left.length < args.size then names := left.flatMap identifiers
  if ["for", "tl.for", "tl.static_range"].contains (word 0) then
    if let some index := args[1]? then names := identifiers index
  for i in [1:args.size] do
    if word (i-1) == "{" then
      for inner in args[i]!.getArgs do names := names ++ assignedNames inner
  return names
where
  identifiers (raw : Syntax) : List String :=
    if raw.isIdent then [raw.getId.eraseMacroScopes.toString] else raw.getArgs.toList.flatMap identifiers

/-- The type that a `tritonDType` of an element type test names. -/
private def testedType? (dtype : Syntax) : MacroM (Option (TSyntax `term)) := do
  match (⟨dtype⟩ : TSyntax `tritonDType) with
  | `(tritonDType| tl.float16) => return some (← `(FloatDType.fp16))
  | `(tritonDType| tl.bfloat16) => return some (← `(FloatDType.bf16))
  | `(tritonDType| tl.float32) => return some (← `(FloatDType.fp32))
  | `(tritonDType| tl.float64) => return some (← `(FloatDType.real))
  | `(tritonDType| tl.float8e4nv) => return some (← `(FloatDType.f8e4))
  | `(tritonDType| tl.float8e5) => return some (← `(FloatDType.f8e5))
  | _ => return none

private partial def condition? (bindings : List (String × TSyntax `term))
    (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `term)) := do
  if e.raw.getKind == ``tritonElementTypeIs || e.raw.getKind == ``tritonElementTypeIsNot then
    let name : Ident := ⟨e.raw[0]⟩
    let some a ← dtypeTerm? bindings (← `(tritonExpr| $name:ident)) | return none
    let some b ← testedType? e.raw[2] | return none
    return some (← if e.raw.getKind == ``tritonElementTypeIs then `(($a : FloatDType) = ($b : FloatDType))
      else `(($a : FloatDType) ≠ ($b : FloatDType)))
  match e with
  | `(tritonExpr| ($inner:tritonExpr)) => condition? bindings inner
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) =>
    let some a ← dtypeTerm? bindings a | return none
    let some b ← dtypeTerm? bindings b | return none
    return some (← `(($a : FloatDType) = ($b : FloatDType)))
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
    let some a ← dtypeTerm? bindings a | return none
    let some b ← dtypeTerm? bindings b | return none
    return some (← `(($a : FloatDType) ≠ ($b : FloatDType)))
  | _ => return none

private def split? (bindings : List (String × TSyntax `term)) :
    List (TSyntax `tritonStmt) → MacroM (Option
      (TSyntax `term × List (TSyntax `tritonStmt) × List (TSyntax `tritonStmt)))
  | [] => pure none
  | st :: rest => do
    match st with
    | `(tritonStmt| if $condition:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* }) =>
      if let some condition ← condition? bindings condition then
        return some (condition,yes.toList ++ rest,no.toList ++ rest)
    | `(tritonStmt| if $condition:tritonExpr { $yes:tritonStmt* }) =>
      if let some condition ← condition? bindings condition then
        return some (condition,yes.toList ++ rest,rest)
    | _ => pure ()
    match ← split? bindings rest with
    | none => return none
    | some (condition,yes,no) => return some (condition,st :: yes,st :: no)

/-- A static choice returns a complete typed kernel in either case. It never
turns a runtime data comparison into a compile-time choice. -/
partial def emit (bindings : List (String × TSyntax `term))
    (leaf : List (TSyntax `tritonStmt) → MacroM (TSyntax `term))
    (body : List (TSyntax `tritonStmt)) : MacroM (TSyntax `term) := do
  -- The declared type is that of the parameter: a name that the body assigns
  -- is decided where the test stands, from the binding in force.
  let assigned := body.flatMap fun st => assignedNames st.raw
  let bindings := bindings.filter fun binding => !assigned.contains binding.1
  match ← split? bindings body with
  | none => leaf body
  | some (condition,yes,no) =>
    let yes ← emit bindings leaf yes
    let no ← emit bindings leaf no
    `(if $condition then $yes else $no)

end VeriTile.Triton.DSL.RawBodyDTypeControl
