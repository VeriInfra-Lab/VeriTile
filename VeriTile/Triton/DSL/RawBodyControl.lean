import VeriTile.Triton.DSL.Syntax
namespace VeriTile.Triton.DSL.RawBodyControl
open Lean
syntax "tl.full(" "(" tritonExpr,*,? ")" ", " tritonExpr ", " tritonDType ")" : tritonExpr

/-- How many conditions of enclosed `while` loops are already held in a
variable. -/
private partial def heldConditions (raw : Syntax) : Nat :=
  if raw.isIdent then
    match raw.getId.eraseMacroScopes.toString.splitOn "__while_condition_" with
    | ["", k] => (k.toNat?.map (· + 1)).getD 0
    | _ => 0
  else raw.getArgs.foldl (fun most child => max most (heldConditions child)) 0

private def callsAtomic (raw : Syntax) : Bool :=
  (raw.find? fun node => node.isAtom && node.getAtomVal.trimAscii.toString.startsWith "tl.atomic_").isSome

/-- A `while` whose condition calls an atomic: the condition is computed into
a variable before the loop and at the end of its body, which is when Triton
computes it. -/
partial def holdConditions (stmts : Array (TSyntax `tritonStmt)) : MacroM (Array (TSyntax `tritonStmt)) := do
  let mut out := #[]
  for st in stmts do
    let args := st.raw.getArgs
    let mut lowered := args
    for i in [1:args.size] do
      if args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == "{" then
        lowered := lowered.set! i
          (args[i]!.setArgs ((← holdConditions (args[i]!.getArgs.map (⟨·⟩))).map (·.raw)))
    let st : TSyntax `tritonStmt := ⟨st.raw.setArgs lowered⟩
    match st with
    | `(tritonStmt| while $condition:tritonExpr { $body:tritonStmt* }) =>
        if callsAtomic condition.raw then
          let held := mkIdent (Name.mkSimple ("__while_condition_" ++ toString (heldConditions st.raw)))
          let test ← withRef st `(tritonStmt| $held:ident = $condition:tritonExpr)
          let body := body.push test
          out := out ++ #[test, ← withRef st `(tritonStmt| while $held:ident { $body* })]
        else out := out.push st
    | _ => out := out.push st
  return out

/-- With `fills`, the tuple shapes of `tl.full`. -/
partial def normalize (raw : Syntax) (fills : Bool := Bool.true) :
    MacroM Syntax := withRef raw do
  let raw := raw.setArgs (← raw.getArgs.mapM (normalize · fills))
  match raw with
  | `(tritonExpr| tl.full(($dims:tritonExpr,*), $value:tritonExpr, $dtype:tritonDType)) =>
    unless fills do return raw
    let value ← if ["tl.uint8","tl.uint16","tl.uint32","tl.uint64"].contains
        (dtype.raw.reprint.getD "").trimAscii.toString then
      let value ← match value with
        | `(tritonExpr| $n:num) => do
          let term : TSyntax `term := ⟨n.raw⟩
          let typed ← `(term| ($term : Nat))
          `(tritonExpr| $($typed))
        | _ => pure value
      `(tritonExpr| tl.cast($value:tritonExpr, $dtype:tritonDType))
      else pure value
    let keyword := mkIdent (Name.mkSimple "dtype")
    return (← `(tritonExpr| tl.full([$dims,*], $value, $keyword:ident=$dtype:tritonDType))).raw
  | _ => return raw

end VeriTile.Triton.DSL.RawBodyControl
