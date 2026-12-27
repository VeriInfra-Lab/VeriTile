import VeriTile.Triton.DSL.Syntax
namespace VeriTile.Triton.DSL.RawBodyControl
open Lean
syntax "tl.full(" "(" tritonExpr,*,? ")" ", " tritonExpr ", " tritonDType ")" : tritonExpr

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes]
  else raw.getArgs.toList.flatMap identifiers

/-- Source writes, including nested statements and loop bindings. -/
private partial def writes (raw : Syntax) : List Name := Id.run do
  let args := raw.getArgs.toList
  let operators := ["=",":=","+=","-=","*=","/="]
  let assignment := args.findIdx? (fun arg => arg.isAtom && operators.contains arg.getAtomVal.trimAscii.toString)
  let direct := match assignment with
    | some n => (args.take n).flatMap identifiers
    | none => []
  let binder := match args with
    | first :: counter :: _ =>
      if first.isAtom && ["for","tl.for"].contains first.getAtomVal.trimAscii.toString && counter.isIdent
      then [counter.getId.eraseMacroScopes] else []
    | _ => []
  return direct ++ binder ++ args.flatMap writes

/-- The counted `while` loops and, with `fills`, the tuple shapes of `tl.full`. -/
partial def normalize (raw : Syntax) (fills : Bool := Bool.true) : MacroM Syntax := do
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
  | `(tritonStmt| while $condition:tritonExpr { $body:tritonStmt* }) => do
    let some last := body[body.size-1]?
      | Macro.throwErrorAt raw "counted while requires a final counter update"
    -- `i += step` and `i = i + step` are the same statement; so are
    -- `i -= step` and `i = i - step`, of a loop that counts down.
    let (updated, stride, ascending) ← match last with
      | `(tritonStmt| $updated:ident += $stride:tritonExpr) => pure (updated, stride, Bool.true)
      | `(tritonStmt| $updated:ident -= $stride:tritonExpr) => pure (updated, stride, Bool.false)
      | `(tritonStmt| $updated:ident = $again:ident + $stride:tritonExpr) =>
          if again.getId.eraseMacroScopes == updated.getId.eraseMacroScopes then pure (updated, stride, Bool.true)
          else Macro.throwErrorAt last "counted while requires a final counter += step or -= step"
      | `(tritonStmt| $updated:ident = $again:ident - $stride:tritonExpr) =>
          if again.getId.eraseMacroScopes == updated.getId.eraseMacroScopes then pure (updated, stride, Bool.false)
          else Macro.throwErrorAt last "counted while requires a final counter += step or -= step"
      | _ => Macro.throwErrorAt last "counted while requires a final counter += step or -= step"
    let isCounter (e : TSyntax `tritonExpr) : Bool := match e with
      | `(tritonExpr| $name:ident) => name.getId.eraseMacroScopes == updated.getId.eraseMacroScopes
      | _ => Bool.false
    -- The condition compares the counter with the bound, on either side.
    -- `(below, bound, strict)`: the counter is the smaller side; the
    -- comparison is strict.
    let mut condition := condition
    repeat match condition with
      | `(tritonExpr| ($inner:tritonExpr)) => condition := inner
      | _ => break
    let compared : Option (Bool × TSyntax `tritonExpr × Bool) := match condition with
      | `(tritonExpr| $x:tritonExpr < $y:tritonExpr) =>
          if isCounter x then some (Bool.true, y, Bool.true) else if isCounter y then some (Bool.false, x, Bool.true) else none
      | `(tritonExpr| $x:tritonExpr <= $y:tritonExpr) =>
          if isCounter x then some (Bool.true, y, Bool.false) else if isCounter y then some (Bool.false, x, Bool.false) else none
      | `(tritonExpr| $x:tritonExpr > $y:tritonExpr) =>
          if isCounter x then some (Bool.false, y, Bool.true) else if isCounter y then some (Bool.true, x, Bool.true) else none
      | `(tritonExpr| $x:tritonExpr >= $y:tritonExpr) =>
          if isCounter x then some (Bool.false, y, Bool.false) else if isCounter y then some (Bool.true, x, Bool.false) else none
      | _ => none
    let some (below, bound, strict) := compared
      | Macro.throwErrorAt condition "counted while requires a comparison of the counter with an unchanged bound"
    -- A counter that moves away from its bound is not a counted loop.
    unless below == ascending do
      Macro.throwErrorAt raw "counted while requires the counter to move toward its bound"
    let counter := updated
    let inner := (body.toList.take (body.size-1)).flatMap (fun stmt => writes stmt.raw)
    if inner.contains counter.getId.eraseMacroScopes then
      Macro.throwErrorAt raw "counted while counter may only be written by the final update"
    let protectedNames := identifiers bound.raw ++ identifiers stride.raw
    let allWrites := body.toList.flatMap (fun stmt => writes stmt.raw)
    if protectedNames.any allWrites.contains then
      Macro.throwErrorAt raw "counted while bound and stride must remain unchanged"
    let typedStride ← match stride with
      | `(tritonExpr| $name:ident) => do
        let term ← `(term| ($name:ident : Nat))
        `(tritonExpr| $($term))
      | `(tritonExpr| $n:num) => do
        let term : TSyntax `term := ⟨n.raw⟩
        `(tritonExpr| $($term))
      | _ => Macro.throwErrorAt stride "counted while requires a Nat constexpr step"
    -- `i <= n` ends one past `n`, and `i >= n` one before it.
    let stop ← if strict then pure bound
      else if ascending then `(tritonExpr| ($bound:tritonExpr) + 1)
      else `(tritonExpr| ($bound:tritonExpr) - 1)
    let marker ← `(tritonStmt| tl.lowered_while $counter:ident)
    if ascending then
      let update ← `(tritonStmt| $counter:ident += $typedStride:tritonExpr)
      let emitted := #[marker] ++ body.set! (body.size-1) update
      return (← `(tritonStmt| for $counter:ident in range($counter:ident, $stop:tritonExpr, $typedStride:tritonExpr) { $emitted* })).raw
    else
      let update ← `(tritonStmt| $counter:ident -= $typedStride:tritonExpr)
      let emitted := #[marker] ++ body.set! (body.size-1) update
      return (← `(tritonStmt| for $counter:ident in range($counter:ident, $stop:tritonExpr, -$typedStride:tritonExpr) { $emitted* })).raw
  | _ => return raw

end VeriTile.Triton.DSL.RawBodyControl
