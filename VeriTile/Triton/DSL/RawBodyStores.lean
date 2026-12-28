import VeriTile.Triton.DSL.SourceDType
namespace VeriTile.Triton.DSL.RawBodyStores
open Lean

private partial def pointer (aliases : List Name) (value : TSyntax `tritonExpr) : Bool :=
  match value with
  | `(tritonExpr| $name:ident) => aliases.contains name.getId.eraseMacroScopes
  | `(tritonExpr| ($value:tritonExpr)) => pointer aliases value
  | `(tritonExpr| $base:tritonExpr + $_:tritonExpr)
  | `(tritonExpr| $base:tritonExpr - $_:tritonExpr) => pointer aliases base
  | `(tritonExpr| tl.advance($base:tritonExpr, ($_:tritonExpr,*))) => pointer aliases base
  | `(tritonExpr| tl.make_block_ptr($_:ident=$base:tritonExpr,
      $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
      $_:ident=($_:tritonExpr,*), $_:ident=($_:num,*))) => pointer aliases base
  | `(tritonExpr| tl.make_block_ptr($_:ident=$base:tritonExpr,
      $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
      $_:ident=($_:tritonExpr,*))) => pointer aliases base
  | _ => Bool.false

private partial def hasStore (raw : Syntax) : Bool :=
  (raw.isAtom && raw.getAtomVal.startsWith "tl.store(") || raw.getArgs.any hasStore

/-- The names and values of a tuple assignment. Python evaluates every value
before it binds a name. -/
private def tupleAssignment? (statement : TSyntax `tritonStmt) :
    Option (List (Ident × TSyntax `tritonExpr)) :=
  match statement with
  | `(tritonStmt| $a:ident, $b:ident $[, $names:ident]* = $x:tritonExpr, $y:tritonExpr $[, $values:tritonExpr]*)
  | `(tritonStmt| $a:ident, $b:ident $[, $names:ident]* = ($x:tritonExpr, $y:tritonExpr $[, $values:tritonExpr]*)) =>
      if names.size == values.size then
        some ((a, x) :: (b, y) :: names.toList.zip values.toList)
      else none
  | _ => none

/-- An incoming pointer alias may not acquire a different source type along
one dynamic arm. Fresh aliases are local to that arm/iteration. -/
private partial def rejectRebind (aliases : List Name) (raw : Syntax) : MacroM Unit := do
  if let `(tritonStmt| $name:ident = $value:tritonExpr) := raw then
    if aliases.contains name.getId.eraseMacroScopes && !pointer aliases value then
      Macro.throwErrorAt name "pointer alias is rebound under runtime control flow"
  if let some assigned := tupleAssignment? ⟨raw⟩ then
    for (name, value) in assigned do
      if aliases.contains name.getId.eraseMacroScopes && !pointer aliases value then
        Macro.throwErrorAt name "pointer alias is rebound under runtime control flow"
  for arg in raw.getArgs do rejectRebind aliases arg

/-- Follow pointer bases, including local block pointers, and lower only the
implicit destination conversion. Unsupported escaping aliases remain untyped
and are rejected by the caller's complete store-coverage check. -/
partial def lower (convert : TSyntax `tritonExpr → MacroM (TSyntax `tritonExpr))
    (aliases : List Name) (body : List (TSyntax `tritonStmt)) :
    MacroM (List (TSyntax `tritonStmt)) := do
  match body with
  | [] => return []
  | stmt :: tail =>
    let mut stmt := stmt
    let mut next := aliases
    if let some assigned := tupleAssignment? stmt then
      let names := assigned.map fun (name, _) => name.getId.eraseMacroScopes
      let bound := (assigned.filter fun (_, value) => pointer aliases value).map
        fun (name, _) => name.getId.eraseMacroScopes
      return stmt :: (← lower convert (bound ++ aliases.filter (!names.contains ·)) tail)
    match stmt with
    | `(tritonStmt| $name:ident = $value:tritonExpr) =>
      let key := name.getId.eraseMacroScopes
      next := aliases.filter (· != key)
      if pointer aliases value then next := key::next
    | `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr)) =>
      if pointer aliases destination then
        let value ← convert value
        stmt ← `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr))
    | `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr,
        $kwarg:tritonMemKwarg $[, $kwargs:tritonMemKwarg]*)) =>
      if pointer aliases destination then
        let value ← convert value
        stmt ← `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr,
          $kwarg:tritonMemKwarg $[, $kwargs:tritonMemKwarg]*))
    | `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr,
        $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      if pointer aliases destination then
        let value ← convert value
        stmt ← `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr,
          $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))
    | `(tritonStmt| if $condition:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* }) =>
      for st in yes do rejectRebind aliases st.raw
      for st in no do rejectRebind aliases st.raw
      let yes := (← lower convert aliases yes.toList).toArray
      let no := (← lower convert aliases no.toList).toArray
      stmt ← `(tritonStmt| if $condition:tritonExpr { $yes* } else { $no* })
    | `(tritonStmt| if $condition:tritonExpr { $yes:tritonStmt* }) =>
      for st in yes do rejectRebind aliases st.raw
      let yes := (← lower convert aliases yes.toList).toArray
      stmt ← `(tritonStmt| if $condition:tritonExpr { $yes* })
    | `(tritonStmt| for $index:ident in range($stop:tritonExpr) { $inner:tritonStmt* }) =>
      for st in inner do rejectRebind aliases st.raw
      let inner := (← lower convert aliases inner.toList).toArray
      stmt ← `(tritonStmt| for $index:ident in range($stop:tritonExpr) { $inner* })
    | `(tritonStmt| for $index:ident in range($start:tritonExpr, $stop:tritonExpr, $stride:tritonExpr) { $inner:tritonStmt* }) =>
      for st in inner do rejectRebind aliases st.raw
      let inner := (← lower convert aliases inner.toList).toArray
      stmt ← `(tritonStmt| for $index:ident in range($start:tritonExpr, $stop:tritonExpr, $stride:tritonExpr) { $inner* })
    | _ =>
      let args := stmt.raw.getArgs
      let word (i : Nat) : String := match args[i]? with
        | some arg => if arg.isAtom then arg.getAtomVal.trimAscii.toString else ""
        | none => ""
      -- The other loops: `tl.static_range` and `while`.
      if ["for", "tl.for", "tl.static_range", "while"].contains (word 0) then
        let mut out := args
        for i in [1:args.size] do
          if word (i-1) == "{" then
            let inner : Array (TSyntax `tritonStmt) := args[i]!.getArgs.map (⟨·⟩)
            for st in inner do rejectRebind aliases st.raw
            out := out.set! i (args[i]!.setArgs ((← lower convert aliases inner.toList).toArray.map (·.raw)))
        return ⟨stmt.raw.setArgs out⟩ :: (← lower convert next tail)
      rejectRebind aliases stmt.raw
      if hasStore stmt.raw then Macro.throwErrorAt stmt "unsupported store control flow"
    return stmt::(← lower convert next tail)
end VeriTile.Triton.DSL.RawBodyStores
