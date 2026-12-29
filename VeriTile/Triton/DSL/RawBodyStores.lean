import VeriTile.Triton.DSL.SourceDType
import VeriTile.Triton.DSL.Expansion.Constants
namespace VeriTile.Triton.DSL.RawBodyStores
open Lean

private partial def pointer (aliases : List Name) (value : TSyntax `tritonExpr) : Bool :=
  match value with
  | `(tritonExpr| $name:ident) => aliases.contains name.getId.eraseMacroScopes
  | `(tritonExpr| ($value:tritonExpr)) => pointer aliases value
  | `(tritonExpr| $base:tritonExpr + $_:tritonExpr)
  | `(tritonExpr| $base:tritonExpr - $_:tritonExpr) => pointer aliases base
  | `(tritonExpr| tl.advance($base:tritonExpr, ($_:tritonExpr,*)))
  | `(tritonExpr| tl.advance($base:tritonExpr, [$_:tritonExpr,*])) => pointer aliases base
  | `(tritonExpr| tl.make_block_ptr($_:ident=$base:tritonExpr,
      $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
      $_:ident=($_:tritonExpr,*), $_:ident=($_:num,*))) => pointer aliases base
  | `(tritonExpr| tl.make_block_ptr($_:ident=$base:tritonExpr,
      $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
      $_:ident=($_:tritonExpr,*))) => pointer aliases base
  | _ => Bool.false

/-- The names of `aliases` that `raw` assigns another value than an address from
the same pointer. -/
private partial def rebound (aliases : List Name) (raw : Syntax) : List Name :=
  match (⟨raw⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| $name:ident = $value:tritonExpr) =>
      if pointer aliases value then [] else aliases.filter (· == name.getId.eraseMacroScopes)
  | `(tritonStmt| $_:ident += $_:tritonExpr) | `(tritonStmt| $_:ident -= $_:tritonExpr) => []
  | _ =>
      let suite := raw.getArgs.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{"
      if suite || raw.getKind == nullKind then raw.getArgs.toList.flatMap (rebound aliases)
      else aliases.filter ((Constants.assignedNames raw).map (·.eraseMacroScopes)).contains

/-- The names of `aliases` that keep their pointer through every run of `raws`,
in any order. -/
private partial def kept (aliases : List Name) (raws : Array Syntax) : List Name :=
  let lost := raws.toList.flatMap (rebound aliases)
  if lost.isEmpty then aliases else kept (aliases.filter (!lost.contains ·)) raws

/-- Follow pointer bases, including local block pointers, and lower only the
implicit destination conversion. The expansion of a store converts the value
itself where this pass does not know the pointer: one that depends on the path,
or a component of a tuple. -/
partial def lower (convert : TSyntax `tritonExpr → MacroM (TSyntax `tritonExpr))
    (aliases : List Name) (body : List (TSyntax `tritonStmt)) :
    MacroM (List (TSyntax `tritonStmt)) := do
  match body with
  | [] => return []
  | stmt :: tail => withRef stmt do
    let mut stmt := stmt
    let mut next := kept aliases #[stmt.raw]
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
      let yes := (← lower convert aliases yes.toList).toArray
      let no := (← lower convert aliases no.toList).toArray
      stmt ← `(tritonStmt| if $condition:tritonExpr { $yes* } else { $no* })
    | `(tritonStmt| if $condition:tritonExpr { $yes:tritonStmt* }) =>
      let yes := (← lower convert aliases yes.toList).toArray
      stmt ← `(tritonStmt| if $condition:tritonExpr { $yes* })
    | `(tritonStmt| for $index:ident in range($stop:tritonExpr) { $inner:tritonStmt* }) =>
      let inner := (← lower convert next inner.toList).toArray
      stmt ← `(tritonStmt| for $index:ident in range($stop:tritonExpr) { $inner* })
    | `(tritonStmt| for $index:ident in range($start:tritonExpr, $stop:tritonExpr, $stride:tritonExpr) { $inner:tritonStmt* }) =>
      let inner := (← lower convert next inner.toList).toArray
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
            out := out.set! i (args[i]!.setArgs ((← lower convert next inner.toList).toArray.map (·.raw)))
        return ⟨stmt.raw.setArgs out⟩ :: (← lower convert next tail)
    return stmt::(← lower convert next tail)
end VeriTile.Triton.DSL.RawBodyStores
