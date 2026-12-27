import Lean
import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.Typing

/-!
`tl.range(...)` and the two- and three-argument `tl.static_range`.

Triton 3.7.1 compiles `tl.range(a, b, c)` to the same loop as `range(a, b, c)`;
its keywords (`num_stages`, `loop_unroll_factor`, `flatten`,
`disallow_acc_multi_buffer`, `warp_specialize`, `disable_licm`) only attach
scheduling attributes to that loop. `tl.static_range(a, b, c)` is unrolled over Python's
`range(a, b, c)`, with the index a Python integer.

Both are rewritten here, before the body is expanded, to forms the expansion
already has: `tl.range` to `range`, and `tl.static_range(a, b, c)` with
literal bounds to its iterations written one after another, each starting
with the index bound to its Python integer. `tl.static_range(0, n)` is
`tl.static_range(n)`. With a bound that is a constant of the kernel the loop is
kept; a negative step or a negative literal bound makes its index an integer.
-/

namespace VeriTile.Triton.DSL
open Lean

declare_syntax_cat tritonRangeKwarg (behavior := both)
syntax &"num_stages" "=" num : tritonRangeKwarg
syntax &"num_stages" "=" ident : tritonRangeKwarg
syntax &"num_stages" "=" "$(" term ")" : tritonRangeKwarg
syntax &"loop_unroll_factor" "=" num : tritonRangeKwarg
syntax &"loop_unroll_factor" "=" ident : tritonRangeKwarg
syntax &"loop_unroll_factor" "=" "$(" term ")" : tritonRangeKwarg
-- A pasted Python source reaches the DSL with `True` spelled `true`.
syntax &"flatten" "=" (&"True" <|> &"False" <|> "true" <|> "false") : tritonRangeKwarg
syntax &"disallow_acc_multi_buffer" "=" (&"True" <|> &"False" <|> "true" <|> "false") : tritonRangeKwarg
syntax &"warp_specialize" "=" (&"True" <|> &"False" <|> "true" <|> "false") : tritonRangeKwarg
syntax &"disable_licm" "=" (&"True" <|> &"False" <|> "true" <|> "false") : tritonRangeKwarg

syntax "for " ident " in " "tl.range(" tritonExpr ("," tritonRangeKwarg)* ")"
  " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "tl.range(" tritonExpr ", " tritonExpr ("," tritonRangeKwarg)* ")"
  " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "tl.range(" tritonExpr ", " tritonExpr ", " tritonExpr
  ("," tritonRangeKwarg)* ")" " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "tl.static_range(" notFollowedBy("$(") notFollowedBy(num ")") tritonExpr ")"
  " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "tl.static_range(" tritonExpr ", " tritonExpr ")"
  " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "tl.static_range(" tritonExpr ", " tritonExpr ", " tritonExpr ")"
  " { " tritonStmt* " }" : tritonStmt
/-- What a multi-argument `tl.static_range` whose bounds are not all literals
is rewritten to: natural constants for the start, stop and step. -/
syntax "tl.static_range " ident " in " "$(" term ")" ", " "$(" term ")" ", " "$(" term ")"
  " { " tritonStmt* " }" : tritonStmt

/-- The same with signed bounds: integer constants for the start and stop and
the magnitude of the step, counting up. -/
syntax "tl.static_range " ident " in " &"ascending " "$(" term ")" ", " "$(" term ")" ", " "$(" term ")"
  " { " tritonStmt* " }" : tritonStmt
/-- The same counting down by the magnitude of the step. -/
syntax "tl.static_range " ident " in " &"descending " "$(" term ")" ", " "$(" term ")" ", " "$(" term ")"
  " { " tritonStmt* " }" : tritonStmt

namespace RangeForms

/-- A `tl.static_range` operand: an integer literal, or a natural constant
of the kernel. -/
inductive Bound where
  | literal (value : Int)
  | constant (value : TSyntax `term)

def bound (raw : TSyntax `tritonExpr) : MacroM Bound := do
  match raw with
  | `(tritonExpr| $n:num) => return .literal n.getNat
  | `(tritonExpr| -$n:num) => return .literal (-(n.getNat : Int))
  | `(tritonExpr| $($t:term)) => return .constant t
  | _ => return .constant (← withRef raw <| natDimTerm "tl.static_range" raw)

/-- The number of values in Python's `range(start, stop, step)`. -/
def literalCount (start stop step : Int) : Nat :=
  if step > 0 then ((stop - start + (step - 1)) / step).toNat
  else ((start - stop + (-step - 1)) / (-step)).toNat

/-- The most iterations of a `tl.static_range` loop that are written out. -/
def maxIterations : Nat := 64

/-- The iterations of an unrolled loop one after another. The index is a Python
integer in each, not a tensor; the literal carries the mark that says so.

A `return` of the loop body itself ends the statements of its iteration. Triton
still compiles the ones after the iteration, which never run, so it becomes a
`return` under a condition that holds. -/
def iterations (i : Ident) (values : List Int) (body : Array (TSyntax `tritonStmt)) :
    MacroM (Array (TSyntax `tritonStmt)) := do
  let body ← match body.findIdx? (·.raw.getKind == ``tritonReturn) with
    | some place => pure ((body.extract 0 place).push (← `(tritonStmt| if true { return })))
    | none => pure body
  let mut out := #[]
  for value in values do
    let index := Syntax.mkNumLit (toString value.natAbs) pythonIndexLiteralInfo
    let assign ← if value < 0 then `(tritonStmt| $i:ident = -$index:num)
      else `(tritonStmt| $i:ident = $index:num)
    out := (out.push assign) ++ body
  return out

/-- The statements a multi-argument `tl.static_range` loop stands for. -/
def unroll (loop : Syntax) (i : Ident) (start stop : TSyntax `tritonExpr)
    (step : Option (TSyntax `tritonExpr)) (body : Array (TSyntax `tritonStmt)) :
    MacroM (Array Syntax) := do
  let a ← bound start
  let b ← bound stop
  let c : Int ← match step with
    | none => pure 1
    | some step => match ← bound step with
      | .literal v => pure v
      | .constant _ => Macro.throwErrorAt step "tl.static_range: the step is an integer literal"
  if c == 0 then
    Macro.throwErrorAt loop "tl.static_range: the step must not be zero (Python rejects range() with a zero step)"
  match a, b with
  | .literal a, .literal b =>
      let count := literalCount a b c
      if a == 0 && c == 1 then
        let n := Syntax.mkNumLit (toString count)
        return #[(← `(tritonStmt| for $i:ident in tl.static_range($n:num) { $body* })).raw]
      if count > maxIterations then
        Macro.throwErrorAt loop s!"tl.static_range: with a start or a step, at most {maxIterations} iterations are unrolled"
      return (← iterations i ((List.range count).map fun k => a + c * (k : Int)) body).map (·.raw)
  | _, _ =>
      -- A bound that is a constant of the kernel: the loop is kept, counting
      -- from the start by the step, with a Python-integer index.
      let negative : Bound → Bool
        | .literal v => v < 0
        | .constant _ => Bool.false
      let magnitude : TSyntax `term := ⟨Syntax.mkNumLit (toString c.natAbs)⟩
      if c < 0 || negative a || negative b then
        -- Signed bounds, or a count downwards: the index is an integer.
        let signed : Bound → MacroM (TSyntax `term)
          | .constant t => `((($t : Nat) : Int))
          | .literal v => do
              let n : TSyntax `term := ⟨Syntax.mkNumLit (toString v.natAbs)⟩
              if v < 0 then `((-($n : Int))) else `((($n : Int)))
        let start' ← signed a
        let stop' ← signed b
        if c < 0 then
          return #[(← `(tritonStmt| tl.static_range $i:ident in descending $($start'), $($stop'), $($magnitude) { $body* })).raw]
        return #[(← `(tritonStmt| tl.static_range $i:ident in ascending $($start'), $($stop'), $($magnitude) { $body* })).raw]
      let constant : Bound → TSyntax `term
        | .constant t => t
        | .literal v => ⟨Syntax.mkNumLit (toString v.toNat)⟩
      let start' := constant a
      let stop' := constant b
      if c == 1 then
        if let .literal 0 := a then
          return #[(← `(tritonStmt| for $i:ident in tl.static_range($($stop')) { $body* })).raw]
      return #[(← `(tritonStmt| tl.static_range $i:ident in $($start'), $($stop'), $($magnitude) { $body* })).raw]

/-- Rewrite one node. A statement may become several, so a statement list is
rebuilt from what each of its statements returns. -/
partial def rewrite (raw : Syntax) : MacroM (Array Syntax) := do
  let .node info kind args := raw | return #[raw]
  if kind == nullKind then
    let mut out := #[]
    for arg in args do out := out ++ (← rewrite arg)
    return #[.node info kind out]
  let mut inner := #[]
  for arg in args do
    let parts ← rewrite arg
    inner := inner.push (if h : parts.size = 1 then parts[0] else mkNullNode parts)
  let next : TSyntax `tritonStmt := ⟨.node info kind inner⟩
  match next with
  | `(tritonStmt| for $i:ident in tl.range($n:tritonExpr $[, $_:tritonRangeKwarg]*) { $body:tritonStmt* }) =>
      -- Triton visits the bound of Python's `range(e)` twice, that of
      -- `tl.range(e)` once, which an atomic in it can tell.
      if (n.raw.find? fun node => node.isAtom && node.getAtomVal.trimAscii.toString.startsWith "tl.atomic_").isSome then
        return #[(← `(tritonStmt| for $i:ident in range(0, $n) { $body* })).raw]
      return #[(← `(tritonStmt| for $i:ident in range($n) { $body* })).raw]
  | `(tritonStmt| for $i:ident in tl.range($a:tritonExpr, $b:tritonExpr $[, $_:tritonRangeKwarg]*) { $body:tritonStmt* }) =>
      return #[(← `(tritonStmt| for $i:ident in range($a, $b) { $body* })).raw]
  | `(tritonStmt| for $i:ident in tl.range($a:tritonExpr, $b:tritonExpr, $c:tritonExpr $[, $_:tritonRangeKwarg]*) { $body:tritonStmt* }) =>
      return #[(← `(tritonStmt| for $i:ident in range($a, $b, $c) { $body* })).raw]
  | `(tritonStmt| for $i:ident in tl.static_range($n:tritonExpr) { $body:tritonStmt* }) =>
      match ← bound n with
      | .literal v =>
          let count := Syntax.mkNumLit (toString v.toNat)
          return #[(← `(tritonStmt| for $i:ident in tl.static_range($count:num) { $body* })).raw]
      | .constant count => return #[(← `(tritonStmt| for $i:ident in tl.static_range($($count)) { $body* })).raw]
  | `(tritonStmt| for $i:ident in tl.static_range($a:tritonExpr, $b:tritonExpr) { $body:tritonStmt* }) =>
      unroll raw i a b none body
  | `(tritonStmt| for $i:ident in tl.static_range($a:tritonExpr, $b:tritonExpr, $c:tritonExpr) { $body:tritonStmt* }) =>
      unroll raw i a b (some c) body
  | _ => return #[next.raw]

/-- `tl.range` and the multi-argument `tl.static_range` are rewritten before
any other pass reads the body. -/
@[macro tritonBlock]
def rewriteBlock : Macro := fun source => do
  let prepared ← rewrite source
  let prepared := if h : prepared.size = 1 then prepared[0] else source
  if prepared == source then Macro.throwUnsupported
  return prepared

end RangeForms
end VeriTile.Triton.DSL
