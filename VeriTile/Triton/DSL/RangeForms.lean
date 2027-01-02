import Lean
import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.Typing
import VeriTile.Triton.DSL.Expansion.Common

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

The count of a `tl.static_range` loop may read the index of one around it, which
is a number in each iteration: the outer loop is then written out.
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

/-- The mark of a kernel in which a loop reuses the index name of a loop around it, if one of the two is a
`tl.static_range` loop (`SourceBinding.markReusedIndices`). `Typing/PythonNames.lean` gives each index name of
such a kernel a register for its Python integer. -/
syntax (name := tritonPythonIndices) "tl.__python_indices" : tritonStmt
/-- From here on the register `name` holds this natural number, a Python integer. -/
syntax "tl.__python " ident " = " tritonExpr : tritonStmt
/-- The same for an integer that may be negative. -/
syntax "tl.__python_signed " ident " = " tritonExpr : tritonStmt
/-- A loop from 0 to below a Python integer, which may be negative, with this step. -/
syntax "tl.__python_range " ident " in " "(" tritonExpr ", " num ")" " { " tritonStmt* " }" : tritonStmt

namespace RangeForms

/-- A `tl.static_range` operand: an integer literal, or a natural constant
of the kernel. -/
inductive Bound where
  | literal (value : Int)
  | constant (value : TSyntax `term)

def bound (raw : TSyntax `tritonExpr) : MacroM Bound := do
  let raw : TSyntax `tritonExpr := ⟨← foldPythonLiterals raw.raw⟩
  if let some value := pythonIntegerLiteralValue? raw then return .literal value
  match raw with
  | `(tritonExpr| $($t:term)) => return .constant t
  | `(tritonExpr| tl.__rank($_:ident)) =>
      Macro.throwErrorAt raw "tl.static_range: the DSL does not read the rank of a tensor as a count; write the number"
  | _ => return .constant (← withRef raw <| natDimTerm "tl.static_range" raw)

/-- The number of values in Python's `range(start, stop, step)`. -/
def literalCount (start stop step : Int) : Nat :=
  if step > 0 then ((stop - start + (step - 1)) / step).toNat
  else ((start - stop + (-step - 1)) / (-step)).toNat

/-- The most iterations of a `tl.static_range` loop that are written out. -/
def maxIterations : Nat := 64

/-- The start of the name of a variable that holds what another one had before
a loop (`LoopCarries`). -/
def loopEntryPrefix : String := "__before_loop_"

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

private def stepValue (loop : Syntax) (step : Option (TSyntax `tritonExpr)) : MacroM Int := do
  let c : Int ← match step with
    | none => pure 1
    | some step => match ← bound step with
      | .literal v => pure v
      | .constant _ => Macro.throwErrorAt step "tl.static_range: the step is an integer literal"
  if c == 0 then
    Macro.throwErrorAt loop "tl.static_range: the step must not be zero (Python rejects range() with a zero step)"
  return c

/-- The statements a multi-argument `tl.static_range` loop stands for. -/
def unroll (loop : Syntax) (i : Ident) (start stop : TSyntax `tritonExpr)
    (step : Option (TSyntax `tritonExpr)) (body : Array (TSyntax `tritonStmt)) :
    MacroM (Array Syntax) := do
  let a ← bound start
  let b ← bound stop
  let c ← stepValue loop step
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

/-- The index, the bounds and the body of a `tl.static_range` loop as written. -/
def staticLoop? (raw : Syntax) : Option (Ident × List (TSyntax `tritonExpr) × Array (TSyntax `tritonStmt)) :=
  match (⟨raw⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| for $i:ident in tl.static_range($($_:term)) { $body:tritonStmt* }) => some (i, [], body)
  | `(tritonStmt| for $i:ident in tl.static_range($n:num) { $body:tritonStmt* }) =>
      some (i, [⟨n.raw⟩], body)
  | `(tritonStmt| for $i:ident in tl.static_range($n:tritonExpr) { $body:tritonStmt* }) => some (i, [n], body)
  | `(tritonStmt| for $i:ident in tl.static_range($a:tritonExpr, $b:tritonExpr) { $body:tritonStmt* }) =>
      some (i, [a, b], body)
  | `(tritonStmt| for $i:ident in tl.static_range($a:tritonExpr, $b:tritonExpr, $c:tritonExpr) { $body:tritonStmt* }) =>
      some (i, [a, b, c], body)
  | _ => none

/-- Whether a range with a symbolic bound runs, in the scope before the loop. -/
def enters (raw : Syntax) (bounds : List (TSyntax `tritonExpr)) : MacroM (TSyntax `tritonExpr) :=
    withRef raw do
  match bounds with
  | [stop] => `(tritonExpr| 0 < $stop)
  | [start, stop] => `(tritonExpr| $start < $stop)
  | [start, stop, step] =>
      if (← stepValue raw (some step)) < 0 then `(tritonExpr| $start > $stop)
      else `(tritonExpr| $start < $stop)
  | _ =>
      let `(tritonStmt| for $_:ident in tl.static_range($($n:term)) { $_* }) := (⟨raw⟩ : TSyntax `tritonStmt)
        | Macro.throwUnsupported
      `(tritonExpr| $(($n : Nat)) != 0)

/-- Reject a `tl.static_range` whose bounds read a runtime argument of the kernel.
Its value is a tensor, and so is what the kernel assigns to its name; the index
of a `tl.static_range` loop with that name is a number in the loop. -/
partial def rejectRuntimeCounts (runtime : List Name) (raw : Syntax) : MacroM Unit := do
  let mut runtime := runtime
  if let some (index, bounds, _) := staticLoop? raw then
    for bound in bounds do
      if (bound.raw.find? fun node => node.isIdent && runtime.contains node.getId.eraseMacroScopes).isSome then
        Macro.throwErrorAt bound ("tl.static_range" ++ runtimeCountMessage)
    runtime := runtime.filter (· != index.getId.eraseMacroScopes)
  for arg in raw.getArgs do rejectRuntimeCounts runtime arg

/-- The values of the index of a `tl.static_range` loop whose bounds are numbers. -/
def staticValues? (bounds : List (TSyntax `tritonExpr)) : MacroM (Option (List Int)) := do
  let value? (bound : TSyntax `tritonExpr) : MacroM (Option Int) := do
    if let some n := bound.raw.isNatLit? then return some n
    let folded : TSyntax `tritonExpr := ⟨← foldPythonLiterals bound.raw⟩
    return pythonIntegerLiteralValue? folded
  let some values := (← bounds.mapM value?).mapM id | return none
  let (start, stop, step) := match values with
    | [stop] => ((0 : Int), stop, (1 : Int))
    | [start, stop] => (start, stop, 1)
    | [start, stop, step] => (start, stop, step)
    | _ => (0, 0, 0)
  if step == 0 then return none
  return some ((List.range (literalCount start stop step)).map fun k => start + step * (k : Int))

private def reads (name : Name) (raw : Syntax) : Bool :=
  (raw.find? fun node => node.isIdent && node.getId == name).isSome

/-- Whether the count of a loop in `raw` reads `name`. -/
private partial def countReads (name : Name) (raw : Syntax) : Bool :=
  ((staticLoop? raw).any fun (_, bounds, _) => bounds.any (reads name ·.raw)) || raw.getArgs.any (countReads name)

/-- `raw` with `name` replaced by its value where it is read. -/
partial def replaceIndex (name : Name) (value : Int) (raw : Syntax) : MacroM Syntax := do
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $($_:term)) => return raw
  | `(tritonExpr| $i:ident) =>
      unless i.getId == name do return raw
      let magnitude := Syntax.mkNumLit (toString value.natAbs)
      if value < 0 then return (← `(tritonExpr| (-$magnitude:num))).raw
      return (← `(tritonExpr| $magnitude:num)).raw
  | _ => return raw.setArgs (← raw.getArgs.mapM (replaceIndex name value))

/-- The counts of the loops in `raw` with `name` replaced by its value. -/
private partial def fixCounts (name : Name) (value : Int) (raw : Syntax) : MacroM Syntax := do
  let raw := raw.setArgs (← raw.getArgs.mapM (fixCounts name value))
  let some _ := staticLoop? raw | return raw
  let args := raw.getArgs
  let body := (args.findIdx? fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{").getD args.size
  let mut out := args
  for i in [0:body] do
    unless args[i]!.isIdent do out := out.set! i (← foldPythonLiterals (← replaceIndex name value args[i]!))
  return raw.setArgs out

def isMark (raw : Syntax) : Bool := raw.isOfKind ``tritonPythonIndices

/-- The names of the indices of the `tl.static_range` loops in `raw`, also of those that a pass wrote out. -/
partial def indexNames (raw : Syntax) : List Name :=
  let own := if let some (i, _) := staticLoop? raw then [i.getId]
    else if raw.getNumArgs > 1 && raw[0].isAtom && raw[0].getAtomVal.trimAscii.toString == "tl.static_range" then [raw[1].getId]
    else if raw.getNumArgs == 3 && raw[0].isIdent && isPythonIndexLiteral raw[2] then [raw[0].getId] else []
  own ++ raw.getArgs.toList.flatMap indexNames

/-- The loop stores its bounds as Lean numbers, where division by zero is
total. Keep the Python computation for the typing walk, in the same suite as
the loop. An embedded Lean value is already computed by the caller. -/
private def checkedBounds (bounds : List (TSyntax `tritonExpr)) (loop : Array Syntax) :
    MacroM (Array Syntax) := do
  let mut checks := #[]
  for bound in bounds do
    if (bound.raw.find? (fun raw => match (⟨raw⟩ : TSyntax `tritonExpr) with
      | `(tritonExpr| $_:tritonExpr // $_:tritonExpr) | `(tritonExpr| $_:tritonExpr % $_:tritonExpr)
      | `(tritonExpr| tl.cdiv($_:tritonExpr, $_:tritonExpr))
      | `(tritonExpr| triton.cdiv($_:tritonExpr, $_:tritonExpr)) => Bool.true
      | _ => Bool.false)).isSome then
      checks := checks.push (← withRef bound `(tritonStmt| tl.evaluated $bound:tritonExpr)).raw
  return checks ++ loop

/-- Rewrite one node. A statement may become several, so a statement list is
rebuilt from what each of its statements returns. In a kernel with the mark, `followed` are the index names:
the number of one may be known only when the kernel runs, so a range that reads it stays an expression. -/
partial def rewrite (raw : Syntax) (followed : List Name := []) : MacroM (Array Syntax) := withRef raw do
  let .node info kind args := raw | return #[raw]
  if let some (i, bounds, body) := staticLoop? raw then
    if bounds.any fun bound => followed.any (reads · bound.raw) then
      let args ← args.mapIdxM fun k arg => do
        if k > 0 && args[k-1]!.isAtom && args[k-1]!.getAtomVal.trimAscii.toString == "{" then
          return arg.setArgs (← arg.getArgs.mapM (rewrite · followed)).flatten
        else return arg
      return #[.node info kind args]
    if body.any (countReads i.getId ·.raw) && followed.isEmpty then
      let some values ← staticValues? bounds
        | Macro.throwErrorAt raw "tl.static_range: the count of an inner loop reads this index, so this loop is \
            written out when the kernel is read, and its own count must be a number: the DSL does not support \
            another one"
      if values.length > maxIterations then
        Macro.throwErrorAt raw s!"tl.static_range: the count of an inner loop reads this index, so this loop is \
          written out, and the DSL writes out at most {maxIterations} iterations"
      let mut out := #[]
      for value in values do
        let body ← body.mapM fun st => return (⟨← fixCounts i.getId value st.raw⟩ : TSyntax `tritonStmt)
        for st in ← iterations i [value] body do out := out ++ (← rewrite st.raw)
      return out
  if kind == nullKind then
    let mut out := #[]
    for arg in args do out := out ++ (← rewrite arg followed)
    return #[.node info kind out]
  let mut inner := #[]
  for arg in args do
    let parts ← rewrite arg followed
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
      | .constant count => checkedBounds [n] #[(← `(tritonStmt| for $i:ident in tl.static_range($($count)) { $body* })).raw]
  | `(tritonStmt| for $i:ident in tl.static_range($a:tritonExpr, $b:tritonExpr) { $body:tritonStmt* }) =>
      checkedBounds [a, b] (← unroll raw i a b none body)
  | `(tritonStmt| for $i:ident in tl.static_range($a:tritonExpr, $b:tritonExpr, $c:tritonExpr) { $body:tritonStmt* }) =>
      checkedBounds [a, b] (← unroll raw i a b (some c) body)
  | _ => return #[next.raw]

/-- `tl.range` and the multi-argument `tl.static_range` are rewritten before
any other pass reads the body. -/
@[macro tritonBlock]
def rewriteBlock : Macro := fun source => do
  let prepared ← rewrite source (if (source.find? isMark).isSome then (indexNames source).eraseDups else [])
  let prepared := if h : prepared.size = 1 then prepared[0] else source
  if prepared == source then Macro.throwUnsupported
  return prepared

end RangeForms
end VeriTile.Triton.DSL
