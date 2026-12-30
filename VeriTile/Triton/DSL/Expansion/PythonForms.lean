import VeriTile.Triton.DSL.Inference
import VeriTile.Triton.DSL.PythonSyntaxText
import VeriTile.Triton.DSL.ErrorText
import VeriTile.Triton.DSL.RangeForms
import VeriTile.Triton.DSL.RawBodyControl
import VeriTile.Triton.DSL.ConstexprAnnotations
import VeriTile.Triton.DSL.Expansion.Common

/-! Python forms with a direct equivalent in the core statements.

Triton 3.7.1 gives these forms the meaning of the statements they are rewritten
to here (`compiler/code_generator.py`):

* `pass` and a docstring emit nothing;
* `r: int = v` is `r = v`; `r: tl.constexpr = v` keeps `v` a compile-time
  value, so its uses are replaced by `v` (`visit_AnnAssign`);
* `(a, b) = …` and `a, b = (…)` are `a, b = …`;
* an expression alone on its line is evaluated and its value is not used;
* a `while` that counts to a bound is a `range` loop.

Every other statement is left as it is. -/

namespace VeriTile.Triton.DSL
open Lean Elab Term

namespace PythonForms

private def isStmtBlock (args : Array Syntax) (i : Nat) : Bool :=
  let atom (j : Nat) (text : String) := match args[j]? with
    | some a => a.isAtom && a.getAtomVal.trimAscii.toString == text
    | none => Bool.false
  i > 0 && atom (i - 1) "{" && atom (i + 1) "}"

/-- Names a statement assigns, in its nested blocks too. -/
partial def writtenNames (raw : Syntax) : List Name :=
  let args := raw.getArgs
  let assignment := args.findIdx? fun arg => arg.isAtom &&
    ["=", ":=", "+=", "-=", "*=", "/=", ">>="].contains arg.getAtomVal.trimAscii.toString
  let rec identifiers (raw : Syntax) : List Name :=
    if raw.isIdent then [raw.getId.eraseMacroScopes] else raw.getArgs.toList.flatMap identifiers
  let direct := match assignment with
    | some n => if raw.getKind == ``tritonAnnAssign then [raw[0].getId.eraseMacroScopes]
        else (args.toList.take n).flatMap identifiers
    | none => []
  let binder := if args.size > 1 && args[0]!.isAtom && args[1]!.isIdent &&
      ["for", "tl.for", "tl.static_range"].contains (args[0]!.getAtomVal.trimAscii.toString)
    then [args[1]!.getId.eraseMacroScopes] else []
  direct ++ binder ++ (List.range args.size).flatMap fun i =>
    if isStmtBlock args i then args[i]!.getArgs.toList.flatMap writtenNames else []

/-- The expression forms: `a if c else b` without parentheses, Python's `max`,
and the host function `triton.cdiv` on constants. -/
partial def lowerExpressions (raw : Syntax) : MacroM Syntax := withRef raw do
  if raw.getKind == choiceKind then return raw.setArgs (← raw.getArgs.mapM lowerExpressions)
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let raw := raw.setArgs (← raw.getArgs.mapM lowerExpressions)
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $a:tritonExpr if $c:tritonExpr else $b:tritonExpr) =>
      return (← `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr))).raw
  | _ => return raw

/-- `x.T` of a tensor `x` is `tl.trans(x)`. `x is None` is `False` and `x is not None` is `True`: the DSL
has no variable that holds `None`, and rejects an assignment of it. An argument that may be `None` is declared with
`optional_pointers`, whose pass runs before this one. -/
private partial def lowerNames (written : List Name) (raw : Syntax) : TermElabM Syntax := withRef raw do
  let check (i : Ident) : TermElabM Unit := do
    let name := i.getId.eraseMacroScopes
    unless written.contains name || ((← getLCtx).findFromUserName? name).isSome ||
        !(← resolveGlobalName name).isEmpty do
      throwErrorAt i "name '{name}' is not defined"
  let constant (name : Name) : TermElabM Syntax := do
    let value : Ident := mkIdent name
    return (← `(tritonExpr| $value:ident)).raw
  if raw.getKind == ``tritonIsNotNone || raw.getKind == ``tritonIsNone then
    -- In a pasted body the value of an argument may stand here.
    if raw[0].isIdent then check ⟨raw[0]⟩
    return ← constant (if raw.getKind == ``tritonIsNotNone then `True else `False)
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $i:ident) =>
      if let .str tensor "T" := i.getId.eraseMacroScopes then
        if written.contains tensor then
          let source := mkIdentFrom i tensor
          return (← `(tritonExpr| tl.trans($source:ident))).raw
      return raw
  | _ => return raw.setArgs (← raw.getArgs.mapM (lowerNames written))

/-- Replace a compile-time name by its value wherever it is read. -/
private partial def substitute (name : Name) (value : TSyntax `tritonExpr) (raw : Syntax) : MacroM Syntax := withRef raw do
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  if let `(tritonExpr| $i:ident) := (⟨raw⟩ : TSyntax `tritonExpr) then
    if i.getId.eraseMacroScopes == name then
      match value with
      | `(tritonExpr| $_:num) | `(tritonExpr| $_:ident) => return value.raw
      | _ => return (← `(tritonExpr| ($value:tritonExpr))).raw
    return raw
  if let `(tritonExpr| $x:tritonExpr[$i:ident]) := (⟨raw⟩ : TSyntax `tritonExpr) then
    -- The index of a component is a bare name, no expression.
    let x : TSyntax `tritonExpr := ⟨← substitute name value x.raw⟩
    unless i.getId.eraseMacroScopes == name do return (← `(tritonExpr| $x:tritonExpr[$i:ident])).raw
    let rec index (value : TSyntax `tritonExpr) : MacroM Syntax := do
      match value with
      | `(tritonExpr| ($e:tritonExpr)) => index e
      | `(tritonExpr| $n:num) => return (← `(tritonExpr| $x:tritonExpr[$n:num])).raw
      | `(tritonExpr| -$n:num) => return (← `(tritonExpr| $x:tritonExpr[-$n:num])).raw
      | `(tritonExpr| $k:ident) => return (← `(tritonExpr| $x:tritonExpr[$k:ident])).raw
      | _ => return (← `(tritonExpr| $x:tritonExpr[($value:tritonExpr)])).raw
    return ← index value
  return raw.setArgs (← raw.getArgs.mapM (substitute name value))

private partial def readNames (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes] else raw.getArgs.toList.flatMap readNames

/-- The names that hold the `count` values of the statement `st`, which has
place `index` in its block. -/
private def heldNames (st : Syntax) (index count : Nat) : Array Ident :=
  (Array.range count).map fun k =>
    mkIdentFrom st (Name.mkSimple s!"__held_{(st.getPos?.getD 0).byteIdx}_{index}_{k}")

private def assignHeld (targets held : Array Ident) : MacroM (Array (TSyntax `tritonStmt)) :=
  (targets.zip held).mapM fun (target, name) => do
    let value ← `(tritonExpr| $name:ident)
    `(tritonStmt| $target:ident = $value:tritonExpr)

/-- `targets = values` with several of each. Python computes every value on the
right before it assigns a name, and the core language assigns one after the
other. Where a value reads an earlier target, these are the statements that
first hold all values in names of their own; otherwise the result is `none`, and
the assignment can stay as it is. `index` is the place of the statement `st` in
its block. The targets are names of the kernel, or the components of a variable
that holds a tuple (`expandTupleVariables`). -/
def holdValues? (st : Syntax) (index : Nat) (targets : Array Ident) (values : Array (TSyntax `tritonExpr)) :
    MacroM (Option (Array (TSyntax `tritonStmt))) := withRef st do
  let reads := values.map fun value => (readNames value.raw).map (·.getRoot)
  let conflict := (List.range values.size).any fun i =>
    (targets.toList.take i).any fun target => reads[i]!.contains target.getId.eraseMacroScopes
  unless conflict do return none
  let held := heldNames st index values.size
  let first ← (held.zip values).mapM fun (name, value) => `(tritonStmt| $name:ident = $value:tritonExpr)
  return some (first ++ (← assignHeld targets held))

/-- The same for the two results of one call: `v, i = tl.max(v, …)`,
`v, i = tl.min(v, …)` and `a, b = tl.broadcast(c, a)`. The core language writes
the first result before it computes the second, so where the second reads the
first target, both results are held first. -/
def holdResults? (st : TSyntax `tritonStmt) (index : Nat) : MacroM (Option (Array (TSyntax `tritonStmt))) := withRef st do
  let parts? := match st with
    | `(tritonStmt| $a:ident, $b:ident = tl.broadcast($_:tritonExpr, $second:tritonExpr))
    | `(tritonStmt| $a:ident, $b:ident := tl.broadcast($_:tritonExpr, $second:tritonExpr))
    | `(tritonStmt| $a:ident, $b:ident = tl.max($second:tritonExpr $[, $_:tritonReduceKwarg]*))
    | `(tritonStmt| $a:ident, $b:ident := tl.max($second:tritonExpr $[, $_:tritonReduceKwarg]*))
    | `(tritonStmt| $a:ident, $b:ident = tl.min($second:tritonExpr $[, $_:tritonReduceKwarg]*))
    | `(tritonStmt| $a:ident, $b:ident := tl.min($second:tritonExpr $[, $_:tritonReduceKwarg]*)) => some (a, b, second)
    | _ => none
  let some (a, b, second) := parts? | return none
  unless ((readNames second.raw).map (·.getRoot)).contains a.getId.eraseMacroScopes do return none
  let held := heldNames st index 2
  -- The targets are the first and the third argument of each of these nodes.
  let call : TSyntax `tritonStmt := ⟨(st.raw.setArg 0 held[0]!).setArg 2 held[1]!⟩
  return some (#[call] ++ (← assignHeld #[a, b] held))

/-- Whether an expression calls a function whose value is known only when the
kernel runs. -/
partial def readsRuntime (raw : Syntax) : Bool :=
  (raw.isAtom && ["tl.program_id", "tl.num_programs", "tl.load", "tl.arange", "tl.atomic", "tl.full",
    "tl.zeros", "tl.rand"].any fun head => raw.getAtomVal.trimAscii.toString.startsWith head) ||
  raw.getArgs.any readsRuntime

/-- The targets of `v, i = tl.max(x, …, keep_dims=True)`, the call without that
argument, and the axis. -/
private def keptIndices? (st : TSyntax `tritonStmt) : TermElabM (Option (Syntax × Syntax × String × String)) := do
  let (value, index, head, e, kwargs) ← match st with
    | `(tritonStmt| $v:ident, $i:ident = tl.max($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => pure (v, i, "tl.max(", e, kwargs)
    | `(tritonStmt| $v:ident, $i:ident = tl.min($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => pure (v, i, "tl.min(", e, kwargs)
    | _ => return none
  let texts := kwargs.toList.map fun kwarg => String.ofList ((PythonSyntaxText.render kwarg).toList.filter (!·.isWhitespace))
  let kept := texts.find? fun text => text.toLower == "keep_dims=true"
  if kept.isNone then return none
  let some along := (texts.find? (·.startsWith "axis=")).map fun text => (text.drop 5).toString |
    throwErrorAt st "{head.dropEnd 1} return_indices requires an explicit axis"
  let others := texts.filter (some · != kept)
  return some (value, index, head ++ String.intercalate ", " (PythonSyntaxText.render e :: others) ++ ")", along)

private def annotationNames : List String :=
  ["int", "float", "bool", "tl.constexpr", "tl.tensor", "triton.language.constexpr"]

mutual

private partial def lowerNested (written : List Name) (raw : Syntax) : TermElabM Syntax := withRef raw do
  let args := raw.getArgs
  let mut out := args
  for i in [0:args.size] do
    if isStmtBlock args i then
      let body ← lowerBlock written (args[i]!.getArgs.map fun st => ⟨st⟩)
      out := out.set! i (args[i]!.setArgs (body.map (·.raw)))
  return raw.setArgs out

/-- One list of statements. `written` are the names the kernel assigns: a name
outside it is an argument or a constant of the kernel. -/
private partial def lowerBlock (written : List Name) (stmts : Array (TSyntax `tritonStmt)) :
    TermElabM (Array (TSyntax `tritonStmt)) := do
  let mut out : Array (TSyntax `tritonStmt) := #[]
  let mut todo := stmts.toList
  let mut separated := Bool.false
  let mut first := Bool.true
  repeat
    let st :: rest := todo | break
    todo := rest
    let kind := st.raw.getKind
    if kind == ``tritonSemicolon then
      if first || separated then throwErrorAt st "`;` must follow a statement"
      separated := Bool.true
      continue
    separated := Bool.false
    first := Bool.false
    if kind == ``tritonPass || kind == ``tritonDocstring then continue
    if kind == ``tritonExprStmt then
      let e : TSyntax `tritonExpr := ⟨st.raw[st.raw.getNumArgs - 1]⟩
      if e.raw.getNumArgs > 0 && e.raw[0].isAtom && e.raw[0].getAtomVal.trimAscii.toString == "tl.advance(" then
        throwErrorAt e "tl.advance: the result is not used, and the call does not move its argument. Assign \
          the result to a variable, or remove the call"
      let unused := mkIdentFrom st (Name.mkSimple s!"__unused_{(st.raw.getPos?.getD 0).byteIdx}_{out.size}")
      out := out.push (← withRef st `(tritonStmt| $unused:ident = $e:tritonExpr))
      continue
    if kind == ``tritonAnnAssign then
      let target : TSyntax `ident := ⟨st.raw[0]⟩
      let annotation := String.ofList <| (st.raw[2].reprint.getD "").trimAscii.toString.toList.filter fun c => c != '«' && c != '»'
      let value : TSyntax `tritonExpr := ⟨st.raw[4]⟩
      unless annotationNames.contains annotation || !st.raw[2].isIdent do
        throwErrorAt st.raw[2] "the annotation `{ErrorText.shown st.raw[2]}` is not a name the DSL knows; \
          write `int`, `float`, `tl.constexpr` or a Triton type"
      if annotation != "tl.constexpr" && annotation != "triton.language.constexpr" then
        out := out.push (← withRef st `(tritonStmt| $target:ident = $value:tritonExpr))
        continue
      let name := target.getId.eraseMacroScopes
      if rest.any fun after => (writtenNames after.raw).contains name then
        throwErrorAt st "`{name}` is annotated as a constexpr and assigned again; the DSL keeps a constexpr fixed"
      if readsRuntime value.raw || (readNames value.raw).any (written.contains ·) then
        throwErrorAt value "`{name}` is annotated as a constexpr, and its value is not known when the \
          kernel is compiled; drop the annotation"
      todo ← liftMacroM <| rest.mapM fun after => return ⟨← substitute name value after.raw⟩
      continue
    let broadcast? : Option (TSyntax `tritonExpr × TSyntax `tritonExpr) := match st with
      | `(tritonStmt| $_:ident = tl.broadcast($a:tritonExpr, $b:tritonExpr)) => some (a, b)
      | _ => none
    if broadcast?.isSome || kind == ``tritonSplitVariable then
      -- A variable that holds the two results.
      let target : TSyntax `ident := ⟨st.raw[0]⟩
      let part (k : Nat) := mkIdentFrom st (Name.mkSimple s!"__pair_{(st.raw.getPos?.getD 0).byteIdx}_{out.size}_{k}")
      let (x, y) := (part 0, part 1)
      if let some (source, other) := broadcast? then
        out := out.push (← withRef st `(tritonStmt| $x:ident, $y:ident = tl.broadcast($source:tritonExpr, $other:tritonExpr)))
      else
        let source : TSyntax `tritonExpr := ⟨st.raw[3]⟩
        out := out.push (← withRef st `(tritonStmt| $x:ident, $y:ident = tl.split($source:tritonExpr)))
      let ex ← `(tritonExpr| $x:ident)
      let ey ← `(tritonExpr| $y:ident)
      out := out.push (← withRef st `(tritonStmt| $target:ident = $ex:tritonExpr, $ey:tritonExpr))
      continue
    -- `v, i = tl.max(x, axis, return_indices=True, keep_dims=True)`: the two
    -- results, each with the axis of length 1 put back.
    if let some (value, index, call, along) ← keptIndices? st then
      let part (k : Nat) := mkIdentFrom st (Name.mkSimple s!"__reduced_{(st.raw.getPos?.getD 0).byteIdx}_{out.size}_{k}")
      let (x, y) := (part 0, part 1)
      let reduced ← match Parser.runParserCategory (← getEnv) `tritonStmt s!"{x.getId}, {y.getId} = {call}" with
        | .ok parsed => pure (PythonSyntaxText.relocate st parsed)
        | .error message => throwErrorAt st "{message}"
      out := out.push ⟨reduced⟩
      for (target, source) in [(value, x), (index, y)] do
        match Parser.runParserCategory (← getEnv) `tritonStmt
            s!"{PythonSyntaxText.render target} = tl.expand_dims({source.getId}, {along})" with
        | .ok parsed => out := out.push ⟨PythonSyntaxText.relocate st parsed⟩
        | .error message => throwErrorAt st "{message}"
      continue
    if kind == ``tritonTupleCallVariable then
      -- `t = tl.rand4x(…)`: the results are named, then the names are the tuple.
      let target : TSyntax `ident := ⟨st.raw[0]⟩
      let count := if st.raw[2].getKind == ``tritonPairCall then 2 else 4
      let parts := (Array.range count).map fun k => mkIdentFrom st
        (Name.mkSimple s!"__part_{(st.raw.getPos?.getD 0).byteIdx}_{out.size}_{k}")
      let names := String.intercalate ", " (parts.toList.map fun part => part.getId.toString)
      match Parser.runParserCategory (← getEnv) `tritonStmt
          (names ++ " = " ++ PythonSyntaxText.render st.raw[2]) with
      | .ok parsed => out := out.push ⟨PythonSyntaxText.relocate st parsed⟩
      | .error _ => throwErrorAt st "the DSL does not support the statement `{ErrorText.shown st}`"
      let (x, y, more) := (parts[0]!, parts[1]!, parts.extract 2 count)
      let ex ← `(tritonExpr| $x:ident)
      let ey ← `(tritonExpr| $y:ident)
      let rest ← more.mapM fun part => `(tritonExpr| $part:ident)
      out := out.push (← withRef st
        `(tritonStmt| $target:ident = $ex:tritonExpr, $ey:tritonExpr $[, $rest:tritonExpr]*))
      continue
    if kind == ``tritonTupleBindNested then
      -- `x = ((a, b))` is `x = (a, b)`.
      let mut tuple := st.raw[4]
      while tuple.getKind == ``tritonNestedTupleMore do tuple := tuple[1]
      let target : Ident := ⟨st.raw[0]⟩
      let more : Array Ident := st.raw[1].getArgs.map fun part => ⟨part[1]⟩
      let same : TSyntax `tritonStmt ← withRef st do
        if more.isEmpty then
          match (⟨tuple⟩ : TSyntax `tritonNestedTuple) with
          | `(tritonNestedTuple| ($x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)) =>
              `(tritonStmt| $target:ident = ($x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*))
          | `(tritonNestedTuple| ($x:tritonExpr,)) => `(tritonStmt| $target:ident = ($x:tritonExpr,))
          | _ => throwUnsupportedSyntax
        else
          let `(tritonNestedTuple| ($x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)) :=
              (⟨tuple⟩ : TSyntax `tritonNestedTuple) |
            throwErrorAt st "{more.size + 1} names for a tuple of 1 value: Python rejects this"
          let second := more[0]!
          let others := more.extract 1 more.size
          `(tritonStmt| $target:ident, $second:ident $[, $others:ident]* = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)
      todo := same :: rest
      continue
    if [``tritonTargetTuple, ``tritonTargetTupleOfTuple, ``tritonTupleOfTuple].contains kind then
      let text := PythonSyntaxText.render st.raw
      let text := if kind != ``tritonTupleOfTuple then
          -- `(a, b) = v`: without the first pair of parentheses.
          let inside := (text.trimAscii.toString.drop 1).toString
          match inside.splitOn ")" with
          | head :: tail => head.trimAscii.toString ++ " " ++ String.intercalate ")" tail
          | [] => inside
        else
          let parts := text.splitOn "="
          let right := (String.intercalate "=" parts.tail!).trimAscii.toString
          parts.head! ++ "= " ++ ((right.drop 1).dropEnd 1).toString
      match Parser.runParserCategory (← getEnv) `tritonStmt text with
      | .ok parsed => todo := ⟨PythonSyntaxText.relocate st parsed⟩ :: rest
      | .error _ => throwErrorAt st "the DSL does not support the statement `{ErrorText.shown st}`"
      continue
    if let some held ← liftMacroM <| holdResults? st out.size then
      out := out ++ held
      continue
    let parts? := match st with
      | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)
      | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* := $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*) =>
          some (#[a, b] ++ more, #[x, y] ++ rest)
      | _ => none
    if let some (targets, values) := parts? then
      unless targets.size == values.size do
        throwErrorAt st "multiple assignment: left side has {targets.size} targets but right side has {values.size} values"
      if let some held ← liftMacroM <| holdValues? st out.size targets values then
        out := out ++ held
        continue
      -- A Python number is a tensor of its own once it is assigned, as in an
      -- assignment to one name.
      if values.any fun value => (pythonConstant? value).isSome then
        for (target, value) in targets.zip values do
          out := out.push (← withRef st `(tritonStmt| $target:ident = $value:tritonExpr))
        continue
    out := out.push ⟨← lowerNested written st.raw⟩
  return out

end

/-- `offset + p` of a pointer argument `p` is `p + offset`: Triton 3.7.1 puts
the pointer first (`semantic.add`). -/
partial def pointersFirst (pointers : List Name) (raw : Syntax) : MacroM Syntax := withRef raw do
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let raw := raw.setArgs (← raw.getArgs.mapM (pointersFirst pointers))
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $a:tritonExpr + $p:ident) =>
      if pointers.contains p.getId.eraseMacroScopes &&
          !(readNames a.raw).any (pointers.contains ·) then
        return (← `(tritonExpr| $p:ident + ($a:tritonExpr))).raw
      return raw
  | _ => return raw

/-- The pass over a whole kernel body. -/
def lower (stmts : Array (TSyntax `tritonStmt)) : TermElabM (Array (TSyntax `tritonStmt)) := do
  let stmts ← liftMacroM <| stmts.mapM fun st => return (⟨← lowerExpressions st.raw⟩ : TSyntax `tritonStmt)
  let plain := stmts.filter fun st => st.raw.getKind != ``tritonAnnAssign
  let written := plain.toList.flatMap fun st => writtenNames st.raw
  let stmts ← stmts.mapM fun st => return (⟨← lowerNames written st.raw⟩ : TSyntax `tritonStmt)
  let lowered ← lowerBlock written stmts
  return lowered

end PythonForms
end VeriTile.Triton.DSL
