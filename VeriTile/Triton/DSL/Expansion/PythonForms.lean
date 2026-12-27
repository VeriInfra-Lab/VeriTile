import VeriTile.Triton.DSL.Inference
import VeriTile.Triton.DSL.PythonCallForms
import VeriTile.Triton.DSL.RawBodyControl

/-! Python forms with a direct equivalent in the core statements.

Triton 3.7.1 gives these forms the meaning of the statements they are rewritten
to here (`compiler/code_generator.py`):

* `pass` and a docstring emit nothing;
* `assert c, "m"` is `tl.device_assert(c, "m")` (`visit_Assert`);
* `r: int = v` is `r = v`; `r: tl.constexpr = v` keeps `v` a compile-time
  value, so its uses are replaced by `v` (`visit_AnnAssign`);
* `(a, b) = …` and `a, b = (…)` are `a, b = …`;
* an expression alone on its line is evaluated and its value is not used;
* a `while` that counts to a bound is a `range` loop;
* the statements after a `return` are not compiled (`visit_compound_statement`),
  and a path that returns skips the statements after its `if`.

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
partial def lowerExpressions (raw : Syntax) : MacroM Syntax := do
  if raw.getKind == choiceKind then return raw.setArgs (← raw.getArgs.mapM lowerExpressions)
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let raw := raw.setArgs (← raw.getArgs.mapM lowerExpressions)
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $a:tritonExpr if $c:tritonExpr else $b:tritonExpr) =>
      return (← `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr))).raw
  | _ => return raw

/-- `x.T` of a tensor `x` is `tl.trans(x)`. `x is None` is `False` and `x is not None` is `True`: a name of a kernel
holds a value. An argument that may be `None` is declared with
`optional_pointers`, whose pass runs before this one. -/
private partial def lowerNames (written : List Name) (raw : Syntax) : TermElabM Syntax := do
  let check (i : Ident) : TermElabM Unit := do
    let name := i.getId.eraseMacroScopes
    unless written.contains name || ((← getLCtx).findFromUserName? name).isSome ||
        !(← resolveGlobalName name).isEmpty do
      throwErrorAt i "name '{name}' is not defined"
  let constant (name : Name) : TermElabM Syntax := do
    let value : Ident := mkIdent name
    return (← `(tritonExpr| $value:ident)).raw
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $i:ident is not None) => check i; return ← constant `True
  | `(tritonExpr| $i:ident is None) => check i; return ← constant `False
  | `(tritonExpr| $i:ident) =>
      if let .str tensor "T" := i.getId.eraseMacroScopes then
        if written.contains tensor then
          let source := mkIdentFrom i tensor
          return (← `(tritonExpr| tl.trans($source:ident))).raw
      return raw
  | _ => return raw.setArgs (← raw.getArgs.mapM (lowerNames written))

/-- Replace a compile-time name by its value wherever it is read. -/
private partial def substitute (name : Name) (value : TSyntax `tritonExpr) (raw : Syntax) : MacroM Syntax := do
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  if let `(tritonExpr| $i:ident) := (⟨raw⟩ : TSyntax `tritonExpr) then
    if i.getId.eraseMacroScopes == name then
      match value with
      | `(tritonExpr| $_:num) | `(tritonExpr| $_:ident) => return value.raw
      | _ => return (← `(tritonExpr| ($value:tritonExpr))).raw
    return raw
  return raw.setArgs (← raw.getArgs.mapM (substitute name value))

private partial def readNames (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes] else raw.getArgs.toList.flatMap readNames

private partial def readsRuntime (raw : Syntax) : Bool :=
  (raw.isAtom && ["tl.program_id", "tl.num_programs", "tl.load", "tl.arange", "tl.atomic", "tl.full",
    "tl.zeros", "tl.rand"].any fun head => raw.getAtomVal.trimAscii.toString.startsWith head) ||
  raw.getArgs.any readsRuntime

private partial def hasReturn (raw : Syntax) : Bool :=
  raw.getKind == ``tritonReturn ||
  -- A `return` inside a loop is rejected by Triton and is left where it is.
  (!(raw.getNumArgs > 0 && raw[0].isAtom &&
      ["for", "tl.for", "while", "tl.static_range"].contains (raw[0].getAtomVal.trimAscii.toString)) &&
    raw.getArgs.any hasReturn)

/-- Statements after a `return` are not compiled, and a path that returns
skips what follows its `if`. `if c { return }` alone is a form of the core. -/
partial def lowerReturns (stmts : List (TSyntax `tritonStmt)) : MacroM (List (TSyntax `tritonStmt)) := do
  match stmts with
  | [] => return []
  | st :: rest =>
      if st.raw.getKind == ``tritonReturn then return []
      unless hasReturn st.raw do return st :: (← lowerReturns rest)
      let st : TSyntax `tritonStmt := ⟨← Inference.normalizeControlFlow st.raw⟩
      let split (c : TSyntax `tritonExpr) (yes no : List (TSyntax `tritonStmt)) := do
        let yes := (← lowerReturns (yes ++ rest)).toArray
        let no := (← lowerReturns (no ++ rest)).toArray
        let done ← if no.isEmpty then `(tritonStmt| if $c:tritonExpr { $yes* })
          else if yes.isEmpty then `(tritonStmt| if not ($c:tritonExpr) { $no* })
          else `(tritonStmt| if $c:tritonExpr { $yes* } else { $no* })
        return [done]
      match st with
      | `(tritonStmt| if $c:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* }) =>
          split c yes.toList no.toList
      | `(tritonStmt| if $c:tritonExpr { $yes:tritonStmt* }) =>
          if yes.size == 1 && yes[0]!.raw.getKind == ``tritonReturn then
            return st :: (← lowerReturns rest)
          split c yes.toList []
      | _ => return st :: (← lowerReturns rest)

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

private partial def lowerNested (written : List Name) (raw : Syntax) : TermElabM Syntax := do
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
      let unused := mkIdentFrom st (Name.mkSimple s!"__unused_{(st.raw.getPos?.getD 0).byteIdx}_{out.size}")
      out := out.push (← withRef st `(tritonStmt| $unused:ident = $e:tritonExpr))
      continue
    if kind == ``tritonAssert then
      let c : TSyntax `tritonExpr := ⟨st.raw[1]⟩
      if st.raw[2].getNumArgs > 0 then
        let message : TSyntax `str := ⟨st.raw[2][1]⟩
        out := out.push (← withRef st `(tritonStmt| tl.device_assert($c:tritonExpr, $message:str)))
      else out := out.push (← withRef st `(tritonStmt| tl.device_assert($c:tritonExpr)))
      continue
    if kind == ``tritonAnnAssign then
      let target : TSyntax `ident := ⟨st.raw[0]⟩
      let annotation := String.ofList <| (st.raw[2].reprint.getD "").trimAscii.toString.toList.filter fun c => c != '«' && c != '»'
      let value : TSyntax `tritonExpr := ⟨st.raw[4]⟩
      unless annotationNames.contains annotation || !st.raw[2].isIdent do
        throwErrorAt st.raw[2] "the annotation `{annotation}` is not a name the DSL knows; \
          write `int`, `float`, `tl.constexpr` or a Triton type"
      if annotation != "tl.constexpr" && annotation != "triton.language.constexpr" then
        out := out.push (← withRef st `(tritonStmt| $target:ident = $value:tritonExpr))
        continue
      let name := target.getId.eraseMacroScopes
      if out.any fun before => (writtenNames before.raw).contains name then
        throwErrorAt st "`{name}` is already defined; Triton rejects a constexpr annotation there"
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
      | .error message => throwErrorAt st "{message}"
      let (x, y, more) := (parts[0]!, parts[1]!, parts.extract 2 count)
      let ex ← `(tritonExpr| $x:ident)
      let ey ← `(tritonExpr| $y:ident)
      let rest ← more.mapM fun part => `(tritonExpr| $part:ident)
      out := out.push (← withRef st
        `(tritonStmt| $target:ident = $ex:tritonExpr, $ey:tritonExpr $[, $rest:tritonExpr]*))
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
      | .error message => throwErrorAt st "{message}"
      continue
    -- Python computes every value on the right before it assigns a name: where
    -- a value reads an earlier target, the values are held first.
    let parts? := match st with
      | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)
      | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* := $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*) =>
          some (#[a, b] ++ more, #[x, y] ++ rest)
      | _ => none
    if let some (targets, values) := parts? then
      unless targets.size == values.size do
        throwErrorAt st "multiple assignment: left side has {targets.size} targets but right side has {values.size} values"
      let reads := values.map fun value => (readNames value.raw).map (·.getRoot)
      let conflict := (List.range values.size).any fun i =>
        (targets.toList.take i).any fun target => reads[i]!.contains target.getId.eraseMacroScopes
      if conflict then
        let held := (Array.range values.size).map fun k =>
          mkIdentFrom st (Name.mkSimple s!"__held_{(st.raw.getPos?.getD 0).byteIdx}_{out.size}_{k}")
        for (name, value) in held.zip values do
          out := out.push (← withRef st `(tritonStmt| $name:ident = $value:tritonExpr))
        for (target, name) in targets.zip held do
          let value ← `(tritonExpr| $name:ident)
          out := out.push (← withRef st `(tritonStmt| $target:ident = $value:tritonExpr))
        continue
    out := out.push ⟨← lowerNested written st.raw⟩
  return out

end

/-- `offset + p` of a pointer argument `p` is `p + offset`: Triton 3.7.1 puts
the pointer first (`semantic.add`). -/
partial def pointersFirst (pointers : List Name) (raw : Syntax) : MacroM Syntax := do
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
  let names : PythonReader.Names :=
    ⟨(stmts.toList.flatMap fun st => writtenNames st.raw).map toString,
      stmts.toList.flatMap fun st => tensorDescriptorNames st.raw⟩
  let stmts ← stmts.mapM fun st => return (⟨← PythonCallForms.lower names st.raw⟩ : TSyntax `tritonStmt)
  let stmts ← liftMacroM <| stmts.mapM fun st => return (⟨← lowerExpressions st.raw⟩ : TSyntax `tritonStmt)
  let plain := stmts.filter fun st => st.raw.getKind != ``tritonAnnAssign
  let written := plain.toList.flatMap fun st => writtenNames st.raw
  let stmts ← stmts.mapM fun st => return (⟨← lowerNames written st.raw⟩ : TSyntax `tritonStmt)
  let lowered ← lowerBlock written stmts
  let returned ← liftMacroM (lowerReturns lowered.toList)
  liftMacroM <| (← liftMacroM (RawBodyControl.holdConditions returned.toArray)).mapM fun st =>
    return ⟨← RawBodyControl.normalize st.raw (fills := Bool.false)⟩

end PythonForms
end VeriTile.Triton.DSL
