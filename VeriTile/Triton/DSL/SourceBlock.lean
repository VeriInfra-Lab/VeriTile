import VeriTile.Triton.DSL.Expansion.Main
import VeriTile.Triton.DSL.RawSourceText
import VeriTile.Triton.DSL.SourceBinding

/-! `triton { … }` as an author writes it. The text is read by the reader of
pasted bodies (`RawSourceText`), parsed as the internal form
`lowered_triton { … }`, and elaborated from there. The parsed statements keep
their positions in the file, so an error stands where its cause is written. -/
namespace VeriTile.Triton.DSL.SourceBlock
open Constants (assignedNames)
open SourceBinding (requireSeparated)
open Lean Elab Term

/-- `triton { … }`: a kernel body, written as Triton source (the user-facing
entry point). It is read as Python: a suite is `:` and an indented block, a
comment starts with `#`, and a Lean term is used by its name. -/
syntax (name := tritonSource) "triton " RawSourceText.block : term
/-- `triton (X : *fp32, Y : *i64, n : i64) { … }`: a kernel body with the
argument types its call supplies. They stand outside the braces because Triton
source has no such declaration; a pointer that is accessed without one is an
error. A scalar argument is a register the launch sets before the body runs.
`triton (seed : i32 := s) { … }` gives an integer argument the value `s`, an
`Int` for `i32` and `i64` and a `Nat` for `u32` and `u64`. -/
syntax (name := tritonTypedSource) "triton " "(" tritonArgument,+ ")" ppSpace RawSourceText.block : term

/-- Move the positions of a syntax tree read from generated text. -/
private partial def relocate (move : String.Pos.Raw → String.Pos.Raw) (raw : Syntax) : Syntax :=
  let info : SourceInfo → SourceInfo
    | .original leading pos trailing stop => .original leading (move pos) trailing (move stop)
    | other => other
  match raw with
  | .node i kind args => .node (info i) kind (args.map (relocate move))
  | .atom i value => .atom (info i) value
  | .ident i text name resolved => .ident (info i) text name resolved
  | .missing => .missing

/-- The modules this file is built on: their syntax is the grammar of a
handwritten body. -/
private def grammarModules : List Name := by_elab do
  return toExpr ((← getEnv).header.moduleNames.toList.filter (`VeriTile).isPrefixOf)

/-- A module that reads pasted bodies declares forms of its own beside those of
the grammar, and where both read a text the parser returns both. The forms of
the grammar are the ones that a handwritten body means, whatever else is
imported. -/
private partial def resolveChoices (environment : Environment) (raw : Syntax) : Syntax :=
  let known (kind : SyntaxNodeKind) : Bool := match environment.getModuleIdxFor? kind with
    | some index => grammarModules.contains environment.header.moduleNames[index.toNat]!
    | none => Bool.true
  let rec inGrammar (raw : Syntax) : Bool := match raw with
    | .node _ kind args =>
        if kind == choiceKind then args.any inGrammar else known kind && args.all inGrammar
    | _ => Bool.true
  match raw with
  | .node info kind args =>
      if kind == choiceKind then
        let kept := args.filter inGrammar
        if kept.isEmpty then .node info kind (args.map (resolveChoices environment))
        else if kept.size == 1 then resolveChoices environment kept[0]!
        else .node info kind (kept.map (resolveChoices environment))
      else .node info kind (args.map (resolveChoices environment))
  | other => other

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId] else raw.getArgs.toList.flatMap identifiers

/-- The arguments in the header of `stx`. -/
private partial def headerArguments (stx : Syntax) : List Syntax :=
  if stx.getKind == ``tritonArgument then [stx] else stx.getArgs.toList.flatMap headerArguments

/-- Elaborate with each definition of a number that the body reads by a plain
name as a local of that name, as an argument is, and put the definition back in
the result. -/
private def withDefinitions (names : List Name) (act : TermElabM Expr) : TermElabM Expr := do
  match names with
  | [] => act
  | name :: rest =>
      if !name.isAtomic || ((← getLCtx).findFromUserName? name).isSome then return ← withDefinitions rest act
      let [(constant, [])] ← resolveGlobalName name | withDefinitions rest act
      let info ← getConstInfo constant
      let type ← Meta.whnfR info.type
      unless info.levelParams.isEmpty && [``Nat, ``Int, ``Real, ``Bool].any (type.isConstOf ·) do
        return ← withDefinitions rest act
      Meta.withLetDecl name type (mkConst constant) fun local' => do
        let value ← withDefinitions rest act
        synthesizeSyntheticMVarsNoPostponing
        return (← instantiateMVars value).replaceFVar local' (mkConst constant)

/-- Run `act`; where a name of the kernel's own has no constexpr and no value,
say so, once for each place. -/
private def explainVariables (assigned : List Name) (act : TermElabM Expr) : TermElabM Expr := do
  let before ← Core.getAndEmptyMessageLog
  let explain (log : MessageLog) : TermElabM MessageLog := do
    let mut out : MessageLog := {}
    let mut seen := []
    for message in log.toList do
      let text ← message.data.toString
      match assigned.find? fun name => text.startsWith s!"Unknown identifier `{name}`" with
      | none => out := out.add message
      | some name =>
          unless seen.contains (name, message.pos) do
            seen := (name, message.pos) :: seen
            out := out.add {message with data := m!"`{name}` is a variable of the kernel; it has no value \
              before an assignment on every path to this place, and a length, a shape or a count cannot read it"}
    return out
  try act
  finally
    let log ← explain (← Core.getMessageLog)
    Core.setMessageLog (before ++ log)

/-- The header with each value `:= v` as it reads under `withHidden`. -/
private partial def closeValues (assigned : List Name) (raw : Syntax) : Syntax := Id.run do
  let args := raw.getArgs
  let mut out := #[]
  for i in [0:args.size] do
    let value := i > 0 && args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == ":="
    out := out.push (if value then SourceBinding.renameHidden assigned args[i]! else closeValues assigned args[i]!)
  return raw.setArgs out

/-- Read the body of `stx`, its last part, and elaborate the internal form that
`build` makes of `stx` and the statements. -/
def elaborate (stx : Syntax) (build : Syntax → Array (TSyntax `tritonStmt) → MacroM Term)
    (expected : Option Expr) : TermElabM Expr := do
  let raw := stx.getArgs.back!
  if (identifiers stx).any (·.hasMacroScopes) then
    throwErrorAt stx "the text of a `triton` body does not follow the names of a hygienic macro; \
      write `lowered_triton \{ … }` in the macro"
  let text := raw.getAtomVal
  let start := (raw.getPos? (canonicalOnly := Bool.true)).getD ⟨0⟩
  let stop := (raw.getTailPos? (canonicalOnly := Bool.true)).getD ⟨0⟩
  let locate (pos : String.Pos.Raw) : Syntax :=
    if stop.byteIdx == 0 then raw else
      let here : String.Pos.Raw := ⟨min (start.byteIdx + pos.byteIdx) stop.byteIdx⟩
      .atom (.synthetic here here Bool.true) ""
  if let some (message, pos) := RawSourceText.firstAbsent? (← getEnv) text then
    throwErrorAt (locate pos) "{message}"
  let arguments := headerArguments stx
  let argumentNames := arguments.map (·[0].getId.toString)
  let (source, places) ← match RawSourceText.normalizeWithPositions (← getEnv) argumentNames text with
    | .ok result => pure result
    | .error (message, pos) => throwErrorAt (locate pos) "{message}"
  let generated := "lowered_triton {\n" ++ source ++ "\n}"
  let context := Parser.mkInputContext generated "<triton>"
  let lines := context.fileMap
  -- The first line of `generated` is the opening one; each other one is a
  -- statement or a header.
  let position (pos : String.Pos.Raw) : String.Pos.Raw :=
    let line := (lines.toPosition pos).line
    let column := pos.byteIdx - (lines.lineStart line).byteIdx
    if line < 2 then ⟨0⟩ else match places[line - 2]? with
    | some bytes => bytes[column]?.getD ((bytes.back?.map fun last => ⟨last.byteIdx + 1⟩).getD ⟨0⟩)
    | none => ⟨text.utf8ByteSize - 1⟩
  let state := (Parser.andthenFn Parser.whitespace (Parser.categoryParserFnImpl `term)).run context
    {env := ← getEnv, options := ← getOptions} (Parser.getTokenTable (← getEnv))
    (Parser.mkParserState generated)
  let failure := (state.allErrors[0]?.map (·.1)).orElse fun _ => if context.atEnd state.pos then none else some state.pos
  if let some pos := failure then
    -- The text is a statement of Python; the grammar has no form for it.
    let line := (lines.toPosition pos).line
    let text := String.Pos.Raw.extract generated (lines.lineStart line) (lines.lineStart (line + 1))
    let column := (String.Pos.Raw.extract generated (lines.lineStart line) pos).length
    let token? := (PythonReader.tokens text).find? fun token => token.start ≤ column && column < token.stop
    match token? with
    | some token =>
        if token.start > 0 then
          throwErrorAt (locate (position pos)) s!"the DSL does not read `{token.name}` here"
        -- The statement before this line has no form.
        let before := lines.lineStart (line - 1)
        throwErrorAt (locate (position (if line > 2 then before else pos))) "the DSL does not read this statement"
    | none => throwErrorAt (locate (position (lines.lineStart line))) "the DSL does not read this statement"
  let parsed := state.stxStack.back
  if let .error (statement, message) := requireSeparated (fun pos => (lines.toPosition pos).line) parsed then
    throwErrorAt (locate (position (statement.getPos?.getD ⟨0⟩))) "{message}"
  let parsed := resolveChoices (← getEnv) parsed
  let parsed := if stop.byteIdx == 0 then parsed else
    relocate (fun pos => ⟨min (start.byteIdx + (position pos).byteIdx) stop.byteIdx⟩) parsed
  let `(lowered_triton { $stmts:tritonStmt* }) := parsed
    | throwErrorAt raw "expected a complete Triton body"
  -- A scalar of the header is a run-time argument, not the Lean value of its name.
  let scalars := (arguments.filter fun argument => argument[2].getNumArgs == 0).map (·[0].getId)
  let targets := (stmts.toList.flatMap fun st => assignedNames st.raw).eraseDups
  let read := (stmts.toList.flatMap fun st => identifiers st.raw).eraseDups
  withDefinitions (read.filter fun name => !(arguments.map (·[0].getId)).contains name) do
  let scope ← SourceBinding.initial scalars targets read
  let stmts ← SourceBinding.bindStatements scope (stmts.toList.map (·.raw))
  let hidden := scalars ++ targets
  -- The values in the header are terms of the surrounding context.
  let stx := closeValues hidden stx
  let lowered ← liftMacroM (build stx (stmts.map (⟨·⟩)))
  explainVariables hidden <| SourceBinding.withHidden scalars targets do
    withMacroExpansion stx lowered (elabTerm lowered expected)

@[term_elab tritonSource] def elaborateSource : TermElab := fun stx expected =>
  elaborate stx (fun _ stmts => `(lowered_triton { $stmts:tritonStmt* })) expected

@[term_elab tritonTypedSource] def elaborateTypedSource : TermElab := fun stx expected =>
  elaborate stx (fun stx stmts => do
    let arguments : Syntax.TSepArray `VeriTile.Triton.DSL.tritonArgument "," := ⟨stx[2].getArgs⟩
    `(lowered_triton ( $arguments:tritonArgument,* ) { $stmts:tritonStmt* })) expected

end VeriTile.Triton.DSL.SourceBlock
