import VeriTile.Triton.DSL.Expansion.Main
import VeriTile.Triton.DSL.BodyReader
import VeriTile.Triton.DSL.ElaborationErrors
import VeriTile.Triton.DSL.SourceBinding
import VeriTile.Triton.DSL.LoopCarries

/-! `triton { … }` as an author writes it. The text is read by the reader of
pasted bodies (`RawSourceText`), parsed as the internal form
`lowered_triton { … }`, and elaborated from there. The parsed statements keep
their positions in the file, so an error stands where its cause is written. -/
namespace VeriTile.Triton.DSL.SourceBlock
open Constants (assignedNames)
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

/-- The header with each value `:= v` as it reads under `withHidden`. -/
private partial def closeValues (assigned : List Name) (raw : Syntax) : Syntax := Id.run do
  let args := raw.getArgs
  let mut out := #[]
  for i in [0:args.size] do
    let value := i > 0 && args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == ":="
    out := out.push (if value then SourceBinding.renameHidden assigned args[i]! else closeValues assigned args[i]!)
  return raw.setArgs out

/-- The value `v` of `n : i32 := v` is an `Int` (or a `Nat`), and that of an
unsigned argument a `Nat`. -/
private def checkValue (argument : Syntax) : TermElabM Unit := do
  let value := argument[4][1]
  let type := (ErrorText.shown argument[3])
  unless ["i32", "i64", "u32", "u64"].contains type do return
  let lean := if type.startsWith "u" then "Nat" else "Int"
  try withoutModifyingState <| withoutErrToSorry do
    discard <| elabTermEnsuringType value (mkConst lean.toName)
    synthesizeSyntheticMVarsNoPostponing
  catch error =>
    if (← error.toMessageData.toString).startsWith "Unknown identifier" then throw error
    throwErrorAt value "`{ErrorText.shown value}` is no value of type `{lean}`, which an argument of type {type} takes"

/-- The names of the header are parameters of the definition: a pointer is
declared with `*`, and a number without it. -/
private def checkHeader (arguments : List Syntax) : TermElabM Unit := do
  for argument in arguments do
    let name := argument[0].getId
    let pointer := isPointerArgument ⟨argument⟩
    if argument[4].getNumArgs != 0 then
      checkValue argument
      continue
    let type? ← match (← getLCtx).findFromUserName? name with
      | some decl => some <$> Meta.whnfR (← instantiateMVars decl.type)
      | none => match ← resolveGlobalName name with
        | [(constant, [])] => some <$> Meta.whnfR (← getConstInfo constant).type
        | _ => pure none
    match type? with
    | none =>
        if pointer then throwErrorAt argument[0] "`{name}` is not defined; give the definition a parameter \
          `({name} : RegionName)`"
    | some type =>
        if SourceBinding.isPointer type && !pointer then
          throwErrorAt argument "`{name}` is a pointer; write its type with a star, `{name} : *fp32`"
        if pointer && !SourceBinding.isPointer type && !type.hasExprMVar then
          throwErrorAt argument "`{name}` is declared as a pointer, and its Lean type is not `RegionName`"

/-- The parameters of the definition that are pointers. -/
private def pointersInScope : TermElabM (List String) := do
  let mut names := []
  for decl in ← getLCtx do
    unless decl.isImplementationDetail do
      if SourceBinding.isPointer (← Meta.whnfR (← instantiateMVars decl.type)) then
        names := decl.userName.toString :: names
  return names

/-- Read the body of `stx`, its last part, and elaborate the internal form that
`build` makes of `stx` and the statements. -/
def elaborate (stx : Syntax) (build : Syntax → Array (TSyntax `tritonStmt) → MacroM Term)
    (expected : Option Expr) : TermElabM Expr := do
  let raw := stx.getArgs.back!
  if (identifiers stx).any (·.hasMacroScopes) then
    throwErrorAt stx "the text of a `triton` body does not follow the names of a hygienic macro; \
      write `lowered_triton \{ … }` in the macro"
  let arguments := headerArguments stx
  let names : PythonReader.Names := {locals := arguments.map (·[0].getId.toString) ++ (← pointersInScope)
                                     defined := ← BodyReader.definedNames}
  let parsed := BodyReader.ownForms own_modules% (← getEnv) (← BodyReader.read raw names)
  let `(lowered_triton { $stmts:tritonStmt* }) := parsed
    | throwErrorAt raw "expected a complete Triton body"
  let stmts ← liftMacroM <| SourceBinding.markReusedIndices stmts
  let stmts : Array (TSyntax `tritonStmt) :=
    ((← liftMacroM <| SourceBinding.unrollAnnotated (stmts.toList.map (·.raw))).map (⟨·⟩)).toArray
  -- A scalar of the header is a run-time argument, not the Lean value of its name.
  checkHeader arguments
  SourceBinding.checkPointers (stmts.map (·.raw))
  let scalars := (arguments.filter fun argument => argument[2].getNumArgs == 0).map (·[0].getId)
  liftMacroM <| ConstexprAnnotations.check scalars (stmts.map (·.raw))
  let targets := (stmts.toList.flatMap fun st => assignedNames st.raw).eraseDups
  let read := (stmts.toList.flatMap fun st => identifiers st.raw).eraseDups
  let names := arguments.map (·[0].getId)
  let context ← getLCtx
  let parameters := targets.filter fun name => (context.findFromUserName? name).any (!·.isImplementationDetail)
  withDefinitions (read.filter fun name => !names.contains name) do
  let scope ← SourceBinding.initial scalars targets read
  let followed := if stmts.any (RangeForms.isMark ·.raw) then (stmts.toList.flatMap (RangeForms.indexNames ·.raw)).eraseDups else []
  let scope := {scope with followed}
  let pointers := (← pointersInScope).map Name.mkSimple
  SourceBinding.checkFinishedIndices scalars (stmts.toList.map (·.raw))
  let start := arguments.map fun argument =>
    let type? := LoopCarries.signatureType? (ErrorText.shown argument[3])
    (argument[0].getId, if isPointerArgument ⟨argument⟩ then type?.map ("*" ++ ·) else type?)
  let start := start ++ (pointers.filter (!names.contains ·)).map (·, none)
  let carried ← LoopCarries.apply start (stmts.toList.map (·.raw))
  let stmts ← SourceBinding.bindStatements scope carried
  let hidden := scalars ++ targets
  -- The values in the header are terms of the surrounding context.
  let stx := closeValues hidden stx
  let lowered ← liftMacroM (build stx (stmts.map (⟨·⟩)))
  ElaborationErrors.explained hidden stmts.toList stx raw <| SourceBinding.withHidden scalars targets do
    withMacroExpansion stx lowered (elabTerm lowered expected)

@[term_elab tritonSource] def elaborateSource : TermElab := fun stx expected =>
  elaborate stx (fun _ stmts => `(lowered_triton { $stmts:tritonStmt* })) expected

@[term_elab tritonTypedSource] def elaborateTypedSource : TermElab := fun stx expected =>
  elaborate stx (fun stx stmts => do
    let arguments : Syntax.TSepArray `VeriTile.Triton.DSL.tritonArgument "," := ⟨stx[2].getArgs⟩
    `(lowered_triton ( $arguments:tritonArgument,* ) { $stmts:tritonStmt* })) expected

end VeriTile.Triton.DSL.SourceBlock
