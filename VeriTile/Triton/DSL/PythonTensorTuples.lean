import VeriTile.Triton.DSL.ClosedBooleanCalls
import VeriTile.Triton.DSL.IntegralBooleanOperands
import VeriTile.Triton.DSL.IntegralAssignments
import VeriTile.Triton.DSL.WeakIntegerConstants

/-! Python reshape shape tuples. A pasted `tl.reshape(x, (2, 4))` is the DSL's
`tl.reshape(x, [2, 4])`; `a, b = tl.split(x)` is lowered with the body. -/
namespace VeriTile.Triton.DSL.PythonTensorTuples
open Lean Elab Term Meta

private partial def first (raw : Syntax) : Syntax :=
  if raw.getKind==choiceKind then first raw[0]! else raw.setArgs (raw.getArgs.map first)

private partial def shapes (raw : Syntax) : MacroM Syntax := do
  let raw:=raw.setArgs (← raw.getArgs.mapM shapes)
  if let `(tritonExpr| tl.reshape($value:tritonExpr, ($dims:tritonExpr,*))):=raw then
    return (← `(tritonExpr| tl.reshape($value:tritonExpr, [$dims,*]))).raw
  return raw

def prepare (stx : Syntax) : TermElabM Syntax := do
  let prepared ← PythonFullConstructors.prepareSource stx
  let raw:=prepared.getArgs.back!
  let source ← match RawSourceText.normalize raw.getAtomVal with
    | .ok value=>pure value | .error message=>throwErrorAt raw "{message}"
  let parsed ← match Parser.runParserCategory (← getEnv) `term ("lowered_triton {\n"++source++"\n}") with
    | .ok value=>pure (first value) | .error message=>throwErrorAt raw "{message}"
  let `(lowered_triton { $body:tritonStmt* }):=parsed | throwError "complete tensor tuple source required"
  let lowered : Array (TSyntax `tritonStmt) ← liftMacroM <| body.mapM fun st => return ⟨← shapes st.raw⟩
  let raw:=Syntax.atom raw.getHeadInfo ("{\n"++String.intercalate "\n"
    (lowered.toList.map (PythonFullConstructors.render ·.raw))++"\n}")
  return prepared.setArgs (prepared.getArgs.set! (prepared.getArgs.size-1) raw)

private partial def listValues (value : Expr) : TermElabM (List Expr) := do
  let value ← whnf value
  if value.isAppOfArity ``List.nil 1 then return []
  if value.isAppOfArity ``List.cons 3 then
    return value.getAppArgs[1]!::(← listValues value.getAppArgs[2]!)
  throwError "pointer profile requires static bindings"

private def discriminator (profile : Expr) : TermElabM (Option FVarId) := do
  for entry in ← listValues (← mkAppM ``CallSignature.pointers #[profile]) do
    let value ← whnf (← mkAppM ``Prod.snd #[entry])
    if value.isConst then continue
    for id in (collectFVars {} value).fvarIds do
      let .const type _ ← whnf (← inferType (mkFVar id)) | continue
      let .inductInfo info ← getConstInfo type | continue
      unless info.numParams==0 && info.numIndices==0 && !info.ctors.isEmpty &&
          info.ctors.length≤32 do continue
      let finite ← info.ctors.allM fun constructor=>do
        let .ctorInfo info ← getConstInfo constructor | return Bool.false
        return info.numFields==0
      if finite then return some id
  return none

partial def elaborateInvocation : TermElab := fun stx expected=>do
  let profile ← instantiateMVars (← elabTermEnsuringType stx[1] (mkConst ``CallSignature))
  if let some id ← discriminator profile then
    let result ← mkFreshExprSyntheticOpaqueMVar (mkConst ``ComputeKernel)
    for branch in ← result.mvarId!.cases id do
      branch.mvarId.withContext do
        let selected ← exprToSyntax (branch.subst.apply profile)
        let value ← elaborateInvocation (stx.setArg 1 selected.raw) (some (← branch.mvarId.getType))
        branch.mvarId.assign value
    return ← instantiateMVars result
  let stx ← IntegralBooleanOperands.prepare (← WeakIntegerConstants.prepare (← prepare stx))
  ClosedBooleanCalls.elaborateInvocation stx expected

end VeriTile.Triton.DSL.PythonTensorTuples
