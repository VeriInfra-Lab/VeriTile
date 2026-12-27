import VeriTile.Triton.DSL.FP32CallValues
import VeriTile.Triton.DSL.SignedIntegerAddressAliases

/-! The call form with `integer_args` for kernels whose addresses are int64
variables: an assigned integer literal is int32, as Triton types it. A `while`
itself needs nothing here: it is `Stmt.whileLoop`, as in every other call
form. -/
namespace VeriTile.Triton.DSL.ScalarInt64StrideWhile
open Lean Elab Term Meta

private partial def lower (raw : Syntax) : MacroM Syntax := do
  if raw.getKind==choiceKind then return ← lower raw[0]!
  if let `(tritonStmt| $name:ident = $value:num) := raw then
    unless value.getNat < 2^31 do Macro.throwErrorAt value "integer literal assignment requires a representable int32 value"
    return (← `(tritonStmt| $name:ident = tl.cast($value:num, tl.int32))).raw
  return raw.setArgs (← raw.getArgs.mapM lower)

private def prepareSource (stx : Syntax) : TermElabM Syntax := do
  let raw:=stx.getArgs.back!
  let source ← match RawSourceText.normalize raw.getAtomVal with
    | .ok value=>pure value | .error message=>throwErrorAt raw "{message}"
  let source:=PythonCallSyntax.normalize (PythonInlineSuites.escapeNames source)
  let parsed ← match Parser.runParserCategory (← getEnv) `term ("lowered_triton {\n"++source++"\n}") with
    | .ok value=>pure value | .error message=>throwErrorAt raw "{message}"
  let body ← liftMacroM (lower parsed)
  let `(lowered_triton { $stmts:tritonStmt* }) := body | throwError "expected a complete source body"
  let source:="{\n"++String.intercalate "\n" (stmts.toList.map (PythonFullConstructors.render ·.raw))++"\n}"
  return stx.setArgs (stx.getArgs.set! (stx.getArgs.size-1) (Syntax.atom raw.getHeadInfo source))

private partial def dedupCasts (raw : Syntax) : MacroM Syntax := do
  if raw.getKind==choiceKind then return ← dedupCasts raw[0]!
  if let `(tritonExpr| tl.cast(tl.cast($value:tritonExpr, tl.int64), tl.int64)) := raw then
    return (← `(tritonExpr| tl.cast($value:tritonExpr, tl.int64))).raw
  return raw.setArgs (← raw.getArgs.mapM dedupCasts)
private def prepareAliases (stx : Syntax) : TermElabM Syntax := do
  let stx ← SignedIntegerAddressAliases.prepareSource stx
  let raw := stx.getArgs.back!
  let source ← match RawSourceText.normalize raw.getAtomVal with
    | .ok text => pure text | .error message => throwError "{message}"
  let parsed ← match Parser.runParserCategory (← getEnv) `term ("lowered_triton {\n"++source++"\n}") with
    | .ok body => pure body | .error message => throwError "{message}"
  let `(lowered_triton { $body:tritonStmt* }) := (← liftMacroM (dedupCasts parsed)) | throwError "complete body required"
  let source := "{\n"++String.intercalate "\n" (body.toList.map (PythonFullConstructors.render ·.raw))++"\n}"
  return stx.setArgs (stx.getArgs.set! (stx.getArgs.size-1) (Syntax.atom raw.getHeadInfo source))

@[term_elab IntegerCallArguments.withIntegers]
def elaborateInvocation : TermElab := fun stx expected => do
  FP32CallValues.elaborateInvocation (← prepareAliases (← prepareSource stx)) expected
end VeriTile.Triton.DSL.ScalarInt64StrideWhile
