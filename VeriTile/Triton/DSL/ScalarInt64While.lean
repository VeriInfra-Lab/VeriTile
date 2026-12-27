import VeriTile.Triton.DSL.SignedIntegerAddressAliases

/-! The call forms with `pointer_offsets` for kernels whose addresses are
int64 variables, among them the counters of `while` loops. A `while` itself
needs nothing here: it is `Stmt.whileLoop`, as in every other call form. -/
namespace VeriTile.Triton.DSL.ScalarInt64While
open Lean Elab Term

private def prepareSource (stx : Syntax) : TermElabM Syntax := do
  let raw:=stx.getArgs.back!
  let source ← match RawSourceText.normalize raw.getAtomVal with
    | .ok value=>pure value | .error message=>throwErrorAt raw "{message}"
  let source:=PythonCallSyntax.normalize (PythonInlineSuites.escapeNames source)
  let parsed ← match Parser.runParserCategory (← getEnv) `term ("lowered_triton {\n"++source++"\n}") with
    | .ok value=>pure value | .error message=>throwErrorAt raw "{message}"
  let `(lowered_triton { $stmts:tritonStmt* }) := parsed | throwError "expected a complete source body"
  let source:="{\n"++String.intercalate "\n" (stmts.toList.map (PythonFullConstructors.render ·.raw))++"\n}"
  return stx.setArgs (stx.getArgs.set! (stx.getArgs.size-1) (Syntax.atom raw.getHeadInfo source))

@[term_elab PointerArguments.withCallOffsets]
def elaborateInvocation : TermElab := fun stx expected => do
  SingleAssignmentPointerOffsets.elaborateInvocation (← SignedIntegerAddressAliases.prepareSource (← prepareSource stx)) expected
@[term_elab PointerArguments.withSignatureOffsets]
def elaborateSignature : TermElab := fun stx expected => do
  SingleAssignmentPointerOffsets.elaborateSignature (← SignedIntegerAddressAliases.prepareSource (← prepareSource stx)) expected
end VeriTile.Triton.DSL.ScalarInt64While
