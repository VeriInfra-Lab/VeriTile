import VeriTile.Triton.DSL.BodyReader
import VeriTile.Triton.DSL.CallSignature

/-! Python positional full constructors, constexpr RHS grouping and signed64
method casts use the existing typed forms. Normalization preserves shape,
values, dtype, casts and source statements. Unsupported typed constructors
continue to fail rather than being replaced by a value of another type. -/
namespace VeriTile.Triton.DSL.PythonFullConstructors
open Lean Elab Term Meta
-- The positional constructor `tl.full(shape, value, dtype)` is the core rule
-- `FloatDTypeConstants.fullPositionalType` in `DSL/Syntax.lean`.

/-- The names of a body that are Python numbers in Triton: the constexprs that it
annotates and the indices of its `tl.static_range` loops. -/
private partial def pythonNumbers (statements : List Syntax) : List Name :=
  statements.flatMap fun st =>
    if SourceBinding.isConstexprAnnotation st then [st[0].getId.eraseMacroScopes]
    else
      let index := if SourceBinding.isStaticRange st then (SourceBinding.loopIndex? st).toList else []
      index ++ (SourceBinding.suites st).flatMap pythonNumbers

/-- `numbers` have no members: a method of one stays a method, which
`SourceBinding` rejects. -/
private partial def lower (numbers : List Name) (raw : Syntax) : MacroM Syntax := withRef raw do
  if raw.getKind == choiceKind then return ← lower numbers raw[0]!
  -- A direct load followed by a pointer-element cast has a dedicated parser
  -- node. Group its receiver before pointer dtype resolution; otherwise the
  -- generic direct-load case can consume the load and discard this cast.
  let pointerLoadCast? ← match raw with
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) =>
      pure (some (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)),target))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) =>
      pure (some (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)),target))
    | _ => pure none
  if let some (operand,target) := pointerLoadCast? then
    match target.getId.eraseMacroScopes with
    | .str (.str _ "dtype") "element_ty" | .str (.str _ "type") "element_ty" =>
      let target : TSyntax `term := ⟨target.raw⟩
      return (← `(tritonExpr| ($operand:tritonExpr).to($target:term))).raw
    | _ => pure ()
  if raw.getKind == ``tritonDottedIdentMethodCast && raw.getNumArgs==4 then
    let callee:=raw[0].getId.eraseMacroScopes.toString
    let dt : TSyntax `tritonDType := ⟨raw[2]⟩
    let int64:=match dt with | `(tritonDType| tl.int64) => Bool.true | _ => Bool.false
    if callee.endsWith ".to" && int64 then
      let receiver:=mkIdent (callee.dropEnd 3).toString.toName
      let result ← if numbers.contains receiver.getId then `(tritonExpr| ($receiver:ident).to($dt:tritonDType))
        else `(tritonExpr| tl.cast($receiver:ident, $dt:tritonDType))
      return ← lower numbers result.raw
  if raw.getKind == ``FloatDTypeConstants.fullPositionalType then
    -- Fields of `tl.full( [ dims ] , value , dtype )`, read by position.
    let dims : Syntax.TSepArray `tritonExpr "," := ⟨raw[2].getArgs⟩
    let value : TSyntax `tritonExpr := ⟨raw[5]⟩
    let dt : TSyntax `tritonDType := ⟨raw[7]⟩
    let result ← `(tritonExpr| tl.full([$dims:tritonExpr,*], $value:tritonExpr, dtype=$dt:tritonDType))
    return ← lower numbers result.raw
  return raw.setArgs (← raw.getArgs.mapM (lower numbers))

private partial def tokens : Syntax → List String
  | .atom _ value => [value]
  | .ident _ spelling _ _ => [spelling.toString]
  | .node _ kind args => if kind==choiceKind then tokens args[0]! else args.toList.flatMap tokens
  | .missing => []
def render (raw : Syntax) : String := Id.run do
  let mut out:=""
  let mut previous:=""
  for token in tokens raw do
    if !out.isEmpty && token != "." && token != "(" && token != "[" && previous != "." then out:=out++" "
    out:=out++token
    previous:=token
  return out

def prepareSource (stx : Syntax) : TermElabM Syntax := do
  let raw:=stx.getArgs.back!
  let source ← BodyReader.normalized raw
  let source:=String.intercalate "\n" ((source.splitOn "\n").map fun line=>
    match line.splitOn ": tl.constexpr =" with
    | [name,value] => if name.trimAscii.toString.toList.all (fun c=>c.isAlphanum || c=='_') then
        name++": tl.constexpr = ("++value++")" else line
    | _ => line)
  let written ← BodyReader.readWritten raw source
  let statements : List Syntax := match written with
    | `(lowered_triton { $stmts:tritonStmt* }) => stmts.toList.map (·.raw)
    | _ => []
  let constants ← try
      let profile ← elabTerm stx[1] (mkConst ``Triton.CallSignature)
      (← CallProfile.listValues (← mkAppM ``Triton.CallSignature.constexpr #[profile])).mapM CallProfile.stringValue
    catch _ => pure []
  let numbers := constants.map (Name.mkSimple ·) ++ pythonNumbers statements
  let body ← liftMacroM (lower numbers written)
  let `(lowered_triton { $stmts:tritonStmt* }):=body | throwError "expected a complete function body"
  let raw:=Syntax.atom raw.getHeadInfo ("{\n"++String.intercalate "\n" (stmts.toList.map (render ·.raw))++"\n}")
  return stx.setArgs (stx.getArgs.set! (stx.getArgs.size-1) raw)

@[term_elab VeriTile.Triton.DSL.CallSignature.withCall]
def elaborateInvocation : TermElab := fun stx expected => do
  CallSignature.elaborateInvocation (← prepareSource stx) expected
@[term_elab VeriTile.Triton.DSL.CallSignature.withSignature]
def elaborateSignature : TermElab := fun stx expected => do
  CallSignature.elaborateSignature (← prepareSource stx) expected
end VeriTile.Triton.DSL.PythonFullConstructors
