import VeriTile.Triton.DSL.BodyReader
import VeriTile.Triton.DSL.ReboundEntryConstants

/-! Explicit integer dtype constexprs are invocation metadata. Resolve only
statically known integer SourceDType constructors in dtype positions; preserve
every original constructor and cast. Unsupported values and writes fail. -/
namespace VeriTile.Triton.DSL.IntegerDTypeCallConstants
open Lean Elab Term Meta

def withoutTypes (profile : CallSignature) (names : List String) : CallSignature :=
  {profile with constexpr := profile.constexpr.filter (!names.contains ·)}
private def textValue (value : Expr) : TermElabM String := do
  let .lit (.strVal text) ← whnf value | throwError "integer dtype names must be static"
  return text
private partial def listValues (value : Expr) : TermElabM (List Expr) := do
  let value ← whnf value
  if value.isAppOfArity ``List.nil 1 then return []
  if value.isAppOfArity ``List.cons 3 then
    return value.getAppArgs[1]! :: (← listValues value.getAppArgs[2]!)
  throwError "integer dtype names must be static"
private def dtypeText (value : Expr) : TermElabM String := do
  let value ← whnf value
  if value.isConstOf ``SourceDType.i8 then return "tl.int8"
  if value.isConstOf ``SourceDType.i16 then return "tl.int16"
  if value.isConstOf ``SourceDType.i32 then return "tl.int32"
  if value.isConstOf ``SourceDType.i64 then return "tl.int64"
  if value.isConstOf ``SourceDType.u8 then return "tl.uint8"
  if value.isConstOf ``SourceDType.u16 then return "tl.uint16"
  if value.isConstOf ``SourceDType.u32 then return "tl.uint32"
  if value.isConstOf ``SourceDType.u64 then return "tl.uint64"
  throwError "integer dtype constexpr requires a known integer SourceDType constructor"
/-- `line` with the type for each name of one: the value of `dtype=`, the
argument of `.to(…)` or the last one of a call that has a type there. -/
private def lower (values : List (String × String)) (line : String) : Except String String := do
  let tokens := PythonReader.tokens line
  let mut out := line.toList.toArray.map String.singleton
  for i in [0:tokens.size] do
    let token := tokens[i]!
    let some (_, type) := values.find? (·.1 == token.name) | continue
    let before := (tokens[i-1]?.map (·.text)).getD ""
    let after := (tokens[i+1]?.map (·.text)).getD ""
    unless i > 0 && [",", "=", "("].contains before && [",", ")"].contains after do
      throw "integer dtype constexpr may occur only in dtype positions"
    out := out.set! token.start type
    for j in [token.start+1:token.stop] do out := out.set! j ""
  return String.join out.toList

@[term_elab VeriTile.Triton.DSL.CallSignature.withCall]
def elaborateInvocation : TermElab := fun stx expected=>do
  let profile ← elabTermEnsuringType stx[1] (mkConst ``CallSignature)
  let mut values : List (String × String):=[]
  for entry in ← listValues (← mkAppM ``CallSignature.constexpr #[profile]) do
    let name ← textValue entry
    let value ← elabTerm (mkIdent name.toName) none
    if ← isDefEq (← inferType value) (mkConst ``SourceDType) then
      values:=values++[(name,← dtypeText value)]
  if values.isEmpty then return ← ReboundEntryConstants.elaborateInvocation stx expected
  let source ← BodyReader.normalized stx.getArgs.back!
  let source ← match (source.splitOn "\n").mapM (lower values) with
    | .ok lines => pure (String.intercalate "\n" lines)
    | .error message => throwError message
  let raw:=Syntax.atom stx.getArgs.back!.getHeadInfo ("{\n"++source++"\n}")
  let names : Array (TSyntax `term):=(values.map (fun p=>⟨Syntax.mkStrLit p.1⟩)).toArray
  let signature : TSyntax `term:=⟨stx[1]⟩
  let signature ← `(withoutTypes $signature [$names,*])
  let adjusted:=stx.setArgs ((stx.getArgs.set! 1 signature).set! (stx.getArgs.size-1) raw)
  ReboundEntryConstants.elaborateInvocation adjusted expected
end VeriTile.Triton.DSL.IntegerDTypeCallConstants
