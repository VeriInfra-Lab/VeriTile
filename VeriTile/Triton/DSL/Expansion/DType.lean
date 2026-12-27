/-
Structured dtype resolution for constructor and cast expansion.

Identifiers are matched as complete Lean names. A spelling inside an unrelated
identifier, expression, or string is not a dtype declaration.
-/

import VeriTile.Triton.DSL.Expansion.Compute

open Lean

namespace VeriTile.Triton.DSL

/-- Recover a dtype name, allowing parentheses around the same identifier. -/
partial def dtypeTermName? (term : TSyntax `term) : Option Name :=
  match term with
  | `($name:ident) => some name.getId.eraseMacroScopes
  | `(($inner:term)) => dtypeTermName? inner
  | `($base:term.$field:ident) => do
      return (← dtypeTermName? base) ++ field.getId.eraseMacroScopes
  | _ => none

/-- Decode the same explicit spellings accepted by the `tritonDType` category. -/
def dtypeSyntaxOfName? (name : Name) : MacroM (Option (TSyntax `tritonDType)) := do
  let dtype ← match name with
    | `tl.float64 => `(tritonDType| tl.float64)
    | `tl.float32 => `(tritonDType| tl.float32)
    | `tl.float16 => `(tritonDType| tl.float16)
    | `tl.bfloat16 => `(tritonDType| tl.bfloat16)
    | `tl.float8e4nv => `(tritonDType| tl.float8e4nv)
    | `tl.float8e5 => `(tritonDType| tl.float8e5)
    | `tl.int1 => `(tritonDType| tl.int1)
    | `tl.int8 => `(tritonDType| tl.int8)
    | `tl.int16 => `(tritonDType| tl.int16)
    | `tl.int32 => `(tritonDType| tl.int32)
    | `tl.int64 => `(tritonDType| tl.int64)
    | `tl.uint8 => `(tritonDType| tl.uint8)
    | `tl.uint16 => `(tritonDType| tl.uint16)
    | `tl.uint32 => `(tritonDType| tl.uint32)
    | `tl.uint64 => `(tritonDType| tl.uint64)
    | `OUT_DTYPE => `(tritonDType| OUT_DTYPE)
    | `DTYPE => `(tritonDType| DTYPE)
    | _ => return none
  return some dtype

inductive DTypeTermSource where
  | explicit (dtype : TSyntax `tritonDType)
  | pointerElement (pointer : Name)

/-- Preserve the distinction between an explicit dtype and a pointer's element
type. The latter keeps the existing constructor inference policy. -/
def resolveDTypeTerm? (term : TSyntax `term) : MacroM (Option DTypeTermSource) := do
  let some name := dtypeTermName? term | return none
  if let some dtype ← dtypeSyntaxOfName? name then
    return some (.explicit dtype)
  match name with
  | .str (.str pointer "dtype") "element_ty"
  | .str (.str pointer "type") "element_ty" =>
      if pointer.isAnonymous then return none
      return some (.pointerElement pointer)
  | _ => return none

/-- Read only the target of an attribute-style `.to(...)` node. The expression
being cast may itself contain dtype spellings and must not affect this result. -/
def methodCastTargetName? (stx : TSyntax `tritonExpr) : Option Name := do
  let args := stx.raw.getArgs
  let opening ← args.findIdx? (fun arg => arg.isAtom && arg.getAtomVal == "(")
  let closing ← args.back?
  unless closing.isAtom && closing.getAtomVal == ")" do failure
  let target := args.extract (opening + 1) (args.size - 1)
  if target.size == 1 then
    return ← dtypeTermName? ⟨target[0]!⟩
  if target.isEmpty || target.size % 2 == 0 then failure
  let mut name := Name.anonymous
  for i in [:target.size] do
    let part := target[i]!
    if i % 2 == 0 then
      unless part.isIdent do failure
      name := name ++ part.getId.eraseMacroScopes
    else
      unless part.isAtom && part.getAtomVal == "." do failure
  return name

def methodCastTargetDType? (stx : TSyntax `tritonExpr) : MacroM (Option DInfo) := do
  let some name := methodCastTargetName? stx | return none
  let some dtype ← dtypeSyntaxOfName? name | return none
  return some (← expandDType dtype)

/-- The tensor named by a type query: `x` in `x.dtype` and `x.type.element_ty`.
The second is a pointer's element type too; the environment tells which. -/
def castTargetTensor? : Name → Option Name
  | .str (.str tensor "type") "element_ty" => some tensor
  | .str tensor "dtype" => some tensor
  | _ => none

/-- A tensor's `.dtype` is its current source type, including the fp32/fp64
distinction carried separately from the shared real register representation. -/
def methodCastRegisterDType? (env : Env) (stx : TSyntax `tritonExpr) : Option DInfo := do
  let tensorName ← castTargetTensor? (← methodCastTargetName? stx)
  let (_, dtype, _, precision) ← env.find? (fun entry => entry.1 == tensorName.toString)
  match dtype with
  | .real => some (if precision == some .real then .real else .fp32)
  | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => some dtype
  | _ => none

/-- The explicit spelling of an integer type. -/
def integerDTypeSyntax? (signed : Bool) (width : Nat) : MacroM (Option (TSyntax `tritonDType)) := do
  match signed, width with
  | Bool.true, 8 => some <$> `(tritonDType| tl.int8)
  | Bool.true, 16 => some <$> `(tritonDType| tl.int16)
  | Bool.true, 32 => some <$> `(tritonDType| tl.int32)
  | Bool.true, 64 => some <$> `(tritonDType| tl.int64)
  | Bool.false, 8 => some <$> `(tritonDType| tl.uint8)
  | Bool.false, 16 => some <$> `(tritonDType| tl.uint16)
  | Bool.false, 32 => some <$> `(tritonDType| tl.uint32)
  | Bool.false, 64 => some <$> `(tritonDType| tl.uint64)
  | _, _ => return none

/-- The integer or Bool type that `x.dtype`, `x.type.element_ty` or
`P.dtype.element_ty` names, for a variable `x` and a pointer `P`. A float
type is not answered here: its spelling also depends on the kernel's
polymorphic types. -/
def integerCastTarget? (env : Env) (regionUnsigned regionSigned : String → Option Nat)
    (regionDType : String → Option DInfo) (target : Name) :
    MacroM (Option (TSyntax `tritonDType)) := do
  let typeOf (value : TSyntax `tritonExpr) (dtype : DInfo) : MacroM (Option (TSyntax `tritonDType)) := do
    match dtype with
    | .bool => some <$> `(tritonDType| tl.int1)
    | .nat | .int | .int8 | .int32 =>
        if let some width := unsignedWidthIn env regionUnsigned value then
          integerDTypeSyntax? Bool.false width
        else
          let width := (signedWidthIn env regionSigned value).getD (if dtype == .int8 then 8 else 32)
          integerDTypeSyntax? Bool.true width
    | _ => return none
  match target with
  | .str (.str pointer "dtype") "element_ty" | .str (.str pointer "type") "element_ty" =>
      if let some dtype := regionDType pointer.toString then
        let p : Ident := mkIdent pointer
        return ← typeOf (← `(tritonExpr| tl.load($p:ident))) dtype
  | _ => pure ()
  let some tensor := castTargetTensor? target | return none
  let some entry := env.find? (fun entry => entry.1 == tensor.toString) | return none
  let x : Ident := mkIdent tensor
  typeOf (← `(tritonExpr| $x:ident)) entry.2.1

/-- A conversion whose target names no type is an error, as it is in Triton;
it is never dropped. A pointer's element type is checked with the pointer's
declaration instead. -/
def rejectUnknownCastTarget (env : Env) (stx : TSyntax `tritonExpr) : MacroM Unit := do
  let some name := methodCastTargetName? stx | return
  if (← dtypeSyntaxOfName? name).isSome || (methodCastRegisterDType? env stx).isSome then return
  -- A pointer has the element type at `.dtype.element_ty`; `.element_ty` is
  -- no member of a pointer or a tensor argument.
  if let .str (.str _ field) "element_ty" := name then
    if field == "dtype" || field == "type" then return
  match castTargetTensor? name with
  | some tensor =>
      Macro.throwErrorAt stx s!".to({name}): `{tensor}` is not a tensor with a known type here"
  | none =>
      if [`tl.float8e4b15, `tl.float8e4b8, `tl.float8e5b16].contains name then
        Macro.throwErrorAt stx s!".to({name}): this 8-bit type of Triton is not modeled"
      Macro.throwErrorAt stx s!".to({name}): `{name}` is not a type of Triton 3.7.1"

/-- The type of the variable that `x.dtype` names, as a Triton type. -/
def variableDType? (env : Env) (dtype : TSyntax `term) : MacroM (Option (TSyntax `tritonDType)) := do
  let some name := dtypeTermName? dtype | return none
  let .str tensor "dtype" := name | return none
  let some (_, stored, _, precision) := env.find? (·.1 == tensor.toString) | return none
  match stored with
  | .real => if precision == some .real then some <$> `(tritonDType| tl.float64) else some <$> `(tritonDType| tl.float32)
  | .fp32 => some <$> `(tritonDType| tl.float32)
  | .fp16 => some <$> `(tritonDType| tl.float16)
  | .bf16 => some <$> `(tritonDType| tl.bfloat16)
  | .f8e4 => some <$> `(tritonDType| tl.float8e4nv)
  | .f8e5 => some <$> `(tritonDType| tl.float8e5)
  | _ => integerCastTarget? env (fun _ => none) (fun _ => none) (fun _ => none) name

def expandFullDTypeTerm (expandExpr : ExprExpander) (env : Env)
    (dims : Array (TSyntax `tritonExpr)) (value : TSyntax `tritonExpr)
    (dtype : TSyntax `term) : MacroM EOut := do
  match ← resolveDTypeTerm? dtype with
  | some (.explicit dtype) => expandComputeFull expandExpr env dims value dtype
  | some (.pointerElement _) => expandFull expandExpr env dims value
  | none =>
      if let some dtype ← variableDType? env dtype then return ← expandComputeFull expandExpr env dims value dtype
      Macro.throwError "tl.full: expected `dtype=<ptr>.dtype.element_ty` or a Triton dtype"

def expandZerosDTypeTerm (expandExpr : ExprExpander) (env : Env)
    (dims : Array (TSyntax `tritonExpr)) (dtype : TSyntax `term) : MacroM EOut := do
  match ← resolveDTypeTerm? dtype with
  | some (.explicit dtype) => expandComputeZeros expandExpr env dims dtype
  | some (.pointerElement _) =>
      expandFull expandExpr env dims (← `(tritonExpr| 0))
  | none =>
      if let some dtype ← variableDType? env dtype then return ← expandComputeZeros expandExpr env dims dtype
      Macro.throwError "tl.zeros: expected `dtype=<ptr>.dtype.element_ty` or a Triton dtype"

end VeriTile.Triton.DSL
