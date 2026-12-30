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

/-- `x.type.element_ty` for a tensor `x` without dimensions. Its type is the
element type itself, which has no such member in Triton. -/
def scalarElementQuery (env : Env) : Name → Bool
  | .str (.str tensor "type") "element_ty" =>
      match env.find? (fun entry => entry.1 == tensor.toString) with
      | some (_, dtype, .dims [], _) => ![DInfo.ptr, .blockPtr].contains dtype
      | _ => Bool.false
  | _ => Bool.false

/-- A tensor's `.dtype` is its current source type, including the fp32/fp64
distinction carried separately from the shared real register representation. -/
def methodCastRegisterDType? (env : Env) (stx : TSyntax `tritonExpr) : Option DInfo := do
  let target ← methodCastTargetName? stx
  if scalarElementQuery env target then none
  let tensorName ← castTargetTensor? target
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

/-- The type name of the element type of a pointer. Real storage that is not
declared `tl.float64` has none. -/
def elementDTypeSyntax? (type : ElementType) : MacroM (Option (TSyntax `tritonDType)) := do
  if let some (signed, width) := type.integer? then return ← integerDTypeSyntax? signed width
  match type.carrier with
  | .real => if type.float64 then some <$> `(tritonDType| tl.float64) else return none
  | .fp32 => some <$> `(tritonDType| tl.float32)
  | .fp16 => some <$> `(tritonDType| tl.float16)
  | .bf16 => some <$> `(tritonDType| tl.bfloat16)
  | .f8e4 => some <$> `(tritonDType| tl.float8e4nv)
  | .f8e5 => some <$> `(tritonDType| tl.float8e5)
  | .floatVar "dtype" => some <$> `(tritonDType| DTYPE)
  | .floatVar "out_dtype" => some <$> `(tritonDType| OUT_DTYPE)
  | .floatVar name => do
      let name := mkIdent (Name.mkSimple name)
      some <$> `(tritonDType| storage_dtype($name:ident))
  | .bool => some <$> `(tritonDType| tl.int1)
  | .int8 => some <$> `(tritonDType| tl.int8)
  | .int | .int32 | .nat => some <$> `(tritonDType| tl.int32)
  | .ptr | .blockPtr => return none

/-- What `target` names where it is no scalar type: the block type of a block pointer
at `P.dtype.element_ty`, and the pointer type of a tensor of pointers at
`P.type.element_ty`. -/
def typeOfNoElement? (env : Env) (target : Name) : Option String := do
  let .str (.str pointer field) "element_ty" := target | none
  let (_, stored, .dims dims, _) ← env.find? (·.1 == pointer.toString)
  if stored == .blockPtr && ["dtype", "type"].contains field then some "a block type"
  else if stored == .ptr && field == "type" && !dims.isEmpty then some "a pointer type"
  else none

/-- The element type of the block pointer whose block type `target` names. -/
def blockElement? (env : Env) (target : Name) : Option ElementType := do
  let .str (.str pointer _) _ := target | none
  if typeOfNoElement? env target != some "a block type" then none
  else match pointerType? env pointer.toString with
    | some (.known type) => some type
    | _ => none

/-- The element type that `P.dtype.element_ty` or `P.type.element_ty` names,
for a pointer `P` of the binding in force. -/
def pointerCastTarget? (env : Env) (target : Name) : MacroM (Option (TSyntax `tritonDType)) := do
  if let some what := typeOfNoElement? env target then
    Macro.throwError ("`" ++ target.toString ++ "` is " ++ what ++ " here, and a scalar type is needed; \
      name the element type of the pointer argument")
  match target with
  | .str (.str pointer "dtype") "element_ty" | .str (.str pointer "type") "element_ty" =>
      match pointerType? env pointer.toString with
      | some (.known type) => elementDTypeSyntax? type
      | _ => return none
  | _ => return none

/-- The type that `x.dtype`, `x.type.element_ty` or `P.dtype.element_ty`
names, for an integer or Bool variable `x` and a pointer `P`. The type of a
float variable is not answered here: its spelling also depends on the kernel's
polymorphic types. -/
def castTarget? (env : Env) (target : Name) : MacroM (Option (TSyntax `tritonDType)) := do
  if let some dtype ← pointerCastTarget? env target then return some dtype
  if scalarElementQuery env target then return none
  let some tensor := castTargetTensor? target | return none
  let some entry := env.find? (fun entry => entry.1 == tensor.toString) | return none
  let x : Ident := mkIdent tensor
  let value ← `(tritonExpr| $x:ident)
  match entry.2.1 with
  | .bool => some <$> `(tritonDType| tl.int1)
  | .nat | .int | .int8 | .int32 =>
      if let some width := unsignedWidthIn env value then
        integerDTypeSyntax? Bool.false width
      else
        let width := (signedWidthIn env value).getD (if entry.2.1 == .int8 then 8 else 32)
        integerDTypeSyntax? Bool.true width
  | _ => return none

/-- A conversion whose target names no type is an error, as it is in Triton;
it is never dropped. Real storage without a declared precision has an element
type that no name spells, and its conversion is read later. -/
def rejectUnknownCastTarget (env : Env) (stx : TSyntax `tritonExpr) : MacroM Unit := do
  let some name := methodCastTargetName? stx | return
  if (← dtypeSyntaxOfName? name).isSome || (methodCastRegisterDType? env stx).isSome then return
  -- A pointer has the element type at `.dtype.element_ty`; `.element_ty` is
  -- no member of a pointer or a tensor argument.
  if let .str (.str _ field) "element_ty" := name then
    if field == "dtype" || field == "type" then
      let .str (.str pointer _) _ := name | return
      if pointerType? env pointer.toString matches some (.known _) then return
      Macro.throwErrorAt stx s!".to({name}): `{pointer}` is not a pointer with a declared element type here"
  match castTargetTensor? name with
  | some tensor =>
      Macro.throwErrorAt stx s!".to({name}): `{tensor}` is not a tensor with a known type here"
  | none =>
      if [`tl.float8e4b15, `tl.float8e4b8, `tl.float8e5b16].contains name then
        Macro.throwErrorAt stx s!".to({name}): this 8-bit type of Triton is not modeled"
      if name.getRoot == `tl then Macro.throwErrorAt stx s!".to({name}): `{name}` is not a type of Triton 3.7.1"
      Macro.throwErrorAt stx s!".to({name}): the DSL does not support a dtype in the variable `{name}`; write the dtype itself"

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
  | _ => castTarget? env name

/-- The element type of a named pointer, where a constructor needs it. -/
def requirePointerElement (env : Env) (pointer : Name) : MacroM (TSyntax `tritonDType) := do
  let some dtype ← pointerCastTarget? env (.str (.str pointer "dtype") "element_ty")
    | Macro.throwError ("`" ++ pointer.toString ++ ".dtype.element_ty`: `" ++ pointer.toString ++
        "` is not a pointer with a declared element type here")
  return dtype

def expandFullDTypeTerm (expandExpr : ExprExpander) (env : Env)
    (dims : Array (TSyntax `tritonExpr)) (value : TSyntax `tritonExpr)
    (dtype : TSyntax `term) : MacroM EOut := do
  let typed (dtype : TSyntax `tritonDType) : MacroM EOut := do
    expandExpr env (← `(tritonExpr| tl.full([$dims,*], $value:tritonExpr, $dtype:tritonDType)))
  match ← resolveDTypeTerm? dtype with
  | some (.explicit dtype) => typed dtype
  | some (.pointerElement pointer) => typed (← requirePointerElement env pointer)
  | none =>
      if let some dtype ← variableDType? env dtype then return ← typed dtype
      Macro.throwError "tl.full: expected `dtype=<ptr>.dtype.element_ty` or a Triton dtype"

def expandZerosDTypeTerm (expandExpr : ExprExpander) (env : Env)
    (dims : Array (TSyntax `tritonExpr)) (dtype : TSyntax `term) : MacroM EOut := do
  match ← resolveDTypeTerm? dtype with
  | some (.explicit dtype) => expandComputeZeros expandExpr env dims dtype
  | some (.pointerElement pointer) => do
      expandComputeZeros expandExpr env dims (← requirePointerElement env pointer)
  | none =>
      if let some dtype ← variableDType? env dtype then return ← expandComputeZeros expandExpr env dims dtype
      Macro.throwError "tl.zeros: expected `dtype=<ptr>.dtype.element_ty` or a Triton dtype"

end VeriTile.Triton.DSL
