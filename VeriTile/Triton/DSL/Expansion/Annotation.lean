/-
VeriTile.Triton.DSL.Expansion.Annotation

The rewrites that write out what a statement leaves implicit before it is
expanded: the storage type of a load, the type of a constructor, tuples and
tensor descriptors.
-/

import VeriTile.Triton.DSL.Expansion.Expression
import VeriTile.Triton.DSL.RangeForms

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000

namespace VeriTile.Triton.DSL

/-- Explicit value conversions can establish a new type for a reused source
name, including when the conversion is nested inside an arithmetic expression.
The caller still checks the expanded result type before overriding a pin. -/
partial def containsExplicitConversion (env : Env) (raw : Syntax) : Bool :=
  let e : TSyntax `tritonExpr := ⟨raw⟩
  (methodCast? e).isSome || (methodCastRegisterDType? env e).isSome ||
    (match e with
      | `(tritonExpr| tl.cast($_:tritonExpr, $_:tritonDType)) => Bool.true
      | _ => Bool.false) || raw.getArgs.any (containsExplicitConversion env)

/-- Carry known floating and int32 storage into nested load expressions, and
preserve integer storage underneath unsigned casts. This is
internal elaboration metadata: the surface source and its operations stay the
same. Unknown roots and explicit load dtypes are left unchanged. -/
partial def annotateFloatingLoadStorage (regions : Inference.RegionDTypes) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args => do
        let args ← args.mapM (annotateFloatingLoadStorage regions)
        pure (.node info kind args)
    | other => pure other
  let keyword? (p : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg)
      (unsignedCast : Bool := Bool.false) :
      MacroM (Option (TSyntax `tritonMemKwarg)) := do
    for kw in kwargs do
      match kw with
      | `(tritonMemKwarg| $name:ident = $_:tritonDType)
      | `(tritonMemKwarg| $name:ident = $_:tritonExpr) =>
          if name.getId.eraseMacroScopes.toString == "dtype" then return none
      | _ => pure ()
    if unsignedCast then
      if let some (signed, width) := Inference.pointerIntegerType? regions p then
        if let some dtype ← integerDTypeSyntax? signed width then
          let kwName : Ident := mkIdent `dtype
          return some (← `(tritonMemKwarg| $kwName:ident = $dtype:tritonDType))
    let dtype ← match Inference.pointerElementDType? regions p with
      | some .fp16 => `(tritonDType| tl.float16)
      | some .bf16 => `(tritonDType| tl.bfloat16)
      | some .f8e4 => `(tritonDType| tl.float8e4nv)
      | some .f8e5 => `(tritonDType| tl.float8e5)
      | some .int32 => `(tritonDType| tl.int32)
      | some .int =>
          if unsignedCast then `(tritonDType| tl.int64) else return none
      | some .int8 =>
          if unsignedCast then `(tritonDType| tl.int8) else return none
      | some .nat =>
          if unsignedCast then `(tritonDType| tl.uint64) else return none
      | some (.floatVar "dtype") => `(tritonDType| DTYPE)
      | some (.floatVar "out_dtype") => `(tritonDType| OUT_DTYPE)
      | some (.floatVar name) => do
          let name := mkIdent (Name.mkSimple name)
          `(tritonDType| storage_dtype($name:ident))
      | _ => return none
    let kwName : Ident := mkIdent `dtype
    return some (← `(tritonMemKwarg| $kwName:ident = $dtype:tritonDType))
  let expr : TSyntax `tritonExpr := ⟨raw⟩
  let hasExplicitDType (kwargs : TSyntaxArray `tritonMemKwarg) : Bool :=
    kwargs.any fun kw => match kw with
      | `(tritonMemKwarg| $name:ident = $_:tritonDType)
      | `(tritonMemKwarg| $name:ident = $_:tritonExpr) =>
          name.getId.eraseMacroScopes.toString == "dtype"
      | _ => Bool.false
  -- Machine integer casts may contain arbitrarily parenthesized loads. Preserve the
  -- load's declared channel and canonicalize the cast even if a dtype kwarg
  -- is already present; that kwarg must not cause the conversion to disappear.
  let rec unsignedLoad? (e : TSyntax `tritonExpr) :
      MacroM (Option (TSyntax `tritonExpr)) := do
    match e with
    | `(tritonExpr| ($inner:tritonExpr)) => unsignedLoad? inner
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
        let kwargs ← match ← keyword? p kwargs Bool.true with
          | some kw => pure (kwargs.push kw)
          | none =>
              if hasExplicitDType kwargs then pure kwargs else return none
        return some (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
        let kwargs ← match ← keyword? p kwargs Bool.true with
          | some kw => pure (kwargs.push kw)
          | none =>
              if hasExplicitDType kwargs then pure kwargs else return none
        return some (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)))
    | _ => return none
  let cast? ← match expr with
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
        pure (some (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)), dt))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
        pure (some (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)), dt))
    | `(tritonExpr| tl.cast($e:tritonExpr, $dt:tritonDType)) => pure (some (e, dt))
    | _ => pure (methodCast? expr)
  if let some (operand, dtype) := cast? then
    if (unsignedCastWidth? dtype).isSome || signedMachineCast dtype then
      if let some loaded ← unsignedLoad? operand then
        return (← `(tritonExpr| ($loaded:tritonExpr).to($dtype:tritonDType))).raw
  match expr with
  | `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      let some kw ← keyword? p kwargs ((unsignedCastWidth? dt).isSome || signedMachineCast dt) | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      let some kw ← keyword? p kwargs ((unsignedCastWidth? dt).isSome || signedMachineCast dt) | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  -- Direct-load attribute casts have their own parser nodes. Canonicalize
  -- them only when source storage is known, so the regular attribute-cast
  -- resolver sees both the original load channel and the register's dtype.
  -- Merely erasing `.to(other.dtype)` would lose two numerical events.
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($target:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($target:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($base:ident.$field:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($base:ident.$field:ident))).raw
  | `(tritonExpr| tl.cast(tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*), $dt:tritonDType)) =>
      if (unsignedCastWidth? dt).isNone && !signedMachineCast dt then return raw
      let some kw ← keyword? p kwargs Bool.true | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.cast(tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*), $dt:tritonDType))).raw
  | `(tritonExpr| tl.cast(tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*), $dt:tritonDType)) =>
      if (unsignedCastWidth? dt).isNone && !signedMachineCast dt then return raw
      let some kw ← keyword? p kwargs Bool.true | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.cast(tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*), $dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | _ => return raw

/-- Storage-profile presence is a property of the complete source, not of the
current pointer map. Only unprofiled mathematical surfaces retain their legacy
pointer-element cast interpretation. -/
structure FPSourceContext where
  legacyPointerCasts : Bool
  callSignature : Bool := Bool.false
  /-- An int8 load of a kernel with a call signature is a signed byte. -/
  signedByteReads : Bool := Bool.false

/-- The option under which int8 loads are read as signed bytes; the module
`SignedByteReads` sets it. -/
def signedByteReadsOption : Name := `veritile.signedByteReads

/-- Whether the pointer's element type is declared and floating. -/
def readsFloats (pointers : Inference.RegionDTypes) (p : TSyntax `tritonExpr) : Bool :=
  (Inference.pointerElementType? pointers p).any fun type => type.integer?.isNone && type.carrier.isFloating

/-- The carrier of the pointer's element type when it is a declared one: real
storage counts only when it is declared `tl.float64`. -/
def fpPointerDType? (pointers : Inference.RegionDTypes) (p : TSyntax `tritonExpr) : Option DInfo :=
  match Inference.pointerElementType? pointers p with
  | some type => if type.carrier == .real && !type.float64 then none else some type.carrier
  | none => none

/-- A conversion whose target is written as a name, such as `x.dtype`. -/
private def isNamedCast (raw : Syntax) : Bool :=
  [``tritonMethodCastElementTy, ``tritonMethodCastDTypeIdent, ``tritonMethodCastElementTyIdent,
    ``tritonIdentMethodCastDTypeIdent, ``tritonIdentMethodCastDTypeIdentSpaced,
    ``tritonIdentMethodCastElementTyIdent, ``tritonIdentMethodCastElementTyIdentSpaced].contains raw.getKind

/-- A cast to `x.type.element_ty` needs a pointer or a tensor `x` with a known
type. One of a pointer in force is resolved by `annotateCastTargets`. -/
private partial def checkElementCasts (env : Env) (raw : Syntax) : MacroM Unit := do
  for arg in raw.getArgs do checkElementCasts env arg
  unless isNamedCast raw do return
  let expr : TSyntax `tritonExpr := ⟨raw⟩
  if let some (.str (.str _ "type") "element_ty") := methodCastTargetName? expr then
    if let some name := methodCastTargetName? expr then
      if scalarElementQuery env name then
        Macro.throwErrorAt raw s!".to({name}): a tensor without dimensions has no `.type.element_ty`; Triton rejects this. Write `.dtype`"
    if (methodCastRegisterDType? env expr).isNone then
      Macro.throwError "pointer .type.element_ty cast needs a pointer with a declared element type"

/-- A dimension of a tensor as a source expression. It is kept as `(n : Nat)`,
the form a written one gets again. -/
partial def dimensionExpr (dim : TSyntax `term) : MacroM (TSyntax `tritonExpr) := do
  match inner dim with
  | `($n:num) => `(tritonExpr| $n:num)
  | dim => `(tritonExpr| $($dim))
where
  inner (dim : TSyntax `term) : TSyntax `term := match dim with
    | `(($e:term)) | `(($e:term : $_:term)) => inner e
    | _ => dim

/-- The two results of `tl.broadcast(a, b)`: each operand at the common shape. -/
def broadcastedOperands (env : Env) (a b : TSyntax `tritonExpr) : MacroM (EOut × EOut) := do
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  if a'.shape.eq b'.shape then return (a', b')
  let (_, common) ← broadcastTerm a'.shape b'.shape "tl.broadcast"
  let .dims target := common
  let lift (e : TSyntax `tritonExpr) (out : EOut) : MacroM EOut := do
    if out.shape.eq common then return out
    let .dims dims := out.shape
    let mut source := e
    unless dims.isEmpty do
      for _ in [dims.length:target.length] do source ← `(tritonExpr| tl.expand_dims($source:tritonExpr, 0))
    let sizes ← target.toArray.mapM dimensionExpr
    expandExpr env (← `(tritonExpr| tl.broadcast_to($source:tritonExpr, [$sizes,*])))
  return (← lift a a', ← lift b b')

/-- The dimensions that `x.shape` names. -/
def shapeOf? (env : Env) (name : Name) : Option (List (TSyntax `term)) :=
  match name.eraseMacroScopes with
  | .str tensor "shape" => (env.find? (·.1 == tensor.toString)).map fun entry =>
      match entry.2.2.1 with | .dims dims => dims
  | _ => none

/-- `x.shape[k]` is a compile-time integer, and `x.shape` as a shape stands
for the dimensions of `x`. -/
partial def resolveShapes (env : Env) (raw : Syntax) : MacroM Syntax := withRef raw do
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let shapeOf? (e : Syntax) : Option (List (TSyntax `term)) :=
    match (⟨e⟩ : TSyntax `tritonExpr) with
    | `(tritonExpr| $i:ident) => DSL.shapeOf? env i.getId
    | _ => none
  let dimension := dimensionExpr
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $x:tritonExpr[$k:num]) =>
      if let some dims := shapeOf? x.raw then
        let some dim := dims[k.getNat]? | Macro.throwErrorAt raw "tuple index out of range"
        return (← dimension dim).raw
  | `(tritonExpr| $x:tritonExpr[-$k:num]) =>
      if let some dims := shapeOf? x.raw then
        unless 0 < k.getNat && k.getNat ≤ dims.length do Macro.throwErrorAt raw "tuple index out of range"
        return (← dimension dims[dims.length - k.getNat]!).raw
  | `(tritonExpr| tl.__rank($x:ident)) =>
      let some dims := DSL.shapeOf? env (.str x.getId.eraseMacroScopes "shape") |
        Macro.throwErrorAt raw s!"`{x.getId.eraseMacroScopes}` is not a tensor with a known shape here"
      return (← dimension (Syntax.mkNumLit (toString dims.length))).raw
  | _ => pure ()
  if raw.getKind == nullKind && raw.getArgs.any fun arg => (shapeOf? arg).isSome then
    let mut parts : Array Syntax := #[]
    for arg in raw.getSepArgs do
      let new ← match shapeOf? arg with
        | some dims => dims.toArray.mapM fun dim => return (← dimension dim).raw
        | none => pure #[← resolveShapes env arg]
      for part in new do
        if !parts.isEmpty then parts := parts.push (mkAtom ",")
        parts := parts.push part
    return raw.setArgs parts
  return raw.setArgs (← raw.getArgs.mapM (resolveShapes env))

/-- The load in `tl.load(…).to(name)`, which has a grammar form of its own. -/
private def namedLoadCast? (raw : Syntax) : MacroM (Option (TSyntax `tritonExpr)) := do
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($_:ident))
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($_:ident.$_:ident)) =>
      some <$> `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($_:ident))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($_:ident.$_:ident)) =>
      some <$> `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))
  | _ => return none

/-- Write the type in place of a query that names one: `x.to(i.dtype)` for an
int32 tensor `i` is `x.to(tl.int32)`, and `x.to(p.dtype.element_ty)` converts to
the element type of the pointer that `p` is at this statement. A load of that
type already is unchanged. For a block pointer `p` the target is a block type, and Triton
converts a block of any shape to its element type (`checkBlockTargets` has the scalars). -/
partial def annotateCastTargets (env : Env) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args => pure (.node info kind (← args.mapM (annotateCastTargets env)))
    | other => pure other
  let load? ← namedLoadCast? raw
  unless load?.isSome || isNamedCast raw do return raw
  let some target := methodCastTargetName? ⟨raw⟩ | return raw
  let value : TSyntax `tritonExpr := load?.getD ⟨raw[0]⟩
  let castTarget? (env : Env) (target : Name) : MacroM (Option (TSyntax `tritonDType)) :=
    match blockElement? env target with
    | some type => elementDTypeSyntax? type
    | none => castTarget? env target
  -- A number has no method `.to`: `tl.cast` makes it a tensor first.
  let number := match withoutParentheses value with
    | `(tritonExpr| tl.__number($inner:tritonExpr)) => inner
    | bare => bare
  if load?.isNone && isPythonNumber env number then
    let named : Ident := mkIdent target
    let dtype? := (← castTarget? env target) <|> (← variableDType? env (← `(term| $named:ident)))
    let some dtype := dtype? | return raw
    return (← withRef raw `(tritonExpr| tl.cast($number:tritonExpr, $dtype:tritonDType))).raw
  let some dtype ← castTarget? env target | return raw
  if let some load := load? then
    let pointers := Inference.pointersInForce env
    let element? : Option ElementType := do
      let pointer ← load.raw.getArgs[1]?
      Inference.pointerElementType? pointers ⟨pointer⟩
    if let some element := element? then
      if let some loaded ← elementDTypeSyntax? element then
        if loaded.raw.reprint == dtype.raw.reprint then return load.raw
  return (← withRef raw `(tritonExpr| ($value:tritonExpr).to($dtype:tritonDType))).raw

/-- Write on each load the element type of the pointer it reads. A load without
it is read as the type of its place: as an integer in an index, as a real number
elsewhere. Storage with no declared type is left as it is; natural storage of a
signed type is read through its natural view. -/
partial def annotateLoadStorage (regions : Inference.RegionDTypes) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args => do
        let args ← args.mapM (annotateLoadStorage regions)
        pure (.node info kind args)
    | other => pure other
  let keyword? (p : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg) :
      MacroM (Option (TSyntax `tritonMemKwarg)) := do
    for kw in kwargs do
      match kw with
      | `(tritonMemKwarg| $name:ident = $_:tritonDType)
      | `(tritonMemKwarg| $name:ident = $_:tritonExpr) =>
          if name.getId.eraseMacroScopes.toString == "dtype" then return none
      | _ => pure ()
    let some type := Inference.pointerElementType? regions p | return none
    let dtype? ← match type.integer?, type.carrier with
      | some (Bool.true, _), .nat | none, .nat => some <$> `(tritonDType| tl.natural_view)
      | none, .int | none, .int32 => return none
      | _, _ => elementDTypeSyntax? type
    let some dtype := dtype? | return none
    let kwName : Ident := mkIdent `dtype
    return some (← `(tritonMemKwarg| $kwName:ident = $dtype:tritonDType))
  let expr : TSyntax `tritonExpr := ⟨raw⟩
  match expr with
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let some kw ← keyword? p kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | _ => return raw

/-- A Bool offset of a pointer is 0 or 1: Triton 3.7.1 extends an offset of an
unsigned type or of int1 with zeros. Python's `False` is 0; `True` is an int1 number, which
is -1 there, and stays without a value. -/
partial def annotateBoolOffsets (env : Env) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args => pure (.node info kind (← args.mapM (annotateBoolOffsets env)))
    | other => return other
  let isPointer (e : TSyntax `tritonExpr) : Bool :=
    (Inference.pointerElementType? (Inference.pointersInForce env) e).isSome
  let isBool (e : TSyntax `tritonExpr) : MacroM Bool := do
    return operandInteger? env ⟨← annotateLoadStorage (Inference.pointersInForce env) e.raw⟩ == some .bool
  let isFalse (e : TSyntax `tritonExpr) : Bool := boolLiteralSyntax env e && literalTruth? e == some Bool.false
  if let `(tritonStmt| $p:ident += $offset:tritonExpr) := (⟨raw⟩ : TSyntax `tritonStmt) then
    unless isPointer (← `(tritonExpr| $p:ident)) do return raw
    if isFalse offset then return (← withRef raw `(tritonStmt| $p:ident += 0)).raw
    unless ← isBool offset do return raw
    return (← withRef raw `(tritonStmt| $p:ident += ($offset:tritonExpr).to(tl.int32))).raw
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $p:tritonExpr + $offset:tritonExpr) =>
      unless isPointer p do return raw
      if isFalse offset then return (← withRef raw `(tritonExpr| $p:tritonExpr + 0)).raw
      unless ← isBool offset do return raw
      return (← withRef raw `(tritonExpr| $p:tritonExpr + ($offset:tritonExpr).to(tl.int32))).raw
  | _ => return raw

/-- Annotate only unsigned-load casts at a statement's current program point.
Do not annotate whole branch bodies with pointer evidence from before them. -/
private partial def annotateMachineLoadCasts (regions : Inference.RegionDTypes) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM (annotateMachineLoadCasts regions)))
    | other => pure other
  let expr : TSyntax `tritonExpr := ⟨raw⟩
  let dtype? := match expr with
    | `(tritonExpr| tl.load($_p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => some dt
    | `(tritonExpr| tl.load($_p:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => some dt
    | `(tritonExpr| tl.cast($_e:tritonExpr, $dt:tritonDType)) => some dt
    | _ => (methodCast? expr).map Prod.snd
  if let some dtype := dtype? then
    if (unsignedCastWidth? dtype).isSome || signedMachineCast dtype then
      return ← annotateFloatingLoadStorage regions raw
  return raw

/-- A load inside an expression reads its region's declared integer type.
Without this a `tl.load` of `tl.uint32`, `tl.uint64`, `tl.int64` or `tl.int8`
storage used as an operand would be read through the floating channel. -/
private partial def annotateIntegerLoads (regions : Inference.RegionDTypes) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM (annotateIntegerLoads regions)))
    | other => pure other
  let hasDType (kwargs : TSyntaxArray `tritonMemKwarg) : Bool :=
    kwargs.any fun kw => match kw with
      | `(tritonMemKwarg| $name:ident = $_:tritonDType)
      | `(tritonMemKwarg| $name:ident = $_:tritonExpr) =>
          name.getId.eraseMacroScopes.toString == "dtype"
      | _ => Bool.false
  let keyword? (p : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonMemKwarg)) := do
    -- Natural storage with no declared unsigned width (a nonnegative view of
    -- signed storage) is read through the natural carrier, but its values
    -- are not unsigned: `tl.natural_view` names the carrier without a width.
    let dtype ←
      match Inference.pointerUnsignedWidth? regions p with
      | some 8 => `(tritonDType| tl.uint8)
      | some 16 => `(tritonDType| tl.uint16)
      | some 32 => `(tritonDType| tl.uint32)
      | some _ => `(tritonDType| tl.uint64)
      | none => match Inference.pointerElementDType? regions p with
        | some .nat => `(tritonDType| tl.natural_view)
        | some .int =>
            if Inference.pointerIntegerType? regions p == some (Bool.true, 16) then
              `(tritonDType| tl.int16)
            else `(tritonDType| tl.int64)
        | some .int8 => `(tritonDType| tl.int8)
        | _ => return none
    let kwName : Ident := mkIdent `dtype
    return some (← `(tritonMemKwarg| $kwName:ident = $dtype:tritonDType))
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  -- `.to` names the result type, not the storage: read the integer, then convert.
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | _ => return raw


/-- Triton 3.7.1's tensor operators `+`, `-` and `*` call `tl.add`, `tl.sub`
and `tl.mul` with the same arguments, so these calls are rewritten to the
operators before any other pass. Two Python numbers are rejected: Triton makes
them tensors there, while the operator form would fold them as constants. -/
partial def rewriteFunctionalArith (stx : Syntax) : MacroM Syntax := withRef stx do
  let stx ← match stx with
    | .node info kind args => pure (.node info kind (← args.mapM rewriteFunctionalArith))
    | other => pure other
  let number (e : TSyntax `tritonExpr) : Bool :=
    e.raw.isOfKind numLitKind || e.raw.isOfKind scientificLitKind ||
      (e.raw.getNumArgs == 1 && (e.raw[0].isOfKind numLitKind || e.raw[0].isOfKind scientificLitKind))
  let sanitized (flag : TSyntax `tritonSanitizeArg) (e : TSyntax `tritonExpr) : MacroM Syntax := do
    match flag with
    | `(tritonSanitizeArg| sanitize_overflow= $value:ident) =>
        match value.getId.eraseMacroScopes.toString with
        | "False" => return (← `(tritonExpr| tl.__unsanitized($e))).raw
        | "True" => return e.raw
        | _ => Macro.throwErrorAt value "sanitize_overflow takes True or False"
    | _ => return e.raw
  let guard (name : String) (a b : TSyntax `tritonExpr) : MacroM Unit := do
    if number a && number b then
      Macro.throwError (name ++ " of two Python numbers is not supported; write the operator or convert one to a tensor")
  match (⟨stx⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.add($a:tritonExpr, $b:tritonExpr)) => do
      guard "tl.add" a b; return (← `(tritonExpr| (($a) + ($b)))).raw
  | `(tritonExpr| tl.sub($a:tritonExpr, $b:tritonExpr)) => do
      guard "tl.sub" a b; return (← `(tritonExpr| (($a) - ($b)))).raw
  | `(tritonExpr| tl.mul($a:tritonExpr, $b:tritonExpr)) => do
      guard "tl.mul" a b; return (← `(tritonExpr| (($a) * ($b)))).raw
  | `(tritonExpr| tl.add($a:tritonExpr, $b:tritonExpr, $flag:tritonSanitizeArg)) => do
      guard "tl.add" a b; sanitized flag (← `(tritonExpr| (($a) + ($b))))
  | `(tritonExpr| tl.sub($a:tritonExpr, $b:tritonExpr, $flag:tritonSanitizeArg)) => do
      guard "tl.sub" a b; sanitized flag (← `(tritonExpr| (($a) - ($b))))
  | `(tritonExpr| tl.mul($a:tritonExpr, $b:tritonExpr, $flag:tritonSanitizeArg)) => do
      guard "tl.mul" a b; sanitized flag (← `(tritonExpr| (($a) * ($b))))
  -- `tl.PropagateNan.ALL`: Triton 3.7.1 emits `maximumf` / `minimumf`, whose
  -- result is NaN when an operand is. `e == e` is false exactly for a NaN.
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr, propagate_nan=tl.PropagateNan.ALL)) =>
      return (← `(tritonExpr| tl.where((($a) == ($a)),
        tl.where((($b) == ($b)), tl.maximum($a, $b), ($b)), ($a)))).raw
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr, propagate_nan=tl.PropagateNan.ALL)) =>
      return (← `(tritonExpr| tl.where((($a) == ($a)),
        tl.where((($b) == ($b)), tl.minimum($a, $b), ($b)), ($a)))).raw
  | `(tritonExpr| tl.clamp($x:tritonExpr, $lo:tritonExpr, $hi:tritonExpr, propagate_nan=tl.PropagateNan.ALL)) =>
      return (← `(tritonExpr| tl.where((($x) == ($x)), tl.clamp($x, $lo, $hi), ($x)))).raw
  | _ => return stx

/-- Triton 3.7.1 `swizzle2d` is integer arithmetic on its arguments, written
out here as the function's body. The two results are computed before either
name is bound, so `i, j = tl.swizzle2d(i, j, …)` reads the old `i` and `j`. -/
def swizzleStatements? (st : Syntax) : MacroM (Option (Array Syntax)) := do
  match (⟨st⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| $a:ident, $b:ident = tl.swizzle2d($i:tritonExpr, $j:tritonExpr,
      $sizeI:tritonExpr, $sizeJ:tritonExpr, $sizeG:tritonExpr)) => do
      let name (s : String) : Ident := mkIdent (Name.mkSimple ("__swizzle_" ++ s))
      let (ij, off, group, within, newI, newJ) :=
        (name "ij", name "off", name "group", name "within", name "i", name "j")
      -- Two Python integers are multiplied by Python, before Triton sees them.
      let sizeGJ ← match pythonConstant? sizeG, pythonConstant? sizeJ with
        | some (Bool.false, g, 1), some (Bool.false, w, 1) =>
            if g ≥ 0 && w ≥ 0 then
              let product : TSyntax `num := ⟨Syntax.mkNumLit (toString (g * w).toNat)⟩
              `(tritonExpr| $product:num)
            else `(tritonExpr| (($sizeG) * ($sizeJ)))
        | _, _ => `(tritonExpr| (($sizeG) * ($sizeJ)))
      return some #[
        (← `(tritonStmt| $ij:ident = ($i) * ($sizeJ) + ($j))).raw,
        (← `(tritonStmt| $off:ident = ($ij:ident // $sizeGJ) * ($sizeG))).raw,
        (← `(tritonStmt| $group:ident = tl.minimum(($sizeI) - $off:ident, $sizeG))).raw,
        (← `(tritonStmt| $within:ident = $ij:ident % $sizeGJ)).raw,
        (← `(tritonStmt| $newI:ident = $off:ident + $within:ident % $group:ident)).raw,
        (← `(tritonStmt| $newJ:ident = $within:ident // $group:ident)).raw,
        (← `(tritonStmt| $a:ident = $newI:ident)).raw,
        (← `(tritonStmt| $b:ident = $newJ:ident)).raw]
  | _ => return none

/-- Replace every `tl.swizzle2d` binding, at any depth, by its statements. -/
partial def expandSwizzleBindings (stx : Syntax) : MacroM Syntax := withRef stx do
  match stx with
  | .node info kind args =>
      let mut out : Array Syntax := #[]
      for arg in args do
        let arg ← expandSwizzleBindings arg
        match ← swizzleStatements? arg with
        | some stmts => out := out ++ stmts
        | none => out := out.push arg
      return .node info kind out
  | other => return other

/-- The variable that holds component `k` of the tuple variable `t`. -/
def tupleSlot (t : String) (k : Nat) : Ident :=
  mkIdent (Name.mkSimple ("__tuple_" ++ t ++ "_" ++ toString k))

/-- The kind of a node whose arguments are statements that stand for one
statement of a block. `expandTupleVariables` puts them into the block. -/
private def statementGroup : SyntaxNodeKind := `VeriTile.Triton.DSL.statementGroup

/-- What a name holds at a place of the kernel. -/
inductive Held where
  /-- A tuple with this number of components. -/
  | tuple (length : Nat)
  /-- A value that is known only when the kernel runs. -/
  | value
  /-- The index of a `tl.static_range` loop, with its number where there is one. -/
  | index (value : Option Int)
  /-- Nothing: the name is not defined. -/
  | unbound
  deriving BEq, Inhabited

private def Held.isTuple : Held → Bool
  | .tuple _ => Bool.true
  | _ => Bool.false

/-- The names with a value at a place of the kernel. A name holds more than one
thing where that depends on a condition that Triton decides when it compiles the
kernel, as after `if n > 9: t = (a, b)`. A name that is not in the list holds
nothing. -/
abbrev HeldNames := List (String × List Held)

private def HeldNames.of (names : HeldNames) (name : String) : List Held :=
  (names.lookup name).getD [.unbound]

/-- Why a statement has no expansion where it stands. -/
inductive TupleIssue where
  /-- Triton rejects the kernel when it visits this statement. -/
  | rejected (ref : Syntax) (message : String)
  /-- The statement has an expansion for each value of a condition that Triton
  decides, and no common one. -/
  | undecided (ref : Syntax) (message : String)

/-- What is known of the path to a place of the kernel. -/
structure TuplePath where
  /-- The running kernel chooses whether it gets here. -/
  runtime : Bool := Bool.false
  /-- Triton may leave this place out where the running kernel does not: a tuple
  conflict here is not certain, and is not reported. -/
  uncertain : Bool := Bool.false

/-- The number counts the copies that `maxTupleCopies` limits. -/
abbrev TupleM := ReaderT TuplePath (StateT HeldNames (ExceptT TupleIssue (StateT Nat MacroM)))

/-- How often the expansion of tuples in one kernel may repeat statements: those
after an `if`, or the body of a loop. -/
def maxTupleCopies : Nat := 64

/-- The statement of a path on which Triton rejects the kernel. -/
private def noValueStatement : MacroM Syntax := do
  let never := mkIdent `False
  return (← `(tritonStmt| tl.assume($never:ident))).raw

/-- The result of `expand`, or why there is none. -/
private def attempt {α : Type} (expand : TupleM α) : TupleM (Except TupleIssue α) := do
  try return .ok (← expand) catch issue => return .error issue

/-- Count one repetition of statements, or report `issue` when there are too many. -/
private def copyStatements (issue : TupleIssue) : TupleM Unit := do
  if (← getThe Nat) ≥ maxTupleCopies then throw issue
  modifyThe Nat (· + 1)

/-- The name that is held after a path on which Triton rejects the kernel. -/
private def rejectedPath : String := ""

/-- The names after paths of which Triton visits one, by a condition that it
decides. -/
private def eitherHeld (paths : List HeldNames) : HeldNames :=
  ((paths.flatMap (·.map (·.1))).eraseDups).map fun name =>
    (name, (paths.flatMap (·.of name)).eraseDups)

/-- The names after a statement `st` whose path the running kernel chooses.
A name that is not defined before `st` is defined after it only when every path
assigns it. Triton gives a name one type: where one path leaves a tuple and
another path, or the names `entry` before `st`, something else, it rejects `st`.
That is reported when it holds for every value of the constexprs. Otherwise the
name holds all of it, and a read that needs to know which is rejected. `certain`
says that no value of the constexprs lets Triton choose the path. -/
private def meetHeld (st : Syntax) (entry : HeldNames) (paths : List HeldNames) (certain : Bool := Bool.true) :
    TupleM HeldNames := do
  if paths.any (·.any (·.1 == rejectedPath)) then
    -- What Triton rejects on one path of `st` it rejects on every path.
    throw (.undecided st "Triton rejects a statement inside this one for some values of the constexprs, and \
      the DSL does not support this here")
  if !certain then return eitherHeld paths
  let assigned := PythonForms.writtenNames st
  let mut after : HeldNames := []
  for name in ((entry :: paths).flatMap (·.map (·.1))).eraseDups do
    unless assigned.any (·.toString == name) do
      after := (name, entry.of name) :: after
      continue
    let choices := paths.foldr (init := [[]]) fun path rest =>
      (path.of name).flatMap fun held => rest.map (held :: ·)
    let results := (entry.of name).flatMap fun before => choices.map fun ends =>
      if before == .unbound && ends.contains .unbound then [.unbound]
      else
        let several := (if before == .unbound then ends else before :: ends).eraseDups
        if several.length > 1 && !several.any (·.isTuple) then [.value] else several
    if results.all (·.length > 1) && !(← read).uncertain then
      throw (.rejected st s!"`{name}` holds a tuple on one path of this statement and another kind of \
        value, or a tuple of another length, on another path; Triton rejects this. Use another name")
    after := (name, results.flatten.eraseDups) :: after
  return after

/-- Whether the value of a condition is known only when the kernel runs: it reads
a variable, or it calls a function of Triton, which returns a tensor also for
numbers. Triton decides `and` and `or` by one operand that it knows; `always`
asks whether no value of the constexprs lets it decide the condition. -/
private partial def readsKernel (names : HeldNames) (raw : Syntax) (always : Bool := Bool.false) : Bool :=
  if raw.isIdent then
    mentionsCallValue raw || (names.of raw.getId.toString).any fun held => held == .value || held.isTuple
  else if raw.isAtom then
    let text := raw.getAtomVal.trimAscii.toString
    text.startsWith "tl." && text.contains '(' && !text.startsWith "tl.cdiv("
  else
    let operands := match (⟨raw⟩ : TSyntax `tritonExpr) with
      | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) | `(tritonExpr| $a:tritonExpr or $b:tritonExpr)
      | `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) => [a.raw, b.raw]
      | _ => []
    if always && !operands.isEmpty then operands.all (readsKernel names · always)
    else raw.getArgs.any (readsKernel names · always)

/-- The truth of a condition that numbers and loop indices with a number decide. -/
private def decidedTruth? (names : HeldNames) (condition : TSyntax `tritonExpr) : MacroM (Option Bool) := do
  let mut raw := condition.raw
  for (name, held) in names do
    if let [.index (some value)] := held then raw ← RangeForms.replaceIndex (Name.mkSimple name) value raw
  return literalTruth? ⟨raw⟩

private def atomAt (args : Array Syntax) (i : Nat) : String := match args[i]? with
  | some arg => if arg.isAtom then arg.getAtomVal.trimAscii.toString else ""
  | none => ""

/-- The places of the suites among the arguments of a statement. -/
private def suitePlaces (args : Array Syntax) : List Nat :=
  if atomAt args 0 == "lowered_triton" then [] else
    (List.range args.size).filter fun i => 0 < i && atomAt args (i - 1) == "{" && atomAt args (i + 1) == "}"

/-- The condition and the suites of an `if`. An `elif` is an `if` in the `else`
suite by now (`Inference.normalizeControlFlow`). -/
private def ifParts? (st : Syntax) : Option (TSyntax `tritonExpr × Array Syntax × Array Syntax) :=
  let args := st.getArgs
  if !["if", "tl.if"].contains (atomAt args 0) then none else
    match suitePlaces args with
    | [yes] => some (⟨args[1]!⟩, args[yes]!.getArgs, #[])
    | [yes, no] => some (⟨args[1]!⟩, args[yes]!.getArgs, args[no]!.getArgs)
    | _ => none

/-- Statements where `condition` has the value `holds`: the suite that Triton
visits of every `if` on it. After a name of the condition is bound again, the
same text is another condition. -/
private partial def visitedUnder (condition : TSyntax `tritonExpr) (holds : Bool) : List Syntax → List Syntax
  | [] => []
  | st :: rest =>
      let bound := PythonForms.writtenNames st ++ Constants.assignedNames st
      if (condition.raw.find? fun node => node.isIdent && bound.contains node.getId.eraseMacroScopes).isSome then
        st :: rest
      else
        let suite (raw : Syntax) := visitedUnder condition holds raw.getArgs.toList
        let here := match (ifParts? st).filter fun (c, _) => (Constants.testOf c).1.raw == condition.raw with
          | some (c, yes, no) =>
              visitedUnder condition holds (if (Constants.testOf c).2 != holds then yes else no).toList
          | none => [(suitePlaces st.getArgs).foldl (init := st) fun st i =>
              st.setArg i (st[i].setArgs (suite st[i]).toArray)]
        here ++ visitedUnder condition holds rest

/-- A variable that holds a tuple is one variable for each component.
`t = tl.swizzle2d(…)`, `t = tl.max(x, axis, return_indices=True)`, `t = a, b`
and `t = u` (another tuple) bind the components; `t[k]` reads one and
`a, b = t` unpacks them. The statements are read in source order, as Python
binds names; the state is what each name holds (`HeldNames`). Every
other statement that assigns a name, and a loop over it, makes it an ordinary
variable. Each branch of an `if` starts from the names before it, and the body
of a `tl.static_range` loop also from those that an iteration leaves.
`x = x[1], x[0]` reads both components before it binds them, so the values are
held first, as for `a, b = b, a` (`PythonForms.holdValues?`,
`PythonForms.holdResults?`). `index` is the place of `stx` among the arguments
of its parent.

Where a condition that Triton decides chooses what a name holds, and a later
statement needs to know it, the statements after that `if` go into both of its
suites, and a loop with a written count is written out. A path on which Triton
rejects the kernel has no value. -/
partial def expandTupleVariables (stx : Syntax) (index : Nat := 0) : TupleM Syntax := withRef stx do
  let sub (e : TSyntax `tritonExpr) : TupleM (TSyntax `tritonExpr) := do
    return ⟨← expandTupleVariables e.raw⟩
  let bind (t : Ident) (n : Nat) : TupleM (Array Ident) := do
    let name := t.getId.toString
    modify fun vars => (name, [.tuple n]) :: vars.filter (·.1 != name)
    return (Array.range n).map (tupleSlot name)
  let unbindName (name : String) (held : Held := .value) : TupleM Unit :=
    modify fun vars => (name, [held]) :: vars.filter (·.1 != name)
  let unbind (t : Ident) : TupleM Unit := unbindName t.getId.toString
  let dependent (t : Ident) : String :=
    s!"a condition that Triton decides when it compiles the kernel chooses what `{t.getId}` holds here, and the \
      DSL does not support this statement for more than one of the choices"
  let lengthOf (t : Ident) : TupleM (Option Nat) := do
    match ((← get).of t.getId.toString).filter (· != .unbound) with
    | [.tuple n] => return some n
    | held =>
        if held.any (·.isTuple) then throw (.undecided stx (dependent t))
        return none
  let group (stmts : Array (TSyntax `tritonStmt)) : Syntax := .node .none statementGroup (stmts.map (·.raw))
  -- The two results of one call, both computed before a component is bound.
  let results (st : TSyntax `tritonStmt) : TupleM Syntax := do
    if let some held ← PythonForms.holdResults? st index then return group held
    return st.raw
  -- `targets = values`, component by component, all values read first.
  let parallel (targets : Array Ident) (values : Array (TSyntax `tritonExpr)) :
      TupleM Syntax := do
    if let some held ← PythonForms.holdValues? stx index targets values then return group held
    let a := targets[0]!
    if targets.size == 1 then
      let x := values[0]!
      return (← `(tritonStmt| $a:ident = $x:tritonExpr)).raw
    let b := targets[1]!
    let more := targets.extract 2 targets.size
    let x := values[0]!
    let y := values[1]!
    let rest := values.extract 2 values.size
    return (← `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)).raw
  let readSlots (t : Ident) (n : Nat) : TupleM (Array (TSyntax `tritonExpr)) :=
    (Array.range n).mapM fun k => do
      let slot := tupleSlot t.getId.toString k
      `(tritonExpr| $slot:ident)
  let literal (t : Ident) (values : Array (TSyntax `tritonExpr)) :
      TupleM Syntax := do
    let values ← values.mapM sub
    parallel (← bind t values.size) values
  -- `return_indices=True`, in any of its spellings.
  let rec atomsOf (raw : Syntax) : String :=
    if raw.isAtom then raw.getAtomVal.trimAscii.toString
    else if raw.isIdent then raw.getId.toString
    else raw.getArgs.foldl (fun text arg => text ++ atomsOf arg) ""
  let returnsIndices (kwarg : TSyntax `tritonReduceKwarg) : Bool :=
    (atomsOf kwarg.raw).toLower == "return_indices=true"
  if stx.getKind == ``tritonTupleBindOne then return ← literal ⟨stx[0]⟩ #[⟨stx[3]⟩]
  match (⟨stx⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| $t:ident = tl.swizzle2d($i:tritonExpr, $j:tritonExpr, $sizeI:tritonExpr,
      $sizeJ:tritonExpr, $sizeG:tritonExpr)) => do
      let (i, j, sizeI, sizeJ, sizeG) := (← sub i, ← sub j, ← sub sizeI, ← sub sizeJ, ← sub sizeG)
      let slots ← bind t 2
      let (a, b) := (slots[0]!, slots[1]!)
      return (← `(tritonStmt| $a:ident, $b:ident = tl.swizzle2d($i, $j, $sizeI, $sizeJ, $sizeG))).raw
  | `(tritonStmt| $t:ident = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*) =>
      literal t (#[x, y] ++ rest)
  | `(tritonStmt| $t:ident = ($x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)) =>
      literal t (#[x, y] ++ rest)
  | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $t:ident) => do
      let targets := #[a, b] ++ more
      match ← lengthOf t with
      | some n =>
          -- Triton gives the names the first values, and leaves the others.
          unless targets.size ≤ n do
            throw (.rejected stx s!"{targets.size} names for a tuple of {n} values: Triton rejects this")
          let values ← readSlots t targets.size
          for target in targets do unbind target
          parallel targets values
      | none =>
          -- `a, b = x.shape` waits until the shape of `x` is known.
          if t.getId.eraseMacroScopes matches .str (.str _ _) "shape" then
            for target in targets do unbind target
            return stx
          throw (.rejected stx s!"`{t.getId}` is not a tuple: Triton rejects unpacking a tensor")
  | `(tritonStmt| $t:ident = $value:tritonExpr) => do
      let pair? : Option (TSyntax `tritonStmt → MacroM Syntax) := none
      discard <| pure pair?
      match value with
      | `(tritonExpr| $u:ident) =>
          if let some n := ← lengthOf u then
            let values ← readSlots u n
            return ← parallel (← bind t n) values
      | `(tritonExpr| tl.max($x:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) =>
          if kwargs.any returnsIndices then
            let x ← sub x
            let slots ← bind t 2
            let (a, b) := (slots[0]!, slots[1]!)
            return ← results (← `(tritonStmt| $a:ident, $b:ident = tl.max($x $[, $kwargs:tritonReduceKwarg]*)))
      | `(tritonExpr| tl.min($x:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) =>
          if kwargs.any returnsIndices then
            let x ← sub x
            let slots ← bind t 2
            let (a, b) := (slots[0]!, slots[1]!)
            return ← results (← `(tritonStmt| $a:ident, $b:ident = tl.min($x $[, $kwargs:tritonReduceKwarg]*)))
      | _ => pure ()
      let value ← sub value
      -- A shape is a tuple, which is read by its own rules.
      let shape := match value with
        | `(tritonExpr| $source:ident) => (source.getId.eraseMacroScopes matches .str (.str _ _) "shape")
        | _ => Bool.false
      -- An iteration that is written out starts with the number of its index.
      let index? := if isPythonIndexLiteral value.raw then literalInteger? value else none
      unbindName t.getId.toString (if shape then .unbound else if index?.isSome then .index index? else .value)
      return (← `(tritonStmt| $t:ident = $value:tritonExpr)).raw
  | _ =>
  let component (x : TSyntax `tritonExpr) (index : Nat → Option Nat) :
      TupleM (Option Syntax) := do
    let `(tritonExpr| $t:ident) := x | return none
    let held := ((← get).of t.getId.toString).filter (· != .unbound)
    unless held.any (·.isTuple) do
      if held.isEmpty then return none
      throw (.rejected stx s!"`{t.getId}` is not a tuple: Triton rejects `{ErrorText.shown stx}`")
    -- Tuples of several lengths have the components that all of them have.
    let k ← match (held.map fun | .tuple n => index n | _ => none).eraseDups, held with
      | [some k], _ => pure k
      | _, [.tuple n] => throw (.rejected stx s!"index out of range for the tuple `{t.getId}` of {n} values")
      | _, _ => throw (.undecided stx (dependent t))
    let slot := tupleSlot t.getId.toString k
    return some (← `(tritonExpr| $slot:ident)).raw
  match (⟨stx⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $x:tritonExpr[$k:num]) =>
      if let some slot := ← component x (fun n => if k.getNat < n then some k.getNat else none) then
        return slot
  | `(tritonExpr| $x:tritonExpr[-$k:num]) =>
      if let some slot := ← component x
          (fun n => if 0 < k.getNat && k.getNat ≤ n then some (n - k.getNat) else none) then
        return slot
  | `(tritonExpr| $t:ident) =>
      let held := ((← get).of t.getId.toString).filter (· != .unbound)
      if held.any (·.isTuple) then
        unless held.all (·.isTuple) do throw (.undecided stx (dependent t))
        throw (.rejected stx s!"the tuple `{t.getId}` used as a value: read a component with \
          `{t.getId}[0]` or unpack it")
  | _ => pure ()
  match stx with
  | .node info kind args =>
      if let some (condition, _) := ifParts? stx then
        return ← conditional info kind (args.set! 1 (← sub condition).raw) condition
      if !(suitePlaces args).isEmpty then
        let isStatic := (List.range args.size).any fun i => (atomAt args i).startsWith "tl.static_range"
        return ← if isStatic then staticLoop info kind args else runtimeLoop info kind args
      -- A list of statements, or the parts of a statement or an expression.
      let out ← parts #[] args.toList
      -- Any other statement leaves an ordinary value in its targets.
      if (kind.toString.splitOn "Kwarg").length == 1 then
        for name in PythonForms.writtenNames stx do unbindName name.toString
      return .node info kind out
  | other => return other
where
  /-- An `if`, whose arguments are `args` with the condition already expanded. -/
  conditional (info : SourceInfo) (kind : SyntaxNodeKind) (args : Array Syntax) (condition : TSyntax `tritonExpr) :
      TupleM Syntax := do
    let (rejected, before) := (← get).partition (·.1 == rejectedPath)
    let visited ← decidedTruth? before condition
    let known := visited.isSome || !readsKernel before condition.raw
    let certain := !known && readsKernel before condition.raw (always := Bool.true)
    let inside (path : TuplePath) : TuplePath :=
      { runtime := path.runtime || !known, uncertain := path.uncertain || !certain && (path.runtime || !known) }
    let blocks := suitePlaces args
    let mut out := args
    let mut paths := []
    let mut failure := none
    for (place, holds) in blocks.zip [Bool.true, Bool.false] do
      set before
      let suite ← attempt (withReader inside (expandTupleVariables args[place]!))
      let after ← get
      match suite with
      | .ok suite =>
          out := out.set! place suite
          if visited != some !holds then paths := paths ++ [after]
      | .error issue =>
          if visited != some !holds then
            unless known && issue matches .rejected .. do throw issue
            failure := some issue
          out := out.set! place (args[place]!.setArgs #[← noValueStatement])
    if blocks.length == 1 && visited != some Bool.true then paths := paths ++ [before]
    if let some rejection := failure then
      if paths.isEmpty then throw rejection
      set ((rejectedPath, [Held.unbound]) :: eitherHeld paths)
    else set (rejected ++ (← if known then pure (eitherHeld paths) else meetHeld stx before paths certain))
    return .node info kind out
  /-- A loop: its parts, and the names after an iteration that starts with `entry`. -/
  iteration (args : Array Syntax) (index : Held) (before entry : HeldNames) (inside : TuplePath → TuplePath) :
      TupleM (Array Syntax × HeldNames) := do
    let blocks := suitePlaces args
    let index? := indexOf? args
    let mut out := args
    let mut after := entry
    for i in [0:args.size] do
      let body := blocks.contains i
      unless index?.isSome && i == 1 do
        -- The bounds of a `for` are read once, before the loop.
        set <| if !body then if index?.isSome then before else entry
          else match index? with
            | some name => (name, [index]) :: entry.filter (·.1 != name)
            | none => entry
        out := out.set! i (← withReader (if body then inside else id) (expandTupleVariables args[i]!))
        if body then after ← get
    return (out, after)
  indexOf? (args : Array Syntax) : Option String :=
    if ["for", "tl.for", "tl.static_range"].contains (atomAt args 0) then
      (args[1]?.filter (·.isIdent)).map (·.getId.toString)
    else none
  /-- The index of a loop replaces what its name held before. -/
  outside (args : Array Syntax) (names : HeldNames) : HeldNames := names.filter (some ·.1 != indexOf? args)
  runtimeLoop (info : SourceInfo) (kind : SyntaxNodeKind) (args : Array Syntax) : TupleM Syntax := do
    let (rejected, before) := (← get).partition (·.1 == rejectedPath)
    let (out, after) ← iteration args .value before before ({ · with runtime := Bool.true })
    let index := after.filter (some ·.1 == indexOf? args)
    -- The loop may end before its first iteration.
    set (rejected ++ index ++ (← meetHeld stx (outside args before) [outside args after, outside args before]))
    return .node info kind out
  staticLoop (info : SourceInfo) (kind : SyntaxNodeKind) (args : Array Syntax) : TupleM Syntax := do
    let start ← get
    let before := start.filter (·.1 != rejectedPath)
    let values ← match RangeForms.staticLoop? stx with
      | some (_, bounds, _) => RangeForms.staticValues? bounds
      | none => pure none
    let runs := values.any (!·.isEmpty)
    let index : Held := .index <| match values with
      | some [value] => some value
      | _ => none
    match ← attempt (iterations args values index before (outside args before)
        fun path => { path with uncertain := path.uncertain || path.runtime && !runs }) with
    | .ok (out, after) =>
        set (start.filter (·.1 == rejectedPath) ++ after)
        return .node info kind out
    | .error issue =>
        let .rejected .. := issue | throw issue
        -- Triton compiles the kernel when the loop has no iteration.
        if runs || (← readThe TuplePath).runtime && values != some [] then throw issue
        set start
        let suite := #[← noValueStatement]
        return .node info kind ((suitePlaces args).foldl (fun out i => out.set! i (args[i]!.setArgs suite)) args)
  /-- The parts of a `tl.static_range` loop and the names after it. An iteration
  starts from the names before the loop, or from those that the iteration before
  it leaves. -/
  iterations (args : Array Syntax) (values : Option (List Int)) (index : Held) (before entry : HeldNames)
      (inside : TuplePath → TuplePath) : TupleM (Array Syntax × HeldNames) := do
    let (out, after) ← iteration args index before entry inside
    let next := eitherHeld [entry, outside args after]
    if values.any (·.length == 1) then return (out, after)
    if next.all fun (name, held) => name == rejectedPath || held.all (entry.of name).contains then
      if values == some [] then return (out, before)
      return (out, if values.isSome then after else next ++ after.filter (some ·.1 == indexOf? args))
    iterations args values index before (next.filter (·.1 != rejectedPath)) inside
  /-- The parts of a node, in order. -/
  parts (out : Array Syntax) : List Syntax → TupleM (Array Syntax)
    | [] => return out
    | arg :: rest => do
        let before ← get
        let result ← match ← attempt (expandTupleVariables arg out.size) with
          | .error issue => if (ifParts? arg).isSome then throw issue else pure (.error issue)
          | .ok expanded => do
              let next := if expanded.isOfKind statementGroup then out ++ expanded.getArgs else out.push expanded
              let chosen := (← get).any fun (name, held) =>
                name != rejectedPath && held.any (·.isTuple) && held.length > 1 && held != before.of name
              if !chosen || rest.isEmpty then return ← parts next rest
              attempt (parts next rest)
        match result with
        | .ok out => return out
        | .error issue =>
            let .undecided .. := issue | throw issue
            let some statements ← writtenOut? before arg rest | throw issue
            copyStatements issue
            set before
            parts out statements
  /-- The statements `st :: rest` in the form that tells more of what the names
  hold: an `if` that Triton decides with `rest` in both suites, and a
  `tl.static_range` loop with a written count as its iterations. -/
  writtenOut? (before : HeldNames) (st : Syntax) (rest : List Syntax) : MacroM (Option (List Syntax)) := do
    if let some (condition, yes, no) := ifParts? st then
      if rest.isEmpty || readsKernel before condition.raw then return none
      let (test, negated) := Constants.testOf condition
      let path (suite : Array Syntax) (holds : Bool) : Array (TSyntax `tritonStmt) :=
        ((visitedUnder test (holds != negated) (suite.toList ++ rest)).map (⟨·⟩)).toArray
      let (yes, no) := (path yes Bool.true, path no Bool.false)
      return some [← `(tritonStmt| if $condition:tritonExpr { $yes* } else { $no* })]
    let some (index, bounds, body) := RangeForms.staticLoop? st | return none
    let some values ← RangeForms.staticValues? bounds | return none
    if values.length > RangeForms.maxIterations then return none
    return some ((← RangeForms.iterations index values body).toList.map (·.raw) ++ rest)

/-- `expandTupleVariables` on a kernel body, with the names before it. -/
def bindTupleVariables (names : List String) (body : Syntax) : MacroM Syntax := do
  match ← (((expandTupleVariables body).run {}).run' (names.map (·, [Held.value]))).run.run' 0 with
  | .ok expanded => return expanded
  | .error (.rejected ref message) | .error (.undecided ref message) => Macro.throwErrorAt ref message

/-- A tensor descriptor bound by `d = tl.make_tensor_descriptor(…)`. Its
shape and leading strides are the int64 values read when it was made. -/
structure DescriptorInfo where
  name : String
  base : TSyntax `tritonExpr
  shape : Array (TSyntax `tritonExpr)
  strides : Array (TSyntax `tritonExpr)
  block : Array (TSyntax `tritonExpr)
  /-- `padding_option="nan"`: an out-of-bounds lane of a read is NaN, not zero. -/
  nanPadding : Bool := Bool.false

namespace DescriptorInfo

/-- The int64 coordinates `offset … offset + size - 1` of one axis. -/
def coordinate (offset size : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
  `(tritonExpr| (tl.to_tensor($offset).to(tl.int64) + tl.arange(0, $size).to(tl.int64)))

/-- A per-axis tensor placed on axis `k` of the block. -/
def place (d : DescriptorInfo) (k : Nat) (e : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  if d.block.size == 1 then return e
  let one ← `(tritonExpr| 1)
  let dims := (Array.range d.block.size).map fun j => if j == k then d.block[k]! else one
  `(tritonExpr| tl.reshape($e, [$dims,*]))

/-- The element address and the in-bounds mask of a block whose per-axis
coordinates, already placed, are `coords`: the address is
`Σ coordinate * stride` and a lane is in bounds when every coordinate is
inside the tensor. -/
def access (d : DescriptorInfo) (coords : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `tritonExpr × TSyntax `tritonExpr) := do
  let rank := d.block.size
  let mut address? : Option (TSyntax `tritonExpr) := none
  let mut mask? : Option (TSyntax `tritonExpr) := none
  for k in [:rank] do
    let c := coords[k]!
    let stride := d.strides[k]!
    let size := d.shape[k]!
    let term ← if k + 1 == rank then pure c else `(tritonExpr| ($c * $stride))
    address? := some (← match address? with
      | none => pure term
      | some a => `(tritonExpr| ($a + $term)))
    let inside ← `(tritonExpr| (($c >= 0) & ($c < $size)))
    mask? := some (← match mask? with
      | none => pure inside
      | some m => `(tritonExpr| ($m & $inside)))
  match address?, mask? with
  | some a, some m => return (a, m)
  | _, _ => Macro.throwError "tl.make_tensor_descriptor: internal error: empty descriptor"

/-- Address and mask of the block at `offsets`. -/
def blockAccess (d : DescriptorInfo) (ctx : String) (offsets : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `tritonExpr × TSyntax `tritonExpr) := do
  unless offsets.size == d.block.size do
    Macro.throwError s!"{ctx}: expected {d.block.size} offsets, but got {offsets.size}"
  let mut coords := #[]
  for k in [:d.block.size] do
    coords := coords.push (← d.place k (← coordinate offsets[k]! d.block[k]!))
  d.access coords

/-- Address and mask of the rows `rows` at column offset `column`, for
`gather` and `scatter`. -/
def rowAccess (d : DescriptorInfo) (ctx : String) (rows column : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr × TSyntax `tritonExpr) := do
  unless d.block.size == 2 do
    Macro.throwError s!"{ctx}: descriptor must be 2D; Triton rejects another"
  unless pythonIntegerLiteralValue? d.block[0]! == some 1 do
    Macro.throwError s!"{ctx}: descriptor block must have 1 row; Triton rejects another"
  let r ← `(tritonExpr| tl.expand_dims(($rows).to(tl.int64), 1))
  let columns ← coordinate column d.block[1]!
  let c ← `(tritonExpr| tl.expand_dims($columns, 0))
  d.access #[r, c]

end DescriptorInfo

/-- The positional list `[a, b, …]` of a method argument. -/
private def descriptorListArg? (arg : TSyntax `tritonMethodArg) :
    Option (Array (TSyntax `tritonExpr)) :=
  match arg with
  | `(tritonMethodArg| [$xs:tritonExpr,*]) => some xs.getElems
  | _ => none

private def descriptorExprArg? (arg : TSyntax `tritonMethodArg) : Option (TSyntax `tritonExpr) :=
  match arg with
  | `(tritonMethodArg| $e:tritonExpr) => some e
  | _ => none

/-- A method argument that parses both as an expression and as a keyword
form, such as a bare number, is read as the expression. -/
private def descriptorArg (a : Syntax) : TSyntax `tritonMethodArg :=
  if a.getKind == choiceKind then
    ⟨(a.getArgs.find? fun alt =>
      (descriptorExprArg? ⟨alt⟩).isSome || (descriptorListArg? ⟨alt⟩).isSome).getD a⟩
  else ⟨a⟩

/-- `d = tl.make_tensor_descriptor(…)`: record `d` and bind what it reads. -/
def descriptorCreation? (names : HeldNames) (st : Syntax) :
    StateT (Array DescriptorInfo) MacroM (Option (Array Syntax)) := do
  let make (d : Ident) (base : TSyntax `tritonExpr)
      (shape strides block : Array (TSyntax `tritonExpr)) (padding? : Option (TSyntax `str)) :
      StateT (Array DescriptorInfo) MacroM (Option (Array Syntax)) := do
    let ctx := "tl.make_tensor_descriptor"
    let name := d.getId.eraseMacroScopes.toString
    if (← get).any (·.name == name) then
      Macro.throwErrorAt d s!"{ctx}: `{name}` already names a tensor descriptor; bind each descriptor to its own name"
    let rank := shape.size
    unless 1 ≤ rank && rank ≤ 5 do
      Macro.throwError s!"{ctx}: Expected 1 <= ndim <= 5 but got {rank} dimensions"
    unless strides.size == rank do
      Macro.throwError s!"{ctx}: Expected {rank} strides but got {strides.size}"
    unless block.size == rank do
      Macro.throwError s!"{ctx}: Expected block_shape to have {rank} dimensions but got {block.size}"
    unless pythonIntegerLiteralValue? strides[rank - 1]! == some 1 do
      Macro.throwError s!"{ctx}: the last stride must be the literal 1; Triton rejects another"
    for b in block do
      if readsKernel names b.raw then
        Macro.throwErrorAt b s!"{ctx}: a block dimension must be known when the kernel is compiled; Triton rejects this"
      if let some n := pythonIntegerLiteralValue? b then
        unless n > 0 && n.toNat &&& (n.toNat - 1) == 0 do
          Macro.throwErrorAt b s!"{ctx}: a block dimension must be a power of 2; Triton rejects another"
    if let some p := padding? then
      unless p.getString == "zero" || p.getString == "nan" do
        Macro.throwErrorAt p s!"{ctx}: padding_option must be \"zero\" or \"nan\""
    let hidden (part : String) (k : Nat) : Ident :=
      mkIdent (Name.mkSimple s!"__desc_{name}_{part}_{k}")
    let mut stmts : Array Syntax := #[]
    let mut baseRef := base
    unless base.raw.isIdent || (base.raw.getNumArgs == 1 && base.raw[0].isIdent) do
      let b := mkIdent (Name.mkSimple s!"__desc_{name}_base")
      stmts := stmts.push (← `(tritonStmt| $b:ident = $base:tritonExpr)).raw
      baseRef ← `(tritonExpr| $b:ident)
    let mut shapeRefs := #[]
    let mut strideRefs := #[]
    for k in [:rank] do
      let s := hidden "shape" k
      let size := shape[k]!
      let stride := strides[k]!
      stmts := stmts.push (← `(tritonStmt| $s:ident = tl.to_tensor($size).to(tl.int64))).raw
      shapeRefs := shapeRefs.push (← `(tritonExpr| $s:ident))
      if k + 1 < rank then
        let t := hidden "stride" k
        -- A stride is made int64 at once, a size int32 first.
        let wide ← if (pythonIntegerLiteralValue? stride).isSome then `(tritonExpr| tl.to_tensor($stride).to(tl.int64))
          else `(tritonExpr| tl.cast($stride, tl.int64))
        stmts := stmts.push (← `(tritonStmt| $t:ident = $wide:tritonExpr)).raw
        strideRefs := strideRefs.push (← `(tritonExpr| $t:ident))
      else
        strideRefs := strideRefs.push strides[k]!
    let nanPadding := (padding?.map (fun p => p.getString == "nan")).getD Bool.false
    modify (·.push { name, base := baseRef, shape := shapeRefs, strides := strideRefs, block, nanPadding })
    return some stmts
  match (⟨st⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| $d:ident = tl.make_tensor_descriptor($base:tritonExpr, $n1:ident = [$shape:tritonExpr,*],
      $n2:ident = [$strides:tritonExpr,*], $n3:ident = [$block:tritonExpr,*]
      $[, padding_option= $padding?:str]?)) =>
      unless n1.getId.eraseMacroScopes.toString == "shape" &&
          n2.getId.eraseMacroScopes.toString == "strides" &&
          n3.getId.eraseMacroScopes.toString == "block_shape" do
        Macro.throwError "tl.make_tensor_descriptor: write `shape=[…], strides=[…], block_shape=[…]` in this order"
      make d base shape.getElems strides.getElems block.getElems padding?
  | `(tritonStmt| $d:ident = tl.make_tensor_descriptor($base:tritonExpr, [$shape:tritonExpr,*],
      [$strides:tritonExpr,*], [$block:tritonExpr,*] $[, padding_option= $padding?:str]?)) =>
      make d base shape.getElems strides.getElems block.getElems padding?
  | _ => return none

/-- `tl.load_tensor_descriptor(d, offsets)` and
`tl.store_tensor_descriptor(d, offsets, value)` of Triton 3.7.1 are
`d.load(offsets)` and `d.store(offsets, value)`. Rewrite the function
spelling to the method; any other syntax is returned unchanged. -/
def descriptorFunctionForm (st : Syntax) : MacroM Syntax := do
  unless (st.getKind == ``tritonDottedTensorMethodCall || st.getKind == ``tritonDescriptorCall) &&
      st[0].isIdent do return st
  let function := st[0].getId.eraseMacroScopes.toString
  let method ←
    if function == "tl.load_tensor_descriptor" then pure "load"
    else if function == "tl.store_tensor_descriptor" then pure "store"
    else return st
  let args := st[2].getArgs
  let owner? : Option Name :=
    if args.size < 3 then none else
      match descriptorExprArg? (descriptorArg args[0]!) with
      | some e =>
          match e with
          | `(tritonExpr| $d:ident) => some d.getId.eraseMacroScopes
          | _ => none
      | none => none
  let some owner := owner? |
    Macro.throwErrorAt st[0] s!"{function}: the first argument must be the name of a tensor descriptor bound by `d = tl.make_tensor_descriptor(…)`"
  return (st.setArg 0 (mkIdentFrom st[0] (Name.str owner method))).setArg 2
    (st[2].setArgs (args.extract 2 args.size))

/-- A method call on a recorded descriptor, as the internal read or write
form; any other syntax is returned unchanged. -/
def descriptorUse (st : Syntax) : StateT (Array DescriptorInfo) MacroM Syntax := do
  let st ← descriptorFunctionForm st
  let split (f : Ident) : Option (String × String) :=
    match f.getId.eraseMacroScopes with
    | .str p m => some (p.toString, m)
    | _ => none
  let lookup (f : Ident) : StateT (Array DescriptorInfo) MacroM (Option (DescriptorInfo × String)) := do
    let some (owner, method) := split f | return none
    let some d := (← get).find? (·.name == owner) | return none
    return some (d, method)
  let maskId := mkIdent `mask
  let otherId := mkIdent `other
  if st.getKind == ``tritonMakeTensorDescriptor ||
      st.getKind == ``tritonMakeTensorDescriptorPositional then
    Macro.throwErrorAt st "tl.make_tensor_descriptor: bind the descriptor to a name, `d = tl.make_tensor_descriptor(…)`, and use `d.load([…])`, `d.store([…], value)` and its other methods"
  if st.getKind == ``tritonDottedTensorMethodCall then
    match st[0].isIdent with
    | Bool.true =>
        let f : Ident := ⟨st[0]⟩
        let some (d, method) ← lookup f | return st
        let ctx := s!"{d.name}.{method}"
        let last := d.block[d.block.size - 1]!
        let base := d.base
        let args := st[2].getSepArgs.map descriptorArg
        if method == "load" then
          let some offsets := (if args.size == 1 then descriptorListArg? args[0]! else none) |
            Macro.throwErrorAt f s!"{ctx}: write `{d.name}.load([offset, …])`"
          let (address, mask) ← d.blockAccess ctx offsets
          let pad ← if d.nanPadding then `(tritonExpr| float("nan")) else `(tritonExpr| 0)
          return (← `(tritonExpr| tl.__descriptor_read($last,
            tl.load($base + $address, $maskId:ident = $mask:tritonExpr, $otherId:ident = $pad:tritonExpr)))).raw
        else if method == "gather" then
          let some rows := (if args.size == 2 then descriptorExprArg? args[0]! else none) |
            Macro.throwErrorAt f s!"{ctx}: descriptor gather only supports 2D indexing: `{d.name}.gather(x_offsets, y_offset)`"
          let some column := descriptorExprArg? args[1]! |
            Macro.throwErrorAt f s!"{ctx}: descriptor gather only supports 2D indexing: `{d.name}.gather(x_offsets, y_offset)`"
          let (address, mask) ← d.rowAccess ctx rows column
          let pad ← if d.nanPadding then `(tritonExpr| float("nan")) else `(tritonExpr| 0)
          return (← `(tritonExpr| tl.__descriptor_read($last,
            tl.load($base + $address, $maskId:ident = $mask:tritonExpr, $otherId:ident = $pad:tritonExpr), $rows))).raw
        else
          Macro.throwErrorAt f s!"{ctx}: a tensor descriptor has `load` and `gather` as values, and `store`, `scatter` and `atomic_add`, `atomic_min`, `atomic_max`, `atomic_and`, `atomic_or`, `atomic_xor` as statements"
    | Bool.false => return st
  else if st.getKind == ``tritonDescriptorCall then
    match st[0].isIdent with
    | Bool.true =>
        let f : Ident := ⟨st[0]⟩
        let some (d, method) ← lookup f | return st
        let ctx := s!"{d.name}.{method}"
        let last := d.block[d.block.size - 1]!
        let base := d.base
        let args := st[2].getSepArgs.map descriptorArg
        let kind : TSyntax `str := Syntax.mkStrLit method
        if ["store", "atomic_add", "atomic_min", "atomic_max", "atomic_and", "atomic_or",
            "atomic_xor"].contains method then
          let some offsets := (if args.size == 2 then descriptorListArg? args[0]! else none) |
            Macro.throwErrorAt f s!"{ctx}: write `{ctx}([offset, …], value)`"
          let some value := descriptorExprArg? args[1]! |
            Macro.throwErrorAt f s!"{ctx}: write `{ctx}([offset, …], value)`"
          let (address, mask) ← d.blockAccess ctx offsets
          return (← `(tritonStmt| tl.__descriptor_write($kind, $last,
            $base + $address, $mask, $value))).raw
        else if method == "scatter" then
          let exprs := args.filterMap descriptorExprArg?
          unless args.size == 3 && exprs.size == 3 do
            Macro.throwErrorAt f s!"{ctx}: descriptor scatter only supports 2D indexing: `{ctx}(value, x_offsets, y_offset)`"
          let value := exprs[0]!
          let rows := exprs[1]!
          let (address, mask) ← d.rowAccess ctx rows exprs[2]!
          return (← `(tritonStmt| tl.__descriptor_write($kind, $last,
            $base + $address, $mask, $value, $rows))).raw
        else
          Macro.throwErrorAt f s!"{ctx}: `load` and `gather` are values; the statements of a tensor descriptor are `store`, `scatter` and `atomic_add`, `atomic_min`, `atomic_max`, `atomic_and`, `atomic_or`, `atomic_xor`"
    | Bool.false => return st
  else return st

/-- Resolve every tensor-descriptor creation and method call, at any depth
and in source order. `names` are the variables of the kernel. -/
partial def expandDescriptorForms (names : HeldNames) (stx : Syntax) : StateT (Array DescriptorInfo) MacroM Syntax := withRef stx do
  match stx with
  | .node info kind args =>
      let mut out : Array Syntax := #[]
      for arg in args do
        match ← descriptorCreation? names arg with
        | some stmts => out := out ++ stmts
        | none => out := out.push (← descriptorUse (← expandDescriptorForms names arg))
      return .node info kind out
  | other => return other

/-- Signed-use propagation must not turn arithmetic on an already typed
floating register into integer arithmetic merely because its other operand
is an invocation integer. -/
partial def hasFloatingRegister (env : Env) (raw : Syntax) : Bool :=
  if raw.isIdent then
    env.any (fun entry =>
      (entry.1 == raw.getId.toString || entry.1 == raw.getId.eraseMacroScopes.toString) &&
      match entry.2.1 with
      | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => Bool.true
      | _ => Bool.false)
  else raw.getArgs.any (hasFloatingRegister env)

/-- `tl.region` declarations of concrete element types, with the declared type. -/
partial def declaredRegionTypes (raw : Syntax) : List (String × TSyntax `tritonDType) :=
  let concrete (dt : TSyntax `tritonDType) : Bool :=
    match dt with
    | `(tritonDType| tl.int1) | `(tritonDType| tl.int8) | `(tritonDType| tl.int16)
    | `(tritonDType| tl.int32) | `(tritonDType| tl.int64) | `(tritonDType| tl.uint8)
    | `(tritonDType| tl.uint16) | `(tritonDType| tl.uint32) | `(tritonDType| tl.uint64)
    | `(tritonDType| tl.float64) | `(tritonDType| tl.float32) | `(tritonDType| tl.float16)
    | `(tritonDType| tl.bfloat16) | `(tritonDType| tl.float8e4nv) | `(tritonDType| tl.float8e5) => Bool.true
    | _ => Bool.false
  match (⟨raw⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| tl.region $i:ident = $dt:tritonDType $[, $is:ident = $dts:tritonDType]*) =>
      ((#[(i, dt)] ++ is.zip dts).toList.filter (fun e => concrete e.2)).map
        (fun e => (e.1.getId.toString, e.2))
  | _ => raw.getArgs.toList.foldl (fun acc a => acc ++ declaredRegionTypes a) []

/-- `X - e` for a pointer argument `X` that the program has not assigned. A
bare name on the left of `-` is otherwise read as a number: the name is written
as the pointer `X + 0`, and the subtraction is then the pointer subtraction,
which keeps the signed offset. `p -= e` of a pointer is `p = p - (e)`, and
`p += e` is `p = p + (e)`. -/
partial def markPointerSubtraction (env : Env) (raw : Syntax) : MacroM Syntax := withRef raw do
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let raw := raw.setArgs (← raw.getArgs.mapM (markPointerSubtraction env))
  let rec argument (e : TSyntax `tritonExpr) : Bool :=
    match e with
    | `(tritonExpr| $r:ident) =>
        let name := r.getId.toString
        (pointerType? env name).isSome && !env.any (·.1 == name)
    | `(tritonExpr| ($inner:tritonExpr)) => argument inner
    | _ => Bool.false
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) =>
      if argument a then return (← `(tritonExpr| ($a:tritonExpr + 0) - $b:tritonExpr)).raw
      else return raw
  | _ =>
      let (p, e, back) ← match (⟨raw⟩ : TSyntax `tritonStmt) with
        | `(tritonStmt| $p:ident -= $e:tritonExpr) => pure (p, e, Bool.true)
        | `(tritonStmt| $p:ident += $e:tritonExpr) => pure (p, e, Bool.false)
        | _ => return raw
      let pointer ← `(tritonExpr| $p:ident)
      unless argument pointer || (env.find? (·.1 == p.getId.toString)).any (·.2.1 == .ptr) do return raw
      if !back then
        let offset ← match e with
          | `(tritonExpr| ($_:tritonExpr)) => pure e
          | _ => `(tritonExpr| ($e))
        return (← `(tritonStmt| $p:ident = $pointer + $offset)).raw
      if argument pointer then return (← `(tritonStmt| $p:ident = ($pointer + 0) - ($e))).raw
      return (← `(tritonStmt| $p:ident = $pointer - ($e))).raw

/-- A condition that is known when the statement is expanded. -/
private def decidedCondition (value : Bool) : MacroM (TSyntax `tritonExpr) := do
  let name := mkIdent (if value then `True else `False)
  `(tritonExpr| $name:ident)

def decidedCondition? (e : TSyntax `tritonExpr) : Option Bool :=
  match e with
  | `(tritonExpr| $name:ident) =>
      if name.getId == `True then some Bool.true else if name.getId == `False then some Bool.false else none
  | _ => none

/-- Whether an element type test holds, by the binding in force. -/
private def elementTypeTest? (env : Env) (raw : Syntax) : MacroM (Option Bool) := do
  let equal := raw.getKind == ``tritonElementTypeIs
  unless equal || raw.getKind == ``tritonElementTypeIsNot do return none
  let target := raw[0].getId.eraseMacroScopes
  -- The type of a pointer is no scalar type either.
  let pointer := match target with
    | .str name "dtype" => (env.find? (·.1 == name.toString)).any fun entry => entry.2.1 == .ptr || entry.2.1 == .blockPtr
    | _ => Bool.false
  if pointer || (typeOfNoElement? env target).isSome then return some !equal
  let some type ← castTarget? env target
    | Macro.throwErrorAt raw ("the DSL does not support this test of `" ++ target.toString ++
        "`; compare the element type of a pointer, as in `X.dtype.element_ty == tl.float32`")
  let text (dtype : Syntax) : String := (dtype.find? (·.isAtom)).elim "" (·.getAtomVal.trimAscii.toString)
  let (left, right) := (text type.raw, text raw[2])
  -- A type parameter stands for a floating type.
  let integer (name : String) : Bool := name.startsWith "tl.int" || name.startsWith "tl.uint"
  if integer left != integer right then return some !equal
  unless [left, right].all (·.startsWith "tl.") do
    Macro.throwErrorAt raw "the DSL decides an element type test between types of Triton only, not for a type parameter"
  return some ((left == right) == equal)

/-- The element type tests of a statement, decided. A `Bool` literal stands for
each, and a condition that this makes a literal is reduced. -/
partial def decideElementTypes (env : Env) (raw : Syntax) : MacroM Syntax := do
  if let some holds ← elementTypeTest? env raw then return (← decidedCondition holds).raw
  if raw.getArgs.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{" then
    -- Only the condition: the suites are read with the bindings inside them.
    let mut args := raw.getArgs
    if args.size > 1 && args[0]!.isAtom && ["if", "while"].contains args[0]!.getAtomVal.trimAscii.toString then
      args := args.set! 1 (← decideElementTypes env args[1]!)
    return raw.setArgs args
  let before := raw
  let raw := raw.setArgs (← raw.getArgs.mapM (decideElementTypes env))
  if raw == before then return raw
  let literal? := decidedCondition?
  let known (value : Bool) : MacroM Syntax := return (← decidedCondition value).raw
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| ($e:tritonExpr)) => if (literal? e).isSome then return e.raw else return raw
  | `(tritonExpr| not $e:tritonExpr) => match literal? e with
      | some value => known !value
      | none => return raw
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => match literal? a, literal? b with
      | some Bool.false, _ | _, some Bool.false => known Bool.false
      | some Bool.true, _ => return b.raw
      | _, some Bool.true => return a.raw
      | _, _ => return raw
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => match literal? a, literal? b with
      | some Bool.true, _ | _, some Bool.true => known Bool.true
      | some Bool.false, _ => return b.raw
      | _, some Bool.false => return a.raw
      | _, _ => return raw
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) => match literal? c with
      | some value => return if value then a.raw else b.raw
      | none => return raw
  | _ => return raw

/-- `dtype=p.dtype.element_ty` and `dtype=x.dtype` in `tl.full` and `tl.zeros`,
with the type of the binding in force written out. -/
partial def annotateConstructors (env : Env) (raw : Syntax) : MacroM Syntax := do
  let raw := raw.setArgs (← raw.getArgs.mapM (annotateConstructors env))
  let key := mkIdent `dtype
  let full (dims : Syntax.TSepArray `tritonExpr ",") (value : TSyntax `tritonExpr) (target : Name) :
      MacroM Syntax := do
    let some dtype ← castTarget? env target | return raw
    return (← `(tritonExpr| tl.full([$dims,*], $value:tritonExpr, $key:ident = $dtype:tritonDType))).raw
  let member (pointer field element : Ident) : Name :=
    .str (.str pointer.getId.eraseMacroScopes field.getId.toString) element.getId.toString
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.full([$dims,*], $v:tritonExpr, $_:ident = $t:ident)) => full dims v t.getId.eraseMacroScopes
  | `(tritonExpr| tl.full([$dims,*], $v:tritonExpr, $_:ident = $p:ident . $f:ident . $e:ident)) =>
      full dims v (member p f e)
  | `(tritonExpr| tl.full([$dims,*], $_:ident = $t:ident, $_:ident = $v:tritonExpr)) =>
      full dims v t.getId.eraseMacroScopes
  | `(tritonExpr| tl.full([$dims,*], $_:ident = $p:ident . $f:ident . $e:ident, $_:ident = $v:tritonExpr)) =>
      full dims v (member p f e)
  | `(tritonExpr| tl.full([$dims,*], $_:ident = $v:tritonExpr, $_:ident = $t:ident)) =>
      full dims v t.getId.eraseMacroScopes
  | `(tritonExpr| tl.full([$dims,*], $_:ident = $v:tritonExpr, $_:ident = $p:ident . $f:ident . $e:ident)) =>
      full dims v (member p f e)
  | `(tritonExpr| tl.zeros([$dims,*], $_:ident = $t:term)) => do
      let some target := dtypeTermName? t | return raw
      let some dtype ← castTarget? env target | return raw
      return (← `(tritonExpr| tl.zeros([$dims,*], $key:ident = $dtype:tritonDType))).raw
  | _ => return raw

/-- The element types of what a pointer expression may be, by the bindings in
force. A name that is bound to no pointer is none, and a name the kernel does
not bind is an argument without a declared type. -/
def pointerRootsIn (env : Env) (e : TSyntax `tritonExpr) : List PointerType :=
  Inference.pointerRoots (fun name => match pointerType? env name with
    | some type => some type
    | none => if env.any (·.1 == name) then none else some .undeclared) e

/-- The pointer operand of a memory operation. -/
private def pointerOperand? (raw : Syntax) : Option (TSyntax `tritonExpr) :=
  let head := if raw.getNumArgs > 1 && raw[0].isAtom then raw[0].getAtomVal.trimAscii.toString else ""
  if head == "tl.load(" || head == "tl.store(" || head.startsWith "tl.atomic_" then some ⟨raw[1]⟩ else none

private def pointerTypeNames (types : List PointerType) : String :=
  " and ".intercalate (types.filterMap fun type => match type with
    | .known type => some ("pointer<" ++ type.shown ++ ">")
    | _ => none)

/-- A load, store or atomic goes through a pointer with one element type. -/
partial def checkPointerTypes (env : Env) (raw : Syntax) : MacroM Unit := do
  for arg in raw.getArgs do checkPointerTypes env arg
  let some pointer := pointerOperand? raw | return
  let known := (pointerRootsIn env pointer).filter fun type => match type with
    | .known _ => Bool.true
    | _ => Bool.false
  if known.length > 1 then
    Macro.throwErrorAt pointer ("this pointer is one of " ++ pointerTypeNames known ++
      " by a value that is known only when the kernel runs; Triton rejects that")
  if (pointerRootsIn env pointer).contains .perProgram then
    Macro.throwErrorAt pointer ("the element type of this pointer depends on a compile-time condition of an \
      enclosing statement, so each value of the condition is a kernel of its own; the DSL has no one type for \
      this access. Put the access in the branches of the `if`")

/-- Under `signedByteReadsOption`, a load through a pointer to int8 is the
signed byte of the integer cell it reads. A load that names another storage type
stays. -/
partial def readSignedBytes (context : FPSourceContext) (pointers : Inference.RegionDTypes)
    (raw : Syntax) : MacroM Syntax := do
  unless context.signedByteReads do return raw
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let raw := raw.setArgs (← raw.getArgs.mapM (readSignedBytes context pointers))
  let read (p : TSyntax `tritonExpr) (mask : Option (TSyntax `tritonExpr))
      (kwargs : TSyntaxArray `tritonMemKwarg) : MacroM Syntax := do
    unless Inference.pointerElementDType? pointers p == some .int8 do return raw
    let mut others := #[]
    for kw in kwargs do
      match kw with
      | `(tritonMemKwarg| $name:ident = tl.int8) =>
          unless name.getId.eraseMacroScopes == `dtype do others := others.push kw
      | _ =>
          if loadDTypeKwarg #[kw] then return raw
          others := others.push kw
    let key := mkIdent `dtype
    let kwargs := others.push (← `(tritonMemKwarg| $key:ident = tl.int64))
    let loaded ← match mask with
      | some mask => `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))
      | none => `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))
    return (← `(tritonExpr| tl.cast($loaded:tritonExpr, tl.int8))).raw
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => read p (some mask) kwargs
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => read p none kwargs
  | _ => return raw

/-- The records of the pointers that a statement without a block binds. The
values are read with the bindings in force before it. -/
def recordPointerTypes (env nextEnv : Env) (st : TSyntax `tritonStmt) : MacroM Env := do
  if st.raw.getArgs.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{" then
    return nextEnv
  let isPointer (env : Env) (name : String) : Bool :=
    match env.find? (·.1 == name) with
    | some entry => entry.2.1 == .ptr || entry.2.1 == .blockPtr
    | none => Bool.false
  let mut nextEnv := nextEnv
  let mut recorded : List String := []
  for (name, assigned) in (assignmentOf st.raw).reverse do
    -- The last target of a name in one statement is the binding that stays.
    if recorded.contains name then continue
    recorded := name :: recorded
    unless isPointer nextEnv name && (pointerType? nextEnv name).isNone do continue
    let types := match assigned with
      | .value e => pointerRootsIn env e
      | .augmented _ => (match pointerType? env name with | some type => [type] | none => [])
      | _ => []
    match types with
    | [type] => nextEnv := insertRecord (pointerTypeRecord name type) name nextEnv
    | [] =>
      if !env.any (·.1 == name) then
        Macro.throwErrorAt st s!"`{name}` has no value that the DSL can read here: it was the index of a loop, or \
          only one path of a compile-time `if` assigns it. Assign it before"
      Macro.throwErrorAt st ("`" ++ name ++ "` is a pointer whose element type the DSL cannot tell; \
        write it as an offset from a pointer")
    | _ => Macro.throwErrorAt st ("`" ++ name ++ "` is one of " ++ pointerTypeNames types ++
        " by a value that is known only when the kernel runs; Triton rejects that")
  return nextEnv

/-- `p = a if c else b` with a compile-time `c` and pointers `a` and `b` to
different types, written as an `if`; and the same choice as the pointer of a
memory operation, held in a variable first. -/
partial def choosePointerPerProgram? (env : Env) (st : TSyntax `tritonStmt) :
    MacroM (Option (List (TSyntax `tritonStmt))) := do
  let differ (e : TSyntax `tritonExpr) : Bool := (pointerRootsIn env e).length > 1
  let rec choice? : TSyntax `tritonExpr →
      Option (TSyntax `tritonExpr × TSyntax `tritonExpr × TSyntax `tritonExpr)
    | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) => some (a, c, b)
    | `(tritonExpr| ($e:tritonExpr)) => choice? e
    | _ => none
  if let `(tritonStmt| $target:ident = $e:tritonExpr) := st then
    if differ e then
      if let some (a, c, b) := choice? e then
        if compileTimeConstant env c || staticBoolCond? env c then
          return some [← `(tritonStmt| if $c:tritonExpr { $target:ident = $a:tritonExpr }
            else { $target:ident = $b:tritonExpr })]
  let rec chosen? (raw : Syntax) : Option (TSyntax `tritonExpr) :=
    match pointerOperand? raw with
    | some pointer =>
        if differ pointer && ((choice? pointer).any fun (_, c, _) =>
            compileTimeConstant env c || staticBoolCond? env c) then some pointer
        else raw.getArgs.findSome? chosen?
    | none => raw.getArgs.findSome? chosen?
  let some pointer := chosen? st.raw | return none
  let earlier := (env.filter fun entry => entry.1.startsWith "__chosen_pointer_").length
  let held := mkIdent (Name.mkSimple ("__chosen_pointer_" ++ toString earlier))
  let value ← `(tritonExpr| $held:ident)
  let first ← `(tritonStmt| $held:ident = $pointer:tritonExpr)
  let second ← st.raw.replaceM fun node => do
    if node == pointer.raw then return some value.raw else return none
  return some [first, ⟨second⟩]

/-- `z = tl.atomic_cas(p, c, v)` with an integer `v` of the other sign than the
elements of `p`: Triton 3.7.1 gives the result the type of `v`. -/
def casOfOtherSign? (env : Env) (pointers : Inference.RegionDTypes) (st : TSyntax `tritonStmt) :
    MacroM (Option (List (TSyntax `tritonStmt))) := do
  let `(tritonStmt| $z:ident = tl.atomic_cas($p:tritonExpr, $c:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) := st
    | return none
  let some (signed, width) := Inference.pointerIntegerType? pointers p | return none
  let some type := integerType? env v | return none
  let .tensor ownSign ownWidth := type.asTensor v | return none
  unless ownSign != signed && ownWidth == width do return none
  let element ← integerDTypeSyntax signed width
  let own ← integerDTypeSyntax ownSign width
  let v ← if type == .python then `(tritonExpr| tl.to_tensor($v)) else pure v
  return some [← `(tritonStmt| $z:ident = tl.atomic_cas($p, $c, tl.cast($v, $element:tritonDType) $[, $kwargs:tritonMemKwarg]*)),
    ← `(tritonStmt| $z:ident = tl.cast($z:ident, $own:tritonDType))]

/-- The part of a statement before its suites. -/
def statementHead (st : Syntax) : List Syntax :=
  st.getArgs.toList.takeWhile fun arg => !(arg.isAtom && arg.getAtomVal.trimAscii.toString == "{")

/-- The conditions of the choices on constexprs in `raw`. -/
def choicesConditions (env : Env) (raw : Syntax) : List (TSyntax `tritonExpr) :=
  let rec conditions (fuel : Nat) (raw : Syntax) : List (TSyntax `tritonExpr) := match fuel with
    | 0 => []
    | fuel + 1 =>
        let own := match (⟨raw⟩ : TSyntax `tritonExpr) with
          | `(tritonExpr| ($_:tritonExpr if $c:tritonExpr else $_:tritonExpr)) =>
              if (literalTruth? c).isNone && (staticConditionSyntax env c || compileTimeConstant env c) then
                [(Constants.testOf c).1] else []
          | _ => []
        own ++ raw.getArgs.toList.flatMap (conditions fuel)
  (conditions 1000 raw).foldl (init := []) fun known c =>
    if known.any (·.raw == c.raw) then known else known ++ [c]

/-- Those in the head of a statement. -/
def choiceConditions (env : Env) (st : TSyntax `tritonStmt) : List (TSyntax `tritonExpr) :=
  choicesConditions env (mkNullNode (statementHead st.raw).toArray)

/-- The most conditions whose paths are written out for one whole statement. With more of
them each operation whose type depends on one is a statement of its own first. -/
def maxStatementConditions : Nat := 2

/-- The most paths that are tried where a choice may not be what is wrong. -/
def maxTriedPaths : Nat := 64

/-- The paths through the choices on constexprs in the head of a statement, or more: a chain
of `n` choices, each under the other branch of the one before, has `n + 1` of them, and `n`
choices side by side have `2 ^ n`. One condition decides its choices together. -/
def choicePathCount (env : Env) (st : TSyntax `tritonStmt) : Nat :=
  let rec paths (fuel : Nat) (raw : Syntax) : Nat := match fuel with
    | 0 => maxTriedPaths + 1
    | fuel + 1 =>
        let below (raw : Syntax) : Nat := raw.getArgs.foldl (init := 1) fun count part => count * paths fuel part
        match (⟨raw⟩ : TSyntax `tritonExpr) with
        | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
            if staticConditionSyntax env c || compileTimeConstant env c then
              paths fuel c.raw * (paths fuel a.raw + paths fuel b.raw)
            else below raw
        | _ => below raw
  let conditions := (choiceConditions env st).length
  let written := (statementHead st.raw).foldl (init := 1) fun count part => count * paths 1000 part
  if conditions ≤ maxTriedPaths.log2 then min written (2 ^ conditions) else written

/-- A statement with choices on constexprs, for each value of one condition: that of the
choice at `choice?` where it is given, or the first. Triton compiles only the chosen
value, and types it as it types that value alone. The condition decides all the choices
under it together. -/
def choicePaths? (env : Env) (st : TSyntax `tritonStmt) (choice? : Option Syntax := none) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonStmt × TSyntax `tritonStmt)) := do
  let conditions := choiceConditions env st
  let own? := choice?.bind fun choice => (choicesConditions env choice).find? fun c => conditions.any (·.raw == c.raw)
  let some condition := own? <|> conditions.head? | return none
  -- A condition that is a Python float on some path, which Triton rejects, is decided itself first.
  let condition := if floatCondition? env condition == some Bool.false then condition
    else ((choicesConditions env condition).head?).getD condition
  let path (holds : Bool) : MacroM (TSyntax `tritonStmt) := do
    let head := (statementHead st.raw).length
    let mut args := st.raw.getArgs
    for i in [0:head] do
      let chosen ← Constants.chooseUnder condition holds args[i]!
      args := args.set! i (← Constants.evaluate (constantKinds env) (← foldPythonLiterals chosen))
    return ⟨st.raw.setArgs args⟩
  return some (condition, ← path Bool.true, ← path Bool.false)

/-- The record that the choices in a statement are being tried as they stand. -/
def choicesInPlaceKey : String := "the choices of this statement stand in place"

/-- A statement that makes a choice of written integers a tensor, one of them
outside int32 (`wideChoice`), as an `if`: Triton gives the chosen integer its own
type, and the statements after it read the variable at that type. -/
def chooseWrittenInteger? (env : Env) (st : TSyntax `tritonStmt) : MacroM (Option (List (TSyntax `tritonStmt))) := do
  let assigned? := match st with
    | `(tritonStmt| $_:ident = $e:tritonExpr) => if wideChoice env e then some e else none
    | _ => none
  let some choice := assigned? <|> wideChoice? env st.raw | return none
  let some (a, c, b) := Constants.choiceParts? choice | return none
  let chosen (value : TSyntax `tritonExpr) : MacroM (TSyntax `tritonStmt) := do
    return ⟨← st.raw.replaceM fun node => return if node == choice.raw then some value.raw else none⟩
  let first ← chosen a
  let second ← chosen b
  return some [← `(tritonStmt| if $c:tritonExpr { $first:tritonStmt } else { $second:tritonStmt })]

/-- The region a load reads when its pointer is a declared region plus or minus
offsets. -/
private partial def loadRegionRoot? (e : TSyntax `tritonExpr) : Option String :=
  match e with
  | `(tritonExpr| $r:ident) => some r.getId.toString
  | `(tritonExpr| ($inner:tritonExpr)) => loadRegionRoot? inner
  | `(tritonExpr| $a:tritonExpr + $_:tritonExpr) => loadRegionRoot? a
  | `(tritonExpr| $a:tritonExpr - $_:tritonExpr) => loadRegionRoot? a
  | _ => none

private partial def identifiersIn (raw : Syntax) : List String :=
  if raw.isIdent then [raw.getId.toString] else raw.getArgs.toList.flatMap identifiersIn

/-- The declared arguments whose name is a pointer to the declared type in the
whole kernel. A name that the kernel also binds to a pointer to another type has
the type of the binding in force, which is known when the statement is expanded. -/
def argumentsOfOneType (declared : Inference.RegionDTypes)
    (regions : List (String × TSyntax `tritonDType)) (body : List (TSyntax `tritonStmt)) :
    List (String × TSyntax `tritonDType) := Id.run do
  let start := Inference.declaredPointers declared
  let assignments := body.flatMap fun st => assignmentsIn st.raw
  let mut types : List (String × List PointerType) := []
  -- The types a name may have grow with the types of the names it is read from.
  for _ in [0:assignments.length + 1] do
    let known := types
    let typesOf (name : String) : List PointerType :=
      ((pointerType? start name).toList ++ (known.lookup name).getD []).eraseDups
    let mut next : List (String × List PointerType) := []
    for (name, assigned) in assignments do
      let roots : List PointerType := match assigned with
        | .value e =>
            let read := (identifiersIn e.raw).eraseDups
            (read.filter fun source => !(Inference.pointerRoots
              (fun name => if name == source then some .undeclared else none) e).isEmpty).flatMap typesOf
        | _ => []
      next := (name, (roots ++ (next.lookup name).getD []).eraseDups) :: next.filter (·.1 != name)
    if next == types then break
    types := next
  return regions.filter fun (name, _) =>
    (((pointerType? start name).toList ++ (types.lookup name).getD []).eraseDups).length ≤ 1

/-- A load of a region declared with a concrete element type gets that type as a
generated `dtype=` before any inference pass reads the body. Several passes read
only such an annotation: the ones that decide whether index arithmetic is signed,
the fp32 compute annotation of mixed arithmetic, and the storage type of a load
inside `tl.cast`. A declared region therefore gives the same kernel as the former
source spelling with `dtype=`. The
generated keyword has no source position and is not rejected. -/
partial def annotateDeclaredRegionLoads
    (regions : List (String × TSyntax `tritonDType)) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM (annotateDeclaredRegionLoads regions)))
    | other => pure other
  let hasDType (kwargs : TSyntaxArray `tritonMemKwarg) : Bool :=
    kwargs.any fun kw => match kw with
      | `(tritonMemKwarg| $name:ident = $_:tritonDType)
      | `(tritonMemKwarg| $name:ident = $_:tritonExpr) =>
          name.getId.eraseMacroScopes.toString == "dtype"
      | _ => Bool.false
  let keyword? (p : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonMemKwarg)) := do
    let some root := loadRegionRoot? p | return none
    let some entry := regions.find? (fun e => e.1 == root) | return none
    let kwName : Ident := mkIdent `dtype
    let dt := entry.2
    return some (← `(tritonMemKwarg| $kwName:ident = $dt:tritonDType))
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) =>
      if hasDType kwargs then return raw
      let some kw ← keyword? p | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident))).raw
  | _ => return raw

/-- Write the integer element type of the pointer on each load that leaves a lane
undefined: one with a mask and no `other`, and one of a block pointer with a
boundary check and no padding. The statements of a block are left for their own
expansion, where the pointer bindings are the ones in force there. -/
partial def annotateUndefinedLanes (regions : Inference.RegionDTypes) (raw : Syntax) : MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args => do
        let mut depth := 0
        let mut out := #[]
        for arg in args do
          let token := if arg.isAtom then arg.getAtomVal.trimAscii.toString else ""
          if token == "{" then depth := depth + 1
          if token == "}" then depth := depth - 1
          out := out.push (← if depth == 0 then annotateUndefinedLanes regions arg
            else pure arg)
        pure (.node info kind out)
    | other => pure other
  let keyword? (p : TSyntax `tritonExpr) (mask : Option (TSyntax `tritonExpr))
      (kwargs : TSyntaxArray `tritonMemKwarg) : MacroM (Option (TSyntax `tritonMemKwarg)) := do
    let mut masked := mask.any (!isNoneMask ·)
    let mut other := Bool.false
    let mut checked := Bool.false
    let mut padded := Bool.false
    for kw in kwargs do
      match kw with
      | `(tritonMemKwarg| tl.__element_type=$_:tritonDType) => return none
      | `(tritonMemKwarg| boundary_check=$_:term)
      | `(tritonMemKwarg| boundary_check=($_:term))
      | `(tritonMemKwarg| boundary_check=([$_:num,*] : $_:term))
      | `(tritonMemKwarg| boundary_check=($_:num,*)) => checked := Bool.true
      | `(tritonMemKwarg| padding_option=$value:str) => padded := !value.getString.isEmpty
      | `(tritonMemKwarg| $_:ident = $_:tritonDType) => pure ()
      | `(tritonMemKwarg| $name:ident = $value:tritonExpr) =>
          match name.getId.eraseMacroScopes.toString with
          | "mask" => masked := !isNoneMask value
          | "other" => other := !isNoneMask value
          | _ => pure ()
      | _ => pure ()
    unless (masked && !other) || (checked && !padded) do return none
    let some (signed, width) := Inference.pointerIntegerType? regions p | return none
    let dt ← match signed, width with
      | Bool.true, 8 => `(tritonDType| tl.int8)
      | Bool.true, 16 => `(tritonDType| tl.int16)
      | Bool.true, 32 => `(tritonDType| tl.int32)
      | Bool.true, _ => `(tritonDType| tl.int64)
      | Bool.false, 8 => `(tritonDType| tl.uint8)
      | Bool.false, 16 => `(tritonDType| tl.uint16)
      | Bool.false, 32 => `(tritonDType| tl.uint32)
      | Bool.false, _ => `(tritonDType| tl.uint64)
    return some (← `(tritonMemKwarg| tl.__element_type=$dt:tritonDType))
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let some kw ← keyword? p (some mask) kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let some kw ← keyword? p none kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      let some kw ← keyword? p (some mask) kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      let some kw ← keyword? p none kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) =>
      let some kw ← keyword? p (some mask) kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) =>
      let some kw ← keyword? p none kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) =>
      let some kw ← keyword? p (some mask) kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) =>
      let some kw ← keyword? p none kwargs | return raw
      let kwargs := kwargs.push kw
      return (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident))).raw
  | _ => return raw

/-- Triton 3.7.1's `load(pointer, mask, other, boundary_check, padding_option,
cache_modifier, eviction_policy, volatile)` and `store(pointer, value, mask,
boundary_check, cache_modifier, eviction_policy)` take no `dtype`: the
pointer's element type decides the access, and a source that passes one
does not compile. -/
private def rejectDTypeKeyword (ctx : String) (kwargs : TSyntaxArray `tritonMemKwarg) : MacroM Unit := do
  for kw in kwargs do
    let named? : Option (TSyntax `ident) := match kw with
      | `(tritonMemKwarg| $name:ident = $_:tritonDType) => some name
      | `(tritonMemKwarg| $name:ident = $_:tritonExpr) => some name
      | _ => none
    -- Only a keyword written in the source is rejected. Annotation passes
    -- (for example `SignedByteReads`) add their own `dtype=`, which carries
    -- no original source position.
    if let some name := named? then
      let written := match name.raw.getHeadInfo with
        | .original .. => Bool.true
        | _ => Bool.false
      if written && name.getId.eraseMacroScopes.toString == "dtype" then
        Macro.throwErrorAt kw (ctx ++ ": Triton 3.7.1 has no `dtype=` argument; the " ++
          "pointer's element type decides the access. Declare it before the body, " ++
          "`triton (R : *fp32) { … }`, or convert the loaded value with `.to(...)`")

/-- A tuple assignment whose right-hand side is a call the DSL does not
expand. It is an error: lowering it to an empty statement would leave the
targets with their previous values. -/
def unknownTupleCall {α : Type} (fn : Syntax) : MacroM α :=
  Macro.throwErrorAt fn ("tuple assignment: `" ++ fn.getId.eraseMacroScopes.toString ++
    "(…)` is not a call the DSL expands; a helper function must be defined in the same " ++
    "`triton` block, and a `tl` function must be one the library supports with tuple results")

/-- `stmt`, whose statement also evaluates `args` and what its `reads` name. The
memory calls among them are statements before it (`PythonReader`), so only an
error can be left. -/
def reading (env : Env) (args : Array (TSyntax `tritonExpr)) (reads? : Option (TSyntax ``tritonReads))
    (stmt : TSyntax `term) : MacroM (TSyntax `term) := do
  let named ← match reads? with
    | some reads => match reads with
      | `(tritonReads| , reads = [$names,*]) => pure names.getElems
      | _ => Macro.throwUnsupported
    | none => pure #[]
  let mut terms : Array (TSyntax `term) := #[]
  for e in args ++ named do
    match e with
    | `(tritonExpr| $i:ident) =>
        let name := i.getId.eraseMacroScopes.toString
        unless env.any fun entry => entry.1 == name || entry.1 == pointerArgumentKey name do
          terms := terms.push i
    | _ => terms := terms.push (← expandExpr env e).term
  if terms.isEmpty then return stmt
  `(evaluated% [$terms,*] $stmt)

/-- The statement without an effect that evaluates `args` and what its `reads`
name. -/
def readingOnly (env : Env) (args : Array (TSyntax `tritonExpr)) (reads? : Option (TSyntax ``tritonReads)) :
    MacroM (TSyntax `term × TSyntax `term) := do
  let stmt ← reading env args reads? (← `(Stmt.ifThen (Op.constBool Bool.false) []))
  return (stmt, ← `(ComputeStmt.alg $stmt))

/-- In Triton 3.7.1 a load's element type is the pointer's element type;
`tl.load` and `tl.store` have no `dtype` parameter, so a `dtype=` written in
the source is rejected (`rejectDTypeKeyword`). This runs on the source before
the annotation passes add their own `dtype=`, which the later comparison
against a declared floating region type still checks. -/
partial def checkExplicitLoadDTypes (regions : Inference.RegionDTypes) (raw : Syntax) (root : Bool := Bool.true) : MacroM Unit := do
  -- A nested statement (a loop or branch body) is checked when it is expanded,
  -- against the pointer bindings in force there.
  if !root && (raw.getKind.toString.splitOn "tritonStmt").length > 1 then return
  for arg in raw.getArgs do
    checkExplicitLoadDTypes regions arg (root := Bool.false)
  -- Only floating element types are compared: integer `dtype=` tags also
  -- name raw-byte storage (for example int8 bytes under an fp8 bitcast), a
  -- DSL convention that does not map one-to-one onto region tags.
  let floating := [DInfo.real, .fp32, .fp16, .bf16, .f8e4, .f8e5]
  let compare (given declared : DInfo) : MacroM Unit := do
    if floating.contains given && floating.contains declared then
        unless given == declared do
          Macro.throwErrorAt raw "tl.load: `dtype=` differs from the region's declared element type; Triton loads the pointer's element type"
  let check (p : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg) : MacroM Unit := do
    let some declared := Inference.pointerElementDType? regions p |
      -- Every pointer has an element type where the kernel states them.
      if regions.isEmpty || !kwargs.isEmpty && kwargs.any (fun kw => match kw with
          | `(tritonMemKwarg| $name:ident = $_:tritonDType) => name.getId.eraseMacroScopes.toString == "dtype"
          | _ => Bool.false) then return
      if p.raw.find? (fun node => node.isAtom && node.getAtomVal.trimAscii.toString == "$(") |>.isSome then return
      Macro.throwErrorAt p s!"`{ErrorText.shown p}` is not an address with an element type that the DSL knows; \
        read memory through a pointer argument, or a variable that holds an address from one"
    -- An untyped `RegionName` is the real carrier, not declared fp64 storage.
    if declared == .real && fpPointerDType? regions p != some .real then return
    for kw in kwargs do
      match kw with
      | `(tritonMemKwarg| $name:ident = $dt:tritonDType) =>
          if name.getId.eraseMacroScopes.toString == "dtype" then
            let given? ← try pure (some (← expandStorageDType dt)) catch _ => pure none
            if let some given := given? then compare given declared
      | `(tritonMemKwarg| $name:ident = $v:tritonExpr) =>
          if name.getId.eraseMacroScopes.toString == "dtype" then
            let given? ← try pure (some (← expandStorageDTypeExpr v)) catch _ => pure none
            if let some given := given? then compare given declared
      | _ => pure ()
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.load($p:tritonExpr, $_:tritonExpr $[, $kwargs:tritonMemKwarg]*))
  | `(tritonExpr| tl.load($p:tritonExpr, $_:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($_:tritonDType))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($_:tritonDType)) =>
      rejectDTypeKeyword "tl.load" kwargs
      check p kwargs
  | _ => pure ()
  match (⟨raw⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| tl.store($_:tritonExpr, $_:tritonExpr, $kw0:tritonMemKwarg $[, $kwargs:tritonMemKwarg]*)) =>
      rejectDTypeKeyword "tl.store" (#[kw0] ++ kwargs)
  | `(tritonStmt| tl.store($_:tritonExpr, $_:tritonExpr, $_:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      rejectDTypeKeyword "tl.store" kwargs
  | _ => pure ()

/-- `tl.load(x).to(t)` of a floating pointer: the load reads the element type of
the pointer, and a conversion to another type follows. With a rounding mode the
conversion follows the load of any pointer, and its operand is checked. -/
partial def separateLoadCasts (regions : Inference.RegionDTypes) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args => pure (.node info kind (← args.mapM (separateLoadCasts regions)))
    | other => return other
  let converts (p : TSyntax `tritonExpr) (dt : TSyntax `tritonDType) : MacroM Bool := do
    unless readsFloats regions p do return Bool.false
    let some type := Inference.pointerElementType? regions p | return Bool.false
    let some element ← elementDTypeSyntax? type | return (dtypeIntegerType? dt).isSome
    return element.raw.reprint != dt.raw.reprint
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      unless ← converts p dt do return raw
      return (← withRef raw `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      unless ← converts p dt do return raw
      return (← withRef raw `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType, fp_downcast_rounding=$m:str)) =>
      return (← withRef raw `(tritonExpr| tl.cast(tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*), $dt:tritonDType,
        fp_downcast_rounding=$m:str))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType, fp_downcast_rounding=$m:str)) =>
      return (← withRef raw `(tritonExpr| tl.cast(tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*), $dt:tritonDType,
        fp_downcast_rounding=$m:str))).raw
  | _ => return raw

/-- A type of a tensor in Triton, told from the others: the carrier and the width of an
integer, `none` for a float. -/
private def typeKey (stored : DInfo) (integer? : Option (Bool × Nat)) (float64 : Bool) : DInfo × Option (Bool × Nat) :=
  match integer?, stored with
  | some type, _ => (.int, some type)
  | none, .int | none, .int32 | none, .nat => (.int, some (Bool.true, 32))
  | none, .int8 => (.int, some (Bool.true, 8))
  | none, .real | none, .fp32 => (if float64 then .real else .fp32, none)
  | none, other => (other, none)

mutual

/-- Triton converts no scalar to a block type, such as `p.dtype.element_ty` of a block
pointer `p`. A scalar that has the element type already is returned as it is. -/
partial def checkBlockTargets (env : Env) (fpSource : FPSourceContext) (raw : Syntax) : MacroM Unit := withRef raw do
  let load? ← namedLoadCast? raw
  let target? := if load?.isSome || isNamedCast raw then methodCastTargetName? ⟨raw⟩ else none
  let some type := target?.bind (blockElement? env) |
    for arg in raw.getArgs do checkBlockTargets env fpSource arg
  let value : TSyntax `tritonExpr := load?.getD ⟨raw[0]⟩
  let number := match withoutParentheses value with
    | `(tritonExpr| tl.__number($inner:tritonExpr)) => inner
    | bare => bare
  let wanted := typeKey type.carrier type.integer? type.float64
  let found ← if isPythonNumber env number then
      pure <| if pythonBoolean env number then typeKey .bool none Bool.false
        else if certainPythonInteger env number then typeKey .int none Bool.false else typeKey .fp32 none Bool.false
    else do
      let value ← annotateExpression env fpSource value
      let out ← expandExpr env value
      unless out.shape.eq SInfo.scalar do return
      let integer? := match integerType? env value with
        | some (.tensor signed width) => some (signed, width)
        | _ => none
      pure (typeKey out.dtype (if [DInfo.nat, .int, .int32, .int8].contains out.dtype then integer? else none)
        (out.computeDType? == some .real))
  unless found == wanted do
    Macro.throwError ("`" ++ ((target?.map (·.toString)).getD "") ++ "` is a block type here, and Triton converts no scalar \
      to it; name the element type of the pointer argument")

/-- An expression with the conversions and the element types that the pointers in
force give it: a query of a type becomes the type, and each load names the
element type that it reads. Every expression of a statement passes here,
the condition before a `return` included. -/
partial def annotateExpression (env : Env) (fpSource : FPSourceContext) (e : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  let pointers := Inference.pointersInForce env
  checkExplicitLoadDTypes pointers e.raw
  checkBlockTargets env fpSource e.raw
  let raw ← annotateBoolOffsets env (← separateLoadCasts pointers (← annotateCastTargets env e.raw))
  unless fpSource.legacyPointerCasts do checkElementCasts env raw
  let raw ← annotateLoadStorage pointers raw
  let raw ← annotateMachineLoadCasts pointers raw
  let raw ← annotateFloatingLoadStorage pointers raw
  return ⟨← annotateIntegerLoads pointers raw⟩

end

end VeriTile.Triton.DSL
