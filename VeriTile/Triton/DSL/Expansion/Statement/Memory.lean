/-
VeriTile.Triton.DSL.Expansion.Statement.Memory

The expansion of stores and atomics.
-/

import VeriTile.Triton.DSL.Expansion.Statement.Site

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000

namespace VeriTile.Triton.DSL

namespace StatementSite

/-- `sem` and `scope` choose the memory ordering and do not change a value.
Triton 3.7.1 gives `tl.atomic_cas` no `mask`. `tl.atomic_xchg` has one.
The value it returns on a masked-off lane is read from shared memory
that lane never wrote, so it is not defined: `Stmt.atomicRMW` draws it
from the state's unspecified-value oracle, as a masked load without
`other` does. -/
def atomicKwargs (op : String) (kwargs : TSyntaxArray `tritonMemKwarg) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  let mut mask : Option (TSyntax `tritonExpr) := none
  for kw in kwargs do
    if ← atomicOrderingKwarg op kw then continue
    match kw with
    | `(tritonMemKwarg| $name:ident = $value:tritonExpr) =>
        unless name.getId.eraseMacroScopes.toString == "mask" do
          Macro.throwError (op ++ ": the keywords are `mask`, `sem` and `scope`")
        if op == "tl.atomic_cas" then
          Macro.throwError "tl.atomic_cas: Triton has no `mask` keyword on atomic_cas"
        if mask.isSome then Macro.throwError (op ++ ": duplicate `mask=` argument")
        unless isNoneMask value do
          mask := some value
    | _ => Macro.throwError (op ++ ": the keywords are `mask`, `sem` and `scope`")
  return mask

/-- An atomic statement, once its operands have the type of the cell. -/
def expandAtomicRMWCore (site : StatementSite) (opName : String) (opTerm : TSyntax `term)
    (dest : Option Ident) (p input : TSyntax `tritonExpr)
    (extraInput : Option (TSyntax `tritonExpr))
    (mask : Option (TSyntax `tritonExpr) := none) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let mask' ← match mask with
    | none => pure none
    | some m => do
        let m' ← site.expandExpr site.env m
        withRef m <| ensureDType .bool m'.dtype (opName ++ " mask")
        pure (some m')
  let floating := site.floatingAtomic p
  let round (source : TSyntax `tritonExpr) (e : EOut) : MacroM EOut :=
    if floating then pythonNumberThroughFP32 site.env source e (fpPointerDType? site.pointers p == some .real)
    else pure e
  -- An RMW's returned value comes from memory, not from its input operand.
  -- Operand storage provenance must not become provenance of that result.
  let input' ← round input (← site.expandExpr site.env input).forgetStorageWidth
  -- A register is read the same way at every precision, so a variable is
  -- an operand as it stands; a computed float operand is assigned first
  -- (the statement loop does this).
  let isRegister (e : EOut) : Bool := match e.term with
    | `(Op.ref $_ $_ $_) => Bool.true
    | _ => Bool.false
  unless isRegister input' do ensureAlgorithmOnly opName input'
  let extra' ←
    match extraInput with
    | none => pure none
    | some extra => do
        let e ← round extra (← site.expandExpr site.env extra).forgetStorageWidth
        unless isRegister e do ensureAlgorithmOnly opName e
        ensureDType input'.dtype e.dtype opName
        pure (some e)
  let mkTerms (memOf : Option (TSyntax `term) → MacroM (TSyntax `term)) (targetShape : SInfo) :
      MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    let rawMask? ← match mask' with
      | none => pure none
      | some m => pure (some (← coerceAtomicOperand m.term m.shape targetShape (opName ++ " mask")))
    let memTerm ← memOf rawMask?
    let inputTerm ← coerceAtomicOperand input'.term input'.shape targetShape opName
    let extraTerm? ←
      match extra' with
      | none => pure none
      | some e => pure (some (← coerceAtomicOperand e.term e.shape targetShape opName))
    let dt ← input'.dtype.term
    let sh ← targetShape.term
    let destTerm ←
      match dest with
      | none => `(Option.none)
      | some ident =>
          let lit ← identAsStr ⟨ident.raw⟩
          `(Option.some $lit)
    let extraAlgTerm ←
      match extraTerm? with
      | none => `(Option.none)
      | some t => `(Option.some $t)
    let extraComputeTerm ←
      match extraTerm? with
      | none => `(Option.none)
      | some t => `(Option.some (ComputeExpr.alg $t))
    let maskTerm ← match mask' with
      | none => `(MaskOpt.none)
      | some m => do
          let m ← coerceAtomicOperand m.term m.shape targetShape (opName ++ " mask")
          `(MaskOpt.mask $m)
    -- The value returned on a masked-off lane is an unspecified value of the
    -- element type.
    let integerType? : Option (Bool × Nat) :=
      if mask'.isNone || dest.isNone ||
          ![DInfo.int, .int8, .int32, .nat].contains input'.dtype then none
      else Inference.pointerIntegerType? site.pointers p <|>
        if input'.dtype == .int32 then some (Bool.true, 32) else none
    let (alg, compute) ← match integerType? with
      | none =>
          pure (← `(Stmt.atomicRMW $opTerm $dt $sh $memTerm $inputTerm $extraAlgTerm
              $maskTerm $destTerm),
            ← `(ComputeStmt.atomicRMW $opTerm $dt $sh $memTerm
              (ComputeExpr.alg $inputTerm) $extraComputeTerm $maskTerm $destTerm))
      | some (signed, width) => do
          let type ← intTypeTerm signed width
          pure (← `(Stmt.atomicRMW $opTerm $dt $sh $memTerm $inputTerm $extraAlgTerm
              $maskTerm $destTerm (Option.some $type)),
            ← `(ComputeStmt.atomicRMW $opTerm $dt $sh $memTerm
              (ComputeExpr.alg $inputTerm) $extraComputeTerm $maskTerm $destTerm
              (Option.some $type)))
    let nextEnv :=
      match dest with
      | none => site.env
      | some ident => site.env.push (ident.getId.toString, input'.dtype, targetShape, none)
    pure (alg, compute, nextEnv, Bool.false)
  match ← site.expandStaticPtrExpr site.env p with
  | some sp =>
      mkTerms (fun mask? => do
        let off ← accessOffsetTerm sp.offset mask?
        `(MemAccess.region $sp.region $off)) sp.shape
  | none =>
      let p' ← site.expandExpr site.env p
      withRef p <| ensureDType .ptr p'.dtype (opName ++ " pointer")
      mkTerms (fun _ => `(MemAccess.ptr $p'.term)) p'.shape

/-- The element type of the pointer of a store, which decides how the value is
converted. Every pointer of a call has one; where the DSL does not find it,
the call must have written the conversion. -/
def storedDType (site : StatementSite) (p v : TSyntax `tritonExpr) : MacroM (Option DInfo) := do
  let hint := site.pointerDTypeHint p
  let converted := match v with
    | `(tritonExpr| tl.implicit_store_cast($_:tritonExpr, $_:tritonDType)) => Bool.true
    | _ => Bool.false
  if (site.fpSource.callSignature || !site.pointers.isEmpty) && hint.isNone && !converted then
    let address ← site.expandExpr site.env p
    unless address.dtype == .ptr || address.dtype == .blockPtr do return hint
    Macro.throwErrorAt p s!"tl.store pointer: the DSL does not know the element type of `{ErrorText.shown p}` here; \
      store through a pointer argument of the call, or a variable that holds an address from one"
  return hint

/-- Triton 3.7.1 converts a stored value to the element type of the pointer.
Into an unsigned region a wider unsigned value is truncated and an
integer literal keeps its low bits: 300 stored into uint8 is 44, -1 is 255. -/
def unsignedStoredValue (site : StatementSite) (p v : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  let some width := unsignedPointerWidth? site.env p |
    return v
  let literal? : Option Int := match v with
    | `(tritonExpr| $n:num) => some (Int.ofNat n.getNat)
    | `(tritonExpr| -$e:tritonExpr) =>
        match e with
        | `(tritonExpr| $n:num) => some (-(Int.ofNat n.getNat))
        | _ => none
    | _ => none
  if let some value := literal? then
    let wrapped := value % ((2 : Int) ^ width)
    if wrapped == value then return v
    let digits : TSyntax `num := ⟨Syntax.mkNumLit (toString wrapped.toNat)⟩
    return ← `(tritonExpr| $digits:num)
  let target ← match width with
    | 8 => `(tritonDType| tl.uint8)
    | 16 => `(tritonDType| tl.uint16)
    | 64 => `(tritonDType| tl.uint64)
    | _ => `(tritonDType| tl.uint32)
  match unsignedWidthIn site.env v with
  | some source =>
      if source > width then `(tritonExpr| tl.cast($v:tritonExpr, $target:tritonDType))
      else pure v
  | none =>
      -- A floating value is converted to the region's own unsigned type,
      -- not to uint32: only values that fit it have a result.
      if width == 32 then return v
      let v' ← site.expandExpr site.env v
      if [DInfo.real, .fp32, .bf16, .fp16, .f8e4, .f8e5].contains v'.dtype then
        `(tritonExpr| tl.cast($v:tritonExpr, $target:tritonDType))
      else pure v

/-- A `tl.int1` region is a region of bytes. Triton 3.7.1 stores the value
converted to int8 and a load reads "the byte is not zero": the int32
value 256 stored there reads back False, and the fp32 value 0.5 too. -/
def boolStoredValue (site : StatementSite) (hint : Option DInfo) (v : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  unless hint == some .bool do return v
  let literal? : Option Int := match v with
    | `(tritonExpr| $n:num) => some (Int.ofNat n.getNat)
    | `(tritonExpr| -$e:tritonExpr) =>
        match e with
        | `(tritonExpr| $n:num) => some (-(Int.ofNat n.getNat))
        | _ => none
    | _ => none
  if let some value := literal? then
    let digits : TSyntax `num := ⟨Syntax.mkNumLit (toString (value % 256).toNat)⟩
    return ← `(tritonExpr| $digits:num != 0)
  let v' ← site.expandExpr site.env v
  if v'.dtype == .bool then pure v
  else if v'.dtype == .nat then `(tritonExpr| tl.cast($v:tritonExpr, tl.uint8) != 0)
  else if [DInfo.int, .int8, .int32].contains v'.dtype then
    `(tritonExpr| tl.cast($v:tritonExpr, tl.int8) != 0)
  else if [DInfo.real, .fp32, .bf16, .fp16, .f8e4, .f8e5].contains v'.dtype then
    `(tritonExpr| tl.cast($v:tritonExpr, tl.int8) != 0)
  else pure v

/-- A number or a choice of numbers that is made a tensor before it is converted. -/
def convertedNumber (env : Env) (v : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  if let some tensor ← float64Tensor? v then return tensor
  return (← typedNumberChoice? env .conversion [] v).getD v

/-- The operand of an atomic, as Triton 3.7.1 types it. The operand is
converted to the pointer's element type. Atomics exist for fp32, fp64 and
the 32-bit and 64-bit integers; `tl.atomic_add` also for fp16 and bf16.
Triton rejects every other element type.
A written integer is expanded as an fp32 constant where its place gives it no
type; from 2^24 on it is made an integer tensor first, as in Triton. -/
def largeLiteral (v : TSyntax `tritonExpr) : Bool := (integerLiteral? v).any fun value => value.natAbs > 2 ^ 24

partial def atomicOperand (site : StatementSite) (op : String) (p v : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  -- An atomic converts its operand, and `tl.atomic_cas` takes it as it is.
  let v ← if op == "tl.atomic_cas" then do checkNumberOrTensor site.env v; pure v
    else convertedNumber site.env v
  let width? := unsignedPointerWidth? site.env p
  let pointed? := Inference.pointerIntegerType? site.pointers p
  -- `tl.atomic_cas` compares and stores the bits of elements of 16 bits too.
  let cas := op == "tl.atomic_cas"
  if width? == some 8 || (!cas && (width? == some 16 || pointed? == some (Bool.true, 16))) then
    Macro.throwError (op ++ (if cas then ": an 8-bit element type: Triton rejects this"
      else ": an 8-bit or 16-bit integer element type: Triton rejects this"))
  -- A Python integer becomes a tensor of its own type first.
  let v ← if unwrittenInteger site.env v && (site.pointerDTypeHint p).any [DInfo.int, .int32, .nat].contains then
      `(tritonExpr| tl.to_tensor($v))
    else pure v
  if let some value ← try pure (some (← site.expandExpr site.env v)) catch _ => pure none then
    withRef v <| rejectPointerValue (op ++ ": the operand") value.dtype
  let some elem := site.pointerDTypeHint p | return v
  if elem == .int8 || elem == .bool then
    Macro.throwError (op ++ ": an int8 or Bool element type: Triton rejects this")
  if elem == .f8e4 || elem == .f8e5 then
    Macro.throwError (op ++ ": an 8-bit floating element type: Triton rejects this")
  if (elem == .bf16 || elem == .fp16) && !cas && op != "tl.atomic_add" then
    Macro.throwError (op ++ ": a bf16 or fp16 element type: Triton rejects this (only tl.atomic_add and tl.atomic_cas accept bf16 and fp16)")
  if cas then
    -- Triton 3.7.1 converts neither operand of tl.atomic_cas: the comparand
    -- and the new value must already have the width and the shape of the
    -- pointer's elements, or the compiler rejects the kernel. Its integers
    -- have no sign there, so an operand of the other sign gives its bits.
    let p' ← site.expandExpr site.env p
    let v' ← site.expandExpr site.env v
    unless v'.shape.sameLengths p'.shape do
      Macro.throwError (op ++ ": an operand whose shape differs from the pointer's: Triton neither broadcasts nor converts the operands of tl.atomic_cas")
    -- The operand's own Triton type. A written integer is the first of
    -- int32, uint32, int64 and uint64 that holds it; a written float is
    -- fp32; an index value (`tl.program_id`, `tl.arange`) is int32.
    let integer? : Option (Bool × Nat) :=
      match (integerTypeOf site.env none v).map (IntegerType.asTensor v) with
      | some (IntegerType.tensor signed width) => some (signed, width)
      | _ => none
    let rec floatLiteral : TSyntax `tritonExpr → Bool
      | `(tritonExpr| $_:scientific) => Bool.true
      | `(tritonExpr| -$e:tritonExpr) | `(tritonExpr| ($e:tritonExpr)) => floatLiteral e
      | _ => Bool.false
    let written := (integerLiteral? v).isSome
    let integral := [DInfo.int, .int32, .nat].contains v'.dtype || written
    let floatWidth ← floatSourceWidth? v'
    let element? : Option (Bool × Nat) := pointed? <|> match elem with
      | .int32 => some (Bool.true, 32)
      | .int => some (Bool.true, 64)
      | _ => none
    let same : Bool := match elem with
      | .int32 | .int | .nat => integral && element?.isSome && integer?.map (·.2) == element?.map (·.2)
      | .fp32 => floatWidth == some 32 || floatLiteral v
      | .real => floatWidth == some 64
      | other => v'.dtype == other
    unless same do
      Macro.throwError (op ++ ": an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas")
    if let (some (signed, width), some (ownSign, _)) := (element?, integer?) then
      if signed != ownSign then
        let dtype ← integerDTypeSyntax signed width
        return ← `(tritonExpr| tl.cast($v:tritonExpr, $dtype:tritonDType))
    -- The operand already has the element type. The model carries a
    -- written integer and an index value differently from a loaded one, so
    -- both operands are put on the carrier of the element type.
    if elem == .int32 && !(v'.dtype == .int || v'.dtype == .int32) then
      return ← `(tritonExpr| tl.cast($v:tritonExpr, tl.int32))
    if elem == .int && v'.dtype != .int then
      let dtype ← integerDTypeSyntax Bool.true ((element?.map (·.2)).getD 64)
      return ← `(tritonExpr| tl.cast($v:tritonExpr, $dtype:tritonDType))
    if elem == .nat && v'.dtype != .nat && written then return ← `(tritonExpr| tl.to_tensor($v))
    return v
  if let some width := width? then
    let target ← if width == 64 then `(tritonDType| tl.uint64) else `(tritonDType| tl.uint32)
    -- A written integer keeps its low bits. A nonnegative value of no more
    -- than `width` bits is itself in the unsigned type; every other value is
    -- converted.
    let stored ← site.unsignedStoredValue p v
    let stored' ← site.expandExpr site.env stored
    let fits := stored'.dtype == .nat &&
      ((unsignedWidthIn site.env stored).orElse (fun _ => signedWidthIn site.env stored)).all (· ≤ width)
    if fits then return stored
    return ← `(tritonExpr| tl.cast($stored:tritonExpr, $target:tritonDType))
  let v ← if largeLiteral v && [DInfo.real, .int32, .int].contains elem then `(tritonExpr| tl.to_tensor($v)) else pure v
  let v' ← site.expandExpr site.env v
  let integer := [DInfo.int, .int8, .int32, .nat, .bool].contains v'.dtype
  let floating := [DInfo.real, .fp32, .bf16, .fp16, .f8e4, .f8e5].contains v'.dtype
  -- A signed value of no more than `width` bits is itself in the element
  -- type; every other integer and a Bool are converted.
  let signedOperand (width : Nat) (target : TSyntax `tritonDType) (v : TSyntax `tritonExpr) :
      MacroM (TSyntax `tritonExpr) := do
    let v' ← site.expandExpr site.env v
    let fits := [DInfo.int, .int8, .int32].contains v'.dtype && (unsignedWidthIn site.env v).isNone &&
      (signedWidthIn site.env v).all (· ≤ width)
    if fits then return v
    `(tritonExpr| tl.cast($v:tritonExpr, $target:tritonDType))
  match elem with
  | .bf16 => if v'.dtype == .bf16 then pure v else `(tritonExpr| ($v:tritonExpr).to(tl.bfloat16))
  | .fp16 => if v'.dtype == .fp16 then pure v else `(tritonExpr| ($v:tritonExpr).to(tl.float16))
  | .fp32 =>
      if integer || v'.dtype == .bf16 || v'.dtype == .fp16 || (← floatSourceWidth? v') == some 64 then
        `(tritonExpr| ($v:tritonExpr).to(tl.float32))
      else pure v
  -- A region declared fp64: the operand becomes fp64, exactly for a float.
  | .real =>
      let wide : TSyntax `tritonDType ←
        if site.float64Pointer p then `(tritonDType| tl.float64) else `(tritonDType| tl.float32)
      if integer || v'.dtype == .bf16 || v'.dtype == .fp16 || (site.float64Pointer p && v'.dtype == .fp32) then
        `(tritonExpr| ($v:tritonExpr).to($wide:tritonDType))
      else pure v
  | .int32 =>
      let v ← wrapIntegerLiteral 32 v
      if floating then `(tritonExpr| ($v:tritonExpr).to(tl.int32))
      else
        -- Triton converts the operand to the element type: a wider integer
        -- is truncated, an unsigned one of the same width reinterpreted,
        -- and a Python integer outside the range keeps its low bits.
        signedOperand 32 (← `(tritonDType| tl.int32)) v
  | .int =>
      if floating then `(tritonExpr| ($v:tritonExpr).to(tl.int64))
      else signedOperand 64 (← `(tritonDType| tl.int64)) v
  | _ => pure v

/-- The operand of a returning atomic, converted. One that is computed
is not expanded here: the statement loop assigns it to a
variable first and gives the atomic that variable, so the operand is
evaluated at the precision and integer width of the model. The request
reaches the loop as an error that carries the converted operand. -/
def heldOperand (site : StatementSite) (op : String) (place : Nat) (p v : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  -- The address likewise: a pointer that is not a variable, or a region
  -- with a variable or constant offset, is assigned to a variable first.
  let pointerHeld ← match ← site.expandStaticPtrExpr site.env p with
    | some sp => pure (match sp.offset with
        | `(Op.ref $_ $_ $_) => Bool.true
        | `(Op.constNat $_) => Bool.true
        | _ => Bool.false)
    | none => pure Bool.false
  unless pointerHeld || p.raw[0].isIdent do
    throw (Macro.Exception.error p.raw atomicPointerPrefix)
  let converted ← site.atomicOperand op p v
  let alreadyHeld := v.raw[0].isIdent &&
    v.raw[0].getId.toString.startsWith atomicOperandPrefix
  let mut namesRead := 0
  for node in converted.raw.topDown do
    if node.isIdent then namesRead := namesRead + 1
  -- A program index names no variable, and its conversion is computed too.
  let evaluated ← site.expandExpr site.env converted
  let computed := match evaluated.computeTerm with
    | some compute => match compute with
        | `(ComputeExpr.alg $_) => Bool.false
        | _ => Bool.true
    | none => Bool.false
  if (namesRead > 0 || computed) && !converted.raw[0].isIdent && !alreadyHeld then
    throw (Macro.Exception.error converted.raw (atomicOperandPrefix ++ toString place))
  pure converted

/-- `tl.atomic_max`, `min`, `and`, `or` and `xor`: the cell is combined with
the operand, and the value returned is the one the cell held. -/
def expandCombiningAtomic (site : StatementSite) (op : String) (opTerm : TSyntax `term) (bitwise : Bool)
    (dest : Option Ident) (p v : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let mask ← atomicKwargs op kwargs
  let v ← site.heldOperand op 3 p v
  if bitwise then
    let operand := (← site.expandExpr site.env v).forgetStorageWidth
    unless operand.dtype == DInfo.int || operand.dtype == DInfo.nat do
      Macro.throwError (op ++ ": a floating element type: Triton combines the bit patterns of the floats, which the DSL does not model")
  site.expandAtomicRMWCore op opTerm dest p v none mask

/-- A load inside a stored value reads its own region's storage type, as it
does on the right of an assignment. -/
def storedValueLoads (site : StatementSite) (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  let e : TSyntax `tritonExpr := ⟨← annotateFloatingLoadStorage site.pointers e.raw⟩
  return ⟨← annotateLoadStorage site.pointers e.raw⟩

/-- `tl.store(p, v, mask)`. -/
def storeStatement (site : StatementSite) (p v : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg)
    (mask? : Option (TSyntax `tritonExpr)) : MacroM StmtExpansion := do
  -- Triton converts no value that is stored through a block pointer.
  let block ← if (← site.expandStaticPtrExpr site.env p).isSome then pure Bool.false
    else try pure ((← site.expandExpr site.env p).dtype == .blockPtr) catch _ => pure Bool.false
  -- Where the DSL does not find the element type, the conversion that the call
  -- wrote is what names it.
  let v := if !block || (site.pointerDTypeHint p).isNone then v else match v with
    | `(tritonExpr| tl.implicit_store_cast($value:tritonExpr, $_:tritonDType)) => value
    | _ => v
  let v ← if block then do checkNumberOrTensor site.env v; pure v
    else convertedNumber site.env v
  let signedWidth? := signedWidthIn site.env v
  let v ← if !block && site.float64Pointer p && largeLiteral v then `(tritonExpr| tl.full([], $v, tl.float64))
    else if block then pure v else site.unsignedStoredValue p v
  let elem ← site.storedDType p v
  let v ← if block then pure v else site.boolStoredValue elem v
  let v ← site.storedValueLoads v
  expandStore site.expandExpr site.expandStaticPtrExpr site.env p v kwargs (positionalMask := mask?)
    (destinationDType? := elem)
    (destinationUnsignedWidth? := unsignedPointerWidth? site.env p)
    (valueUnsignedWidth? := unsignedWidthIn site.env v)
    (destinationInt16 := Inference.pointerIntegerType? site.pointers p == some (Bool.true, 16))
    (destinationFP64 := fpPointerDType? site.pointers p == some .real)
    (sourceSignedWidth? := signedWidth?)

/-- Atomics whose returned value is assigned. -/
def expandAtomicAssignment (site : StatementSite) (otherwise : MacroM StatementOut) : MacroM StatementOut := do
  match site.stx with
  | `(tritonStmt| $i:ident := tl.atomic_xchg($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let mask ← atomicKwargs "tl.atomic_xchg" kwargs
      let v ← site.heldOperand "tl.atomic_xchg" 3 p v
      site.expandAtomicRMWCore "tl.atomic_xchg" (← `(RMWOp.xchg)) (some i) p v none mask
  | `(tritonStmt| $i:ident := tl.atomic_cas($p:tritonExpr, $cmp:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      discard <| atomicKwargs "tl.atomic_cas" kwargs
      let cmp ← site.heldOperand "tl.atomic_cas" 3 p cmp
      let v ← site.heldOperand "tl.atomic_cas" 5 p v
      site.expandAtomicRMWCore "tl.atomic_cas" (← `(RMWOp.cas)) (some i) p cmp (some v)
  | `(tritonStmt| $i:ident = tl.atomic_max($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_max" (← `(RMWOp.max)) Bool.false (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_min($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_min" (← `(RMWOp.min)) Bool.false (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_and($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_and" (← `(RMWOp.and)) Bool.true (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_or($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_or" (← `(RMWOp.or)) Bool.true (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_xor($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_xor" (← `(RMWOp.xor)) Bool.true (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_xchg($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let mask ← atomicKwargs "tl.atomic_xchg" kwargs
      let v ← site.heldOperand "tl.atomic_xchg" 3 p v
      site.expandAtomicRMWCore "tl.atomic_xchg" (← `(RMWOp.xchg)) (some i) p v none mask
  | `(tritonStmt| $i:ident = tl.atomic_cas($p:tritonExpr, $cmp:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      discard <| atomicKwargs "tl.atomic_cas" kwargs
      let cmp ← site.heldOperand "tl.atomic_cas" 3 p cmp
      let v ← site.heldOperand "tl.atomic_cas" 5 p v
      site.expandAtomicRMWCore "tl.atomic_cas" (← `(RMWOp.cas)) (some i) p cmp (some v)
  | _ => otherwise

/-- Stores, and atomics whose returned value is not used. -/
def expandMemoryStatement (site : StatementSite) (otherwise : MacroM StatementOut) : MacroM StatementOut := do
  match site.stx with
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      site.storeStatement p v kwargs (some mask)
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr, $kw0:tritonMemKwarg $[, $kwargs:tritonMemKwarg]*)) =>
      site.storeStatement p v (#[kw0] ++ kwargs) none
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr)) => site.storeStatement p v #[] none
  | `(tritonStmt| tl.atomic_add($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let v ← site.atomicOperand "tl.atomic_add" p v
      -- The integer element type the sum is written to, when the pointer's
      -- storage records one: a declared uint32 or uint64 region, an int32
      -- element, or the int64 carrier `.int`.
      let width : Option (TSyntax `term) ←
        match unsignedPointerWidth? site.env p with
        | some w =>
            let wl : TSyntax `num := Syntax.mkNumLit (toString w)
            pure (some (← `((⟨⟨Bool.false, $wl⟩, FitKind.wraps⟩ : IntCheck))))
        | none =>
            match site.pointerDTypeHint p with
            | some .int32 => pure (some (← `((⟨IntType.i32, FitKind.wraps⟩ : IntCheck))))
            | some .int => pure (some (← `((⟨IntType.i64, FitKind.wraps⟩ : IntCheck))))
            | _ => pure none
      expandAtomicAdd site.expandExpr site.expandStaticPtrExpr site.env p v kwargs width
        (floating := site.floatingAtomic p) (fp64 := site.float64Pointer p)
  | `(tritonStmt| tl.atomic_max($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_max" (← `(RMWOp.max)) Bool.false none p v kwargs
  | `(tritonStmt| tl.atomic_min($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_min" (← `(RMWOp.min)) Bool.false none p v kwargs
  | `(tritonStmt| tl.atomic_and($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_and" (← `(RMWOp.and)) Bool.true none p v kwargs
  | `(tritonStmt| tl.atomic_or($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_or" (← `(RMWOp.or)) Bool.true none p v kwargs
  | `(tritonStmt| tl.atomic_xor($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      site.expandCombiningAtomic "tl.atomic_xor" (← `(RMWOp.xor)) Bool.true none p v kwargs
  | `(tritonStmt| tl.atomic_xchg($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let mask ← atomicKwargs "tl.atomic_xchg" kwargs
      let v ← site.heldOperand "tl.atomic_xchg" 3 p v
      site.expandAtomicRMWCore "tl.atomic_xchg" (← `(RMWOp.xchg)) none p v none mask
  | `(tritonStmt| tl.atomic_cas($p:tritonExpr, $cmp:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      discard <| atomicKwargs "tl.atomic_cas" kwargs
      let cmp ← site.heldOperand "tl.atomic_cas" 3 p cmp
      let v ← site.heldOperand "tl.atomic_cas" 5 p v
      site.expandAtomicRMWCore "tl.atomic_cas" (← `(RMWOp.cas)) none p cmp (some v)
  | _ => otherwise

end StatementSite

end VeriTile.Triton.DSL
