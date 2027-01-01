/-
VeriTile.Triton.DSL.Expansion.Expression

The expansion of an expression of a kernel body.
-/

import VeriTile.Triton.DSL.Expansion.Constants
import VeriTile.Triton.Core
import VeriTile.Triton.DSL.Expansion.PointerTypes
import VeriTile.Triton.Core.Integer
import VeriTile.Triton.Core.FixedInteger
import VeriTile.Triton.Core.SignedCast
import VeriTile.Triton.DSL.Metadata
import VeriTile.Triton.DSL.Inference
import VeriTile.Triton.DSL.RangeForms
import VeriTile.Triton.DSL.RandomProfile
import VeriTile.Triton.DSL.FiniteHelperSource
import VeriTile.Triton.DSL.WelfordSource
import VeriTile.Triton.DSL.Expansion.Common
import VeriTile.Triton.DSL.Expansion.EvaluatedNames
import VeriTile.Triton.DSL.Expansion.Memory
import VeriTile.Triton.DSL.Expansion.Compute
import VeriTile.Triton.DSL.Expansion.DType
import VeriTile.Triton.DSL.Expansion.Control
import VeriTile.Triton.DSL.Expansion.DirectRandom
import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.Typing
import VeriTile.Triton.DSL.Expansion.PythonForms
import VeriTile.Triton.DSL.Expansion.BlockPointers
import VeriTile.Triton.DSL.Expansion.PythonIndex

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000
set_option maxRecDepth 1024

namespace VeriTile.Triton.DSL

def extractDTypeKwarg (kwargs : TSyntaxArray `tritonMemKwarg) :
    MacroM (Option DInfo) := do
  for kw in kwargs do
    match kw with
    | `(tritonMemKwarg| $name:ident = $dt:tritonDType) =>
        if name.getId.toString == "dtype" then
          return some (← expandDType dt)
    | _ => pure ()
  return none

private def typedRegionAntiquote? (r : TSyntax `term) :
    MacroM (Option (TSyntax `term × DInfo)) := do
  let dtype? ←
    match r with
    | `(($_:term : Region .real)) => pure (some DInfo.real)
    | `(($_:term : Region .fp32)) => pure (some DInfo.fp32)
    | `(($_:term : Region .fp16)) => pure (some DInfo.fp16)
    | `(($_:term : Region .bf16)) => pure (some DInfo.bf16)
    | `(($_:term : Region .f8e4)) => pure (some DInfo.f8e4)
    | `(($_:term : Region .f8e5)) => pure (some DInfo.f8e5)
    | `(($_:term : Region .int)) => pure (some DInfo.int)
    | `(($_:term : Region .nat)) => pure (some DInfo.nat)
    | `(($_:term : Region .bool)) => pure (some DInfo.bool)
    | `(($_:term : Region TileDType.real)) => pure (some DInfo.real)
    | `(($_:term : Region TileDType.fp32)) => pure (some DInfo.fp32)
    | `(($_:term : Region TileDType.fp16)) => pure (some DInfo.fp16)
    | `(($_:term : Region TileDType.bf16)) => pure (some DInfo.bf16)
    | `(($_:term : Region TileDType.f8e4)) => pure (some DInfo.f8e4)
    | `(($_:term : Region TileDType.f8e5)) => pure (some DInfo.f8e5)
    | `(($_:term : Region TileDType.int)) => pure (some DInfo.int)
    | `(($_:term : Region TileDType.nat)) => pure (some DInfo.nat)
    | `(($_:term : Region TileDType.bool)) => pure (some DInfo.bool)
    | _ => pure none
  let some dtype := dtype?
    | pure none
  pure (some (r, dtype))

private def expandIdentRefByName (env : Env) (name : String) : MacroM EOut := do
  let (dtype, shape) ← lookupEnv env name
  let s : TSyntax `term := Syntax.mkStrLit name
  let dt ← dtype.term
  let sh ← shape.term
  let term ← `(Op.ref $dt $sh $s)
  match lookupComputeDType? env name with
  | some .fp32 =>
      pure ⟨term, dtype, shape, some (← fp32ComputeExpr term), some .fp32⟩
  | some .real =>
      pure ⟨term, dtype, shape, some (← fp64ComputeExpr term), some .real⟩
  | _ =>
      pure ⟨term, dtype, shape, none, none⟩

private partial def nonnegativeIntTermAsNat? (term : TSyntax `term) :
    MacroM (Option (TSyntax `term)) := do
  match term with
  | `(Op.castNatToInt $e) =>
      pure (some e)
  | `(Op.constInt (Int.ofNat $e)) =>
      pure (some (← `(Op.constNat $e)))
  | `(Op.constInt $n:num) =>
      pure (some (← `(Op.constNat $n)))
  | `(Op.add NumericDType.int $bc $a $b) => do
      match ← nonnegativeIntTermAsNat? a, ← nonnegativeIntTermAsNat? b with
      | some aNat, some bNat =>
          pure (some (← `(Op.add NumericDType.nat $bc $aNat $bNat)))
      | _, _ => pure none
  | `(Op.mul NumericDType.int $bc $a $b) => do
      match ← nonnegativeIntTermAsNat? a, ← nonnegativeIntTermAsNat? b with
      | some aNat, some bNat =>
          pure (some (← `(Op.mul NumericDType.nat $bc $aNat $bNat)))
      | _, _ => pure none
  | _ =>
      pure none

private def pointerOffsetIntAsNat (out : EOut) : MacroM EOut := do
  match ← nonnegativeIntTermAsNat? out.term with
  | some natTerm => pure { out with term := natTerm, dtype := .nat }
  | none => pure { out with term := ← `(Op.castIntToNat $out.term), dtype := .nat }

/-- A pointer moved forward by an offset. A signed offset stays signed: the
pointer value carries it, and only an access checks it. -/
def pointerAddTerm (bc ptr : TSyntax `term) (off : EOut) : MacroM (TSyntax `term) := do
  if off.dtype == .int then
    match ← nonnegativeIntTermAsNat? off.term with
    | some natTerm => `(Op.ptrAdd $bc $ptr $natTerm)
    | none => `(Op.ptrAddInt $bc $ptr $off.term)
  else
    `(Op.ptrAdd $bc $ptr $off.term)

/-- A signed integer term whose value is never negative, so that its negation
cannot leave the type: a natural number, and sums, products and quotients of
such terms below 64 bits. -/
private partial def neverNegative : TSyntax `term → Bool
  | `(Op.castNatToInt $_) | `(Op.boolToInt $_) | `(Op.constInt (Int.ofNat $_)) | `(Op.constInt $_:num) => Bool.true
  | `(Op.add NumericDType.int $_ $a $b) | `(Op.mul NumericDType.int $_ $a $b)
  | `(Op.truncDiv $_ $a $b) | `(Op.truncMod $_ $a $b) => neverNegative a && neverNegative b
  | `(Op.intFit $_ $a) | `(Op.intRequire $_ $a) | `(Op.full $_ $a) | `(Op.broadcast $a $_) => neverNegative a
  | _ => Bool.false

/-- How the offset `b` of a pointer subtraction `p - b` moves the pointer. -/
inductive OffsetStep where
  /-- By adding this value, the negation of `b` in the type of `b`. -/
  | add (value : EOut)
  /-- By subtracting this value: its negation leaves no type. -/
  | sub (value : EOut)
  deriving Inhabited

/-- The pointer value of a statically resolved `region + offset`. -/
private def staticPointerTerm (bc region offset : TSyntax `term) : MacroM (TSyntax `term) := do
  match offset with
  | `(Op.castIntToNat $inner) => `(Op.ptrAddInt $bc (Op.ptrBase $region) $inner)
  | _ => `(Op.ptrAdd $bc (Op.ptrBase $region) $offset)

/-- `p + b` for a static pointer `p` and the expanded offset `b0`; `natural` is
`b` expanded as a natural number. `none` where `b` is a float. -/
private def addStaticOffset (p : StaticPtrOut) (b0 : EOut) (natural : MacroM EOut) :
    MacroM (Option StaticPtrOut) := do
  -- A floating addend is no pointer offset: `$(c) + x` is arithmetic
  -- on a Lean value, not an address.
  -- An integer literal offset (`base + 0`) expands as a real constant.
  let literal := (pythonDoubleMarker? b0.term).isSome ||
    (match b0.term with | `(Op.const $_) => Bool.true | _ => Bool.false)
  if !literal && [DInfo.real, .fp32, .fp16, .bf16, .f8e4, .f8e5].contains b0.dtype then
    return none
  -- A static region offset is accumulated before the natural-address
  -- conversion. Converting each signed addend separately would turn
  -- `cols + base + i` into `base + i.toNat`, which is wrong for i < 0.
  let signedPrefix := match p.offset with
    | `(Op.castIntToNat $_) => Bool.true
    | _ => Bool.false
  if !p.baseOnly && (b0.dtype == .int || signedPrefix) then
    let left ← match p.offset with
      | `(Op.castIntToNat $inner) => pure inner
      | _ => `(Op.castNatToInt $p.offset)
    let right ←
      if b0.dtype == .int then pure b0
      else
        let bNat ← if b0.dtype == .nat then pure b0 else natural
        pure { bNat with term := ← `(Op.castNatToInt $bNat.term), dtype := .int }
    let (bc, outShape) ← broadcastTerm p.shape right.shape "pointer offset"
    let total ← `(Op.add NumericDType.int $bc $left $right.term)
    let offset ← pointerOffsetIntAsNat ⟨total, .int, outShape, none, none⟩
    return some ⟨p.region, p.regionDType?, offset.term, outShape, Bool.false⟩
  let b' ←
    if b0.dtype == .int then
      pointerOffsetIntAsNat b0
    else if b0.dtype == .nat then
      pure b0
    else
      natural
  if p.baseOnly then
    pure (some ⟨p.region, p.regionDType?, b'.term, b'.shape, Bool.false⟩)
  else
    let (bc, outShape) ← broadcastTerm p.shape b'.shape "pointer offset"
    let off := p.offset
    let bTerm := b'.term
    let nextOff ← `(Op.add NumericDType.nat $bc $off $bTerm)
    pure (some ⟨p.region, p.regionDType?, nextOff, outShape, Bool.false⟩)

def unsignedCastWidth? : TSyntax `tritonDType → Option Nat
  | `(tritonDType| tl.uint8) => some 8
  | `(tritonDType| tl.uint16) => some 16
  | `(tritonDType| tl.uint32) => some 32
  | `(tritonDType| tl.uint64) => some 64
  | _ => none

def signedCastWidth? : TSyntax `tritonDType → Option Nat
  | `(tritonDType| tl.int8) => some 8
  | `(tritonDType| tl.int16) => some 16
  | `(tritonDType| tl.int32) => some 32
  | `(tritonDType| tl.int64) => some 64
  | _ => none

/-- Numeric float-to-integer casts keep their own source precision because
integer results have no enclosing floating compute channel. -/
private def floatingIntegerCast? (dst : TSyntax `tritonDType) (src : EOut) :
    MacroM (Option EOut) := do
  match src.dtype with
  | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => pure ()
  | _ => return none
  let signedWidth := signedCastWidth? dst
  let some width := signedWidth.orElse (fun _ => unsignedCastWidth? dst) | return none
  let bits : TSyntax `term := ⟨Syntax.mkNumLit (toString width)⟩
  let sourceDType ← src.dtype.floatProof
  let precision ← match src.computeDType? with
    | some .fp32 => `(some IndexComputePrecision.fp32)
    | some .real => `(some IndexComputePrecision.fp64)
    | _ => `(none)
  let child ← if src.computeDType?.isSome then src.scopedFloatingTerm else src.floatingTerm
  if signedWidth.isSome then
    let dtype := if width == 8 then DInfo.int8 else if width == 32 then DInfo.int32 else DInfo.int
    return some ⟨← `(Op.floatToInt $precision $sourceDType $bits $child),
      dtype, src.shape, none, none⟩
  return some ⟨← `(Op.floatToNat $precision $sourceDType $bits $child),
    .nat, src.shape, none, none⟩

/-- A `tl.load` that names its storage with `dtype=`. -/
def loadDTypeKwarg (kwargs : TSyntaxArray `tritonMemKwarg) : Bool :=
  kwargs.any fun kw => match kw with
    | `(tritonMemKwarg| $name:ident = $_:tritonDType) =>
        name.getId.eraseMacroScopes.toString == "dtype"
    | `(tritonMemKwarg| $name:ident = $_:tritonExpr) =>
        name.getId.eraseMacroScopes.toString == "dtype"
    | _ => Bool.false

/-- A `.to` target that is a floating type. -/
private def floatingCastTarget (dst : DInfo) : Bool :=
  [DInfo.real, .fp32, .fp16, .bf16, .f8e4, .f8e5].contains dst

/-- Machine casts must be evaluated before forgetting source storage width.
Signed i8/i16/i32 narrowing keeps the low word and reinterprets its sign.
This preserves explicit casts; it does not attach i16 width to all arithmetic. -/
def machineIntegerCast? (dst : TSyntax `tritonDType) (src : EOut)
    (srcUnsignedWidth : Option Nat := none) :
    MacroM (Option EOut) := do
  if let some cast ← floatingIntegerCast? dst src then return some cast
  if let `(tritonDType| tl.int8) := dst then
    match src.dtype with
    | .nat => return some ⟨← `(Op.intToSigned 8 (Op.castNatToInt $src.term)), .int8,
        src.shape, none, none⟩
    | .int | .int32 => return some ⟨← `(Op.intToSigned 8 $src.term), .int8,
        src.shape, none, none⟩
    | .bool => return some ⟨← `(Op.boolToInt $src.term), .int8,
        src.shape, none, none⟩
    | .int8 => return some src
    | _ => return none
  if let `(tritonDType| tl.int16) := dst then
    let term ← match src.dtype with
      | .nat => `(Op.intToSigned 16 (Op.castNatToInt $src.term))
      | .int | .int8 | .int32 => `(Op.intToSigned 16 $src.term)
      | .bool => `(Op.intToSigned 16 (Op.boolToInt $src.term))
      | _ => return none
    return some ⟨term, .int, src.shape, none, none⟩
  if let `(tritonDType| tl.int32) := dst then
    match src.dtype with
    | .nat => return some ⟨← `(Op.intToSigned 32 (Op.castNatToInt $src.term)), .int32,
        src.shape, none, none⟩
    | .int => return some ⟨← `(Op.intToSigned 32 $src.term), .int32,
        src.shape, none, none⟩
    | .bool => return some ⟨← `(Op.boolToInt $src.term), .int32,
        src.shape, none, none⟩
    | .int32 => return some src
    | .int8 => return some { src with dtype := .int32 }
    | _ => return none
  if let `(tritonDType| tl.int64) := dst then
    if src.dtype == .bool then
      return some ⟨← `(Op.boolToInt $src.term),.int,src.shape,none,none⟩
    -- A uint64 value is reinterpreted: one of 2^63 or more is negative.
    if src.dtype == .nat && srcUnsignedWidth == some 64 then
      return some ⟨← `(Op.intToSigned 64 (Op.castNatToInt $src.term)),.int,src.shape,none,none⟩
  let some width := unsignedCastWidth? dst | return none
  let bits : TSyntax `term := ⟨Syntax.mkNumLit (toString width)⟩
  let term ← match src.dtype with
    | .int | .int8 | .int32 => `(Op.intToUnsigned $bits $src.term)
    | .nat => `(Op.natToUnsigned $bits $src.term)
    | _ => return none
  return some ⟨term, .nat, src.shape, none, none⟩

def signedMachineCast (dt : TSyntax `tritonDType) : Bool :=
  match dt with
  | `(tritonDType| tl.int8) | `(tritonDType| tl.int16) | `(tritonDType| tl.int32) => Bool.true
  | _ => Bool.false

/-- Facts about immutable, external constexpr parameters on the current path.
The optional string identifies a string-equality atom; `none` is a Bool atom.
Register bindings shadow these parameters, so facts are only consulted while
the corresponding name is absent from the register environment. -/
abbrev StaticBoolFacts := List ((Name × Option String) × Bool)

/-- The name of a variable that holds the operand of a returning atomic. -/
def atomicOperandPrefix : String := "__atomic_operand_"

/-- The name of a variable that holds the address of a returning atomic. -/
def atomicPointerPrefix : String := "__atomic_pointer_"

/-- The message with which a loop says that an `if` in its body assigns a block
pointer that the loop carries: no iteration can read the carried value. -/
def loopLostPointerPrefix : String := "__loop_lost_pointer:"

/-- A load through an int1 pointer, or one without a declared type, reads a Bool.
Any other element is loaded and compared with zero. -/
def readsBool (env : Env) (p : TSyntax `tritonExpr) : Bool :=
  (pointerElementIn? env p).all (·.carrier == .bool)

/-- `tl.multiple_of` and `tl.max_contiguous` take a tensor and a constant
integer: Triton 3.7.1 asserts `values element 0 must have type constexpr[int]`. -/
def checkLayoutHint (env : Env) (ctx : String) (e value : TSyntax `tritonExpr) : MacroM Unit := do
  if writtenConstant env e then
    Macro.throwErrorAt e (ctx ++ ": a Python number is not a tensor; Triton rejects this")
  let named := match value with
    | `(tritonExpr| $i:ident) => env.pointerArguments.contains i.getId.toString
    | _ => Bool.false
  if named || floatConstantSyntax value || !compileTimeConstant env value then
    Macro.throwErrorAt value (ctx ++ ": the value must be an integer known when the kernel is compiled; Triton rejects this")

/-- A Bool where an integer is read and no conversion is known. -/
def rejectBoolInteger {α : Type} (stx : TSyntax `tritonExpr) : MacroM α :=
  Macro.throwErrorAt stx "an integer is read here and this value is a Bool; the DSL needs `.to(tl.int32)` on it"

/-- `-b` and `~b` of a Python Bool that Triton knows when it compiles are Python
integers, not a Bool. The ones the DSL computes were made numbers before
(`pythonBoolean`); a comparison of floats or of strings is left. Of `b or t`
with a constant `b` and a Bool tensor `t` Triton knows some values. -/
def rejectConstantBool (env : Env) (e : TSyntax `tritonExpr) : MacroM Unit := do
  if compileTimeConstant env e then
    Macro.throwErrorAt e "`-` and `~` of a Python Bool are integers in Python, and the DSL does not compute them here; \
      write the integer, for example `(-1 if c else 0)`"
  if mayBeConstantCondition env Bool.true e || mayBeConstantCondition env Bool.false e then
    Macro.throwErrorAt e "for some values of the constexprs this is a Python Bool, of which `-` and `~` are integers, \
      and for others a Bool tensor, of which they are Bools; assign it to a variable first, which makes it a tensor"

/-- Triton 3.7.1 makes the elements of a block pointer into Bool memory int8: a
load gives int8 values and a store takes them. The cells of such memory are
Bools here, so the DSL has no such block pointer. -/
def rejectBoolBlockPointer (env : Env) (base : TSyntax `tritonExpr) : MacroM Unit := do
  if (pointerElementIn? env base).any (·.carrier == .bool) then
    Macro.throwErrorAt base "tl.make_block_ptr: a block pointer into tl.int1 memory reads and writes int8 values in Triton, \
      which the DSL does not support; use tl.load and tl.store with an offset, or declare the argument *i8"

/-- Whether a register holds a variable of the author: one written in the
kernel or in a helper function, or a component of a tuple variable
(`tupleSlot`). -/
def isAuthorVariable (name : String) : Bool :=
  !name.startsWith "__" || name.startsWith "__veritile_statement_jit_" || (ErrorText.tupleComponent? name).isSome

/-- The name of a variable that holds the value of an operation of a statement, which
`expandStmts` assigns before that statement. -/
def heldValuePrefix : String := "__held_value_"

/-- Whether a variable may have two types that a compile-time condition decides. -/
def mayBeUndecided (name : String) : Bool := isAuthorVariable name || name.startsWith heldValuePrefix

/-- A variable as its author reads it. -/
def variableShown (name : String) : String := s!"`{(ErrorText.tupleComponent? name <|> ErrorText.reusedIndex? name).getD (ErrorText.helperLocal name)}`"

/-- `//` and `%` of Python numbers of which one is a float. Python computes them on
doubles, and they jump: `1.0 % 0.1` is 0.0999… there and 0 on the real numbers. -/
def rejectFloatRemainder (env : Env) (op : String) (a b : TSyntax `tritonExpr) : MacroM Unit := do
  let isFloat (e : TSyntax `tritonExpr) : Bool := floatConstantSyntax e || (namedPythonFloat? e).isSome
  if isPythonNumber env a && isPythonNumber env b && (isFloat a || isFloat b) then
    Macro.throwError s!"`{op}` of the Python numbers `{ErrorText.shown a}` and `{ErrorText.shown b}` is not modeled: \
      Python computes it on doubles, and a rounding error there can change the whole result. \
      Give the kernel the result as a parameter"

mutual

partial def expandNatExpectedExprCore (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM EOut := do
  if let some out ← expandIndexNatural env stx then return out
  if let some counted ← constantBoolBesideInteger? env stx then
    return ← expandNatExpectedExprCore env counted
  if let some typed ← typeNumberBesideUnsigned? env stx then
    return ← expandNatExpectedExprCore env typed
  if let some shifted ← shiftByBool? env stx then
    return ← expandNatExpectedExprCore env shifted
  checkPythonIntegerBesideTensor env stx
  rejectMixedSignDivision env stx
  if stx.raw.getKind == ``tritonDottedIdentMethodCast then
    let args := stx.raw.getArgs
    if h : args.size = 4 then
      let i : TSyntax `ident := ⟨args[0]⟩
      match dottedToBaseName? i with
      | some name =>
          let dt : TSyntax `tritonDType := ⟨args[2]⟩
          let e' ← if (unsignedCastWidth? dt).isSome then expandExpr env stx
            else if (← lookupEnv env name).1 == .bool then do
              let value := mkIdent name.toName
              expandExpr env (← `(tritonExpr| ($value:ident).to(tl.uint32)))
            else expandIdentRefByName env name
          ensureDType .nat e'.dtype "integer expression"
          pure e'
      | none => ErrorText.unsupported stx.raw
    else
      ErrorText.unsupported stx.raw
  else
  if stx.raw.getKind == ``tritonMethodCastElementTy ||
      stx.raw.getKind == ``tritonMethodCastDTypeIdent ||
      stx.raw.getKind == ``tritonMethodCastElementTyIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastDTypeIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastDTypeIdentSpaced ||
      stx.raw.getKind == ``tritonIdentMethodCastElementTyIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastElementTyIdentSpaced then
    let args := stx.raw.getArgs
    if h : 0 < args.size then
      let e : TSyntax `tritonExpr := ⟨args[0]⟩
      rejectUnknownCastTarget env stx
      expandNatExpectedExpr env e
    else
      ErrorText.unsupported stx.raw
  else
  match methodCast? stx with
  | some (e, dt) =>
      let dst ← expandDType dt
      if dst == .int then
        -- A Bool becomes 0 or 1, the same number in every integer type.
        if operandInteger? env e == some .bool then
          return ← expandExpr env (← `(tritonExpr| ($e:tritonExpr).to(tl.uint32)))
        expandNatExpectedExpr env e
      else
        let e' ← expandExpr env stx
        ensureDType .nat e'.dtype "integer expression"
        pure e'
  | none =>
  match stx with
  | `(tritonExpr| $n:num) =>
      pure ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
  | `(tritonExpr| $i:ident) =>
      let rawName := i.getId.toString
      let userName := i.getId.getString!
      let erasedName := i.getId.eraseMacroScopes.toString
      if env.any (fun entry => entry.1 == rawName || entry.1 == userName || entry.1 == erasedName) then
        let name :=
          if env.any (fun entry => entry.1 == rawName) then rawName
          else if env.any (fun entry => entry.1 == userName) then userName
          else erasedName
        let (dtype, shape) ← lookupEnv env name
        if dtype == .bool then rejectBoolInteger stx
        ensureDType .nat dtype ("`" ++ name ++ "`")
        let s : TSyntax `term := Syntax.mkStrLit name
        let sh ← shape.term
        pure ⟨← `(Op.ref TileDType.nat $sh $s), .nat, shape, none, none⟩
      else
        let t : TSyntax `term := ⟨i.raw⟩
        pure ⟨← `(Op.constNat $t), .nat, SInfo.scalar, none, none⟩
  -- A negative number has no value where a natural one is needed.
  | `(tritonExpr| $(($t:term : Int))) =>
      pure ⟨← `(Op.castIntToNat (Op.intRequire
        (Op.ge ComparableDType.int Broadcast.nil (Op.constInt $t) (Op.constInt 0)) (Op.constInt $t))),
        .nat, SInfo.scalar, none, none⟩
  | `(tritonExpr| $($t:term)) =>
      pure ⟨← `(Op.constNat $t), .nat, SInfo.scalar, none, none⟩
  | `(tritonExpr| ($e:tritonExpr)) =>
      expandNatExpectedExpr env e
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      let out : EOut := ⟨← `(Op.add NumericDType.nat $bc $a'.term $b'.term), .nat, outShape, none, none⟩
      match arithUnsignedWidth? env stx with
      | some width => wrapUnsigned width ("uint" ++ toString width ++ " arithmetic") out
      | none => signedFit env "integer +" stx out
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      let out : EOut := ⟨← `(Op.sub NumericDType.nat $bc $a'.term $b'.term), .nat, outShape, none, none⟩
      match arithUnsignedWidth? env stx with
      | some width => wrapUnsignedSub width ("uint" ++ toString width ++ " arithmetic") a'.shape out
      | none => requireNaturalDifference out
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      let out : EOut := ⟨← `(Op.mul NumericDType.nat $bc $a'.term $b'.term), .nat, outShape, none, none⟩
      match arithUnsignedWidth? env stx with
      | some width => wrapUnsigned width ("uint" ++ toString width ++ " arithmetic") out
      | none => signedFit env "integer *" stx out
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      let b' ← requireNonzeroDivisor "integer expression" a' b'
      pure ⟨← `(Op.floorDiv IntegralDType.nat $bc $a'.term $b'.term),
        .nat, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      let b' ← requireNonzeroDivisor "integer expression" a' b'
      pure ⟨← `(Op.mod IntegralDType.nat $bc $a'.term $b'.term),
        .nat, outShape, none, none⟩
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some .nat) (some mask)
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => do
      let dst ← expandDType dt
      let e' ← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some dst) (some mask)
      ensureDType .nat e'.dtype "integer expression"
      pure e'
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) => do
      expandNatExpectedExpr env (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($target:ident)))
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) => do
      expandNatExpectedExpr env (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($base:ident.$field:ident)))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some .nat)
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => do
      let dst ← expandDType dt
      let e' ← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some dst)
      ensureDType .nat e'.dtype "integer expression"
      pure e'
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) => do
      expandNatExpectedExpr env (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($target:ident)))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) => do
      expandNatExpectedExpr env (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($base:ident.$field:ident)))
  | _ => do
      let e' ← expandExpr env stx
      if e'.dtype == .bool then rejectBoolInteger stx
      ensureDType .nat e'.dtype "integer expression"
      pure e'

partial def expandIntExpectedExprCore (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM EOut := do
  if let some out ← expandIndexInteger env stx then return out
  if let some counted ← constantBoolBesideInteger? env stx then
    return ← expandIntExpectedExprCore env counted
  if let some typed ← typeNumberBesideUnsigned? env stx then
    return ← expandIntExpectedExprCore env typed
  if let some shifted ← shiftByBool? env stx then
    return ← expandIntExpectedExprCore env shifted
  checkPythonIntegerBesideTensor env stx
  rejectMixedSignDivision env stx
  -- Arithmetic on an unsigned tensor wraps at its width: its value is the
  -- unsigned one, read as an integer.
  let unsigned := match stx with
    | `(tritonExpr| $_:tritonExpr + $_:tritonExpr) | `(tritonExpr| $_:tritonExpr - $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr * $_:tritonExpr) | `(tritonExpr| $_:tritonExpr // $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr % $_:tritonExpr) | `(tritonExpr| -$_:tritonExpr) =>
        (unsignedWidth? env stx).isSome
    | _ => Bool.false
  if unsigned then
    let value ← expandExpr env stx
    if value.dtype == .nat then
      return { value with term := ← `(Op.castNatToInt $value.term), dtype := .int }
  -- A divisor read from a natural number is never -1.
  let heldNatural (divisor : TSyntax `term) : Bool :=
    match divisor with
    | `(Op.castNatToInt $_) | `(Op.constInt (Int.ofNat $_)) => Bool.true
    | _ => Bool.false
  let natToInt (e' : EOut) : MacroM EOut := do
    match e'.dtype with
    | .int | .int8 | .int32 => pure e'.forgetStorageWidth
    | .nat =>
        pure ⟨← `(Op.castNatToInt $e'.term), .int, e'.shape,
          e'.computeTerm, e'.computeDType?⟩
    | .bool =>
        rejectBoolInteger stx
    | _ =>
        ensureDType .int e'.dtype "integer expression"
        pure e'
  -- A load of unsigned storage has a natural number.
  let signedView (loaded : EOut) : MacroM EOut :=
    if loaded.dtype == .nat then natToInt loaded else pure loaded
  -- A Bool operand beside an integer becomes that integer type first.
  let operands (a b : TSyntax `tritonExpr) : MacroM (EOut × EOut) := do
    let (a, b) := (← promotePair? env a b).getD (a, b)
    return (← expandIntExpectedExpr env a, ← expandIntExpectedExpr env b)
  if stx.raw.getKind == ``tritonDottedIdentMethodCast then
    let args := stx.raw.getArgs
    if h : args.size = 4 then
      let i : TSyntax `ident := ⟨args[0]⟩
      match dottedToBaseName? i with
      | some name =>
          let dt : TSyntax `tritonDType := ⟨args[2]⟩
          if (unsignedCastWidth? dt).isSome || signedMachineCast dt then natToInt (← expandExpr env stx)
          else natToInt (← expandIdentRefByName env name)
      | none => ErrorText.unsupported stx.raw
    else
      ErrorText.unsupported stx.raw
  else
  if stx.raw.getKind == ``tritonMethodCastElementTy ||
      stx.raw.getKind == ``tritonMethodCastDTypeIdent ||
      stx.raw.getKind == ``tritonMethodCastElementTyIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastDTypeIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastDTypeIdentSpaced ||
      stx.raw.getKind == ``tritonIdentMethodCastElementTyIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastElementTyIdentSpaced then
    let args := stx.raw.getArgs
    if h : 0 < args.size then
      let e : TSyntax `tritonExpr := ⟨args[0]⟩
      rejectUnknownCastTarget env stx
      if methodCastTargetName? stx == some `tl.int32 then
        natToInt (← expandExpr env stx)
      else expandIntExpectedExpr env e
    else
      ErrorText.unsupported stx.raw
  else
  match methodCast? stx with
  | some (e, dt) =>
      let dst ← expandDType dt
      if dst == .nat then
        natToInt (← expandExpr env stx)
      else
        natToInt (← expandExpr env stx)
  | none =>
  match stx with
  | `(tritonExpr| $n:num) =>
      pure ⟨← `(Op.constInt $n), .int, SInfo.scalar, none, none⟩
  | `(tritonExpr| $i:ident) =>
      let rawName := i.getId.toString
      let userName := i.getId.getString!
      let erasedName := i.getId.eraseMacroScopes.toString
      if env.any (fun entry => entry.1 == rawName || entry.1 == userName || entry.1 == erasedName) then
        let name :=
          if env.any (fun entry => entry.1 == rawName) then rawName
          else if env.any (fun entry => entry.1 == userName) then userName
          else erasedName
        natToInt (← expandIdentRefByName env name)
      else
        let t : TSyntax `term := ⟨i.raw⟩
        pure ⟨← `(Op.constInt (Int.ofNat $t)), .int, SInfo.scalar, none, none⟩
  | `(tritonExpr| $(($t:term : Int))) =>
      pure ⟨← `(Op.constInt $t), .int, SInfo.scalar, none, none⟩
  | `(tritonExpr| $($t:term)) =>
      pure ⟨← `(Op.constInt (Int.ofNat $t)), .int, SInfo.scalar, none, none⟩
  | `(tritonExpr| ($e:tritonExpr)) =>
      expandIntExpectedExpr env e
  | `(tritonExpr| -$e:tritonExpr) => do
      let e' ← expandIntExpectedExpr env e
      let (bc, shape) ← broadcastTerm SInfo.scalar e'.shape "int negation"
      signedFit env "integer unary -" stx ⟨← `(Op.sub NumericDType.int $bc (Op.constInt 0) $e'.term),
        .int, shape, none, none⟩
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => do
      let (a', b') ← operands a b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      signedFit env "integer +" stx ⟨← `(Op.add NumericDType.int $bc $a'.term $b'.term),
        .int, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      let (a', b') ← operands a b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      signedFit env "integer -" stx ⟨← `(Op.sub NumericDType.int $bc $a'.term $b'.term),
        .int, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
      let (a', b') ← operands a b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      signedFit env "integer *" stx ⟨← `(Op.mul NumericDType.int $bc $a'.term $b'.term),
        .int, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => do
      let a' ← expandIntExpectedExpr env a
      let b' ← expandIntExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      let divisor ← requireNonzeroDivisor "integer expression" a' b'
      let quotient ← `(Op.truncDiv $bc $a'.term $divisor.term)
      pure ⟨← definedSignedDivision env "integer expression" a b (heldNatural b'.term) outShape
        quotient quotient Bool.true, .int, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => do
      let a' ← expandIntExpectedExpr env a
      let b' ← expandIntExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "integer expression"
      let divisor ← requireNonzeroDivisor "integer expression" a' b'
      let quotient ← `(Op.truncDiv $bc $a'.term $b'.term)
      pure ⟨← definedSignedDivision env "integer expression" a b (heldNatural b'.term) outShape
        quotient (← `(Op.truncMod $bc $a'.term $divisor.term)) Bool.false, .int, outShape, none, none⟩
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      signedView (← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some .int) (some mask))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      signedView (← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some .int))
  | _ => do
      natToInt (← expandExpr env stx)

/-- The rand source profile determines an inline integer load's carrier.
Unsigned loads use Nat and then inject into Int. -/
partial def expandRandIntegerExpr (env : Env) (sourceType : Random.IntegerType)
    (stx : TSyntax `tritonExpr) : MacroM EOut := do
  let isUnsigned := sourceType == .u32 || sourceType == .u64
  let loadedToInt (e : EOut) : MacroM EOut := do
    if isUnsigned then
      ensureDType .nat e.dtype "tl.rand unsigned load"
      return ⟨← `(Op.castNatToInt $e.term), .int, e.shape, none, none⟩
    let e := e.forgetStorageWidth
    ensureDType .int e.dtype "tl.rand signed load"
    return e
  match stx with
  | `(tritonExpr| ($e:tritonExpr)) => expandRandIntegerExpr env sourceType e
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      loadedToInt (← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some (if isUnsigned then .nat else .int)))
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      loadedToInt (← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some (if isUnsigned then .nat else .int)) (some mask))
  -- Arithmetic is the ordinary one, with the checks of its type.
  | _ => return (← expandIntExpectedExpr env stx).forgetStorageWidth

private partial def valueTypedAntiquote? (stx : TSyntax `tritonExpr) : MacroM Bool := do
  match stx with
  | `(tritonExpr| $(($_:term : Nat))) => pure Bool.true
  | `(tritonExpr| $(($_:term : Int))) => pure Bool.true
  | `(tritonExpr| $(($_:term : Bool))) => pure Bool.true
  | `(tritonExpr| $(($_:term : ℝ))) => pure Bool.true
  | `(tritonExpr| $(($_:term : Real))) => pure Bool.true
  | _ => pure Bool.false

/-- The step of `p - b`. Triton 3.7.1 computes it as `p + (-b)`: it negates `b`
in the type of `b` and then widens the result to 64 bits, an unsigned one with
zeros. So a value `b` of an unsigned type of 8, 16 or 32 bits gives
`p + (2^width - b)`, and the least value of a signed type is its own negation.

A Python integer is a tensor of its own type here (`integerTensorType?`): one
that the kernel writes follows its value. A named one is int32, as wherever it
becomes a tensor (`namedIntegersOfOwnType`); where the kernel writes a number
outside int32 in the computation, each value has its own type.

`static` is the offset of a pointer argument, which is computed as one signed
sum; a 64-bit difference wraps to the same address there. -/
partial def subtractedOffset (env : Env) (b : TSyntax `tritonExpr) (static : Bool) : MacroM OffsetStep := do
  let added (negation : TSyntax `tritonExpr) : MacroM OffsetStep := do
    let value := (← expandExpr env negation).forgetStorageWidth
    ensureAlgorithmOnly "pointer subtraction" value
    return .add value
  if (unsignedWidthIn env b).any (· < 64) || (signedWidthIn env b).any (· < 32) then
    return ← added (← `(tritonExpr| -($b:tritonExpr)))
  let written : TSyntax `tritonExpr := ⟨← substitutePythonIntegers env b⟩
  let value? := (literalInteger? written).orElse fun _ => writtenIntegerValue? written
  if let some value := value? then
    if 2 ^ 31 ≤ value && value < 2 ^ 32 then
      let number : TSyntax `num := Syntax.mkNumLit (toString value.toNat)
      return ← added (← `(tritonExpr| -(tl.full([], $number:num, tl.uint32))))
    if value == -(2 ^ 31) then return .add (← expandIntExpectedExpr env (← `(tritonExpr| -2147483648)))
  let python := value?.isNone && (pythonIntegerSyntax env b || pythonExpression env b)
  let writesLarge := (b.raw.find? fun node => node.isNatLit?.any (2 ^ 31 ≤ ·)).isSome
  if python && writesLarge && !indexExpression env b then
    if let some number ← Constants.number? (constantKinds env) b then
      let value ← number.integer
      let negated ← `((let offset : Int := $value
        if 2147483648 ≤ offset ∧ offset < 4294967296 then 4294967296 - offset
        else if offset = -2147483648 then offset else -offset : Int))
      return ← added (← `(tritonExpr| tl.full([], $(($negated : Int)), tl.int64)))
  let value ← if static || value?.any (· < 0) then expandIntExpectedExpr env b else do
    let value := (← expandExpr env b).forgetStorageWidth
    if value.dtype == .nat then pure value
    else if value.dtype == .int then
      pure <| (← nonnegativeIntTermAsNat? value.term).elim value fun natural =>
        { value with term := natural, dtype := .nat }
    else expandNatExpectedExpr env b
  ensureAlgorithmOnly "pointer subtraction" value
  let natural := value.dtype == .nat || neverNegative value.term
  let needsFit ← if !python then pure Bool.false
    else if indexExpression env b || Constants.isChoice b then indexNeedsFit env b (1 - 2 ^ 31) (2 ^ 31 - 1)
    else pure Bool.true
  let value ← if !needsFit then pure value
    else if value.dtype == .nat then
      pure { value with term := ← `(Op.natFit ⟨IntType.i32, FitKind.undefined⟩ $value.term) }
    else pure { value with term := ← `(Op.intFit ⟨IntType.i32, FitKind.undefined⟩ $value.term) }
  if natural || (static && (value?.isSome || (signedWidthIn env b).any (· == 64) || (unsignedWidthIn env b).isSome)) then
    return .sub value
  let (bc, shape) ← broadcastTerm SInfo.scalar value.shape "pointer subtraction"
  let negation : EOut := ⟨← `(Op.sub NumericDType.int $bc (Op.constInt 0) $value.term), .int, shape, none, none⟩
  if needsFit then return .add (← fitInteger Bool.true 32 "integer unary -" negation)
  return .add (← signedFit env "integer unary -" (← `(tritonExpr| -($b:tritonExpr))) negation)

partial def expandStaticPtrExpr (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM (Option StaticPtrOut) := do
  if ← valueTypedAntiquote? stx then
    return none
  -- `n + 1` of a constexpr integer `n` is a number, not an address. The first
  -- operand decides that; only a Python Bool there needs the whole sum.
  let number := certainPythonInteger env
  match stx with
  | `(tritonExpr| $($r:term)) =>
      if number stx then return none
      let zero ← `(Op.constNat 0)
      match ← typedRegionAntiquote? r with
      | some (region, dtype) =>
          pure (some ⟨region, some dtype, zero, SInfo.scalar, Bool.true⟩)
      | none =>
          pure (some ⟨r, none, zero, SInfo.scalar, Bool.true⟩)
  | `(tritonExpr| $r:ident) =>
      if number stx || boolLiteralSyntax env stx then return none
      let rawName := r.getId.toString
      let userName := r.getId.getString!
      let erasedName := r.getId.eraseMacroScopes.toString
      if env.any (fun entry => entry.1 == rawName || entry.1 == userName || entry.1 == erasedName) then
        pure (none : Option StaticPtrOut)
      else
        let zero ← `(Op.constNat 0)
        let region : TSyntax `term := ⟨r.raw⟩
        pure (some ⟨region, none, zero, SInfo.scalar, Bool.true⟩)
  | `(tritonExpr| ($e:tritonExpr)) =>
      expandStaticPtrExpr env e
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => do
      if pythonBoolean env a && number stx then return none
      match ← expandStaticPtrExpr env a with
      | some p =>
          addStaticOffset p (← expandExpr env b).forgetStorageWidth (expandNatExpectedExpr env b)
      | none => pure (none : Option StaticPtrOut)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      if pythonBoolean env a && number stx then return none
      match ← expandStaticPtrExpr env a with
      | some p =>
          let right ← match ← subtractedOffset env b (static := Bool.true) with
            | .add negated => return ← addStaticOffset p negated (pure negated)
            | .sub right => pure right
          -- Accumulate signed offsets before converting the final address:
          -- `base + 2 - 5 + 7` must retain the intermediate negative offset.
          let left ← match p.offset with
            | `(Op.castIntToNat $inner) => pure inner
            | _ => `(Op.castNatToInt $p.offset)
          let (bc, outShape) ← broadcastTerm p.shape right.shape "pointer subtraction"
          let total ← `(Op.sub NumericDType.int $bc $left $right.term)
          let offset ← pointerOffsetIntAsNat ⟨total, .int, outShape, none, none⟩
          pure (some ⟨p.region, p.regionDType?, offset.term, outShape, Bool.false⟩)
      | none => pure (none : Option StaticPtrOut)
  | _ => pure (none : Option StaticPtrOut)

partial def expandWhereFromCond (env : Env) (c' : EOut)
    (x y : Operand) : MacroM EOut := do
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  let again (a2 b2 : TSyntax `tritonExpr) : MacroM EOut := do
    expandWhereFromCond env c' (← x.rewrite expandExpr env a2) (← y.rewrite expandExpr env b2)
  -- Two Python integers: Triton gives each its own type (`to_tensor`: int32,
  -- else uint32, else int64, else uint64) and then promotes the pair.
  if let (some va, some vb) := (pythonIntegerLiteralValue? a, pythonIntegerLiteralValue? b) then
    let int32 (v : Int) : Bool := -2147483648 ≤ v && v < 2147483648
    let typed (e : TSyntax `tritonExpr) (v : Int) : MacroM (Option (TSyntax `tritonExpr)) := do
      if int32 v then return some (← `(tritonExpr| tl.full([], $e, tl.int32)))
      else if 0 ≤ v && v < 4294967296 then return some (← `(tritonExpr| tl.full([], $e, tl.uint32)))
      else if -9223372036854775808 ≤ v && v < 9223372036854775808 then
        return some (← `(tritonExpr| tl.full([], $e, tl.int64)))
      else if 0 ≤ v && v < 18446744073709551616 then
        return some (← `(tritonExpr| tl.full([], $e, tl.uint64)))
      else return none
    unless int32 va && int32 vb do
      if let (some a2, some b2) := (← typed a va, ← typed b vb) then
        return ← again a2 b2
  -- A Bool branch beside a branch of another type is converted to it:
  -- Python `True`/`False` become 1/0, and a Bool tensor beside an integer
  -- branch becomes int32.
  let boolLiteral? : TSyntax `tritonExpr → MacroM (Option (TSyntax `tritonExpr))
    | `(tritonExpr| True) | `(tritonExpr| true) => do return some (← `(tritonExpr| 1))
    | `(tritonExpr| False) | `(tritonExpr| false) => do return some (← `(tritonExpr| 0))
    | _ => pure none
  if a'.dtype == .bool && b'.dtype != .bool then
    if let some a2 ← boolLiteral? a then
      return ← again a2 b
    if b'.dtype == .int || b'.dtype == .int32 || (pythonIntegerLiteralValue? b).isSome then
      return ← again (← `(tritonExpr| ($a:tritonExpr).to(tl.int32))) b
  if b'.dtype == .bool && a'.dtype != .bool then
    if let some b2 ← boolLiteral? b then
      return ← again a b2
    if a'.dtype == .int || a'.dtype == .int32 || (pythonIntegerLiteralValue? a).isSome then
      return ← again a (← `(tritonExpr| ($b:tritonExpr).to(tl.int32)))
  if let some (a2, b2) ← narrowBesideIntegerTensor env a b a' b' Bool.false then
    return ← again a2 b2
  -- Triton's result is unsigned when one branch is uint32 or uint64: a
  -- signed branch is converted.
  if let some (a2, b2) ← convertSignedBesideUnsigned env "tl.where" a b a' b' (minWidth := 8) then
    return ← again a2 b2
  -- An integer branch beside a Python float or an fp32 branch is converted
  -- to fp32, and the result is fp32.
  if ← integerBesideFP32 env a a' b b' then
    return ← again (← `(tritonExpr| ($a:tritonExpr).to(tl.float32))) b
  if ← integerBesideFP32 env b b' a a' then
    return ← again a (← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
  let a' ← antiquoteBesideNarrow b' a a'
  let b' ← antiquoteBesideNarrow a' b b'
  let a' ← pythonDoubleBeside64 b' a'
  let b' ← pythonDoubleBeside64 a' b'
  let b' ← literalInIntegerContext a'.dtype b b'
  let a' ← literalInIntegerContext b'.dtype a a'
  let (a', b') := if a'.dtype == b'.dtype then (a', b')
    else (a'.forgetStorageWidth, b'.forgetStorageWidth)
  -- Triton casts integer conditions to int1 with `value != 0`.
  -- Keep the original integer load and compare in its own dtype.
  let c' ← match c'.dtype with
    | .int | .int8 | .int32 => do
        ensureAlgorithmOnly "tl.where integer condition" c'
        let zero ← coerceShape (← `(Op.constInt 0)) SInfo.scalar c'.shape "tl.where integer condition"
        let (bc, _) ← broadcastTerm c'.shape c'.shape "tl.where integer condition"
        pure ⟨← `(Op.ne ComparableDType.int $bc $c'.term $zero),
          .bool, c'.shape, none, none⟩
    | .nat => do
        ensureAlgorithmOnly "tl.where integer condition" c'
        let zero ← coerceShape (← `(Op.constNat 0)) SInfo.scalar c'.shape "tl.where integer condition"
        let (bc, _) ← broadcastTerm c'.shape c'.shape "tl.where integer condition"
        pure ⟨← `(Op.ne ComparableDType.nat $bc $c'.term $zero),
          .bool, c'.shape, none, none⟩
    | _ => pure c'
  ensureDType .bool c'.dtype "tl.where condition"
  let expandNatToIntBranch (e : TSyntax `tritonExpr) (out : EOut) : MacroM EOut := do
    match methodCast? e with
    | some (_inner, dt) =>
        let dst ← expandDType dt
        if out.dtype == .nat && dst == .int then
          pure ⟨← `(Op.castNatToInt $out.term), .int, out.shape, none, none⟩
        else
          pure out
    | none => pure out
  let (a', b') ←
    if a'.dtype == b'.dtype then
      pure (a', b')
    else
      if a'.dtype == .nat && b'.dtype == .int then
        pure (⟨← `(Op.castNatToInt $a'.term), .int, a'.shape,
          a'.computeTerm, a'.computeDType?⟩, b')
      else if a'.dtype == .int && b'.dtype == .nat then
        pure (a', ⟨← `(Op.castNatToInt $b'.term), .int, b'.shape,
          b'.computeTerm, b'.computeDType?⟩)
      else do
        let aCast ← expandNatToIntBranch a a'
        let bCast ← expandNatToIntBranch b b'
        pure (aCast, bCast)
  let floating : DInfo → Bool
    | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => Bool.true
    | _ => Bool.false
  -- A literal branch takes the other branch's dtype, exactly as a literal
  -- operand of arithmetic does. Without this `tl.where(c, -float("inf"), x)` on a
  -- bfloat16 `x` would widen `x` and return an untyped tensor.
  -- Two Python literals: Triton builds an fp32 tensor when either is a float.
  let untypedLiteral (e : EOut) : Bool :=
    e.computeDType?.isNone && e.dtype == .real &&
      ((pythonDoubleMarker? e.term).isSome ||
        (match e.term with | `(Op.const $_) => Bool.true | _ => Bool.false))
  let rec floatLiteralSyntax : TSyntax `tritonExpr → Bool
    | `(tritonExpr| ($inner:tritonExpr)) => floatLiteralSyntax inner
    | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) => Bool.true
    | _ => Bool.false
  -- Two integer literals build an integer tensor (int32 in Triton).
  let rec intLiteralSyntax : TSyntax `tritonExpr → MacroM (Option (TSyntax `term))
    | `(tritonExpr| ($inner:tritonExpr)) => intLiteralSyntax inner
    | `(tritonExpr| $n:num) => do return some (← `(Op.constInt $n))
    | `(tritonExpr| -$n:num) => do return some (← `(Op.constInt (-($n : Int))))
    | _ => pure none
  let (a', b') ← if untypedLiteral a' && untypedLiteral b' then do
      match ← intLiteralSyntax a, ← intLiteralSyntax b with
      | some x, some y =>
          pure ((⟨x, .int, SInfo.scalar, none, none⟩ : EOut), (⟨y, .int, SInfo.scalar, none, none⟩ : EOut))
      | _, _ =>
          if floatLiteralSyntax a || floatLiteralSyntax b then
            pure (← scalarLiteralAt .fp32 a', ← scalarLiteralAt .fp32 b')
          else pure (a', b')
    else pure (a', b')
  let (a', b') ← if floating a'.dtype && floating b'.dtype then do
    let aa ← scalarLiteralAt b'.dtype a'
    let bb ← scalarLiteralAt a'.dtype b'
    coerceRealArithOperands "tl.where" aa bb
    else pure (a', b')
  if a'.dtype == .ptr || b'.dtype == .ptr then
    Macro.throwError "tl.where: the DSL does not choose between pointers; choose the offset, `p + tl.where(c, a, b)`"
  ensureSameDType a'.dtype b'.dtype "tl.where"
  let (_, valueShape) ← broadcastTerm a'.shape b'.shape "tl.where branches"
  let (_, target) ← broadcastTerm c'.shape valueShape "tl.where condition"
  let cTerm ← coerceShape c'.term c'.shape target "tl.where condition"
  let aTerm ← coerceShape a'.term a'.shape target "tl.where then-branch"
  let bTerm ← coerceShape b'.term b'.shape target "tl.where else-branch"
  let algTerm ← `(Op.where $cTerm $aTerm $bTerm)
  let (computeTerm, precision) ← floatingComputeArith? "tl.where" algTerm a' b'
  let out : EOut := ⟨algTerm, a'.dtype, target, computeTerm, precision⟩
  -- A choice between two Python floats is an fp32 value like any other one.
  if out.dtype == .fp32 then return { ← coerceFloatOperand .real out with computeDType? := some .fp32 }
  return out

partial def expandIteFromCond (env : Env) (c' : EOut)
    (x y : Operand) (static : Bool := Bool.false) : MacroM EOut := do
  -- Two Python floats under a runtime condition are two fp32 constants in
  -- Triton, and the result is an fp32 value.
  let literalBranches := floatLiteralSyntax x.stx && floatLiteralSyntax y.stx
  let x ← if literalBranches then x.rewrite expandExpr env (← fp32AssignedLiteral x.stx) else pure x
  let y ← if literalBranches then y.rewrite expandExpr env (← fp32AssignedLiteral y.stx) else pure y
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  let b' ← literalInIntegerContext a'.dtype b b'
  let a' ← literalInIntegerContext b'.dtype a a'
  let (a', b') := if a'.dtype == b'.dtype then (a', b')
    else (a'.forgetStorageWidth, b'.forgetStorageWidth)
  ensureDType .bool c'.dtype "conditional expression condition"
  ensureShape SInfo.scalar c'.shape "conditional expression condition"
  let expandNatToIntBranch (e : TSyntax `tritonExpr) (out : EOut) : MacroM EOut := do
    match methodCast? e with
    | some (_inner, dt) =>
        let dst ← expandDType dt
        if out.dtype == .nat && dst == .int then
          pure ⟨← `(Op.castNatToInt $out.term), .int, out.shape, none, none⟩
        else
          pure out
    | none => pure out
  let (a', b') ←
    if a'.dtype == b'.dtype then
      pure (a', b')
    else
      if a'.dtype == .nat && b'.dtype == .int then
        pure (⟨← `(Op.castNatToInt $a'.term), .int, a'.shape,
          a'.computeTerm, a'.computeDType?⟩, b')
      else if a'.dtype == .int && b'.dtype == .nat then
        pure (a', ⟨← `(Op.castNatToInt $b'.term), .int, b'.shape,
          b'.computeTerm, b'.computeDType?⟩)
      else do
        let aCast ← expandNatToIntBranch a a'
        let bCast ← expandNatToIntBranch b b'
        pure (aCast, bCast)
  if static && storageCarrier a'.dtype != storageCarrier b'.dtype then
    let shown (e : TSyntax `tritonExpr) (out : EOut) : String :=
      if (pythonIntegerLiteralValue? e).isSome then "an integer" else out.dtype.shown
    Macro.throwError s!"conditional expression: one value is {shown a a'} and the other {shown b b'}. Triton \
      compiles only the one that the constexprs choose, and the DSL needs one type for every value of them; convert one of them"
  ensureSameDType a'.dtype b'.dtype "conditional expression"
  let (_, target) ← broadcastTerm a'.shape b'.shape "conditional expression branches"
  let aTerm ← coerceShape a'.term a'.shape target "conditional expression then-branch"
  let bTerm ← coerceShape b'.term b'.shape target "conditional expression else-branch"
  -- The branches are computed at their own precision, as in `tl.where`.
  let algTerm ← `(Op.ite $c'.term $aTerm $bTerm)
  let (computeTerm, precision) ← floatingComputeArith? "conditional expression" algTerm a' b'
  if literalBranches && a'.dtype == .real && precision.isNone then
    return ⟨algTerm, a'.dtype, target, none, some .fp32⟩
  pure ⟨algTerm, a'.dtype, target, computeTerm, precision⟩

partial def staticBoolCond? (env : Env) (cond : TSyntax `tritonExpr) : Bool :=
  match cond with
  | `(tritonExpr| $a:ident == $_:str) =>
      !env.any (fun entry => entry.1 == a.getId.toString)
  | `(tritonExpr| $a:ident != $_:str) =>
      !env.any (fun entry => entry.1 == a.getId.toString)
  | `(tritonExpr| $b:ident) =>
      !env.any (fun entry => entry.1 == b.getId.toString)
  | `(tritonExpr| not $e:tritonExpr) =>
      staticBoolCond? env e
  | _ => Bool.false

/-- An operand of `not`, `and` or `or` in a condition. Python asks an integer
that it knows whether it is zero. A constexpr name that is no integer is a
Bool and stays as it is. -/
partial def conditionOperand (env : Env) (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  match e with
  | `(tritonExpr| ($e:tritonExpr)) => let e ← conditionOperand env e; return ← `(tritonExpr| ($e:tritonExpr))
  | `(tritonExpr| $i:ident) =>
      let name := i.getId.toString
      if !(env.any (·.1 == name) || env.integerConstants.contains name) then return e
  | `(tritonExpr| $(($_:term : Bool))) => return e
  | _ => pure ()
  if namedPythonInteger env e || pythonExpression env e || (pythonIntegerLiteralValue? e).isSome then
    return ← `(tritonExpr| ($e != 0))
  match e with
  | `(tritonExpr| not $e:tritonExpr) => let e ← conditionOperand env e; `(tritonExpr| not $e:tritonExpr)
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      let a ← conditionOperand env a; let b ← conditionOperand env b; `(tritonExpr| $a and $b)
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      let a ← conditionOperand env a; let b ← conditionOperand env b; `(tritonExpr| $a or $b)
  | _ => return e

partial def expandBoolCondition (env : Env) (cond : TSyntax `tritonExpr) :
    MacroM EOut := do
  -- A numeric scalar used as a condition is compared with zero: Triton 3.7.1
  -- emits `cmpi ne` against 0 for an integer and `cmpf une` against 0.0 for a
  -- float.
  let truthValue (cond : TSyntax `tritonExpr) : MacroM EOut := do
    let value ← expandExpr env cond
    let scalar := match value.shape with
      | .dims [] => Bool.true
      | _ => Bool.false
    if !scalar then return value
    match value.dtype with
    | .nat | .int | .int32 | .int8 => expandExpr env (← `(tritonExpr| ($cond) != 0))
    | .real | .fp32 | .fp16 | .bf16 => expandExpr env (← `(tritonExpr| ($cond) != 0.0))
    | _ => return value
  match cond with
  | `(tritonExpr| $a:ident == $b:str) =>
      if env.any (fun entry => entry.1 == a.getId.toString) then
        expandExpr env cond
      else
        let lhs : TSyntax `term := ⟨a.raw⟩
        let rhs : TSyntax `term := ⟨b.raw⟩
        pure ⟨← `(Op.constBool ($lhs == $rhs)), .bool, SInfo.scalar, none, none⟩
  | `(tritonExpr| $a:ident != $b:str) =>
      if env.any (fun entry => entry.1 == a.getId.toString) then
        expandExpr env cond
      else
        let lhs : TSyntax `term := ⟨a.raw⟩
        let rhs : TSyntax `term := ⟨b.raw⟩
        pure ⟨← `(Op.constBool ($lhs != $rhs)), .bool, SInfo.scalar, none, none⟩
  | `(tritonExpr| $b:ident) =>
      -- A constexpr integer is compared with zero, as Python does.
      if env.any (·.1 == b.getId.toString) || env.integerConstants.contains b.getId.toString then
        truthValue cond
      else
        let boolTerm : TSyntax `term := ⟨b.raw⟩
        pure ⟨← `(Op.constBool $boolTerm), .bool, SInfo.scalar, none, none⟩
  | `(tritonExpr| not $e:tritonExpr) =>
      if staticBoolCond? env e then
        let e' ← expandBoolCondition env e
        pure ⟨← `(Op.boolNot $e'.term), .bool, SInfo.scalar, none, none⟩
      else truthValue (← conditionOperand env cond)
  | `(tritonExpr| $_:tritonExpr and $_:tritonExpr) | `(tritonExpr| $_:tritonExpr or $_:tritonExpr) => do
      truthValue (← conditionOperand env cond)
  | _ =>
      truthValue cond

/-- `markUndecidedVariable` for each of `names`. -/
partial def markUndecidedVariables (condition : TSyntax `tritonExpr) (thenEnv elseEnv : Env) (names : List String) (env : Env) : Env :=
  let (condition, negated) := Constants.testOf condition
  let (first, second) := if negated then (elseEnv, thenEnv) else (thenEnv, elseEnv)
  names.foldl (init := env) fun env name => markUndecidedVariable condition.raw first second name env

/-- The environment after an `if` whose condition is a runtime value.

Triton 3.7.1 requires a variable assigned in a branch to have one type on
both paths: the other branch's assignment, or the value from before the `if`
when the other branch leaves it alone. A variable that exists before the `if`
keeps its type there on both paths, even when the two branches agree on
another one (`initial value for a is of type fp32, but the then block
redefines it as fp16`). A mismatch is a compile error, and the type includes
the floating precision, which the DSL records beside the `.real` register of
fp32 and fp64 values. A variable that exists on one path only is undefined
after the `if`. -/
partial def joinRuntimeBranchEnv (ctx : String) (base thenEnv elseEnv : Env)
    (condition? : Option (TSyntax `tritonExpr) := none) : MacroM Env := do
  let constant := condition?.isSome
  let thenNew := thenEnv.since base
  let elseNew := elseEnv.since base
  let names := (boundNames (thenNew ++ elseNew)).eraseDups
  -- The value of a conditional expression that runs an atomic is a variable of
  -- `PythonReader`; its two types are compared like those of any other.
  let isInternal (name : String) : Bool :=
    !isAuthorVariable name && !name.startsWith "__atomic_value_"
  let shown (name : String) : String :=
    if name.startsWith "__atomic_value_" then "a conditional expression or an `and` or `or` with an atomic"
    else variableShown name
  -- Of an `if` whose condition Triton knows it compiles the selected path only.
  let verdict := if constant then
      "Triton compiles only the path that the condition selects; the DSL does not evaluate this condition \
        when the kernel is written and needs one type on both paths"
    else "Triton rejects that"
  -- A variable whose type a compile-time condition decides: the paths join for each
  -- value of that condition.
  unless constant do
    let decides := names.findSome? fun (name : String) =>
      if (base.any (·.1 == name)) || (thenNew.any (·.1 == name) && elseNew.any (·.1 == name)) then
        [thenEnv, elseEnv].findSome? fun env =>
          if undecidedVariable env name then undecidedCondition? env name else none
      else none
    if let some decides := decides then
      let part := decidedPart decides [thenEnv, elseEnv]
      let (thenOwn, elseOwn) := (part Bool.true base thenEnv, part Bool.true base elseEnv)
      let (first, second) ← onEachPath decides fun holds => do
        let base := resolvePath decides holds base
        let after ← joinRuntimeBranchEnv ctx base (resolvePath decides holds thenOwn) (resolvePath decides holds elseOwn)
        return after.since base
      let own ← joinRuntimeBranchEnv ctx base (base.prepend first) (base.prepend second) (some ⟨decides⟩)
      let others ← joinRuntimeBranchEnv ctx base (part Bool.false base thenEnv) (part Bool.false base elseEnv)
      return own.prepend (others.since base)
  let mut dropped : List String := []
  let mut joined : List String := []
  let mut integerJoined : List String := []
  let perProgram := if constant then pointersThatDiffer base thenEnv elseEnv else []
  let mut undecided : List String := if !constant then [] else
    (finishedIndices (thenNew ++ elseNew)).filter fun name =>
      !names.contains name && mayBeUndecided name && leavesUndecidedVariable thenEnv elseEnv name
  for name in names do
    if undecidedVariable thenEnv name || undecidedVariable elseEnv name ||
        (constant && mayBeUndecided name && leavesUndecidedVariable thenEnv elseEnv name) then
      if constant then
        if leavesUndecidedVariable thenEnv elseEnv name then undecided := name :: undecided
      -- Under a tensor condition Triton compares the types where the paths join.
      else if (base.any (·.1 == name)) || (thenNew.any (·.1 == name) && elseNew.any (·.1 == name)) then
        Macro.throwError (ctx ++ ": a compile-time condition inside this `if` gives " ++ shown name ++ " values of \
          different types, and the DSL needs one type where the paths of this `if` join. Convert them explicitly")
      else dropped := name :: dropped
      continue
    -- The type of a pointer includes its element type.
    unless constant do
      if let (some a, some b) := (pointerType? thenEnv name, pointerType? elseEnv name) then
        -- The address of an atomic is held just before it, and nothing reads
        -- the name after the `if`: each path has a pointer of its own.
        if name.startsWith atomicPointerPrefix then
          dropped := name :: dropped
          continue
        unless a == b do
          Macro.throwError (ctx ++ ": `" ++ name ++ "` is " ++ shownPointerType a ++
            " on one path through this `if` and " ++ shownPointerType b ++ " on the other; Triton rejects that")
        if let some before := pointerType? base name then
          unless before == a do
            Macro.throwError (ctx ++ ": `" ++ name ++ "` is " ++ shownPointerType before ++
              " before this `if` and " ++ shownPointerType a ++ " after it; Triton rejects that")
    -- Such a variable is assigned on both paths and has no earlier value.
    let base := if name.startsWith "__atomic_value_" then {} else base
    -- Triton 3.7.1 makes a Python integer int32 where the paths join, so a
    -- float on the other path is a type mismatch.
    if (envIsPythonInteger thenEnv name && envIsFloatingValue elseEnv name) ||
        (envIsPythonInteger elseEnv name && envIsFloatingValue thenEnv name) then
      Macro.throwError (ctx ++ ": " ++ shown name ++ " is an integer literal on one path through this `if` and a float on the other; " ++
        (if constant then verdict else "Triton makes the literal int32 and rejects that") ++ ". Write the literal as a float")
    if !constant && !isInternal name && envIsPythonInteger base name &&
        envIsFloatingValue thenEnv name && envIsFloatingValue elseEnv name then
      Macro.throwError (ctx ++ ": " ++ shown name ++ " is an integer literal before this `if` and a float after it; \
        Triton makes the literal int32 and rejects that. Write the literal as a float")
    let mismatch : MacroM Unit :=
      Macro.throwError (ctx ++ ": " ++ shown name ++ " has a different type or shape on the two paths through this `if`; " ++ verdict ++ ". Give it one type, for example with an explicit conversion")
    match thenEnv.find? (fun entry => entry.1 == name), elseEnv.find? (fun entry => entry.1 == name) with
    | some thenEntry@(_, td, ts, tc), some elseEntry@(_, ed, es, ec) =>
        -- The registers of a signed and an unsigned integer can be the same.
        unless isInternal name do
          if integerSignsDiffer [base, thenEnv, elseEnv] name then
            Macro.throwError (ctx ++ ": " ++ shown name ++ " is an integer of one type on one path through this `if` and of another type on the other; " ++ verdict ++ ". Convert one of them explicitly")
        -- A variable assigned an integer literal is an int32 tensor. Under a
        -- compile-time condition only one path exists.
        let widthOf (env : Env) : Option Nat :=
          if constant then envSignedWidth? env name else (variableIntegerType? env name).map (·.2)
        let widths := ([thenEnv, elseEnv] ++ if constant then [] else [base]).filterMap widthOf
        let widthsDiffer := widths.eraseDups.length > 1
        if widthsDiffer && storageCarrier td == .int && storageCarrier ed == .int &&
            !isInternal name then
          Macro.throwError (ctx ++ ": " ++ shown name ++ " is an integer of one width on one path through this `if` and of another width on the other; " ++ verdict ++ ". Convert one of them explicitly")
        else if td == ed && ts.sameLengths es then
          if tc == ec then pure ()
          else if td == .real &&
              ((tc == none && ec == some .fp32) || (tc == some .fp32 && ec == none)) then
            joined := name :: joined
          else if isInternal name then dropped := name :: dropped
          -- A path whose value has no recorded precision is
          -- not known to differ; the binding before the `if` stays.
          -- The compute tag of another dtype is not part of its Triton type.
          else if td != .real || tc.isNone || ec.isNone then dropped := name :: dropped
          -- fp32 and fp64 values share the `.real` register: their recorded
          -- precisions are the difference between their Triton types.
          else mismatch
        -- An internal name that only the branches bind is undefined after
        -- the `if`. One bound before the `if` would be read from its old
        -- register there, so it is compared like any other variable.
        else if isInternal name && !base.any (fun entry => entry.1 == name) then
          dropped := name :: dropped
        -- An integer literal on one path is int32 where the paths join, so
        -- an int32 tensor on the other path is the same type.
        else if ts.sameLengths es && ((td == .int32 && ed == .int && envIsPythonInteger elseEnv name) ||
            (td == .int && ed == .int32 && envIsPythonInteger thenEnv name)) then
          integerJoined := name :: integerJoined
        -- `.int8` and `.int32` record the storage a value was read from, and
        -- arithmetic drops the tag: `x` and `x + 1` have one Triton type.
        -- The widths are compared when both are known, as in a loop.
        else if ts.sameLengths es && storageCarrier td == .int && storageCarrier ed == .int &&
            (match envSignedWidth? thenEnv name, envSignedWidth? elseEnv name with
              | some a, some b => a == b
              | _, _ => Bool.true) then
          integerJoined := name :: integerJoined
        else
          Macro.throwError (ctx ++ ": " ++ shown name ++ " has a different type or shape on the two paths through this `if`; " ++ verdict ++ ". Give it one type, for example with an explicit conversion")
        -- A variable bound before the `if` has that type on both paths.
        -- A literal before the `if` is compared above, and the integer widths
        -- are joined below.
        -- Of a compile-time condition only the types after it count.
        if !constant && !isInternal name && !envIsPythonInteger base name then
          if let some before := base.find? (fun entry => entry.1 == name) then
            if entryIsFloating before || entryIsFloating thenEntry || entryIsFloating elseEntry then
              for (path, label) in [(thenEntry, "then"), (elseEntry, "else")] do
                unless bindingTypesAgree before path do
                  Macro.throwError (ctx ++ ": " ++ shown name ++ " has one type or shape before this `if` and its " ++ label ++ " path gives it another; " ++
                    "Triton rejects that even when both paths agree. Give it one type, for example with an explicit conversion")
    | _, _ => dropped := name :: dropped
  let kept (entry : Entry) : Bool :=
    !dropped.contains entry.1.name &&
      -- What a variable is a copy of may differ between the paths.
      !(entry.1.note matches .copy _) &&
      -- A name that one path defines is undefined after the `if`.
      !(entry.1.note matches .loopIndexKind _)
  let adjust (entry : Entry) : Entry :=
    if !entry.1.isRegister then entry
    else if joined.contains entry.1.name then (entry.1, entry.2.1, entry.2.2.1, some .fp32)
    else if integerJoined.contains entry.1.name then (entry.1, .int, entry.2.2.1, none)
    else entry
  let elseOnly := elseNew.filter fun entry =>
    kept entry && !(thenNew.any fun t => t.1 == entry.1) &&
      (entry.1.note == .finishedLoopIndex || (entry.1.isRegister && joined.contains entry.1.name))
  -- A literal assigned on one path is not the variable's value after the `if`.
  let after := base.prepend (suspendPythonIntegers ((thenNew.filter kept).map adjust ++ elseOnly.map adjust))
  let after := match condition? with
    | some condition => markUndecidedVariables condition thenEnv elseEnv undecided after
    | none => after
  return perProgram.foldl (init := after) fun env name =>
    insertNote (.pointer .perProgram) name env

/-- The variables that are a natural int32 value (`tl.program_id`, an integer
argument, a `tl.arange` tile) on one path through an `if` and a signed int32
value on the other: an integer literal, which Triton 3.7.1 makes int32 where
the paths join, or a computed int32 value. Both are int32 in Triton. -/
partial def naturalBesideSignedNames (base branchEnv otherEnv : Env) : List String :=
  ((boundNames (branchEnv.since base)).filterMap fun (name : String) =>
    -- Only the binding that leaves the branch is compared.
    match branchEnv.find? (fun binding => binding.1 == name) with
      | some (_, .nat, shape, _) =>
          if (variableIntegerType? branchEnv name).any (!·.1) then none
          else match otherEnv.find? (fun other => other.1 == name) with
            | some (_, .int, otherShape, _) =>
                if envIsPythonInteger otherEnv name then
                  if shape.eq SInfo.scalar then some name else none
                else if shape.sameLengths otherShape && (envSignedWidth? otherEnv name).all (· == 32) then some name
                else none
            | some (_, .int32, otherShape, _) => if shape.sameLengths otherShape then some name else none
            | _ => none
      | _ => none).eraseDups

/-- A variable that is a natural int32 value before a runtime `if`, that one
path assigns a signed int32 value and the other path leaves alone. Both are
int32 in Triton 3.7.1; the variable is converted before the `if`, so that
both paths and the statements after it read one register. -/
partial def branchSignedCarry? (base thenEnv elseEnv : Env) : Option String :=
  let assigned (e : Env) (name : String) : Bool := (e.since base).any (fun entry => entry.1 == name)
  let candidate (branch other : Env) : Option String :=
    (boundNames (branch.since base)).findSome? fun (name : String) =>
      match branch.find? (fun binding => binding.1 == name), base.find? (fun binding => binding.1 == name) with
        | some (_, dtype, shape, _), some (_, .nat, baseShape, _) =>
            if (dtype == .int || dtype == .int32) && shape.sameLengths baseShape && !assigned other name &&
                !(variableIntegerType? base name).any (!·.1) &&
                (envSignedWidth? branch name).all (· == 32) then some name
            else none
        | _, _ => none
  (candidate thenEnv elseEnv).orElse fun _ => candidate elseEnv thenEnv

/-- The assignments of `names` in `stmts`, at any depth, with their value
converted to int32; with `once`, only those that are not converted yet. -/
partial def convertAssignmentsToInt32 (env : Env) (names : List String) (stmts : List (TSyntax `tritonStmt))
    (once : Bool := Bool.false) : MacroM (List (TSyntax `tritonStmt)) :=
  -- Triton makes a Python integer a tensor of its own type first.
  let converted (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
    if unwrittenInteger env e then `(tritonExpr| tl.cast(tl.to_tensor($e), tl.int32)) else `(tritonExpr| tl.cast($e, tl.int32))
  stmts.mapM fun st => do
    let left (i : Ident) (e : TSyntax `tritonExpr) : Bool := names.contains i.getId.toString &&
      !(once && match e with
        | `(tritonExpr| tl.cast($_:tritonExpr, tl.int32)) => Bool.true
        | _ => Bool.false)
    -- The values of `a, b, … = x, y, …`, if one of them is converted.
    let several (targets : Array Ident) (values : Array (TSyntax `tritonExpr)) : MacroM (Option (Array (TSyntax `tritonExpr))) := do
      unless targets.size == values.size && (targets.zip values).any (fun (i, e) => left i e) do return none
      return some (← (targets.zip values).mapM fun (i, e) => if left i e then converted e else pure e)
    let raw ← st.raw.replaceM fun node => do
      match node with
      | `(tritonStmt| $i:ident = $e:tritonExpr) =>
          unless left i e do return none
          let e ← converted e
          return some (← `(tritonStmt| $i:ident = $e:tritonExpr)).raw
      | `(tritonStmt| $i:ident := $e:tritonExpr) =>
          unless left i e do return none
          let e ← converted e
          return some (← `(tritonStmt| $i:ident := $e:tritonExpr)).raw
      | `(tritonStmt| $a:ident, $b:ident $[, $as:ident]* = $x:tritonExpr, $y:tritonExpr $[, $ys:tritonExpr]*) =>
          let some values ← several (#[a, b] ++ as) (#[x, y] ++ ys) | return none
          let (x, y, ys) := (values[0]!, values[1]!, values.extract 2)
          return some (← `(tritonStmt| $a:ident, $b:ident $[, $as:ident]* = $x:tritonExpr, $y:tritonExpr $[, $ys:tritonExpr]*)).raw
      | `(tritonStmt| $a:ident, $b:ident $[, $as:ident]* := $x:tritonExpr, $y:tritonExpr $[, $ys:tritonExpr]*) =>
          let some values ← several (#[a, b] ++ as) (#[x, y] ++ ys) | return none
          let (x, y, ys) := (values[0]!, values[1]!, values.extract 2)
          return some (← `(tritonStmt| $a:ident, $b:ident $[, $as:ident]* := $x:tritonExpr, $y:tritonExpr $[, $ys:tritonExpr]*)).raw
      | _ => return none
    return ⟨raw⟩

/-- A variable that enters a loop and is assigned in its body keeps one type.

Triton 3.7.1 rejects a loop-carried variable whose dtype, shape or floating
precision changes in the body of a `range` or `while` loop: fp32 and fp64 are
different types there although they share the DSL's `.real` register. A
`tl.static_range` loop is unrolled there and may change the type, but the DSL
keeps it as a loop over typed registers, where the next iteration would read
the register of the old type and the statements after the loop would read the
type it had before the loop. `expandStmts` expands such a loop iteration by
iteration when its count is a literal.

`index?` is the index of this loop. Each iteration binds it anew, so the body may
leave it with any type and in any register (`_find_carries` of Triton leaves it
out). A loop inside this one carries it like any other variable. -/
partial def checkLoopCarried (index? : Option String) (entry exit : Env) : MacroM Unit := do
  let assigned := (exit.since entry).filter fun fact => !(fact.1.isRegister && index? == some fact.1.name)
  let names := (boundNames assigned).eraseDups
  -- Triton 3.7.1 makes a Python integer that a `range` loop carries int32,
  -- and rejects a body that assigns it a float. A `tl.static_range` loop is
  -- unrolled and accepts it.
  let staticRange := entry.entries.head?.any (·.1.note matches .pythonIndex ..)
  -- An index that the body reads only where it is assigned in the same iteration.
  let unread (name : String) : Bool := assigned.any (·.1 == { name, note := .restartedIndex })
  let carried := (boundNames assigned).filter fun (name : String) =>
    entry.any (·.1 == name) && !unread name
  let decides := carried.findSome? fun (name : String) => [entry, exit].findSome? fun env =>
    if undecidedVariable env name then undecidedCondition? env name else none
  if let some decides := decides then
    discard <| onEachPath decides fun holds =>
      checkLoopCarried index? (resolvePath decides holds entry)
        (resolvePath decides holds (decidedPart decides [entry, exit] Bool.true entry exit))
    return ← checkLoopCarried index? entry (decidedPart decides [entry, exit] Bool.false entry exit)
  for name in carried do
    if undecidedVariable exit name then
      Macro.throwError ("loop: " ++ variableShown name ++ " has a value before the loop, and a compile-time condition \
        in the body gives it values of different types; the DSL needs one type there. Convert them explicitly")
  unless staticRange do
    for name in names do
      if envIsPythonInteger entry name && envIsFloatingValue exit name then
        Macro.throwError ("loop: " ++ variableShown name ++ " is an integer literal before the loop and the body assigns it a float; Triton makes the literal int32 and rejects that. Write the literal as a float")
    for name in names.filter isAuthorVariable do
      if integerSignsDiffer [entry, exit] name then
          Macro.throwError ("loop: " ++ variableShown name ++ " enters the loop as an integer of one type and the body assigns it another; Triton rejects that. Convert it explicitly")
  for name in names do
    if let (some before, some after) := (pointerType? entry name, pointerType? exit name) then
      unless before == after && after != .perProgram do
        Macro.throwError ("loop: " ++ variableShown name ++ " is " ++ shownPointerType before ++
          " before the loop and " ++ shownPointerType after ++ " after its body; Triton rejects that in a \
          `range` or `while` loop, and a `tl.static_range` loop that does it is expanded only when its count \
          is a literal")
  -- A pointer that an inner loop lost has the mark alone.
  for name in (assigned.filterMap fun entry =>
      if entry.1.isRegister || entry.1.note == .lostBlockPointer then some entry.1.name else none).eraseDups do
    if envIsLostBlockPointer exit name && !envIsLostBlockPointer entry name &&
        entry.any fun before => before.1 == name && before.2.1 == .blockPtr then
      throw (Macro.Exception.error Syntax.missing (loopLostPointerPrefix ++ name))
  -- Only the binding that leaves the body is carried to the next iteration.
  let mut seen : List String := []
  for binding in assigned do
    let name := binding.1.name
    if !binding.1.isRegister || seen.contains name || unread name then continue
    seen := name :: seen
    -- An internal name (the local of an inlined helper, for example) that
    -- enters the loop is carried like any other variable: left alone, the
    -- next iteration would read the register of its old type.
    if (name.splitOn ": ").length == 1 then
      match entry.find? (fun e => e.1 == name) with
      | some before =>
          -- `.int8` and `.int32` record the storage a value was read from;
          -- arithmetic on it drops the tag and keeps the Triton type.
          let carrier : DInfo → DInfo
            | .int8 | .int32 => .int
            | other => other
          let lift (e : Entry) : Entry :=
            (e.1, carrier e.2.1, e.2.2.1, e.2.2.2)
          -- Triton compares the types: int32 and int64 differ. The widths
          -- are compared when both are known. A variable that holds an
          -- integer literal has the type the literal gets as a tensor.
          -- The element types of pointers are compared above.
          let sameWidth := before.2.1 == .ptr || match variableIntegerType? entry name, variableIntegerType? exit name with
            | some (_, before), some (_, after) => before == after
            | _, _ => Bool.true
          -- Both are one Triton integer type; only the register differs.
          if carrier before.2.1 == .nat && carrier binding.2.1 == .int && sameWidth &&
              bindingTypesAgree (lift (before.1, .int, before.2.2.1, before.2.2.2)) (lift binding) then
            throw (Macro.Exception.error Syntax.missing (loopSignedCarryPrefix ++ name))
          if carrier before.2.1 == .int && carrier binding.2.1 == .nat && sameWidth &&
              (variableIntegerType? exit name).any (·.1) &&
              bindingTypesAgree (lift before) (lift (binding.1, .int, binding.2.2.1, binding.2.2.2)) then
            throw (Macro.Exception.error Syntax.missing (loopNaturalValuePrefix ++ name))
          unless carrier binding.2.1 == carrier before.2.1 && sameWidth &&
              bindingTypesAgree (lift before) (lift binding) do
            Macro.throwError ("loop: " ++ variableShown name ++ " enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal of at most 64. Give it one type before the loop")
      | none => pure ()

/-- `z = z0` at the end of a loop body, where `z0` holds the value of `z` before
the loop (`LoopCarries`): the body leaves `z` with the type it had there. -/
partial def checkRestored (env : Env) (st : TSyntax `tritonStmt) : MacroM Unit := do
  let `(tritonStmt| $variable':ident = $first:ident) := st | return
  let (name, first) := (variable'.getId.toString, first.getId.toString)
  unless first.startsWith RangeForms.loopEntryPrefix do return
  let entry := { env with entries := env.entries.filterMap fun (key, fact) =>
    if key.name == first then some ({ key with name }, fact) else none }
  let own := env.entries.filter (·.1.name == name)
  try checkLoopCarried none entry (entry.prepend own)
  catch
    -- The register that holds one Triton type may differ.
    | .error at' message => unless message.startsWith "__loop_" do throw (.error at' message)
    | other => throw other

private partial def staticBoolAtom? (env : Env) (cond : TSyntax `tritonExpr) :
    Option ((Name × Option String) × Bool) :=
  match cond with
  | `(tritonExpr| $a:ident == $b:str) =>
      if env.any (fun entry => entry.1 == a.getId.toString) then none
      else some ((a.getId, some b.getString), Bool.true)
  | `(tritonExpr| $a:ident != $b:str) =>
      if env.any (fun entry => entry.1 == a.getId.toString) then none
      else some ((a.getId, some b.getString), Bool.false)
  | `(tritonExpr| $b:ident) =>
      if env.any (fun entry => entry.1 == b.getId.toString) then none
      else some ((b.getId, none), Bool.true)
  | `(tritonExpr| not $e:tritonExpr) =>
      (staticBoolAtom? env e).map (fun (atom, positive) => (atom, !positive))
  | _ => none

partial def knownStaticBool? (env : Env) (facts : StaticBoolFacts)
    (cond : TSyntax `tritonExpr) : Option Bool := do
  let (atom, positive) ← staticBoolAtom? env cond
  let (_, value) ← facts.find? (fun fact => fact.1 == atom)
  pure (value == positive)

partial def withStaticBool (env : Env) (facts : StaticBoolFacts)
    (cond : TSyntax `tritonExpr) (value : Bool) : StaticBoolFacts :=
  match staticBoolAtom? env cond with
  | some (atom, positive) => (atom, value == positive) :: facts
  | none => facts

partial def mergeStaticBranchEnv (condition : TSyntax `tritonExpr) (base thenEnv elseEnv : Env) : Env :=
  -- Retain rebinding history as well as newly introduced names. An enclosing
  -- constexpr branch must see a nested dtype change even when the name was
  -- already present before either branch. Divergent continuations are expanded
  -- separately by `expandStmts`, so this is not a runtime dtype join.
  let new := thenEnv.since base ++ elseEnv.since base
  let merged := base.prepend new
  let assigned := (boundNames new ++ finishedIndices new).eraseDups.filter mayBeUndecided
  let merged := markUndecidedVariables condition thenEnv elseEnv
    (assigned.filter (leavesUndecidedVariable thenEnv elseEnv)) merged
  -- A pointer to another type on each path has a type per program.
  (pointersThatDiffer base thenEnv elseEnv).foldl (init := merged) fun env name =>
    insertNote (.pointer .perProgram) name env

private partial def sameBranchBindingType
    (a b : Entry) : Bool :=
  let (_, ad, ash, ac) := a
  let (_, bd, bsh, bc) := b
  a.1 == b.1 && ad == bd && ash.sameLengths bsh &&
    (ac == bc || (ad == .real &&
      ((ac == none && bc == some .fp32) || (ac == some .fp32 && bc == none))))

partial def staticBranchChangesType (base thenEnv elseEnv : Env) : Bool :=
  let bindings := thenEnv.since base ++ elseEnv.since base
  (bindings.any fun binding =>
    (match base.find? (fun old => old.1.sameKind binding.1) with
     | some old => !sameBranchBindingType old binding
     | none => Bool.false) ||
    bindings.any (fun other => other.1.sameKind binding.1 &&
      !sameBranchBindingType binding other)) || !(pointersThatDiffer base thenEnv elseEnv).isEmpty

/-- Intermediate assignments within a straight-line arm are not alternative
exit types. For arms containing control flow we retain the conservative history:
it can encode distinct types at the exits of nested constexpr branches. -/
partial def staticBranchExitEnv (base branch : Env)
    (stmts : List (TSyntax `tritonStmt)) : Env :=
  let linear := stmts.all fun st => match st with
    | `(tritonStmt| $_:ident = $_:tritonExpr) => Bool.true
    | `(tritonStmt| $_:ident := $_:tritonExpr) => Bool.true
    | _ => Bool.false
  if !linear then branch else
    let rec latest : List Entry → List Entry
      | [] => []
      | binding :: rest => binding :: latest (rest.filter (fun other => !other.1.sameKind binding.1))
    base.prepend (latest (branch.since base))

partial def natOffsetsWithBaseAdd (env : Env) (ctx : String)
    (offsets strides : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `term × Option (TSyntax `term)) := do
  unless offsets.size == strides.size do
    Macro.throwError (ctx ++ ": offsets and strides must have the same rank")
  let mut staticOffsets : Array (TSyntax `term) := #[]
  let mut dynamicAdds : Array (TSyntax `term) := #[]
  for i in [:offsets.size] do
    let off := offsets[i]!
    let strideTerm ← natDimTerm (ctx ++ " strides") strides[i]!
    match off with
    | `(tritonExpr| $n:num) =>
        staticOffsets := staticOffsets.push (⟨n.raw⟩ : TSyntax `term)
    | `(tritonExpr| $($t:term)) =>
        staticOffsets := staticOffsets.push (← `(($t : Nat)))
    | `(tritonExpr| $id:ident) =>
        if env.any (fun entry => entry.1 == id.getId.toString) then
          staticOffsets := staticOffsets.push (← `((0 : Nat)))
          let off' ← expandNatExpectedExpr env off
          ensureShape SInfo.scalar off'.shape (ctx ++ " offsets")
          dynamicAdds := dynamicAdds.push
            (← `(Op.mul NumericDType.nat Broadcast.nil $off'.term (Op.constNat $strideTerm)))
        else
          let t : TSyntax `term := ⟨id.raw⟩
          staticOffsets := staticOffsets.push (← `(($t : Nat)))
    | _ =>
        staticOffsets := staticOffsets.push (← `((0 : Nat)))
        let off' ← expandNatExpectedExpr env off
        ensureShape SInfo.scalar off'.shape (ctx ++ " offsets")
        dynamicAdds := dynamicAdds.push
          (← `(Op.mul NumericDType.nat Broadcast.nil $off'.term (Op.constNat $strideTerm)))
  let rec listTerm : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List Nat))
    | d :: rest => do
        let tail ← listTerm rest
        `($d :: $tail)
  let rec sumOps : List (TSyntax `term) → MacroM (Option (TSyntax `term))
    | [] => pure none
    | [x] => pure (some x)
    | x :: xs => do
        match ← sumOps xs with
        | none => pure (some x)
        | some rest =>
            pure (some (← `(Op.add NumericDType.nat Broadcast.nil $x $rest)))
  pure (← listTerm staticOffsets.toList, ← sumOps dynamicAdds.toList)

/-- Preserve the static advance AST for constant coordinates; runtime
coordinates use signed scalar operations and retain lookup failure. -/
partial def blockPtrDeltas (env : Env) (offsets : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `term × TSyntax `term × Bool) := do
  let mut constants : Array (TSyntax `term) := #[]
  let mut ops : Array (TSyntax `term) := #[]
  let mut dynamic := Bool.false
  for off in offsets do
    -- An argument of the call is a tensor, whose type is checked.
    let argument? ← if (declaredCallWidth? off).isNone then pure none
      else blockPtrEntry env "tl.advance" Bool.false off (return Bool.true)
    if let some value := argument? then
      dynamic := Bool.true
      constants := constants.push (← `((0 : Int)))
      ops := ops.push value.term
      continue
    let staticTerm? ← match off with
      | `(tritonExpr| $n:num) =>
          discard <| blockPtrEntry env "tl.advance" Bool.false off (return Bool.true)
          pure (some (← `(($n : Int))))
      | `(tritonExpr| $(($t:term : Int))) => pure (some (← `(($t : Int))))
      | `(tritonExpr| $($t:term)) => pure (some (← `((($t : Nat) : Int))))
      | `(tritonExpr| $id:ident) =>
          if env.any (fun entry => entry.1 == id.getId.toString ||
              entry.1 == id.getId.eraseMacroScopes.toString) then pure none
          else
            let t : TSyntax `term := ⟨id.raw⟩
            pure (some (← `((($t : Nat) : Int))))
      | _ => pure none
    match staticTerm? with
    | some t =>
        constants := constants.push t
        ops := ops.push (← `(Op.constInt $t))
    | none =>
        dynamic := Bool.true
        constants := constants.push (← `((0 : Int)))
        let plain : MacroM Bool := try discard <| expandIntExpectedExpr env off; return Bool.true
          catch _ => return Bool.false
        let value ← match ← blockPtrEntry env "tl.advance" Bool.false off plain with
          | some typed => pure typed
          | none => expandIntExpectedExpr env off
        ensureShape SInfo.scalar value.shape "tl.advance offsets"
        ops := ops.push value.term
  let rec intList : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List Int))
    | x :: xs => do let tail ← intList xs; `($x :: $tail)
  let rec opList : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List (Op .int [])))
    | x :: xs => do let tail ← opList xs; `($x :: $tail)
  pure (← intList constants.toList, ← opList ops.toList, dynamic)

/-- One runtime entry of the offsets (`wide` false) or the strides of a block
pointer. Triton 3.7.1 takes a scalar integer: an offset of 32 bits, read
as int32, and a stride of any width, read as int64. The value at that type where
`plain` does not hold: the entry has no expansion as a coordinate of its own, or
is unsigned at the full width. -/
partial def blockPtrEntry (env : Env) (ctx : String) (wide : Bool) (entry : TSyntax `tritonExpr)
    (plain : MacroM Bool) : MacroM (Option EOut) := do
  let type? := integerType? env entry
  if let some value := writtenIntegerValue? entry then
    let bits := if wide then 63 else 31
    unless -(2 ^ bits : Int) ≤ value && value < 2 ^ bits do
      Macro.throwErrorAt entry (ctx ++ s!": {value} does not fit " ++ (if wide then "int64" else "int32") ++
        "; Triton rejects this")
  if certainPythonInteger env entry || indexExpression env entry then return none
  if wide && pythonBoolean env entry then
    Macro.throwErrorAt entry (ctx ++ ": a stride is an integer or a Bool tensor; Triton rejects a Python Bool. \
      Write an integer, such as `1 if … else 0`")
  let value ← expandExpr env entry
  if !wide && value.dtype == .bool then
    Macro.throwErrorAt entry (ctx ++ ": an offset is an integer; Triton rejects a Bool. Convert it with .to(tl.int32)")
  unless [DInfo.nat, .int, .int8, .int32, .bool].contains value.dtype && !boolLiteralSyntax env entry do
    Macro.throwErrorAt entry (ctx ++ ": an entry must be an integer; Triton rejects another")
  unless value.shape.eq SInfo.scalar do
    Macro.throwErrorAt entry (ctx ++ ": an entry must be a scalar; Triton rejects a tensor")
  let width := match type? with
    | some (.tensor _ width) => width
    | _ => 32
  if !wide && width != 32 then
    Macro.throwErrorAt entry (ctx ++ s!": an offset is an integer of 32 bits, and this one has {width}; Triton \
      rejects it. Convert it with .to(tl.int32)")
  let full := type? == some (.tensor Bool.false (if wide then 64 else 32))
  if !full then
    if ← plain then return none
  if wide then some <$> expandIntExpectedExpr env (← `(tritonExpr| tl.cast($entry:tritonExpr, tl.int64)))
  else some <$> expandIntExpectedExpr env (← `(tritonExpr| tl.cast($entry:tritonExpr, tl.int32)))

partial def natBlockPtrOffsets (env : Env) (ctx : String) (wide : Bool)
    (offsets : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `term × TSyntax `term × Bool × TSyntax `term × Bool) := do
  let signedNames := boundNames <| env.entries.filter fun entry =>
    entry.2.1 == DInfo.int || entry.2.1 == DInfo.int8 || entry.2.1 == DInfo.int32
  -- A coordinate is a natural or a signed scalar; a signed one keeps its sign,
  -- as Triton's does.
  -- A coordinate with a subtraction or a negation in it may be negative: it is
  -- signed, as Triton's int32 coordinate is, and is not required to stay at
  -- or above zero.
  let negated := fun (off : TSyntax `tritonExpr) =>
    (off.raw.find? fun node => match node with
      | .atom _ value => value.trimAscii.toString == "-"
      | _ => Bool.false).isSome
  let expandOffset (off : TSyntax `tritonExpr) : MacroM (EOut × Bool) := do
    let signedConstant := (off.raw.find? fun node => match (⟨node⟩ : TSyntax `tritonExpr) with
      | `(tritonExpr| $(($_:term : Int))) => Bool.true
      | _ => Bool.false).isSome
    let coordinate : MacroM (EOut × Bool) := do
      if negated off || signedConstant || Inference.isSignedExpr signedNames off then
        return (← expandIntExpectedExpr env off, Bool.true)
      let value ← expandNatExpectedExpr env off
      if value.dtype == .nat then return (value, Bool.false)
      return (← expandIntExpectedExpr env off, Bool.true)
    let plain : MacroM Bool := try discard coordinate; return Bool.true catch _ => return Bool.false
    if let some typed ← blockPtrEntry env ctx wide off plain then return (typed, Bool.true)
    coordinate
  let mut staticOffsets : Array (TSyntax `term) := #[]
  let mut offsetOps : Array (TSyntax `term) := #[]
  let mut intOps : Array (TSyntax `term) := #[]
  let mut hasDynamic := Bool.false
  let mut hasSigned := Bool.false
  for off in offsets do
    -- A constexpr of type `Int` keeps its sign: the last case reads it.
    let off ← match off with
      | `(tritonExpr| $(($_:term : Int))) => `(tritonExpr| ($off:tritonExpr))
      | _ => pure off
    match off with
    | `(tritonExpr| $n:num) =>
        discard <| blockPtrEntry env ctx wide off (return Bool.true)
        staticOffsets := staticOffsets.push (⟨n.raw⟩ : TSyntax `term)
        offsetOps := offsetOps.push (← `(Op.constNat $n))
        intOps := intOps.push (← `(Op.castNatToInt (Op.constNat $n)))
    | `(tritonExpr| $($t:term)) =>
        staticOffsets := staticOffsets.push (← `(($t : Nat)))
        offsetOps := offsetOps.push (← `(Op.constNat ($t : Nat)))
        intOps := intOps.push (← `(Op.castNatToInt (Op.constNat ($t : Nat))))
    | `(tritonExpr| $id:ident) =>
        if env.any (fun entry => entry.1 == id.getId.toString) then
          hasDynamic := Bool.true
          staticOffsets := staticOffsets.push (← `((0 : Nat)))
          let (off', signed) ← expandOffset off
          ensureShape SInfo.scalar off'.shape (ctx ++ " offsets")
          if signed then
            hasSigned := Bool.true
            offsetOps := offsetOps.push (← `(Op.constNat 0))
            intOps := intOps.push off'.term
          else
            offsetOps := offsetOps.push off'.term
            intOps := intOps.push (← `(Op.castNatToInt $off'.term))
        else
          let t : TSyntax `term := ⟨id.raw⟩
          staticOffsets := staticOffsets.push (← `(($t : Nat)))
          offsetOps := offsetOps.push (← `(Op.constNat ($t : Nat)))
          intOps := intOps.push (← `(Op.castNatToInt (Op.constNat ($t : Nat))))
    | _ =>
        hasDynamic := Bool.true
        staticOffsets := staticOffsets.push (← `((0 : Nat)))
        let (off', signed) ← expandOffset off
        ensureShape SInfo.scalar off'.shape (ctx ++ " offsets")
        if signed then
          hasSigned := Bool.true
          offsetOps := offsetOps.push (← `(Op.constNat 0))
          intOps := intOps.push off'.term
        else
          offsetOps := offsetOps.push off'.term
          intOps := intOps.push (← `(Op.castNatToInt $off'.term))
  let rec natListTerm : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List Nat))
    | d :: rest => do
        let tail ← natListTerm rest
        `($d :: $tail)
  let rec opListTerm : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List (Op .nat [])))
    | d :: rest => do
        let tail ← opListTerm rest
        `($d :: $tail)
  let rec intListTerm : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List (Op .int [])))
    | d :: rest => do
        let tail ← intListTerm rest
        `($d :: $tail)
  pure (← natListTerm staticOffsets.toList, ← opListTerm offsetOps.toList, hasDynamic,
    ← intListTerm intOps.toList, hasSigned)

/-- The `shape=` of `tl.make_block_ptr`: natural numbers when every entry is a
compile-time one. With a runtime entry they are signed scalars instead, each
converted to int64 as Triton converts it. -/
partial def blockPtrParentShape (env : Env) (entries : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `term ⊕ TSyntax `term) := do
  let ctx := "tl.make_block_ptr shape"
  let isVariable (node : Syntax) : Bool := node.isIdent &&
    env.any fun entry => entry.1 == node.getId.toString || entry.1 == node.getId.eraseMacroScopes.toString
  let constant? (entry : TSyntax `tritonExpr) : MacroM (Option (TSyntax `term)) := do
    if (entry.raw.find? isVariable).isSome then return none
    try return some (← natDimTerm ctx entry)
    catch _ => return none
  let constants ← entries.mapM constant?
  if constants.all (·.isSome) then return .inl (← natListTerm ctx entries).1
  let mut shape ← `(([] : List (Op .int [])))
  for (entry, constant) in (entries.zip constants).reverse do
    let extent ← match constant with
      | some n => `(Op.castNatToInt (Op.constNat $n))
      | none => do
          if certainPythonInteger env entry then
            pure (← expandIntExpectedExpr env entry).term
          else
          let value ← expandExpr env entry
          unless [DInfo.nat, .int, .int8, .int32, .bool].contains value.dtype &&
              !boolLiteralSyntax env entry do
            Macro.throwErrorAt entry (ctx ++ ": an entry must be an integer; Triton rejects another")
          unless value.shape.eq SInfo.scalar do
            Macro.throwErrorAt entry (ctx ++ ": an entry must be a scalar; Triton rejects a tensor")
          pure (← expandIntExpectedExpr env (← `(tritonExpr| tl.cast($entry:tritonExpr, tl.int64)))).term
    shape ← `($extent :: $shape)
  return .inr shape

/-- The block pointer of `tl.make_block_ptr`. A runtime `shape=` or a signed
base, stride or offset makes all of them signed expressions; nothing is cut off
at zero. -/
partial def blockPtrTerm (env : Env) (region natBase : TSyntax `term) (signedBase? : Option (TSyntax `term))
    (parentDims strideDims offsetDims blockDims : Array (TSyntax `tritonExpr)) : MacroM EOut := do
  let parentShape ← blockPtrParentShape env parentDims
  let (strideNats, _, dynamicStrides, strideInts, signedStrides) ←
    natBlockPtrOffsets env "tl.make_block_ptr strides" Bool.true strideDims
  let (offsetNats, offsetOps, dynamicOffsets, offsetInts, signedOffsets) ←
    natBlockPtrOffsets env "tl.make_block_ptr" Bool.false offsetDims
  unless [strideDims, offsetDims, blockDims].all (·.size == parentDims.size) do
    Macro.throwError
      "tl.make_block_ptr: shape, strides, offsets and block_shape must have the same length; Triton rejects this"
  for d in blockDims do checkPowerOfTwoDim "tl.make_block_ptr block_shape" d
  let (blockShape, blockShapeInfo) ← natListTerm "tl.make_block_ptr block_shape" blockDims
  let signedBase ← match signedBase? with
    | some base => pure base
    | none => `(Op.castNatToInt $natBase)
  let term ← match parentShape with
    | .inr parentShape =>
        `(Op.makeBlockPtrDynShape $region $signedBase $parentShape $blockShape $strideInts $offsetInts)
    | .inl parentShape =>
        if signedBase?.isSome || signedStrides || signedOffsets || dynamicStrides then
          `(Op.makeBlockPtrDynMetadata $region $signedBase $parentShape $blockShape $strideInts $offsetInts)
        else if dynamicOffsets then
          `(Op.makeBlockPtrDynOffsets $region $natBase $parentShape $blockShape $strideNats $offsetOps)
        else
          `(Op.makeBlockPtrDyn $region $natBase $parentShape $blockShape $strideNats $offsetNats)
  pure ⟨term, .blockPtr, .dims blockShapeInfo, none, none⟩

/-- The signed expression of a static pointer's offset, when it has one. -/
partial def signedPointerOffset? (offset : TSyntax `term) : MacroM (Option (TSyntax `term)) :=
  match offset with
  | `(Op.castIntToNat $inner) => pure (some inner)
  | _ => pure none

/-- A layout hint: the value is the hinted tensor. Triton 3.7.1 wants one
constant for each axis, and one for a scalar under `tl.multiple_of`. A pointer
argument is the address `X + 0`. -/
partial def expandLayoutHint (env : Env) (ctx : String) (e : TSyntax `tritonExpr)
    (values : Array (TSyntax `tritonExpr)) : MacroM EOut := do
  if values.isEmpty then checkLayoutHint env ctx e (← `(tritonExpr| 1))
  for value in values do checkLayoutHint env ctx e value
  let pointer := match e with
    | `(tritonExpr| $i:ident) => env.pointerArguments.contains i.getId.toString
    | _ => Bool.false
  let e' ← expandExpr env (← if pointer then `(tritonExpr| $e:tritonExpr + 0) else pure e)
  let .dims source := e'.shape
  let wanted := if ctx == "tl.multiple_of" then max 1 source.length else source.length
  unless values.size == wanted do
    let kind := if ctx == "tl.multiple_of" then "alignment " else
      if ctx == "tl.max_contiguous" then "contiguity " else ""
    let count := if values.size == 1 then "one " ++ kind ++ "value" else s!"{values.size} {kind}values"
    Macro.throwErrorAt e s!"{ctx}: {count} for a tensor of rank {source.length}; Triton rejects this"
  pure e'

/-- The random forms the profile prepass leaves or should have replaced.
They are matched here, outside `expandExpr`'s own match. -/
partial def expandRandomLibraryExpr? (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM (Option EOut) := do
  match stx with
  | `(tritonExpr| tl.__unsanitized($inner:tritonExpr)) => do
      -- `sanitize_overflow=False`: the result is not checked in the debug
      -- configuration and keeps its low bits. A 64-bit result, which is
      -- never checked, and a floating-point one are as they were.
      let out ← expandExpr env inner
      let wide (ty : TSyntax `ident) : Bool :=
        ["IntType.i64", "IntType.u64"].contains ty.getId.eraseMacroScopes.toString
      match out.term with
      | `(Op.natFit $ty:ident $value) =>
          if wide ty then return some out
          return some { out with term := ← `(Op.natFit ⟨$ty, FitKind.wraps⟩ $value) }
      | `(Op.intFit $ty:ident $value) =>
          if wide ty then return some out
          return some { out with term := ← `(Op.intFit ⟨$ty, FitKind.wraps⟩ $value) }
      | _ => return some out
  | `(tritonExpr| tl.__unsigned_shift64_profiled($left:tritonExpr, $count:num)) => do
      -- The operand is a uint64 value, so the arithmetic shift of its
      -- mathematical value is the shift that fills with zeros.
      unless count.getNat < 64 do
        Macro.throwError "unsigned 64-bit right shift requires a literal count below 64"
      let lhs ← expandRandIntegerExpr env .u64 left
      let (bc, shape) ← broadcastTerm lhs.shape SInfo.scalar "unsigned 64-bit right shift"
      return some ⟨← `(Op.intShiftRight $bc $lhs.term (Op.constNat $count)), .int, shape, none, none⟩
  | `(tritonExpr| tl.__philox_field_profiled($cfg:term, $rounds:term, $field:num, $seed:tritonExpr,
      $c0:tritonExpr, $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr)) => do
      let some types := RandomProfile.directConfigTypes? cfg |
        Macro.throwError "malformed internal Philox source profile"
      let operands := #[seed, c0, c1, c2, c3]
      let mut expanded : Array EOut := #[]
      for index in [:5] do
        expanded := expanded.push (← expandRandIntegerExpr env types[index]! operands[index]!)
      return some (← expandDirectPhiloxField cfg rounds field.getNat expanded)
  | `(tritonExpr| tl.randint($_:tritonExpr, $_:tritonExpr $[$_:tritonRoundsArg]?)) =>
      Macro.throwError "the DSL does not support `tl.randint` in this statement"
  | `(tritonExpr| tl.randn($_:tritonExpr, $_:tritonExpr $[$_:tritonRoundsArg]?)) =>
      Macro.throwError "the DSL does not support `tl.randn` in this statement"
  | _ => return none

/-- A Python integer that may be negative beside an unsigned tensor, with the
type Triton gives it written out: that of the tensor in arithmetic, and int32
in an operation that makes it a tensor first (`namedIntegersOfOwnType`). A
number that is never negative is held as the unsigned tensor is, and needs no
type here. -/
partial def typeNumberBesideUnsigned? (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  let typed (number : TSyntax `tritonExpr) (dtype : TSyntax `tritonDType) : MacroM (Option (TSyntax `tritonExpr)) := do
    if (← signedPythonNumber? env number).isNone then return none
    let mut found := Bool.false
    let mut args := stx.raw.getArgs
    for i in [0:args.size] do
      if !found && args[i]! == number.raw then
        args := args.set! i (← `(tritonExpr| tl.__python_integer($number:tritonExpr, $dtype:tritonDType))).raw
        found := Bool.true
    return if found then some ⟨stx.raw.setArgs args⟩ else none
  -- A quotient converts both integers to a float, each from its own type.
  if let `(tritonExpr| $a:tritonExpr / $b:tritonExpr) := stx then
    let some (number, signed, width) := namedIntegerBesideTensor? env stx | return none
    unless certainPythonInteger env number || pythonExpression env number do return none
    let dtype ← integerDTypeSyntax signed width
    let typed ← `(tritonExpr| tl.__python_integer($number:tritonExpr, $dtype:tritonDType))
    if a == number then return some (← `(tritonExpr| $typed / $b)) else return some (← `(tritonExpr| $a / $typed))
  match namedIntegerBesideTensor? env stx with
  | some (_, Bool.true, _) => return none
  | some (number, Bool.false, width) => typed number (← integerDTypeSyntax Bool.false width)
  | none =>
      let [number] := namedIntegersOfOwnType env stx | return none
      let unsigned := stx.raw.getArgs.any fun arg => !arg.isAtom && !arg.isIdent && (unsignedWidth? env ⟨arg⟩).isSome
      if unsigned then typed number (← `(tritonDType| tl.int32)) else return none

/-- Arithmetic of a constant Python Bool and an integer tensor. Triton 3.7.1
gives the Bool the type of the tensor, like a Python integer
(`binary_op_type_checking_impl`), so it is the integer 0 or 1 here. -/
partial def constantBoolBesideInteger? (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  let (a, b) ← match stx with
    | `(tritonExpr| $a:tritonExpr / $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) | `(tritonExpr| $a:tritonExpr & $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
        pure (a, b)
    | _ => return none
  let constant (e : TSyntax `tritonExpr) : Bool := pythonBoolean env e && !boolLiteralSyntax env e
  -- The other arithmetic on two constants is computed as Python's
  -- (`expandIndexNumber`); a quotient is a float.
  let quotient := match stx with | `(tritonExpr| $_:tritonExpr / $_:tritonExpr) => Bool.true | _ => Bool.false
  let beside (e : TSyntax `tritonExpr) : Bool :=
    match operandInteger? env e with
    | some (.tensor ..) => Bool.true
    | _ => quotient && writtenConstant env e || quotient && constant e
  let integer (e : TSyntax `tritonExpr) : MacroM Syntax := do
    return (← `(tritonExpr| (1 if $e:tritonExpr else 0))).raw
  if constant a && beside b then return some ⟨stx.raw.setArg 0 (← integer a)⟩
  if constant b && beside a then return some ⟨stx.raw.setArg 2 (← integer b)⟩
  return none

/-- A Python integer shifted by a Bool tensor, where the operator needs another
form. One outside int32 is a tensor of its own type. For a shift to the right of
one that may be negative Triton 3.7.1 (`tensor.__rrshift__`) takes the arithmetic
shift only for a signed count, so this is the shift of the bits of the integer,
read as signed again. -/
partial def shiftByBool? (env : Env) (stx : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let (a, b, right) ← match stx with
    | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) => pure (a, b, Bool.true)
    | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) => pure (a, b, Bool.false)
    | _ => return none
  unless operandInteger? env b == some .bool && !pythonBoolean env b do return none
  unless operandInteger? env a == some .python do return none
  let wide := (literalInteger? a).any fun value => value < -(2 ^ 31) || 2 ^ 31 ≤ value
  let negative ← match literalInteger? a with
    | some value => pure (decide (value < 0))
    | none => pure (← signedPythonNumber? env a).isSome
  unless right && negative do
    unless wide do return none
    return some (← if right then `(tritonExpr| tl.to_tensor($a) >> $b) else `(tritonExpr| tl.to_tensor($a) << $b))
  let width := ((literalInteger? a).filter (· < -(2 ^ 31))).elim 32 fun _ => 64
  let signed ← integerDTypeSyntax Bool.true width
  let bits ← integerDTypeSyntax Bool.false width
  return some (← `(tritonExpr| tl.cast(tl.cast(tl.to_tensor($a), $bits:tritonDType) >> tl.cast($b, $bits:tritonDType),
    $signed:tritonDType)))

/-- A choice on constexprs with a Python number in a branch, at a place where `use` needs a
number of one type on every path (`NumberUse`); `others` are the operands beside it.
Triton 3.7.1 compiles the chosen value alone, and types it as it types that value
there. This is the one place that compares these types:

* `none` where each value has them in the choice as it stands;
* the choice with the type written at each value, for arithmetic whose result has one
  type on every path, and for the value of `tl.full`;
* otherwise the error `choicePerPath`. The statement is then written once for each
  value (`choicePaths?`), so that each is typed as the lone value is. -/
partial def typedNumberChoice? (env : Env) (use : NumberUse) (others : List (TSyntax `tritonExpr))
    (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  unless Constants.isChoice e do
    match e with
    | `(tritonExpr| ($e:tritonExpr)) =>
        return ← (← typedNumberChoice? env use others e).mapM fun e => `(tritonExpr| ($e))
    | `(tritonExpr| -$e:tritonExpr) =>
        return ← (← typedNumberChoice? env use others e).mapM fun e => `(tritonExpr| -($e))
    | _ => return none
  let some values := staticValues? env e | return none
  let (numbers, tensors) := values.partition (isPythonNumber env)
  if numbers.isEmpty then
    -- An fp64 tensor on one path only, where the type of the result depends on it.
    if use matches .conversion | .comparison | .fill _ | .integerQuotient then return none
    let double (e : TSyntax `tritonExpr) : MacroM (Option Bool) := return (← floatingType? env e).map (·.1 == 3)
    let types ← tensors.mapM double
    unless types.contains (some Bool.true) && types.contains (some Bool.false) do return none
    if ← others.anyM fun other => return (← double other) == some Bool.true then return none
    return ← Macro.throwErrorAt e choicePerPath
  let isFloat (e : TSyntax `tritonExpr) : Bool := floatConstantSyntax e || (namedPythonFloat? e).isSome
  let (floats, integers) := numbers.partition isFloat
  let perPath : MacroM (Option (TSyntax `tritonExpr)) := Macro.throwErrorAt e choicePerPath
  let types ← tensors.mapM (floatingType? env)
  let ranks := types.filterMap fun type => type.map (·.1)
  -- fp32 holds the integers up to 2^24; a named one may be greater.
  let small := integers.all fun number => (integerLiteral? number).any (·.natAbs ≤ 2 ^ 24)
  -- Every value is an fp32 number or tensor, or an integer that fp32 holds.
  let allFP32 := types.all (·.any (·.1 == 2)) && small
  let allIntegers := floats.isEmpty && tensors.all fun tensor => (operandInteger? env tensor).isSome
  -- Python computes on two integers without a limit, and rounds `//` and `%` down. A
  -- tensor operation gives the same for small written numbers.
  if allIntegers && !tensors.isEmpty && use matches .arithmetic | .quotient | .integerQuotient then
    let beside := others.flatMap fun other => ((staticValues? env (withoutSign other)).getD [other]).filter (isPythonNumber env)
    let same (a b : TSyntax `tritonExpr) : Bool := match use, integerLiteral? a, integerLiteral? b with
      | .arithmetic, some a, some b => max (a.natAbs + b.natAbs) (a.natAbs * b.natAbs) < 2 ^ 31
      | .integerQuotient, some a, some b => 0 < a && 0 < b && max a b < 2 ^ 31
      | _, _, _ => Bool.false
    unless numbers.all fun number => beside.all (same number) do return ← perPath
  match use with
  | .integerQuotient => return none
  | .conversion | .assignment =>
      if allIntegers then return none
      if floats.any isFloat64Number || !allFP32 then
        return ← if integers.isEmpty && tensors.isEmpty && !floats.any isFloat64Number then pure none else perPath
      if use matches .assignment && !integers.isEmpty then return ← perPath
      return none
  | .comparison | .extremum =>
      -- The types of the operands beside it, where they are floats.
      let beside ← others.mapM fun other => do
        if isFloat other then return some (if isFloat64Number other then 3 else 2)
        return (← floatingType? env other).map (·.1)
      let mixed ← others.anyM fun other => return (← numberOrFloatingTensor? env other).isSome
      if mixed || floats.any isFloat64Number then return ← perPath
      if allIntegers then
        -- An integer is rounded to fp16 beside an fp16 tensor.
        if beside.any (·.any (· < 2)) && !integers.all heldByNarrowFloats then return ← perPath
        return none
      if integers.isEmpty && tensors.isEmpty then return none
      if allFP32 && beside.all (· == some 2) then return none
      perPath
  | .fill dtype =>
      -- Integers alone are converted one by one already.
      if ranks.isEmpty then return none
      some <$> written dtype e
  | .arithmetic | .selection | .quotient =>
      -- Of two numbers Python computes the result.
      let computes := !(use matches .selection) && !floats.isEmpty
      if computes && others.all (isPythonNumber env) then return ← perPath
      -- The place in Triton's order of the widest float beside the choice.
      let mut beside : Option Nat := none
      for other in others do
        if let some (floating, rank, _) ← numberOrFloatingTensor? env other then
          unless floating && rank == 2 && !computes do return ← perPath
        if let some (rank, _) ← floatingType? env other then beside := some (max rank (beside.getD 0))
      let some rank := beside
        | if allIntegers || (integers.isEmpty && tensors.isEmpty && !floats.any isFloat64Number) then return none
          else return ← perPath
      if tensors.isEmpty then
        unless rank == 3 || floats.any isFloat64Number || (!(use matches .quotient) && rank < 2 && !numbers.all heldByNarrowFloats) do return none
      else if rank == 2 && allFP32 then return none
      -- The type of the result for a value of the type at `own`.
      let result (own : Nat) : Nat := if use matches .quotient then max (max rank own) 2 else max rank own
      let target := result 0
      unless types.all fun type => match type with
          | some (own, _) => result own == target
          -- An integer tensor beside a float of 32 bits or fewer has rules of its own.
          | none => target == 3 do return ← perPath
      some <$> written (← floatDTypeOfRank target) e
where
  /-- The choice with `dtype` written at each value. -/
  written (dtype : TSyntax `tritonDType) (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
    if let some (a, c, b) := Constants.choiceParts? e then
      let a ← written dtype a
      let b ← written dtype b
      return ← `(tritonExpr| ($a if $c else $b))
    if isPythonNumber env e then return ← `(tritonExpr| tl.full([], $e, $dtype:tritonDType))
    `(tritonExpr| tl.cast($e, $dtype:tritonDType))

/-- Whether `i += e` and the like are expanded as `i = i + e`: a Bool variable
changes its type, and a choice of numbers takes the type of the variable. -/
partial def updateIsOperation (env : Env) (i : Ident) (e : TSyntax `tritonExpr)
    (use : NumberUse := .arithmetic) : MacroM Bool := do
  if (env.find? (·.1 == i.getId.toString)).any (·.2.1 == .bool) then return Bool.true
  if boolLiteralSyntax env e || operandInteger? env e == some .bool then return Bool.true
  return (← typedNumberChoice? env use [← `(tritonExpr| $i:ident)] e).isSome

/-- `typedNumberChoice?` at the operands of an expression. -/
partial def typedNumberOperand? (env : Env) (stx : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let args := stx.raw.getArgs
  let replaced (i : Nat) (use : NumberUse) (others : List (TSyntax `tritonExpr)) := do
    let operand : TSyntax `tritonExpr := ⟨args[i]!⟩
    let some typed ← typedNumberChoice? env use others operand | return none
    return some (⟨stx.raw.setArg i typed.raw⟩ : TSyntax `tritonExpr)
  let among (use : NumberUse) (places : List Nat) := do
    for i in places do
      if let some out ← replaced i use ((places.filter (· != i)).map fun j => ⟨args[j]!⟩) then return some out
    return none
  match stx with
  | `(tritonExpr| $_:tritonExpr + $_:tritonExpr) | `(tritonExpr| $_:tritonExpr - $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr * $_:tritonExpr) => among .arithmetic [0, 2]
  | `(tritonExpr| $_:tritonExpr / $_:tritonExpr) => among .quotient [0, 2]
  | `(tritonExpr| $_:tritonExpr // $_:tritonExpr) | `(tritonExpr| $_:tritonExpr % $_:tritonExpr) =>
      among .integerQuotient [0, 2]
  | `(tritonExpr| -$e:tritonExpr) =>
      -- The negation of an integer that int32 may not hold.
      let some values := staticValues? env (withoutSign e) | return none
      let (numbers, tensors) := values.partition (isPythonNumber env)
      let integers := tensors.all fun tensor => (operandInteger? env tensor).isSome
      if integers && !tensors.isEmpty && numbers.any fun number =>
          !floatConstantSyntax number && (namedPythonFloat? number).isNone &&
            (integerLiteral? number).all (·.natAbs ≥ 2 ^ 31) then
        Macro.throwErrorAt e choicePerPath
      return none
  | `(tritonExpr| tl.where($_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) => among .selection [3, 5]
  | `(tritonExpr| $_:tritonExpr < $_:tritonExpr) | `(tritonExpr| $_:tritonExpr > $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr <= $_:tritonExpr) | `(tritonExpr| $_:tritonExpr >= $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr == $_:tritonExpr) | `(tritonExpr| $_:tritonExpr != $_:tritonExpr) =>
      among .comparison [0, 2]
  | `(tritonExpr| tl.maximum($_:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.minimum($_:tritonExpr, $_:tritonExpr)) => among .extremum [1, 3]
  | `(tritonExpr| tl.clamp($_:tritonExpr, $_:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.fma($_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) => among .extremum [1, 3, 5]
  | `(tritonExpr| tl.cast($_:tritonExpr, $_:tritonDType))
  | `(tritonExpr| tl.implicit_store_cast($_:tritonExpr, $_:tritonDType)) => replaced 1 .conversion []
  | _ =>
  let head := args[0]?.elim "" fun arg => if arg.isAtom then arg.getAtomVal.trimAscii.toString else ""
  -- These reject an integer.
  if floatFunctionHeads.contains head then return ← replaced 1 .assignment []
  if head == "tl.full(" then
    let places := (List.range args.size).filter fun i =>
      !args[i]!.isAtom && !args[i]!.isIdent && !args[i]!.isOfKind nullKind
    let chosen := places.filter fun i => (staticValues? env (withoutSign ⟨args[i]!⟩)).isSome
    let ([value], [_, _]) := (chosen, places) | return none
    let some type := places.find? (· != value) | return none
    return ← replaced value (.fill ⟨args[type]!⟩) []
  return none

/-- `tl.__python_integer(n, dtype)`: a Python integer as a value of that
type. Outside the type it has no value, since Triton rejects the program. -/
partial def expandTypedNumber (env : Env) (number : TSyntax `tritonExpr) (dtype : TSyntax `tritonDType) :
    MacroM EOut := do
  let some value ← pythonNumber? env number | Macro.throwUnsupported
  let some (.tensor signed width) := dtypeIntegerType? dtype | Macro.throwUnsupported
  let (low, high) := integerTypeRange signed width
  let checked ← indexNeedsFit env number low high
  let x ← if value.dtype == .nat then `(Op.castNatToInt $value.term) else pure value.term
  let type ← intTypeTerm signed width
  if signed then
    return { value with dtype := .int, term := ← if checked then `(Op.intFit ⟨$type, FitKind.undefined⟩ $x) else pure x }
  let natural ← if checked then
      `(Op.natFit ⟨$type, FitKind.undefined⟩ (Op.castIntToNat (Op.intRequire
        (Op.ge ComparableDType.int Broadcast.nil $x (Op.constInt 0)) $x)))
    else `(Op.castIntToNat $x)
  return { value with dtype := .nat, term := natural }

/-- The check Triton 3.7.1 makes on a Python integer beside an integer tensor
(`binary_op_type_checking_impl`): the tensor's type must hold it. -/
partial def checkPythonIntegerBesideTensor (env : Env) (stx : TSyntax `tritonExpr)
    (integer : Bool := Bool.false) : MacroM Unit := do
  rejectPythonIntegerOutOfRange env stx integer

/-- Every integer expression has a Triton type. An expansion that gives an
integer without one is a missing rule of the library, never the user's. -/
partial def requireIntegerType (env : Env) (stx : TSyntax `tritonExpr) (out : EOut) : MacroM EOut := do
  let carrier : Bool := match out.dtype with
    | DInfo.int | DInfo.int8 | DInfo.int32 | DInfo.nat => Bool.true
    | _ => Bool.false
  if carrier then
    -- A name that the walk knows as something else gets its own message where it is used.
    if (integerType? env stx).isNone && (env.oneTypeOf? stx).isNone then
      Macro.throwErrorAt stx s!"the DSL does not know the integer type of `{ErrorText.shown stx.raw}`; convert it with `tl.cast(x, dtype)`"
    -- The operands are integers: a value read through a pointer whose
    -- element type nothing names is int32 here.
    checkPythonIntegerBesideTensor env stx Bool.true
  pure out

/-- A bitwise operation, a shift or a complement whose operand is a signed
value the library holds as a natural number (the program index, `tl.arange`,
a loop index, an argument of the call), or whose left operand is a negative Python integer: the same
operation with that operand written as the signed tensor it is in Triton.
Used when the operation as written has no expansion. -/
partial def signedOperands? (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  -- The call signature states the type of an argument of the call.
  let width? (e : TSyntax `tritonExpr) : Option Nat := (signedWidthIn env e).orElse fun _ =>
    (declaredCallWidths e.raw).max?
  let width (e : TSyntax `tritonExpr) : Nat := (width? e).getD 32
  let heldNatural (e : TSyntax `tritonExpr) : Bool := naturalCarrierSyntax env e && (width? e).isSome
  let negativeLiteral (e : TSyntax `tritonExpr) : Bool :=
    integerType? env e == some .python &&
      (match writtenIntegerValue? e with | some value => value < 0 | none => Bool.false)
  let signed (e other : TSyntax `tritonExpr) :
      MacroM (Option (TSyntax `tritonExpr)) := do
    if heldNatural e then
      let dtype ← integerDTypeSyntax Bool.true (width e)
      return some (← `(tritonExpr| (($e)).to($dtype:tritonDType)))
    -- Triton gives a Python integer the type of the tensor beside it.
    if negativeLiteral e then
      if let some otherWidth := signedWidthIn env other then
        let dtype ← integerDTypeSyntax Bool.true otherWidth
        return some (← `(tritonExpr| tl.full([], $e, $dtype:tritonDType)))
    return none
  let both (a b : TSyntax `tritonExpr) :
      MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
    let a2 ← signed a b
    let b2 ← signed b a
    if a2.isNone && b2.isNone then return none
    return some (a2.getD a, b2.getD b)
  match stx with
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) =>
      let some (a2, b2) ← both a b | return none
      return some (← `(tritonExpr| $a2 & $b2))
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) =>
      let some (a2, b2) ← both a b | return none
      return some (← `(tritonExpr| $a2 | $b2))
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) =>
      let some (a2, b2) ← both a b | return none
      return some (← `(tritonExpr| $a2 ^ $b2))
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) =>
      let some (a2, b2) ← both a b | return none
      return some (← `(tritonExpr| $a2 << $b2))
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
      let some (a2, b2) ← both a b | return none
      return some (← `(tritonExpr| $a2 >> $b2))
  | `(tritonExpr| ~$a:tritonExpr) =>
      let some a2 ← (if heldNatural a then signed a a else pure none) | return none
      return some (← `(tritonExpr| ~$a2))
  | _ => return none

/-- The type of a floating tensor, with its place in Triton's order: bf16,
fp16, fp32, fp64. A number written in the kernel is not a tensor yet. -/
partial def floatingType? (env : Env) (e : TSyntax `tritonExpr) :
    MacroM (Option (Nat × TSyntax `tritonDType)) := do
  if let some type := env.oneTypeOf? e then
    let .tensor elem := type | return none
    return ← (["bf16", "fp16", "fp32", "fp64"].findIdx? (· == elem.name)).mapM fun rank => return (rank, ← floatDTypeOfRank rank)
  -- The types differ with the constexprs.
  let type? ← floatingTypeIn? env e
  let name? := type?.bind fun type => ["bf16", "fp16", "fp32", "fp64"][type.1]?
  return env.guessed "floating" e (fun _ => name?) (value := type?) fun
    | .tensor elem => if elem.isFloat then name? == some elem.name else name?.isNone
    | _ => name?.isNone

partial def floatingTypeIn? (env : Env) (e : TSyntax `tritonExpr) :
    MacroM (Option (Nat × TSyntax `tritonDType)) := do
  if writtenConstant env e || (namedPythonFloat? e).isSome then return none
  -- Of a sum or a product the operands tell it, without expanding them once more.
  let joined (a b : TSyntax `tritonExpr) : MacroM (Option (Nat × TSyntax `tritonDType)) := do
    let number (e : TSyntax `tritonExpr) : Bool := isPythonNumber env e ||
      ((staticValues? env e).getD []).any (fun _ => Bool.true) && ((staticValues? env e).getD []).all (isPythonNumber env)
    if number a then return ← floatingTypeIn? env b
    if number b then return ← floatingTypeIn? env a
    let integer (e : TSyntax `tritonExpr) : Bool := (operandInteger? env e).isSome
    if integer a then return (← floatingTypeIn? env b).filter (·.1 > 0)
    if integer b then return (← floatingTypeIn? env a).filter (·.1 > 0)
    let some x ← floatingTypeIn? env a | return none
    let some y ← floatingTypeIn? env b | return none
    return some (if x.1 ≥ y.1 then x else y)
  let known ← match e with
    | `(tritonExpr| ($e:tritonExpr)) | `(tritonExpr| -$e:tritonExpr) => return ← floatingTypeIn? env e
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => joined a b
    | _ => match staticValues? env e with
      -- Of a choice the tensors tell it.
      | some values =>
          let tensors := values.filter fun value => !isPythonNumber env value
          if tensors.isEmpty then return none
          let types ← tensors.mapM (floatingTypeIn? env)
          pure (if types.all fun type => type.map (·.1) == types.head!.map (·.1) then types.head! else none)
      | none => pure none
  if known.isSome then return known
  let out ← expandExpr env e
  match out.dtype with
  | .bf16 => return some (0, ← `(tritonDType| tl.bfloat16))
  | .fp16 => return some (1, ← `(tritonDType| tl.float16))
  | .real | .fp32 =>
      if out.dtype == .fp32 || out.computeDType? == some .fp32 then
        return some (2, ← `(tritonDType| tl.float32))
      else if out.computeDType? == some .real then return some (3, ← `(tritonDType| tl.float64))
      else return none
  | _ => return none

/-- The same for an operand of a function that takes tensors: a Python float is the
tensor that Triton makes of it. `none` where that depends on the value of the float
(`floatOfEitherType`). -/
partial def floatingOperandType? (env : Env) (e : TSyntax `tritonExpr) :
    MacroM (Option (Nat × TSyntax `tritonDType)) := do
  if floatOfEitherType e then return none
  if floatConstantSyntax e || (namedPythonFloat? e).isSome then
    let rank := if isFloat64Number e then 3 else 2
    return some (rank, ← floatDTypeOfRank rank)
  floatingType? env e

/-- The operand of `tl.floor` or `tl.ceil` as a value computed in fp32 or fp64. -/
partial def roundedOperand (env : Env) (name : String) (x : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr × EOut) := do
  let numbers := ((staticValues? env x).getD [x]).all (isPythonNumber env)
  let x ← if numbers then `(tritonExpr| tl.full([], $x, tl.float32)) else pure x
  let out ← expandExpr env x
  let (x, out) ← if out.dtype == .fp32 then do
      let x ← `(tritonExpr| tl.cast($x, tl.float32))
      pure (x, ← expandExpr env x)
    else pure (x, out)
  unless out.dtype == .real && [some .fp32, some .real].contains out.computeDType? do
    Macro.throwError (name ++ ": Triton accepts fp32 or fp64 operands only")
  return (x, out)

/-- The bounds of `tl.clamp`, or the factors of `tl.fma`, where both are integers. Triton
promotes them with each other before they meet the other operand, so a negative one becomes
the unsigned number of its bits where the common type is unsigned. A number without a written value beside a
bound that may differ in sign from it is int32, or has no value here. -/
partial def integerBounds (env : Env) (lo hi : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr × TSyntax `tritonExpr) := do
  let unwritten (e : TSyntax `tritonExpr) : Bool := operandInteger? env e == some .python && (literalInteger? e).isNone
  let type? (e : TSyntax `tritonExpr) : Option IntegerType :=
    if boolLiteralSyntax env e then some .bool else (operandInteger? env e).map (·.asTensor e)
  let negative (e : TSyntax `tritonExpr) : MacroM Bool := do
    if unwritten e then return (← namedPythonInteger? env e).all fun (_, natural) => !natural
    if let some value := literalInteger? e then return value < 0
    return type? e matches some (.tensor Bool.true _)
  let unsigned (e : TSyntax `tritonExpr) : Bool := unwritten e || type? e matches some (.tensor Bool.false _)
  unless ((← negative lo) && unsigned hi) || ((← negative hi) && unsigned lo) do return (lo, hi)
  let some (.tensor signed width) := (type? lo).bind fun a => (type? hi).bind (promoteTensorTypes a) | return (lo, hi)
  let common ← integerDTypeSyntax signed width
  let convert (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
    let tensor ← if !unwritten e then pure e
      -- Beside a 64-bit type the common type holds an int64 as well.
      else if width == 64 then `(tritonExpr| tl.__python_integer($e, tl.int64))
      else `(tritonExpr| tl.__python_integer($e, tl.int32))
    if !signed && (← negative e) then `(tritonExpr| tl.cast($tensor, $common:tritonDType)) else return tensor
  return (← convert lo, ← convert hi)

/-- The factors of `tl.fma(x, y, z)`, one a signed tensor of at most 32 bits and one a natural
constexpr `r`. `r` is an int32, uint32, int64 or uint64 tensor, the first that holds it, and
only as a uint32 one it changes a negative number of the tensor before both are converted
to the type of the float `z`. -/
partial def signedBesideNatural? (env : Env) (x y z : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  let natural (e : TSyntax `tritonExpr) : MacroM Bool := do
    return operandInteger? env e == some .python && (literalInteger? e).isNone && (← namedPythonInteger? env e).any (·.2)
  let signed (e : TSyntax `tritonExpr) : Bool := match operandInteger? env e with
    | some (.tensor Bool.true width) => width ≤ 32
    | _ => Bool.false
  let some type ← (do
    if floatConstantSyntax z || (namedPythonFloat? z).isSome then return some (← `(tritonDType| tl.float32))
    match ← floatingType? env z with
    -- An integer beside bf16 makes both fp32.
    | some (0, _) => return some (← `(tritonDType| tl.float32))
    | other => return other.map (·.2)) | return none
  let tensor (e r : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
    `(tritonExpr| (tl.cast(tl.cast($e, tl.uint32), $type:tritonDType) if $r >= 2147483648 and $r < 4294967296
      else tl.cast($e, $type:tritonDType)))
  let number (r : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
    `(tritonExpr| tl.cast(tl.__python_integer($r, tl.int64), $type:tritonDType))
  if signed x && (← natural y) then return some (← tensor x y, ← number y)
  if signed y && (← natural x) then return some (← number x, ← tensor y x)
  return none

/-- The operands of `tl.fma(x, y, z)` converted as Triton 3.7.1 converts them:
each is a tensor first, then `x` and `y` are promoted, then `z` with each. So
an integer `x` beside an fp16 `y` is rounded to fp16 even when `z` is fp32, and -1 beside
an unsigned `y` is a large number (`integerBounds`). A constexpr integer has the integer
type that holds it, so beside a float it is converted from its own value.
`none` for the operands `expandFma` converts itself. -/
partial def promoteFma? (env : Env) (x y z : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  -- 0 is an integer or Bool, 1 bf16, 2 fp16, 3 fp32, 4 fp64.
  let rank (e : TSyntax `tritonExpr) : MacroM (Option Nat) := do
    if (operandInteger? env e).isSome || boolLiteralSyntax env e then return some 0
    if floatConstantSyntax e || (namedPythonFloat? e).isSome then return some 3
    return (← floatingType? env e).map (·.1 + 1)
  let written := (x, y, z)
  let (x, y) ← match ← signedBesideNatural? env x y z with
    | some converted => pure converted
    | none => integerBounds env x y
  let unchanged := if (x, y, z) == written then none else some (x, y, z)
  let some rx ← rank x | return unchanged
  let some ry ← rank y | return unchanged
  let some rz ← rank z | return unchanged
  let ranks := [(x, rx), (y, ry), (z, rz)]
  let integerTensor := ranks.any fun (e, r) => r == 0 && !isPythonNumber env e
  let constexpr := ranks.any fun (e, r) => r == 0 && isPythonNumber env e && (literalInteger? e).isNone && !boolLiteralSyntax env e
  let narrow := ranks.any fun (_, r) => r == 1 || r == 2
  let written := ranks.any fun (e, r) => r == 3 && isPythonNumber env e
  let named := ranks.any fun (e, _) => (namedPythonFloat? e).isSome
  let boolean := ranks.any fun (e, _) => pythonBoolean env e
  let double := ranks.any (·.2 == 4)
  let bothNarrow := [0, 1, 2].all fun place => ranks.any (·.2 == place)
  unless bothNarrow || (integerTensor && (narrow || written)) || constexpr || boolean || (named && narrow) || (double && ranks.any (·.2 != 4)) do return unchanged
  let join (r s : Nat) : Option Nat :=
    if r == 0 && s == 0 then none
    else if (r == 0 && s == 1) || (r == 1 && s == 0) then some 3
    else some (max r s)
  -- Two integers meet the type of `z`.
  let some first := join rx ry <|> join 0 rz | return unchanged
  let some second := join rz first | return unchanged
  let step (e : TSyntax `tritonExpr) (source target : Nat) : MacroM (TSyntax `tritonExpr) := do
    if source == target then return e
    let type ← match target with
      | 1 => `(tritonDType| tl.bfloat16)
      | 2 => `(tritonDType| tl.float16)
      | 3 => `(tritonDType| tl.float32)
      | _ => `(tritonDType| tl.float64)
    if boolLiteralSyntax env e then
      let number ← if literalTruth? e == some Bool.true then `(tritonExpr| 1) else `(tritonExpr| 0)
      return ← `(tritonExpr| tl.cast($number:tritonExpr, $type:tritonDType))
    if isPythonNumber env e then return ← `(tritonExpr| tl.cast($e:tritonExpr, $type:tritonDType))
    `(tritonExpr| ($e:tritonExpr).to($type:tritonDType))
  return some (← step (← step x rx first) first second, ← step (← step y ry first) first second,
    ← step z rz second)

/-- The conversions Triton 3.7.1 inserts before an operation on two values
(`computation_type_impl`, `integer_promote_impl`), written as casts, where the
lowering of the operation does not insert them itself:

* a Bool beside another type becomes that type;
* fp16 beside bf16 becomes fp16, and a wider float converts a narrower one
  (`floats`);
* integers of two types become the wider one, and the unsigned one at equal
  width (`integers`).

`none` when nothing is to be converted or a type is not known. -/
partial def promotePair? (env : Env) (a b : TSyntax `tritonExpr) (integers floats doubles : Bool := Bool.false) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  let ta := operandInteger? env a
  let tb := operandInteger? env b
  let literal (e : TSyntax `tritonExpr) := boolLiteralSyntax env e
  let isBool (e : TSyntax `tritonExpr) (t : Option IntegerType) := t == some .bool || literal e
  let floatType? := floatingType? env
  let boolBeside (e other : TSyntax `tritonExpr) (type : Option IntegerType) :
      MacroM (Option (TSyntax `tritonExpr)) := do
    -- Python's `True` is the number 1, also beside another Python number.
    let number := type == some .python || floatConstantSyntax other || (namedPythonFloat? other).isSome
    if literal e && number then return some (← if literalTruth? e == some Bool.true then `(tritonExpr| 1) else `(tritonExpr| 0))
    let target? : Option (TSyntax `tritonDType) ← match type with
      | some (.tensor signed width) => pure (some (← integerDTypeSyntax signed width))
      -- The integer is a tensor of its own type there (`to_tensor`).
      | some .python =>
          let (signed, width) := (literalTensorType? other).getD (Bool.true, 32)
          pure (some (← integerDTypeSyntax signed width))
      | some .bool => pure none
      | none =>
          if floatConstantSyntax other || (namedPythonFloat? other).isSome then pure (some (← `(tritonDType| tl.float32)))
          else pure ((← floatType? other).map (·.2))
    let some target := target? | return none
    if literal e then
      let isTrue := literalTruth? e == some Bool.true
      return some (← if isTrue then `(tritonExpr| 1) else `(tritonExpr| 0))
    return some (← `(tritonExpr| ($e).to($target:tritonDType)))
  -- bf16 stays bf16 beside bf16 and beside a Python number only: with a Bool
  -- tensor both operands become fp32.
  let besideBf16 (e other : TSyntax `tritonExpr) :
      MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
    if literal e || floatConstantSyntax other then return none
    let some (0, _) ← floatType? other | return none
    return some (← `(tritonExpr| ($e).to(tl.float32)), ← `(tritonExpr| ($other).to(tl.float32)))
  match isBool a ta, isBool b tb with
  | Bool.true, Bool.true => return none
  | Bool.true, Bool.false =>
      if let some (a, b) ← besideBf16 a b then return some (a, b)
      return (← boolBeside a b tb).map (·, b)
  | Bool.false, Bool.true =>
      if let some (b, a) ← besideBf16 b a then return some (a, b)
      return (← boolBeside b a ta).map (a, ·)
  | Bool.false, Bool.false => pure ()
  match ta, tb with
  | some (.tensor s w), some (.tensor s' w') =>
      if !integers || (s == s' && w == w') then return none
      let (ts, tw) := promoteIntegerTypes (s, w) (s', w')
      let target ← integerDTypeSyntax ts tw
      let a2 ← if s == ts && w == tw then pure a else `(tritonExpr| ($a).to($target:tritonDType))
      let b2 ← if s' == ts && w' == tw then pure b else `(tritonExpr| ($b).to($target:tritonDType))
      return some (a2, b2)
  | none, none =>
      unless floats do return none
      let some (ra, da) ← floatType? a | return none
      let some (rb, db) ← floatType? b | return none
      if ra == rb then return none
      if ra < rb then return some (← `(tritonExpr| ($a).to($db:tritonDType)), b)
      return some (a, ← `(tritonExpr| ($b).to($da:tritonDType)))
  | some (.tensor _ _), none =>
      unless doubles do return none
      let some (3, double) ← floatType? b | return none
      return some (← `(tritonExpr| ($a).to($double:tritonDType)), b)
  | none, some (.tensor _ _) =>
      unless doubles do return none
      let some (3, double) ← floatType? a | return none
      return some (a, ← `(tritonExpr| ($b).to($double:tritonDType)))
  | _, _ => return none

/-- `+` and `*` of a Bool tensor and a written integer outside int32: the Bool tensor
takes the integer's own type. Beside an int32 one the lowering converts it. -/
partial def boolBesideLargeInteger? (env : Env) (stx : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let large (a b : TSyntax `tritonExpr) : Bool :=
    let one (tensor number : TSyntax `tritonExpr) : Bool := operandInteger? env tensor == some .bool &&
      (literalTensorType? number).any (· != (Bool.true, 32))
    one a b || one b a
  match stx with
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
      unless large a b do return none
      return ← (← promotePair? env a b).mapM fun (a, b) => `(tritonExpr| $a + $b)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
      unless large a b do return none
      return ← (← promotePair? env a b).mapM fun (a, b) => `(tritonExpr| $a * $b)
  | _ => return none

/-- The operands of `tl.join`, `tl.interleave` and `tl.cat`. Triton
3.7.1 does not promote there: the result has the type of the first operand, and
an integer of the same width and the other signedness is read with its bits.
Operands of two widths, or of two float types, are a compile error. -/
partial def joinedOperands? (env : Env) (a b : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  let some (.tensor s w) := operandInteger? env a | return none
  let some (.tensor s' w') := operandInteger? env b | return none
  if w != w' then return none
  -- An int32 value held as a natural number, such as the program index.
  let natural (e : TSyntax `tritonExpr) : MacroM Bool := return (← expandExpr env e).dtype == .nat
  let asInteger (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
    if ← natural e then `(tritonExpr| tl.cast($e, tl.int32)) else pure e
  if s == s' then
    if !s || (← natural a) == (← natural b) then return none
    return some (← asInteger a, ← asInteger b)
  let type ← integerDTypeSyntax s w
  let b ← `(tritonExpr| ($b).to($type:tritonDType))
  return some (← if s then asInteger a else pure a, b)

/-- `&`, `|` and `^` of int8 operands: the same bits as the operation on the
sign-extended int32 values, of which the low eight are kept. A Python integer
beside an int8 tensor is an int8 number. -/
partial def bitwiseInt8? (env : Env) (a b : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  let int8 (e : TSyntax `tritonExpr) : Bool := operandInteger? env e == some (.tensor Bool.true 8)
  let constant (e : TSyntax `tritonExpr) : Bool := operandInteger? env e == some .python
  unless (int8 a && (int8 b || constant b)) || (constant a && int8 b) do return none
  let widen (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
    if int8 e then `(tritonExpr| ($e).to(tl.int32))
    else if (literalInteger? e).isSome || !certainPythonInteger env e then pure e
    else `(tritonExpr| (tl.__python_integer($e, tl.int8)).to(tl.int32))
  return some (← widen a, ← widen b)

/-- A Python integer beside a floating tensor is a number of the tensor's type,
as a Python float is. `none` where it is not a named one or the other operand
is not a floating tensor. -/
partial def integerBesideFloat? (env : Env) (e other : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let some number ← namedPythonNumber? env e | return none
  unless floatConstantSyntax other || (← floatingType? env other).isSome do return none
  return some number

/-- A Python integer beside a floating tensor where Triton first makes a tensor
of it (`semantic.to_tensor`): comparisons, `tl.maximum`, `tl.minimum` and
`tl.clamp`. The int32 tensor is converted to fp16 beside an fp16 tensor; beside
bf16 both are converted to fp32. A literal that fp16 holds exactly needs no
conversion. -/
partial def integerTensorBesideFloat? (env : Env) (e other : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let half (value : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) :=
    return some (← `(tritonExpr| tl.cast($value, tl.float16)))
  if let some (Bool.false, n, _) := pythonConstant? e then
    if n.natAbs ≤ 2048 then return none
    unless (← floatingType? env other).any (·.1 == 1) do return none
    return ← half e
  if (← integerBesideFloat? env e other).isNone then return none
  let some (term, natural) ← namedPythonInteger? env e | return none
  unless (← floatingType? env other).any (·.1 == 1) do
    -- Written as an integer, so that beside fp64 it is not taken for a float.
    return some (← if natural then `(tritonExpr| $(Nat.cast ($term : Nat))) else `(tritonExpr| $(Int.cast ($term : Int))))
  half (← if natural then `(tritonExpr| $((($term : Nat) : Int))) else `(tritonExpr| $(($term : Int))))

/-- `integerBesideFloat?` at the operations on two values. -/
partial def namedIntegerOperand? (env : Env) (stx : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let pair (a b : TSyntax `tritonExpr) (build : TSyntax `tritonExpr → TSyntax `tritonExpr → MacroM (TSyntax `tritonExpr)) := do
    if let some a ← integerBesideFloat? env a b then return some (← build a b)
    if let some b ← integerBesideFloat? env b a then return some (← build a b)
    return none
  let tensors (a b : TSyntax `tritonExpr) (build : TSyntax `tritonExpr → TSyntax `tritonExpr → MacroM (TSyntax `tritonExpr)) := do
    if let some a ← integerTensorBesideFloat? env a b then return some (← build a b)
    if let some b ← integerTensorBesideFloat? env b a then return some (← build a b)
    return none
  match stx with
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => pair a b fun a b => `(tritonExpr| $a + $b)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => pair a b fun a b => `(tritonExpr| $a - $b)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => pair a b fun a b => `(tritonExpr| $a * $b)
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => pair a b fun a b => `(tritonExpr| $a / $b)
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) => tensors a b fun a b => `(tritonExpr| $a < $b)
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) => tensors a b fun a b => `(tritonExpr| $a <= $b)
  | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) => tensors a b fun a b => `(tritonExpr| $a > $b)
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) => tensors a b fun a b => `(tritonExpr| $a >= $b)
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) => tensors a b fun a b => `(tritonExpr| $a == $b)
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => tensors a b fun a b => `(tritonExpr| $a != $b)
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr)) => tensors a b fun a b => `(tritonExpr| tl.maximum($a, $b))
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr)) => tensors a b fun a b => `(tritonExpr| tl.minimum($a, $b))
  | `(tritonExpr| tl.where($c:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
      if (← integerBesideFloat? env a b).isSome then
        let some a ← namedRealNumber? env a | return none
        return some (← `(tritonExpr| tl.where($c, $a, $b)))
      if (← integerBesideFloat? env b a).isSome then
        let some b ← namedRealNumber? env b | return none
        return some (← `(tritonExpr| tl.where($c, $a, $b)))
      return none
  | _ => return none

/-- The operands of an arithmetic operation with each Python Bool written as the number 0 or 1
that it is: where Python computes the operation, and beside a float tensor, which takes the
number in its own type. `none` where there is nothing to write. -/
partial def boolsAsNumbers? (env : Env) (a b : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  let isBool := pythonBoolean env
  let isNumber (e : TSyntax `tritonExpr) : Bool :=
    isBool e || isPythonNumber env e || floatConstantSyntax e || (namedPythonFloat? e).isSome
  unless isBool a || isBool b do return none
  let isFloatTensor (e : TSyntax `tritonExpr) : MacroM Bool := return (← floatingType? env e).isSome
  unless (isNumber a && isNumber b) || (isBool a && (← isFloatTensor b)) || (isBool b && (← isFloatTensor a)) do return none
  let number (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
    unless isBool e do return e
    match literalTruth? e with
    | some Bool.true => `(tritonExpr| 1)
    | some Bool.false => `(tritonExpr| 0)
    | none => `(tritonExpr| (1 if $e else 0))
  return some (← number a, ← number b)

/-- `promotePair?` at the operations that need it. -/
partial def promoteOperands? (env : Env) (stx : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let boolsAsNumbers? (a b : TSyntax `tritonExpr) (operation : TSyntax `tritonExpr → TSyntax `tritonExpr → MacroM (TSyntax `tritonExpr)) :
      MacroM (Option (TSyntax `tritonExpr)) := do
    let some (a, b) ← boolsAsNumbers? env a b | return none
    return some (← operation a b)
  let numbers? ← match stx with
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => boolsAsNumbers? a b fun a b => `(tritonExpr| $a + $b)
    | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => boolsAsNumbers? a b fun a b => `(tritonExpr| $a - $b)
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => boolsAsNumbers? a b fun a b => `(tritonExpr| $a * $b)
    | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => boolsAsNumbers? a b fun a b => `(tritonExpr| $a / $b)
    | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => boolsAsNumbers? a b fun a b => `(tritonExpr| $a // $b)
    | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => boolsAsNumbers? a b fun a b => `(tritonExpr| $a % $b)
    | _ => pure none
  if numbers?.isSome then return numbers?
  match stx with
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) =>
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| $a - $b))
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) =>
      unless divisionPromotes a b do return none
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| $a // $b))
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) =>
      unless divisionPromotes a b do return none
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| $a % $b))
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) =>
      unless divisionPromotes a b do return none
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| $a / $b))
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) =>
      -- `(a + (b - 1)) // b`: a Bool `a` is added to an integer first, and
      -- for a Bool tensor `b` the difference is int32.
      let signedByBool : MacroM Unit := Macro.throwErrorAt stx ("tl.cdiv: with a Bool divisor the dividend becomes a " ++
        "signed integer, and Triton rejects a signed integer divided by a Bool. Convert the divisor with .to(...)")
      let wide (number : TSyntax `tritonExpr) : Bool :=
        (literalInteger? number).any fun value => value ≤ -(2 ^ 31) || 2 ^ 31 ≤ value
      if (operandInteger? env a == some .bool && !pythonBoolean env a) && ((staticValues? env b).getD []).any wide then
        Macro.throwErrorAt b choicePerPath
      match operandInteger? env a, operandInteger? env b with
      | some .bool, some (.tensor signed width) =>
          let type ← integerDTypeSyntax signed width
          let a ← if boolLiteralSyntax env a then
              (if literalTruth? a == some Bool.true then `(tritonExpr| 1) else `(tritonExpr| 0))
            else `(tritonExpr| ($a).to($type:tritonDType))
          return some (← `(tritonExpr| tl.cdiv($a, $b)))
      | some .bool, some .python =>
          if boolLiteralSyntax env a || staticConditionSyntax env a then return none
          -- `b - 1` is the integer beside the Bool tensor.
          let (signed, width) := ((integerLiteral? b).bind fun n => integerTensorType? (n - 1)).getD (Bool.true, 32)
          let type ← integerDTypeSyntax signed width
          return some (← `(tritonExpr| tl.cdiv(($a).to($type:tritonDType), $b)))
      | some (.tensor signed width), some .bool =>
          if boolLiteralSyntax env b then return none
          if (promoteIntegerTypes (signed, width) (Bool.true, 32)).1 then signedByBool
      -- A Python integer meets the int32 `b - 1` first, and is int32 or does not fit.
      | some .python, some .bool => unless boolLiteralSyntax env b || pythonBoolean env b do signedByBool
      | _, _ => pure ()
      unless divisionPromotes a b do return none
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| tl.cdiv($a, $b)))
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) =>
      if let some (a, b) ← bitwiseInt8? env a b then
        return some (← `(tritonExpr| (($a & $b)).to(tl.int8)))
      let some (a, b) ← promotePair? env a b (integers := Bool.true) | return none
      return some (← `(tritonExpr| $a & $b))
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) =>
      if let some (a, b) ← bitwiseInt8? env a b then
        return some (← `(tritonExpr| (($a | $b)).to(tl.int8)))
      let some (a, b) ← promotePair? env a b (integers := Bool.true) | return none
      return some (← `(tritonExpr| $a | $b))
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) =>
      if let some (a, b) ← bitwiseInt8? env a b then
        return some (← `(tritonExpr| (($a ^ $b)).to(tl.int8)))
      -- `1 ^ i` is `i ^ 1`; a signed left operand is the form that expands.
      if let (some .python, some (.tensor Bool.true _)) := (operandInteger? env a, operandInteger? env b) then
        return some (← `(tritonExpr| $b ^ $a))
      let some (a, b) ← promotePair? env a b (integers := Bool.true) | return none
      return some (← `(tritonExpr| $a ^ $b))
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) =>
      let some (a, b) ← promotePair? env a b (integers := Bool.true) | return none
      return some (← `(tritonExpr| $a << $b))
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
      -- Triton chooses the arithmetic shift by the type of the operand as
      -- written: a signed value converted to an unsigned type is still
      -- shifted arithmetically, which the lowering of `>>` states itself.
      let converted := match operandInteger? env a, operandInteger? env b with
        | some (.tensor s w), some (.tensor s' w') => s && !(promoteIntegerTypes (s, w) (s', w')).1
        | _, _ => Bool.false
      if converted then return none
      -- A written integer has the type of the count.
      if let some (.tensor Bool.true width) := operandInteger? env b then
        if a.raw.getKind != choiceKind && (literalInteger? a).isSome then
          let type ← integerDTypeSyntax Bool.true width
          return some (← `(tritonExpr| tl.full([], $a, $type:tritonDType) >> $b))
      let some (a, b) ← promotePair? env a b (integers := Bool.true) | return none
      return some (← `(tritonExpr| $a >> $b))
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) =>
      let some (a, b) ← promotePair? env a b (floats := Bool.true) (doubles := Bool.true) | return none
      return some (← `(tritonExpr| $a < $b))
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) =>
      let some (a, b) ← promotePair? env a b (floats := Bool.true) (doubles := Bool.true) | return none
      return some (← `(tritonExpr| $a <= $b))
  | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) =>
      let some (a, b) ← promotePair? env a b (floats := Bool.true) (doubles := Bool.true) | return none
      return some (← `(tritonExpr| $a > $b))
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) =>
      let some (a, b) ← promotePair? env a b (floats := Bool.true) (doubles := Bool.true) | return none
      return some (← `(tritonExpr| $a >= $b))
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) =>
      let some (a, b) ← promotePair? env a b (floats := Bool.true) (doubles := Bool.true) | return none
      return some (← `(tritonExpr| $a == $b))
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
      let some (a, b) ← promotePair? env a b (floats := Bool.true) (doubles := Bool.true) | return none
      return some (← `(tritonExpr| $a != $b))
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr)) =>
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| tl.maximum($a, $b)))
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr)) =>
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| tl.minimum($a, $b)))
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) =>
      -- Python gives one of two constants, unconverted.
      if pythonBoolean env a && writtenConstant env b || writtenConstant env a && pythonBoolean env b then return none
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| min($a, $b)))
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) =>
      -- Python gives one of two constants, unconverted.
      if pythonBoolean env a && writtenConstant env b || writtenConstant env a && pythonBoolean env b then return none
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| max($a, $b)))
  | `(tritonExpr| tl.umulhi($a:tritonExpr, $b:tritonExpr)) =>
      let some (a, b) ← promotePair? env a b (integers := Bool.true) | return none
      return some (← `(tritonExpr| tl.umulhi($a, $b)))
  | `(tritonExpr| tl.join($a:tritonExpr, $b:tritonExpr)) =>
      let some (a, b) ← joinedOperands? env a b | return none
      return some (← `(tritonExpr| tl.join($a, $b)))
  | `(tritonExpr| tl.interleave($a:tritonExpr, $b:tritonExpr)) =>
      let some (a, b) ← joinedOperands? env a b | return none
      return some (← `(tritonExpr| tl.interleave($a, $b)))
  | `(tritonExpr| tl.cat($a:tritonExpr, $b:tritonExpr $[, can_reorder = $flag?]? $[, dim = $dim?]?)) =>
      let some (a, b) ← joinedOperands? env a b | return none
      return some (← `(tritonExpr| tl.cat($a:tritonExpr, $b:tritonExpr $[, can_reorder = $flag?]? $[, dim = $dim?]?)))
  | `(tritonExpr| tl.where($c:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
      let some (a, b) ← promotePair? env a b (doubles := Bool.true) | return none
      return some (← `(tritonExpr| tl.where($c, $a, $b)))
  | `(tritonExpr| tl.fma($x:tritonExpr, $y:tritonExpr, $z:tritonExpr)) =>
      let some (x, y, z) ← promoteFma? env x y z | return none
      return some (← `(tritonExpr| tl.fma($x, $y, $z)))
  | `(tritonExpr| tl.clamp($x:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
      if let some (x, a) ← promotePair? env x a then return some (← `(tritonExpr| tl.clamp($x, $a, $b)))
      let some (x, b) ← promotePair? env x b | return none
      return some (← `(tritonExpr| tl.clamp($x, $a, $b)))
  | _ => return none
where
  /-- Triton rejects a signed and an unsigned operand (a Bool tensor is
  unsigned) in a division; that check reads the operands as written. -/
  divisionPromotes (a b : TSyntax `tritonExpr) : Bool := !dividesSignedByUnsigned env a b

/-- `a if c else b` for a condition known when the kernel is compiled, with a
Python integer in a branch: Triton visits the chosen branch only. Two Python
integers give a Python integer. A Python integer beside an int32 tensor is
int32 once it is assigned; beside another tensor the type of the result would
depend on the condition. -/
partial def staticIntegerChoice? (env : Env) (c : EOut) (a b : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  let python (e : TSyntax `tritonExpr) : Bool := operandInteger? env e == some .python
  let written (e : TSyntax `tritonExpr) : MacroM (TSyntax `term × Bool) := do
    if let some number ← namedPythonInteger? env e then return number
    match pythonIntegerLiteralValue? e with
    | some v =>
        let n : TSyntax `term := ⟨Syntax.mkNumLit (toString v.natAbs)⟩
        if v < 0 then return (← `((-($n : Int))), Bool.false) else return (n, Bool.true)
    | none => Macro.throwErrorAt e "conditional expression: assign this integer to a variable first"
  match python a, python b with
  | Bool.true, Bool.true =>
      -- The index of `tl.static_range` is a register of its own.
      let register (e : TSyntax `tritonExpr) : MacroM Bool := do
        return (← namedPythonInteger? env e).isNone && (pythonIntegerLiteralValue? e).isNone
      if (← register a) || (← register b) then return none
      let (x, nx) ← written a
      let (y, ny) ← written b
      if nx && ny then
        return some ⟨← `(Op.ite $c.term (Op.constNat $x) (Op.constNat $y)), .nat, SInfo.scalar, none, none⟩
      let x ← if nx then `((($x : Nat) : Int)) else pure x
      let y ← if ny then `((($y : Nat) : Int)) else pure y
      return some ⟨← `(Op.ite $c.term (Op.constInt $x) (Op.constInt $y)), .int, SInfo.scalar, none, none⟩
  | Bool.false, Bool.false => return none
  | first, _ =>
      let (number, tensor) := if first then (a, b) else (b, a)
      match operandInteger? env tensor with
      | some (.tensor Bool.true 32) =>
          if let some v := pythonIntegerLiteralValue? number then
            unless -(2^31 : Int) ≤ v && v < 2^31 do
              Macro.throwErrorAt number "conditional expression: this integer is outside int32, the type of the other branch"
          return none
      | some (.tensor signed width) =>
          let type := (if signed then "tl.int" else "tl.uint") ++ toString width
          Macro.throwErrorAt number ("conditional expression: the other branch is a " ++ type ++
            " tensor, so the type of the result would depend on the condition; write `tl.full([], …, " ++ type ++ ")` here")
      | _ => return none

/-- A conditional expression on constexprs that is a Python number on one path
and a floating tensor on the other, also with a number added to it or the like:
whether the number is a float, and the type of the tensor with its place in
Triton's order. -/
partial def numberOrFloatingTensor? (env : Env) (e : TSyntax `tritonExpr) :
    MacroM (Option (Bool × Nat × TSyntax `tritonDType)) := do
  -- A choice of numbers is a number, and a float where each of them is one.
  let rec number? (e : TSyntax `tritonExpr) : Option Bool :=
    if floatConstantSyntax e || (namedPythonFloat? e).isSome then some Bool.true
    else if certainPythonInteger env e then some Bool.false
    else match e with
      | `(tritonExpr| ($e:tritonExpr)) => number? e
      | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
          if staticConditionSyntax env c then do return (← number? a) && (← number? b) else none
      | _ => none
  let beside (a b : TSyntax `tritonExpr) := do
    if (number? a).isSome then numberOrFloatingTensor? env b
    else if (number? b).isSome then numberOrFloatingTensor? env a
    else return none
  match e with
  | `(tritonExpr| ($e:tritonExpr)) | `(tritonExpr| -$e:tritonExpr) => numberOrFloatingTensor? env e
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => beside a b
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      unless staticConditionSyntax env c do return none
      match number? a, number? b with
      | some _, some _ => return none
      | some isFloat, none => return (← floatingType? env b).map fun type => (isFloat, type)
      | none, some isFloat => return (← floatingType? env a).map fun type => (isFloat, type)
      | none, none => return (← numberOrFloatingTensor? env a) <|> (← numberOrFloatingTensor? env b)
  | _ => return none

/-- `numberOrFloatingTensor?` among `others`, the values that Triton gives one
type with it: alone the number becomes an fp32 or int32 tensor, and beside a
floating tensor it takes the type of that. -/
partial def checkNumberOrTensor (env : Env) (e : TSyntax `tritonExpr)
    (others : List (TSyntax `tritonExpr) := []) : MacroM Unit := do
  let some (isFloat, rank, dtype) ← numberOrFloatingTensor? env e | return
  let types ← others.filterMapM (floatingType? env)
  if types.any (·.1 ≥ rank) || (types.isEmpty && isFloat && rank == 2) then return
  rejectNumberOrTensor e dtype

partial def rejectNumberOrTensor {α : Type} (e : TSyntax `tritonExpr) (dtype : TSyntax `tritonDType) : MacroM α := do
  let shown := ErrorText.shown dtype
  Macro.throwErrorAt e s!"conditional expression: for some values of the constexprs this is a Python number and for others \
    a {shown} tensor, so the type of the result would depend on them; write `tl.full([], …, {shown})` for the number"

/-- An operand that is `x if c else 3` for a constexpr `c` and an int32 tensor
`x` has type int32 on one path and is a Python integer on the other. Beside an
operand of another integer type the two give different results. -/
partial def checkStaticChoiceOperand (env : Env) (stx : TSyntax `tritonExpr) : MacroM Unit := do
  -- Whether the value is a Python integer on a path, and a tensor on a path.
  let rec kinds : TSyntax `tritonExpr → Bool × Bool
    | `(tritonExpr| ($e:tritonExpr)) | `(tritonExpr| -$e:tritonExpr) | `(tritonExpr| ~$e:tritonExpr) => kinds e
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) | `(tritonExpr| $a:tritonExpr & $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
        let (x, y) := (kinds a, kinds b)
        (x.1 && y.1, x.2 || y.2)
    | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
        if staticConditionSyntax env c then
          let (x, y) := (kinds a, kinds b)
          (x.1 || y.1, x.2 || y.2)
        else (Bool.false, Bool.true)
    | e => let python := operandInteger? env e == some .python; (python, !python)
  let mixed (e : TSyntax `tritonExpr) : Bool :=
    (e.raw.find? fun node => Constants.isChoice ⟨node⟩).isSome && kinds e == (Bool.true, Bool.true)
  let operands := stx.raw.getArgs.toList.filterMap fun arg =>
    if arg.isAtom || arg.isIdent || arg.isOfKind nullKind then none else some (⟨arg⟩ : TSyntax `tritonExpr)
  let keepsPaths := match stx with
    | `(tritonExpr| ($_:tritonExpr)) | `(tritonExpr| -$_:tritonExpr)
    | `(tritonExpr| ($_:tritonExpr if $_:tritonExpr else $_:tritonExpr))
    | `(tritonExpr| tl.implicit_store_cast($_:tritonExpr, $_:tritonDType))
    | `(tritonExpr| tl.cast($_:tritonExpr, $_:tritonDType))
    -- It promotes nothing, and has no value where the types differ.
    | `(tritonExpr| tl.fdiv($_:tritonExpr, $_:tritonExpr)) => Bool.true
    | e => (methodCast? e).isSome
  unless keepsPaths || (← numberOrFloatingTensor? env stx).isSome do
    for i in [0:operands.length] do
      checkNumberOrTensor env operands[i]! (operands.eraseIdx i)
  let [a, b] := operands | return
  for (choice, other) in [(a, b), (b, a)] do
    if mixed choice then
      match operandInteger? env other with
      | none | some .python | some (.tensor Bool.true 32) => pure ()
      | _ => Macro.throwErrorAt choice "assign this conditional expression to a variable first: its type depends on the condition"

/-- `max`, `triton.cdiv`, `and`, `or` and the conditional expression. They are
apart from `expandExprCore`: with a parenthesized conditional expression after
`($e)` in one match Lean 4.29 cannot infer the type of the alternatives. -/
partial def expandPythonForm? (env : Env) (stx : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  match stx with
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => do
      -- Triton computes `max` of constants itself and emits `tl.maximum`
      -- when one of the values is a tensor (`builtin_max`).
      let known (e : TSyntax `tritonExpr) : Bool := compileTimeConstant env e || pythonBoolean env e
      if known a && known b then
        some <$> expandMinMax expandExpr env "max" (← `(Op.gt)) a b
      else some <$> expandExpr env (← `(tritonExpr| tl.maximum($a, $b)))
  | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr)) => do
      unless pythonIntegerSyntax env a && pythonIntegerSyntax env b do
        Macro.throwErrorAt stx "triton.cdiv is a function of the host package and takes Python integers; write tl.cdiv for a tensor"
      some <$> expandExpr env (← `(tritonExpr| tl.cdiv($a, $b)))
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => do
      some <$> expandPythonBool expandExpr env Bool.true a b
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => do
      some <$> expandPythonBool expandExpr env Bool.false a b
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) => do
      -- Under a condition that is a tensor Triton makes each branch a tensor
      -- on its own and requires one type (`visit_IfExp`).
      unless staticConditionSyntax env c do
        checkNumberOrTensor env a
        checkNumberOrTensor env b
        match integerTypeOf env none a,
            integerTypeOf env none b with
        | some x, some y =>
            unless x.asTensor a == y.asTensor b do
              Macro.throwErrorAt a ("conditional expression: under a condition that is a tensor the " ++
                "two branches must have one integer type; Triton rejects this (inconsistent types)")
        | _, _ => pure ()
      let c' ← expandBoolCondition env c
      if staticConditionSyntax env c then
        if let some out ← staticIntegerChoice? env c' a b then return some out
        -- The number takes the type of a narrow tensor on no path.
        if let some (_, rank, dtype) ← numberOrFloatingTensor? env stx then
          if rank < 2 then rejectNumberOrTensor stx dtype
      -- There a Python integer branch is a tensor of its own type
      -- (`to_tensor`: int32, else uint32, else int64, else uint64).
      let asTensor (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
        if staticConditionSyntax env c then return e
        match pythonIntegerLiteralValue? e with
        | some v =>
            if -2147483648 ≤ v && v < 2147483648 then `(tritonExpr| tl.full([], $e, tl.int32))
            else if 0 ≤ v && v < 4294967296 then `(tritonExpr| tl.full([], $e, tl.uint32))
            else if -9223372036854775808 ≤ v && v < 9223372036854775808 then
              `(tritonExpr| tl.full([], $e, tl.int64))
            else if 0 ≤ v && v < 18446744073709551616 then `(tritonExpr| tl.full([], $e, tl.uint64))
            else Macro.throwErrorAt e "conditional expression: this integer fits no Triton integer type"
        | none => pure e
      let (a2, b2) := (← asTensor a, ← asTensor b)
      let x ← expandOperand expandExpr env a2
      if !staticConditionSyntax env c && x.out.dtype == .blockPtr && !env.copiesLostPointer &&
          BlockPointers.lostValue (BlockPointers.pointerValue env) (fun _ => Bool.false) (staticConditionSyntax env) stx then
        Macro.throwErrorAt a ("conditional expression: Triton cannot compile a choice between two block " ++
          "pointers under a condition that is a tensor. Make one block pointer and choose its offsets")
      let y ← expandOperand expandExpr env b2
      unless staticConditionSyntax env c do
        for branch in [a2, b2] do
          if floatOfEitherType branch then
            Macro.throwErrorAt branch ("conditional expression: under a condition that is a tensor the " ++
              "two branches must have one float type, and the value of this number decides whether it is " ++
              "fp32 or fp64 in Triton; give it a type with tl.full([], ..., tl.float32) or tl.float64")
        unless x.out.shape.sameLengths y.out.shape do
          Macro.throwErrorAt a ("conditional expression: under a condition that is a tensor the " ++
            "two branches must have one shape; Triton rejects this (inconsistent types)")
        let floatRank (e : TSyntax `tritonExpr) : MacroM (Option Nat) :=
          return (← floatingOperandType? env e).map (·.1)
        if let (some x, some y) := (← floatRank a2, ← floatRank b2) then
          unless x == y do
            Macro.throwErrorAt a ("conditional expression: under a condition that is a tensor the " ++
              "two branches must have one float type; Triton rejects this (inconsistent types)")
      some <$> expandIteFromCond env c' x y (static := staticConditionSyntax env c)
  | _ => return none

partial def expandExprCore (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  rejectIntegerFunctionArgument env stx
  rejectConstantMember env stx
  if dividesByZero env stx then
    -- Python has no quotient there. The walk (`Typing/Walk.lean`) rejects a kernel that comes to it for all constants.
    return ⟨← `(Op.intToReal (Op.intRequire (Op.constBool Bool.false) (Op.constInt 0))), .real, SInfo.scalar, none, none⟩
  if let some typed ← doubleNumbers? env stx then return ← expandExprCore env typed
  if let some typed ← typedNumberOperand? env stx then return ← expandExprCore env typed
  checkStaticChoiceOperand env stx
  if let some random ← expandRandomLibraryExpr? env stx then return random
  if let some out ← expandIndexNumber env stx then return out
  if let `(tritonExpr| tl.__python_integer($number:tritonExpr, $dtype:tritonDType)) := stx then
    return ← expandTypedNumber env number dtype
  if let some counted ← constantBoolBesideInteger? env stx then return ← expandExprCore env counted
  if let some typed ← typeNumberBesideUnsigned? env stx then return ← expandExprCore env typed
  if let some shifted ← shiftByBool? env stx then return ← expandExprCore env shifted
  checkPythonIntegerBesideTensor env stx
  -- Triton 3.7.1 makes both operands of a comparison, `tl.maximum` and
  -- `tl.minimum` tensors and promotes them. A written integer of an unsigned type
  -- (2^31 and above) converts a signed, a narrower or a Bool operand to that
  -- type: the conversion is written here so that the operation is the
  -- unsigned one.
  let unsignedLiteral (e : TSyntax `tritonExpr) : Option Nat :=
    if integerType? env e == some .python then
      match literalTensorType? e with
      | some (Bool.false, width) => some width
      | _ => none
    else none
  let convertBeside (literal other : TSyntax `tritonExpr) :
      MacroM (Option (TSyntax `tritonExpr)) := do
    let some width := unsignedLiteral literal | return none
    -- A load from a floating pointer is no integer (`none`).
    let otherType := integerTypeOf env none other
    let convert : Bool := match otherType with
      | some (.tensor signed otherWidth) =>
          (promoteIntegerTypes (signed, otherWidth) (Bool.false, width) != (signed, otherWidth))
      | some .bool => Bool.true
      | _ => Bool.false
    if !convert then return none
    let target := match otherType with
      | some (.tensor signed otherWidth) => promoteIntegerTypes (signed, otherWidth) (Bool.false, width)
      | _ => (Bool.false, width)
    let dtype ← integerDTypeSyntax target.1 target.2
    return some (← `(tritonExpr| (($other)).to($dtype:tritonDType)))
  -- Two written integers become tensors too: `tl.minimum(2, 3)` is an int32
  -- tensor, and no Python number. A Python Bool takes the type of the integer.
  let numberTensor (e other : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
    if pythonBoolean env other then return ← numberTensor? e
    let some (signed, width) := literalTensorType? other | return none
    if pythonBoolean env e then
      let dtype ← integerDTypeSyntax signed width
      return some (← `(tritonExpr| tl.cast($e, $dtype:tritonDType)))
    numberTensor? e
  -- `True` and `False` are fp32 beside a Python float and int32 beside a named
  -- integer.
  let boolTensor (e other : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
    unless boolLiteralSyntax env e && !pythonBoolean env other do return none
    if floatConstantSyntax other || (namedPythonFloat? other).isSome then
      return some (← `(tritonExpr| tl.cast($e, tl.float32)))
    if unwrittenInteger env other then return some (← `(tritonExpr| tl.cast($e, tl.int32)))
    return none
  -- A named integer beside a written one that makes the result unsigned: its
  -- own type decides, so it is a tensor first too.
  let besideUnsigned (e other : TSyntax `tritonExpr) : Bool :=
    (literalTensorType? other).any (!·.1) && (literalTensorType? e).isNone && unwrittenInteger env e
  let namedTensor (e other : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
    if besideUnsigned e other then return some (← `(tritonExpr| tl.cast(tl.to_tensor($e), tl.int32)))
    return none
  let promoted? : Option (TSyntax `tritonExpr) ← (do
    match stx with
    | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) =>
        if let some a2 ← convertBeside b a then return some (← `(tritonExpr| $a2 < $b))
        if let some b2 ← convertBeside a b then return some (← `(tritonExpr| $a < $b2))
        return none
    | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) =>
        if let some a2 ← convertBeside b a then return some (← `(tritonExpr| $a2 > $b))
        if let some b2 ← convertBeside a b then return some (← `(tritonExpr| $a > $b2))
        return none
    | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) =>
        if let some a2 ← convertBeside b a then return some (← `(tritonExpr| $a2 <= $b))
        if let some b2 ← convertBeside a b then return some (← `(tritonExpr| $a <= $b2))
        return none
    | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) =>
        if let some a2 ← convertBeside b a then return some (← `(tritonExpr| $a2 >= $b))
        if let some b2 ← convertBeside a b then return some (← `(tritonExpr| $a >= $b2))
        return none
    | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) =>
        if let some a2 ← convertBeside b a then return some (← `(tritonExpr| $a2 == $b))
        if let some b2 ← convertBeside a b then return some (← `(tritonExpr| $a == $b2))
        return none
    | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
        if let some a2 ← convertBeside b a then return some (← `(tritonExpr| $a2 != $b))
        if let some b2 ← convertBeside a b then return some (← `(tritonExpr| $a != $b2))
        return none
    | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr)) =>
        if let some a2 ← numberTensor a b then return some (← `(tritonExpr| tl.maximum($a2, $b)))
        if let some a2 ← boolTensor a b then return some (← `(tritonExpr| tl.maximum($a2, $b)))
        if let some b2 ← boolTensor b a then return some (← `(tritonExpr| tl.maximum($a, $b2)))
        if let some a2 ← namedTensor a b then return some (← `(tritonExpr| tl.maximum($a2, $b)))
        if let some b2 ← namedTensor b a then return some (← `(tritonExpr| tl.maximum($a, $b2)))
        if let some a2 ← convertBeside b a then return some (← `(tritonExpr| tl.maximum($a2, $b)))
        if let some b2 ← convertBeside a b then return some (← `(tritonExpr| tl.maximum($a, $b2)))
        return none
    | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr)) =>
        if let some a2 ← numberTensor a b then return some (← `(tritonExpr| tl.minimum($a2, $b)))
        if let some a2 ← boolTensor a b then return some (← `(tritonExpr| tl.minimum($a2, $b)))
        if let some b2 ← boolTensor b a then return some (← `(tritonExpr| tl.minimum($a, $b2)))
        if let some a2 ← namedTensor a b then return some (← `(tritonExpr| tl.minimum($a2, $b)))
        if let some b2 ← namedTensor b a then return some (← `(tritonExpr| tl.minimum($a, $b2)))
        if let some a2 ← convertBeside b a then return some (← `(tritonExpr| tl.minimum($a2, $b)))
        if let some b2 ← convertBeside a b then return some (← `(tritonExpr| tl.minimum($a, $b2)))
        return none
    | `(tritonExpr| tl.abs($a:tritonExpr)) =>
        if let some a2 ← numberTensor? a then return some (← `(tritonExpr| tl.abs($a2)))
        return none
    -- `tl.where` gives two Python integers their common type and then puts
    -- each into it (`binary_op_type_checking_impl`).
    | `(tritonExpr| tl.where($c:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
        -- A named integer must fit the unsigned type, as beside a tensor.
        if besideUnsigned a b then
          if let some b2 ← numberTensor? b then return some (← `(tritonExpr| tl.where($c, $a, $b2)))
        if besideUnsigned b a then
          if let some a2 ← numberTensor? a then return some (← `(tritonExpr| tl.where($c, $a2, $b)))
        if let (some ta, some tb) := (literalTensorType? a, literalTensorType? b) then
          if !(promoteIntegerTypes ta tb).1 then
            for branch in [a, b] do
              if (integerLiteral? branch).any (· < 0) then
                Macro.throwErrorAt branch ("tl.where: the other integer makes the result unsigned, and Triton rejects " ++
                  "a negative Python integer beside an unsigned one. Convert one of them, for example with tl.full([], x, tl.int64)")
        return none
    -- `tl.umulhi` makes a Python integer a tensor of its own type and
    -- promotes the two operands.
    | `(tritonExpr| tl.umulhi($a:tritonExpr, $b:tritonExpr)) =>
        for operand in [a, b] do
          let accepted : Bool := match operandInteger? env operand with
            | some (.tensor _ width) => decide (width ≥ 32)
            | some .bool => pythonBoolean env operand && !(pythonBoolean env a && pythonBoolean env b)
            | _ => Bool.true
          unless accepted do
            Macro.throwErrorAt operand "tl.umulhi: Triton takes int32, int64, uint32 and uint64 operands"
        -- The type of the tensor that an operand is or becomes; a named
        -- integer is an int32 tensor, and a Python Bool takes the type beside
        -- it.
        let own (e : TSyntax `tritonExpr) : Option (Bool × Nat) :=
          if integerType? env e == some .python then
            literalTensorType? e <|> (if unwrittenInteger env e then some (Bool.true, 32) else none)
          else if pythonBoolean env e then some (Bool.false, 1)
          else tensorIntegerType? env e
        let some (ownA, ownB) := (own a).bind fun x => (own b).map fun y => (x, y) | return none
        let number (e : TSyntax `tritonExpr) : Bool := integerType? env e == some .python
        unless number a || number b || pythonBoolean env a || pythonBoolean env b || ownA.1 != ownB.1 do return none
        let target := promoteIntegerTypes ownA ownB
        let targetDType ← integerDTypeSyntax target.1 target.2
        let operand (e : TSyntax `tritonExpr) (type : Bool × Nat) : MacroM (TSyntax `tritonExpr) := do
          if number e then
            let dtype ← integerDTypeSyntax type.1 type.2
            let tensor ← if (literalTensorType? e).isSome then `(tritonExpr| tl.full([], $e, $dtype:tritonDType))
              else `(tritonExpr| tl.cast(tl.to_tensor($e), $dtype:tritonDType))
            if type == target then return tensor else `(tritonExpr| ($tensor).to($targetDType:tritonDType))
          else if pythonBoolean env e then `(tritonExpr| tl.cast($e, $targetDType:tritonDType))
          else if type == target then return e else `(tritonExpr| (($e)).to($targetDType:tritonDType))
        let a2 ← operand a ownA
        let b2 ← operand b ownB
        return some (← `(tritonExpr| tl.umulhi($a2, $b2)))
    | _ => return none)
  if let some promoted := promoted? <|> (← boolBesideLargeInteger? env stx) then return ← expandExprCore env promoted
  if let some converted ← namedIntegerOperand? env stx then return ← expandExprCore env converted
  if let some promoted ← promoteOperands? env stx then return ← expandExprCore env promoted
  if let some out ← expandPythonForm? env stx then return out
  -- Python's `True` and `False`. Beside a Bool tensor they are Bool
  -- constants; beside any other tensor Triton converts them like a Bool
  -- tensor, to 1 and 0 of that type.
  if let `(tritonExpr| $i:ident) := stx then
    let name := i.getId.toString
    if (name == "True" || name == "False") && !env.any (fun entry => entry.1 == name) then
      let term ← if name == "True" then `(Op.constBool Bool.true) else `(Op.constBool Bool.false)
      return ⟨term, .bool, SInfo.scalar, none, none⟩
  -- Python evaluates arithmetic on literals before Triton sees it.
  if let some literal ← foldedPythonNumber? stx then
    return ← expandExpr env literal
  -- The `add.u32` assembly adds the 32-bit patterns of its operands. Triton
  -- 3.7.1 passes any operand type through; the bits of a float, or a 64-bit
  -- value in a 32-bit register, are not modelled, so only 32-bit integers
  -- are accepted.
  if let `(tritonExpr| tl.asm_word32_operand($value:tritonExpr)) := stx then
    let value' ← expandExpr env value
    let signed? := signedWidthIn env value
    let unsigned? := unsignedWidthIn env value
    let word := value'.dtype == .int32 ||
      (value'.dtype == .int && signed? == some 32 && unsigned?.isNone) ||
      (value'.dtype == .nat && unsigned? == some 32)
    unless word do
      Macro.throwError "tl.inline_asm_elementwise: an operand that is not a 32-bit integer; the assembly adds its bit pattern, which is modelled only for int32 and uint32 operands"
    return value'
  if let `(tritonExpr| tl.implicit_store_cast($value:tritonExpr, $dtype:tritonDType)) := stx then
    let value' ← expandExpr env value
    withRef value <| rejectPointerValue "tl.store: the value" value'.dtype
    let dst ← expandDType dtype
    let floating := match dst with
      | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => Bool.true
      | _ => Bool.false
    let same := if dst == .fp32 then
        value'.dtype == .real && value'.computeDType? == some .fp32
      else if dst == .real then
        value'.dtype == .real && value'.computeDType? == some .real
      else dst == value'.dtype
    if floating && same then
      return value'
    return ← expandExpr env (← `(tritonExpr| tl.cast($value:tritonExpr, $dtype:tritonDType)))
  -- The source's explicit output-pointer cast can be Bool -> Bool. Preserve
  -- its actual operand instead of treating the register as a numeric load.
  if let some (e, dt) := methodCast? stx then
    if (← expandDType dt) == .bool then
      let e ← if e.raw.isIdent then do
        let i : TSyntax `ident := ⟨e.raw⟩
        `(tritonExpr| $i:ident)
      else pure e
      let original ← expandExpr env e
      if original.dtype == .bool then return original
  if let some (e, dt) := methodBitcast? stx then
    let e ← if e.raw.isIdent then do
      let i : TSyntax `ident := ⟨e.raw⟩
      `(tritonExpr| $i:ident)
    else pure e
    return ← expandExpr env (← `(tritonExpr| tl.bitcast($e:tritonExpr, $dt:tritonDType)))
  if stx.raw.getKind == ``tritonDottedIdentMethodCast then
    let args := stx.raw.getArgs
    if h : args.size = 4 then
      let i : TSyntax `ident := ⟨args[0]⟩
      let dt : TSyntax `tritonDType := ⟨args[2]⟩
      match dottedToBaseName? i with
      | some name =>
          let e' ← expandIdentRefByName env name
          let dst ← expandDType dt
          -- A Bool converts to a floating type as 1 or 0, which are exact in
          -- every floating type, so a narrow destination is reached through
          -- fp32.
          if e'.dtype == .bool then
            let source := mkIdent (Name.mkSimple name)
            if dst == .f8e4 || dst == .f8e5 then
              Macro.throwErrorAt stx "Triton has no conversion from an integer or a Bool to an 8-bit float; convert to tl.float32 first"
            if dst == .fp16 || dst == .bf16 then
              return ← expandExpr env
                (← `(tritonExpr| ($source:ident).to(tl.int32).to(tl.float32).to($dt:tritonDType)))
            if dst == .fp32 || dst == .real then
              return ← expandExpr env (← `(tritonExpr| ($source:ident).to(tl.int32).to($dt:tritonDType)))
          if let some cast ← machineIntegerCast? dt e'
              (srcUnsignedWidth := envUnsignedWidth? env name) then return cast
          match dst with
          | .bool =>
              -- Triton converts to Bool by comparing with zero.
              if e'.dtype == .bool then pure e'
              else
                let source := mkIdent (Name.mkSimple name)
                expandExpr env (← `(tritonExpr| $source:ident != 0))
          | .nat =>
              match e'.dtype with
              | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
                  Macro.throwError "float-to-unsigned cast requires an explicit supported target width"
              | .int | .int8 | .int32 =>
                  pure ⟨← `(Op.castIntToNat $e'.term), .nat, e'.shape, none, none⟩
              | .bool =>
                  pure ⟨← `(Op.castIntToNat (Op.boolToInt $e'.term)), .nat, e'.shape, none, none⟩
              | _ => e'.convertible
          | .int =>
              match e'.dtype with
              | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
                  Macro.throwError "float-to-signed cast requires an explicit supported target width"
              | .nat =>
                  pure ⟨← `(Op.castNatToInt $e'.term), .int, e'.shape, none, none⟩
              | _ => return (← e'.convertible).integerIdentityCast dt
          | .fp32 =>
              explicitFloatCast .fp32 e'
          | .real =>
              explicitFloatCast .real e'
          | _ =>
              let source := mkIdent (Name.mkSimple name)
              explicitFloatCast dst e' (width32 := integerWidth32 env (← `(tritonExpr| $source:ident)))
      | none => ErrorText.unsupported stx.raw
    else
      ErrorText.unsupported stx.raw
  else
  if stx.raw.getKind == ``tritonMethodCastElementTy ||
      stx.raw.getKind == ``tritonMethodCastDTypeIdent ||
      stx.raw.getKind == ``tritonMethodCastElementTyIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastDTypeIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastDTypeIdentSpaced ||
      stx.raw.getKind == ``tritonIdentMethodCastElementTyIdent ||
      stx.raw.getKind == ``tritonIdentMethodCastElementTyIdentSpaced then
    let args := stx.raw.getArgs
    if h : 0 < args.size then
      let e : TSyntax `tritonExpr := ⟨args[0]⟩
      rejectUnknownCastTarget env stx
      let target := (← methodCastTargetDType? stx).orElse
        (fun _ => methodCastRegisterDType? env stx)
      match target with
      | some .int =>
          let original ← expandExpr env e
          if methodCastTargetName? stx == some `tl.int32 then
            if let some cast ← machineIntegerCast? (← `(tritonDType| tl.int32)) original then
              return cast
          expandIntExpectedExpr env e
      | some .nat => expandNatExpectedExpr env e
      | some dst =>
          match dst with
          | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
              let value ← expandExpr env e
              -- A Bool has a conversion of its own, where the type is written.
              if value.dtype == .bool then
                if let some type ← elementDTypeSyntax? { carrier := dst, float64 := dst == .real } then
                  return ← expandExpr env (← `(tritonExpr| ($e:tritonExpr).to($type:tritonDType)))
              explicitFloatCast dst value (width32 := integerWidth32 env e)
          | _ => expandExpr env e
      | none => expandExpr env e
    else
      ErrorText.unsupported stx.raw
  else
  match ← roundingModeCast? stx with
  | some (e, dt, modeLit) =>
      -- Triton 3.7.1 `semantic.cast`: the option is allowed only on a
      -- narrowing floating conversion (or a same-type no-op, which returns
      -- the operand); "rtne" is the default rounding. Of the "rtz"
      -- conversions only fp32 to fp16, bf16 and float8e5 compile for sm_90.
      let mode := modeLit.getString
      unless mode == "rtne" || mode == "rtz" do
        Macro.throwError ("fp_downcast_rounding: Triton 3.7.1 accepts only \"rtne\" and \"rtz\", not \"" ++
          mode ++ "\"")
      let e' ← expandExpr env e
      let dst ← expandDType dt
      let some sw ← floatSourceWidth? e'
        | Macro.throwError "fp_downcast_rounding: the operand must be a floating value of known precision"
      let some dw := floatTargetWidth? dst
        | Macro.throwError "fp_downcast_rounding: the destination must be a floating type"
      let sameType := sw == dw && (dw ≥ 32 || e'.dtype == dst)
      if sameType then
        explicitFloatCast dst e'
      else if dw < sw then
        if mode == "rtne" then
          explicitFloatCast dst e'
        else
          unless sw == 32 && (dst == .fp16 || dst == .bf16 || dst == .f8e5) do
            Macro.throwError
              "fp_downcast_rounding=\"rtz\": Triton 3.7.1 does not compile this conversion for sm_90; only fp32 to fp16, bf16 or float8e5 is supported"
          let srcProof ← e'.dtype.floatProof
          let dstProof ← dst.floatProof
          let alg ← `(Op.castFloatTowardZero $srcProof $dstProof $e'.term)
          let child ← e'.scopedFloatingTerm
          let fp ← `(Op.castFloatTowardZero $srcProof $dstProof $child)
          let ct ← if fp.raw == alg.raw then pure none
            else pure (some (← `(ComputeExpr.alg $fp)))
          pure ⟨alg, dst, e'.shape, ct, none⟩
      else
        Macro.throwError
          "fp_downcast_rounding: Triton 3.7.1 accepts this option only on a narrowing floating conversion"
  | none =>
  match methodCast? stx with
  | some (e, dt) =>
      let dst ← expandDType dt
      match dst with
      | .bool =>
          let rec expandBoolLoadCast (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
            match e with
            | `(tritonExpr| ($inner:tritonExpr)) =>
                expandBoolLoadCast inner
            | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
                unless readsBool env p do return none
                pure (some (← expandLoad expandExpr expandStaticPtrExpr env p kwargs (some .bool) (some mask)))
            | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
                unless readsBool env p do return none
                pure (some (← expandLoad expandExpr expandStaticPtrExpr env p kwargs (some .bool)))
            | _ =>
                pure none
          match ← expandBoolLoadCast e with
          | some out => pure out
          | none =>
              -- Triton converts to Bool by comparing with zero.
              let e' ← expandExpr env e
              if e'.dtype == .bool then pure e'
              else expandExpr env (← `(tritonExpr| ($e) != 0))
      | _ =>
          let e' ← expandExpr env e
          -- A Bool converts to a floating type as 1 or 0.
          if e'.dtype == .bool then
            if dst == .f8e4 || dst == .f8e5 then
              Macro.throwErrorAt stx "Triton has no conversion from an integer or a Bool to an 8-bit float; convert to tl.float32 first"
            if dst == .fp16 || dst == .bf16 then
              return ← expandExpr env
                (← `(tritonExpr| ($e).to(tl.int32).to(tl.float32).to($dt:tritonDType)))
            if dst == .fp32 || dst == .real then
              return ← expandExpr env (← `(tritonExpr| ($e).to(tl.int32).to($dt:tritonDType)))
          if let some cast ← machineIntegerCast? dt e'
              (srcUnsignedWidth := unsignedWidth? env e) then return cast
          match e'.dtype, dst with
          | .real, .nat | .fp32, .nat | .fp16, .nat | .bf16, .nat
          | .f8e4, .nat | .f8e5, .nat
          | .floatVar _, .nat =>
              Macro.throwError "float-to-unsigned cast requires an explicit supported target width"
          | .int, .nat | .int8, .nat | .int32, .nat =>
              pure ⟨← `(Op.castIntToNat $e'.term), .nat, e'.shape, none, none⟩
          | .bool, .nat =>
              pure ⟨← `(Op.castIntToNat (Op.boolToInt $e'.term)), .nat, e'.shape, none, none⟩
          | .real, .int | .fp32, .int | .fp16, .int | .bf16, .int
          | .f8e4, .int | .f8e5, .int
          | .floatVar _, .int =>
              Macro.throwError "float-to-signed cast requires an explicit supported target width"
          | .nat, .int =>
              pure ⟨← `(Op.castNatToInt $e'.term), .int, e'.shape, none, none⟩
          | _, .int =>
              return (← e'.convertible).integerIdentityCast dt
          | _, .fp32 =>
              explicitFloatCast .fp32 e'
          | _, .real =>
              explicitFloatCast .real e'
          | _, _ =>
              -- `tl.cast($(c), tl.bfloat16)`: the Lean value is a Python number.
              explicitFloatCast dst (← antiquoteCastOperand dst e e')
                (width32 := integerWidth32 env e)
  | none =>
  match stx with
  | `(tritonExpr| $n:num) =>
      -- Bare numeric literals are `ℝ` data constants (e.g. `1` in `1 / s`).
      pure ⟨← `(Op.const $n), .real, SInfo.scalar, none, none⟩
  | `(tritonExpr| $n:scientific) =>
      checkLiteralThroughDouble stx n
      pure ⟨← `(Op.const $n), .real, SInfo.scalar, none, none⟩
  | `(tritonExpr| true) =>
      pure ⟨← `(Op.constBool Bool.true), .bool, SInfo.scalar, none, none⟩
  | `(tritonExpr| false) =>
      pure ⟨← `(Op.constBool Bool.false), .bool, SInfo.scalar, none, none⟩
  | `(tritonExpr| $i:ident) =>
      let rawName := i.getId.toString
      let userName := i.getId.getString!
      let erasedName := i.getId.eraseMacroScopes.toString
      unless env.any (fun entry =>
          entry.1 == rawName || entry.1 == userName || entry.1 == erasedName) do
        let t : TSyntax `term := ⟨i.raw⟩
        if env.pointerArguments.contains rawName then
          return ⟨← staticPointerTerm (← `(Broadcast.nil)) t (← `(Op.constNat 0)), .ptr, SInfo.scalar, none, none⟩
        return ⟨← `(Op.constNat $t), .nat, SInfo.scalar, none, none⟩
      let name :=
        if env.any (fun entry => entry.1 == rawName) then rawName
        else if env.any (fun entry => entry.1 == userName) then userName
        else erasedName
      expandIdentRefByName env name
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.fp32 $value:term : ℝ))) => do
      let some out ← suppliedFP32Literal? stx
        | Macro.throwError "invalid internal FP32 call literal"
      return out
  | `(tritonExpr| $(($t:term : ℝ))) =>
      pure ⟨← `(Op.const $t), .real, SInfo.scalar, none, none⟩
  | `(tritonExpr| $(($t:term : Real))) =>
      pure ⟨← `(Op.const $t), .real, SInfo.scalar, none, none⟩
  | `(tritonExpr| $(($t:term : Bool))) =>
      pure ⟨← `(Op.constBool $t), .bool, SInfo.scalar, none, none⟩
  | `(tritonExpr| $(($t:term : Nat))) =>
      pure ⟨← `(Op.constNat $t), .nat, SInfo.scalar, none, none⟩
  | `(tritonExpr| $(($t:term : Int))) =>
      pure ⟨← `(Op.constInt $t), .int, SInfo.scalar, none, none⟩
  | `(tritonExpr| $($t:term)) =>
      -- `$(...)` antiquote is the address/size channel: `Nat`.
      -- Data/scalar contexts reinterpret the same surface form through
      -- `expandLeanAntiquoteAs? .real` before this default is used.
      pure ⟨← `(Op.constNat $t), .nat, SInfo.scalar, none, none⟩
  | `(tritonExpr| ($e:tritonExpr)) =>
      expandExpr env e
  | `(tritonExpr| tl.program_id($e:tritonExpr)) =>
      expandProgramId e
  | `(tritonExpr| tl.program_id(axis=$e:tritonExpr)) =>
      expandProgramId e
  | `(tritonExpr| tl.num_programs($e:tritonExpr)) =>
      expandNumPrograms e
  | `(tritonExpr| tl.num_programs(axis=$e:tritonExpr)) =>
      expandNumPrograms e
  | `(tritonExpr| tl.arange($_:tritonExpr)) =>
      -- `triton.language.arange(start, end)` in Triton 3.7.1 has no default
      -- for either argument.
      (Macro.throwErrorAt stx "tl.arange: Triton requires both start and end; write tl.arange(0, n)" : MacroM EOut)
  | `(tritonExpr| tl.arange($s:tritonExpr, $e:tritonExpr)) => do
      -- Triton 3.7.1 rejects a bound outside [0, 2^32) (its `bound >> 32`
      -- test), a range that is empty, and a length that is not a power of
      -- two, in that order. With literal bounds all three are known here.
      if let (some first, some last) := (pythonIntegerLiteralValue? s, pythonIntegerLiteralValue? e) then
        if first < 0 ∨ first ≥ 2 ^ 32 ∨ last < 0 ∨ last ≥ 2 ^ 32 then
          Macro.throwErrorAt stx "tl.arange: each bound must lie in [0, 2^32): Triton rejects this (arange must fit in int32)"
        if last ≤ first then
          Macro.throwErrorAt stx "tl.arange: the end must be greater than the start: Triton rejects this"
        let length := (last - first).toNat
        if length &&& (length - 1) != 0 then
          Macro.throwErrorAt stx ("tl.arange: the length " ++ toString length ++ " is not a power of 2: Triton rejects this")
        if length > 2 ^ 20 then
          Macro.throwErrorAt stx ("tl.arange: " ++ toString length ++
            " elements exceed Triton's maximum of 1048576: Triton rejects this")
      expandArangeRange env (expandNatExpectedExpr env) s e
  | `(tritonExpr| tl.__descriptor_read($last:tritonExpr, $read:tritonExpr $[, $rows?:tritonExpr]?)) =>
      expandDescriptorRead expandExpr env last read rows?
  | `(tritonExpr| tl.__uniform32_profiled($input:tritonExpr)) => do
      expandDirectUniform32 (← expandExpr env input)
  | `(tritonExpr| tl.__signed_and64_profiled($rt:term, $left:tritonExpr, $right:tritonExpr)) => do
      let some rightType := RandomProfile.integerTypeTerm? rt |
        Macro.throwError "malformed internal signed bitwise rhs profile"
      let lhs ← expandRandIntegerExpr env .i64 left
      let rhs ← expandRandIntegerExpr env rightType right
      let (bc, shape) ← broadcastTerm lhs.shape rhs.shape "signed int64 bitwise AND"
      return ⟨← `(Op.intBitAnd 64 $bc $lhs.term $rhs.term), .int, shape, none, none⟩
  | `(tritonExpr| tl.__signed_shift64_profiled($left:tritonExpr, $count:num)) => do
      unless count.getNat < 64 do
        Macro.throwError "signed int64 right shift requires a literal count below 64"
      let lhs ← expandRandIntegerExpr env .i64 left
      let (bc, shape) ← broadcastTerm lhs.shape SInfo.scalar "signed int64 right shift"
      return ⟨← `(Op.intShiftRight $bc $lhs.term (Op.constNat $count)), .int, shape, none, none⟩
  | `(tritonExpr| tl.__rand_profiled($cfg:term, $seed:tritonExpr, $offsets:tritonExpr)) => do
      let some (seedType, offsetType) := RandomProfile.configTypes? cfg |
        Macro.throwError "tl.rand: malformed internal source profile"
      let seed' ← expandRandIntegerExpr env seedType seed
      let offsets' ← expandRandIntegerExpr env offsetType offsets
      let term ← if seed'.shape.eq SInfo.scalar then
          `(Op.rand $cfg $seed'.term $offsets'.term)
        else do
          ensureShape offsets'.shape seed'.shape
            "tl.rand: vector seeds require the same shape as offsets"
          `(Op.randTensor $cfg $seed'.term $offsets'.term)
      pure ⟨term, .real, offsets'.shape, some (← fp32ComputeExpr term), some .fp32⟩
  | `(tritonExpr| tl.rand($_:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.rand($_:tritonExpr, $_:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.rand($_:tritonExpr, $_:tritonExpr, n_rounds=$_:tritonExpr)) =>
      (Macro.throwError "the DSL does not support `tl.rand` in this statement" : MacroM EOut)
  | _ =>
      let out ← expandFloatFunction env stx
      if takesTensors stx then out.asTensor else return out

/-- Rounded division and square root, the float functions, `tl.floor`, `tl.ceil`,
`tl.clamp` and `tl.abs`. -/
partial def expandFloatFunction (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  match stx with
  | `(tritonExpr| tl.fdiv($a:tritonExpr, $b:tritonExpr, $name:ident = $_:tritonExpr)) => do
      unless name.getId.eraseMacroScopes.toString == "ieee_rounding" do
        Macro.throwError "tl.fdiv: the only keyword is `ieee_rounding`"
      -- Triton 3.7.1 ignores `ieee_rounding`: the division is `div.full.f32`
      -- on fp32 either way.
      expandExpr env (← `(tritonExpr| tl.fdiv($a, $b)))
  | `(tritonExpr| tl.fdiv($a:tritonExpr, $b:tritonExpr)) => do
      -- Triton 3.7.1's `fdiv` converts both operands to tensors, requires
      -- floating types and emits the same instruction as `/`: `div.full.f32`
      -- on fp32 and `div.rn.f64` on fp64. It promotes nothing, so the two types
      -- must be one. fp16 and bf16 do not compile, and a Python integer becomes
      -- an int32 tensor, which is rejected.
      let values (e : TSyntax `tritonExpr) := (staticValues? env (withoutSign e)).getD [e]
      let rank (e : TSyntax `tritonExpr) : MacroM (Option Nat) :=
        return ((← floatingOperandType? env e).map (·.1)).filter (· ≥ 2)
      let (ranksA, ranksB) := (← (values a).mapM rank, ← (values b).mapM rank)
      let common := (ranksA.filterMap id).eraseDups.filter fun r => ranksB.contains (some r)
      if common.isEmpty then
        Macro.throwError "tl.fdiv: operands must both be fp32 or both fp64 (a Python float is fp32, or fp64 outside the normal fp32 range, and has no known type where a constexpr decides that); Triton rejects integer operands and does not compile fp16 or bf16"
      -- Of a choice on constexprs Triton compiles the chosen value and rejects the
      -- kernel where the types differ then, so the choice has no value there. Where
      -- two types are possible, the statement is written once for each path.
      let [shared] := common | Macro.throwErrorAt stx choicePerPath
      let type ← floatDTypeOfRank shared
      let rec branches (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
        if let some (x, c, y) := Constants.choiceParts? e then
          if staticConditionSyntax env c then
            let (x, y) := (← branches x, ← branches y)
            return ← `(tritonExpr| ($x if $c else $y))
        match e with
        | `(tritonExpr| ($e:tritonExpr)) => branches e
        | `(tritonExpr| -$e:tritonExpr) =>
            let e ← branches e
            `(tritonExpr| -($e))
        | _ =>
            if (← rank e) == some shared then
              return ← if isPythonNumber env e then `(tritonExpr| tl.full([], $e, $type:tritonDType)) else pure e
            `(tritonExpr| tl.cast(tl.__python_integer(-1, tl.uint32), $type:tritonDType))
      let a ← if ranksA.all (· == some shared) then pure a else branches a
      let b ← if ranksB.all (· == some shared) then pure b else branches b
      -- Python would divide two numbers in double precision.
      let a ← if (values a ++ values b).all (isPythonNumber env) then `(tritonExpr| tl.full([], $a, $type:tritonDType)) else pure a
      expandExpr env (← `(tritonExpr| ($a) / ($b)))
  | `(tritonExpr| tl.div_rn($a:tritonExpr, $b:tritonExpr)) => do
      let integerConstant (e : TSyntax `tritonExpr) : Bool :=
        boolLiteralSyntax env e || certainPythonInteger env e
      for operand in [a, b] do
        if operandInteger? env operand matches some (.tensor ..) | some .bool then
          Macro.throwErrorAt operand "tl.div_rn: Triton takes fp32 operands only and rejects an integer tensor; convert it with .to(tl.float32)"
      if integerConstant a && integerConstant b then
        Macro.throwErrorAt stx "tl.div_rn: Triton makes two Python integers int32 tensors and rejects them; write one as a float"
      let a' ← expandExpr env a
      let b' ← expandExpr env b
      for operand in [a',b'] do
        if operand.computeDType? == some .real ||
            [.fp16,.bf16,.f8e4,.f8e5].contains operand.dtype then
          Macro.throwError "tl.div_rn requires FP32 operands"
      let (a',b') ← coerceRealArithOperands "tl.div_rn" a' b'
      ensureComputeArithComposable "tl.div_rn" a'
      ensureComputeArithComposable "tl.div_rn" b'
      let av ← realMathTerm "tl.div_rn numerator" a'
      let bv ← realMathTerm "tl.div_rn denominator" b'
      let (bc,shape) ← broadcastTerm a'.shape b'.shape "tl.div_rn"
      let term ← `(Op.divRN $bc $av $bv)
      -- Keep operand-local precision/conversion scopes before installing the
      -- intrinsic's fixed FP32 arithmetic context.
      let avScoped ← realMathTerm "tl.div_rn numerator" { a' with term := ← a'.scopedFloatingTerm }
      let bvScoped ← realMathTerm "tl.div_rn denominator" { b' with term := ← b'.scopedFloatingTerm }
      let fp ← `(Op.divRN $bc $avScoped $bvScoped)
      let compute ← fp32ComputeExpr fp
      pure ⟨term,.real,shape,some compute,some .fp32⟩
  | `(tritonExpr| tl.sqrt_rn($a:tritonExpr)) => do
      -- The correctly rounded square root (`sqrt.rn.f32`). `tl.sqrt` is the
      -- approximate instruction and stays an unspecified function.
      let a' ← expandExpr env a
      unless a'.dtype == .real && a'.computeDType? == some .fp32 do
        Macro.throwError "tl.sqrt_rn requires an FP32 operand"
      ensureComputeArithComposable "tl.sqrt_rn" a'
      let av ← realMathTerm "tl.sqrt_rn operand" a'
      let term ← `(Op.sqrtRN $av)
      let avScoped ← realMathTerm "tl.sqrt_rn operand" { a' with term := ← a'.scopedFloatingTerm }
      let compute ← fp32ComputeExpr (← `(Op.sqrtRN $avScoped))
      pure ⟨term, .real, a'.shape, some compute, some .fp32⟩
  | `(tritonExpr| tl.exp($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.exp" e'
      let term ← `(Op.exp $eTerm)
      let (ct, cp) ← floatingComputeArith? "tl.exp" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.exp($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.exp" e'
      let term ← `(Op.libdeviceExp $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.exp" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.log($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.log" e'
      let term ← `(Op.libdeviceLog $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.log" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.expm1($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.expm1" e'
      let term ← `(Op.libdeviceExpm1 $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.expm1" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.log1p($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.log1p" e'
      let term ← `(Op.libdeviceLog1p $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.log1p" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.exp2($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.exp2" e'
      let term ← `(Op.exp2 $eTerm)
      let (ct, cp) ← floatingComputeArith? "exp2" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.pow($e:tritonExpr, $b:tritonExpr)) =>
      expandLibdevicePow expandExpr env e b
  | `(tritonExpr| tl.log($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.log" e'
      let term ← `(Op.log $eTerm)
      let (ct, cp) ← floatingComputeArith? "tl.log" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.log2($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.log2" e'
      let term ← `(Op.log2 $eTerm)
      let (ct, cp) ← floatingComputeArith? "log2" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  -- Triton 3.7.1 defines `tl.sigmoid(x)` in `standard.py` as the jit function
  -- `1 / (1 + math.exp(-x))`, so it lowers to that composition.
  | `(tritonExpr| tl.sigmoid($e:tritonExpr)) => do
      -- Name `tl.sigmoid`, not its `tl.exp`, when the operand is rejected.
      discard <| realMathTerm "tl.sigmoid" (← expandExpr env e)
      expandExpr env (← `(tritonExpr| 1 / (1 + tl.exp(-($e)))))
  | `(tritonExpr| tl.fma($a:tritonExpr, $b:tritonExpr, $c:tritonExpr)) =>
      expandFma expandExpr env a b c
  | `(tritonExpr| tl.sqrt($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.sqrt" e'
      let term ← `(Op.sqrt $eTerm)
      let (ct, cp) ← floatingComputeArith? "tl.sqrt" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.rsqrt($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.rsqrt" e'
      let term ← `(Op.rsqrt $eTerm)
      let (ct, cp) ← floatingComputeArith? "tl.rsqrt" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.rsqrt($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.rsqrt" e'
      let term ← `(Op.libdeviceRsqrt $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.rsqrt" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.tanh($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.tanh" e'
      let term ← `(Op.libdeviceTanh $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.tanh" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.sin($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.sin" e'
      let term ← `(Op.sin $eTerm)
      let (ct, cp) ← floatingComputeArith? "tl.sin" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.cos($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.cos" e'
      let term ← `(Op.cos $eTerm)
      let (ct, cp) ← floatingComputeArith? "cos" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.tan($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.tan" e'
      let term ← `(Op.tan $eTerm)
      let (ct, cp) ← floatingComputeArith? "tan" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.atan($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.atan" e'
      let term ← `(Op.atan $eTerm)
      let (ct, cp) ← floatingComputeArith? "atan" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.cosh($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.cosh" e'
      let term ← `(Op.cosh $eTerm)
      let (ct, cp) ← floatingComputeArith? "cosh" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.sinh($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.sinh" e'
      let term ← `(Op.sinh $eTerm)
      let (ct, cp) ← floatingComputeArith? "sinh" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.erf($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.erf" e'
      let term ← `(Op.erf $eTerm)
      let (ct, cp) ← floatingComputeArith? "erf" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.erf($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.erf" e'
      let term ← `(Op.erf $eTerm)
      let (ct, cp) ← floatingComputeArith? "erf" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.floor($x:tritonExpr)) => do
      -- Triton emits `cvt.rmi.ftz.f32.f32`: rounding toward minus infinity,
      -- with a subnormal input flushed to zero first. With `t` the value
      -- truncated toward zero, the floor is `t - 1` when `x < t` and `x` is
      -- not subnormal, and `t` otherwise; `t - 1` is exact there, since
      -- `x < t` leaves `|t|` below 2^24. The bound is 2^-126, the smallest
      -- normal fp32 magnitude. The truncation goes through a 64-bit integer.
      -- A float that int64 does not hold is an integer, an infinity or NaN,
      -- and is its own floor.
      let (x, x') ← roundedOperand env "tl.floor" x
      -- For fp64 Triton emits `cvt.rmi.f64.f64`, which does not flush a
      -- subnormal input: `t - 1` when `x < t`, else `t`.
      if x'.dtype == .real && x'.computeDType? == some .real then
        return ← expandExpr env (← `(tritonExpr|
          tl.where(tl.abs($x:tritonExpr) < 9223372036854775808.0,
            tl.where(($x:tritonExpr) < tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64),
              tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64) - 1.0,
              tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64)),
            $x:tritonExpr)))
      expandExpr env (← `(tritonExpr|
        tl.where(tl.abs($x:tritonExpr) < 9223372036854775808.0,
          tl.where(($x:tritonExpr) < tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32),
            tl.where(($x:tritonExpr) <= -1.1754943508222875e-38,
              tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32) - 1.0,
              tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32)),
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32)),
          $x:tritonExpr)))
  | `(tritonExpr| tl.ceil($x:tritonExpr)) => do
      -- Triton emits `cvt.rpi.ftz.f32.f32`: `t + 1` when `x > t` and `x` is
      -- not subnormal, else `t`.
      let (x, x') ← roundedOperand env "tl.ceil" x
      -- For fp64 Triton emits `cvt.rpi.f64.f64`, which does not flush a
      -- subnormal input: `t + 1` when `x > t`, else `t`.
      if x'.dtype == .real && x'.computeDType? == some .real then
        return ← expandExpr env (← `(tritonExpr|
          tl.where(tl.abs($x:tritonExpr) < 9223372036854775808.0,
            tl.where(($x:tritonExpr) > tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64),
              tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64) + 1.0,
              tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64)),
            $x:tritonExpr)))
      expandExpr env (← `(tritonExpr|
        tl.where(tl.abs($x:tritonExpr) < 9223372036854775808.0,
          tl.where(($x:tritonExpr) > tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32),
            tl.where(($x:tritonExpr) >= 1.1754943508222875e-38,
              tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32) + 1.0,
              tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32)),
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32)),
          $x:tritonExpr)))
  | `(tritonExpr| tl.clamp($x:tritonExpr, $lo:tritonExpr, $hi:tritonExpr)) => do
      -- Triton 3.7.1 emits one `tt.clampf` with `propagateNan = none`. Off
      -- NaN it equals a maximum followed by a minimum, whose result type it
      -- takes; it accepts floating results only. `semantic.clamp` first makes
      -- tensors of the bounds, so an integer `x` beside a floating bound takes
      -- their type (`semantic.py#L397`).
      if [x, lo, hi].all fun e => (operandInteger? env e).isSome || boolLiteralSyntax env e then
        Macro.throwError "tl.clamp: Triton clamps floating values only; an integer operand needs a floating bound or .to(tl.float32)"
      let named (e : TSyntax `tritonExpr) : MacroM Bool := return (← namedPythonInteger? env e).isSome
      -- The type of a floating operand there: fp32 for bf16 and a Python float.
      let single ← `(tritonDType| tl.float32)
      let typeOf (e : TSyntax `tritonExpr) : MacroM (Option (Nat × TSyntax `tritonDType)) := do
        if floatOfEitherType e then return some (2, single)
        return (← floatingOperandType? env e).map fun (rank, type) => if rank == 0 then (2, single) else (rank, type)
      -- The bounds are promoted with each other before they meet `x`, so an
      -- integer bound beside a floating one is rounded to its type first. That
      -- is written where the maximum or the minimum below would round it to
      -- another type. A small integer needs no rounding.
      let bound (e other : TSyntax `tritonExpr) (lower : Bool) : MacroM (TSyntax `tritonExpr) := do
        unless (operandInteger? env e).isSome || (← named e) do return e
        let size := (literalInteger? e).map (·.natAbs)
        if size.any (· ≤ 2 ^ 11) || operandInteger? env e == some .bool then return e
        let some (rank, type) ← typeOf other | return e
        let some (own, _) ← typeOf x | return e
        if rank != 1 && own != 1 && size.any (· ≤ 2 ^ 24) then return e
        unless own > rank || (lower && own < rank) do return e
        `(tritonExpr| tl.cast($e, $type:tritonDType))
      let numbers := (← named lo) || (← named hi)
      let (lo, hi) ← integerBounds env (← bound lo hi Bool.true) (← bound hi lo Bool.false)
      let x' ← expandExpr env x
      -- A constexpr integer is an int32 tensor there, and Triton computes a
      -- bf16 tensor beside it in fp32.
      if x'.dtype == .bf16 && numbers then
        return ← expandExpr env (← `(tritonExpr| tl.clamp(tl.cast($x, tl.float32), $lo, $hi)))
      -- A written integer is expanded as a real number. A small one needs no conversion.
      -- It meets the lower bound first, which is a floating tensor beside a floating upper bound.
      let written := (literalInteger? x).any fun value => value.natAbs > 2 ^ 11 || (operandInteger? env lo).isSome
      match if written then DInfo.int else x'.dtype with
      | .real | .fp32 | .fp16 | .bf16 | .floatVar _ =>
          expandExpr env (← `(tritonExpr| tl.minimum(tl.maximum($x, $lo), $hi)))
      | .nat | .int | .int8 | .int32 | .bool =>
          -- It takes the wider type of the bounds.
          let types := [← typeOf lo, ← typeOf hi].filterMap id
          let some first := types.head? |
            Macro.throwError "tl.clamp: Triton clamps floating values only; an integer operand needs a floating bound or .to(tl.float32)"
          let type := (types.foldl (fun a b => if a.1 < b.1 then b else a) first).2
          expandExpr env (← `(tritonExpr|
            tl.minimum(tl.maximum(tl.cast($x, $type:tritonDType), $lo), $hi)))
      | _ => Macro.throwError "tl.clamp: an integer operand is not supported; convert it with .to(tl.float32)"
  | `(tritonExpr| tl.abs($e:tritonExpr)) => do
      let e' ← expandExpr env e
      -- Integer absolute value is `math.absi`, which is not checked for
      -- overflow: the most negative value of the type is its own absolute
      -- value, as the low bits of its negation.
      -- A Bool is its own absolute value too.
      if e'.dtype == .nat || e'.dtype == .bool then return e'
      if e'.dtype == .int || e'.dtype == .int8 || e'.dtype == .int32 then
        let x := e'.forgetStorageWidth
        let (bc, _) ← broadcastTerm x.shape SInfo.scalar "tl.abs"
        let (negBc, _) ← broadcastTerm SInfo.scalar x.shape "tl.abs"
        let magnitude ← `(Op.where (Op.lt ComparableDType.int $bc $x.term (Op.constInt 0))
          (Op.sub NumericDType.int $negBc (Op.constInt 0) $x.term) $x.term)
        -- `math.absi` is not checked: the least value is its own absolute
        -- value, as its type keeps it (`FitKind.wraps`).
        let width := (signedWidthIn env e).getD 32
        let ty ← intTypeTerm Bool.true width
        let term ← `(Op.intFit ⟨$ty, FitKind.wraps⟩ $magnitude)
        return ⟨term, .int, x.shape, none, none⟩
      let dtype ← e'.dtype.floatProof
      let term ← `(Op.absFloat $dtype $e'.term)
      match e'.computeDType? with
      | some .fp32 =>
          let child ← e'.scopedFloatingTerm
          let fp ← `(Op.absFloat $dtype $child)
          pure ⟨term, e'.dtype, e'.shape, some (← fp32ComputeExpr fp), some .fp32⟩
      | some .real =>
          let child ← e'.scopedFloatingTerm
          let fp ← `(Op.absFloat $dtype $child)
          pure ⟨term, e'.dtype, e'.shape, some (← fp64ComputeExpr fp), some .real⟩
      | _ =>
          if e'.computeTerm.isSome then
            let child ← e'.floatingTerm
            let fp ← `(Op.absFloat $dtype $child)
            pure ⟨term, e'.dtype, e'.shape, some (← `(ComputeExpr.alg $fp)), none⟩
          else pure ⟨term, e'.dtype, e'.shape, none, none⟩
  | _ => expandLogicAndReduction env stx

/-- `tl.logical_and` and its like, `tl.maximum` and `tl.minimum`, and the forms
that work along an axis. -/
partial def expandLogicAndReduction (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  match stx with
  | `(tritonExpr| tl.logical_and($a:tritonExpr, $b:tritonExpr)) => do
      expandBoolBin expandExpr env "tl.logical_and" (← `(Op.boolAnd)) a b
  | `(tritonExpr| tl.logical_or($a:tritonExpr, $b:tritonExpr)) => do
      expandBoolBin expandExpr env "tl.logical_or" (← `(Op.boolOr)) a b
  | `(tritonExpr| tl.logical_not($a:tritonExpr)) => do
      expandBoolNot "tl.logical_not" (← expandExpr env a)
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) => do
      expandCdiv expandExpr env a b
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr)) => do
      expandMinMax expandExpr env "tl.maximum" (← `(Op.gt)) a b
  | `(tritonExpr| tl.minimum($a:tritonExpr, float ($arg:term))) => do
      -- Keep this operation in the FP AST. Only its real interpretation is
      -- identity; no numerical FP rewrite is inferred from the literal.
      match arg with
      | `(term| $s:str) =>
          if s.getString == "inf" then
            let a' ← expandExpr env a
            -- Triton widens a bf16 or fp16 operand to fp32 before `tl.minimum`.
            let a' ← if a'.dtype == .bf16 || a'.dtype == .fp16 then
                expandExpr env (← `(tritonExpr| ($a:tritonExpr).to(tl.float32)))
              else pure a'
            ensureDType .real a'.dtype "tl.minimum(..., +inf): explicitly cast to fp32 or fp64 first"
            ensureComputeArithComposable "tl.minimum(..., +inf)" a'
            let aTerm ← widenedMathTerm "tl.minimum(..., +inf)" a'
            let term ← `(Op.minPosInf $aTerm)
            let (ct, cp) ← floatingComputeArith? "tl.minimum(..., +inf)" term a' a'
            pure ⟨term, .real, a'.shape, ct, cp⟩
          else
            expandMinMax expandExpr env "tl.minimum" (← `(Op.lt)) a
              (← `(tritonExpr| float ($arg:term)))
      | _ => Macro.throwError "tl.minimum: expected the literal float(\"inf\")"
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr)) => do
      expandMinMax expandExpr env "tl.minimum" (← `(Op.lt)) a b
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => do
      let known (e : TSyntax `tritonExpr) : Bool := compileTimeConstant env e || pythonBoolean env e
      if known a && known b then
        expandMinMax expandExpr env "min" (← `(Op.lt)) a b
      else expandExpr env (← `(tritonExpr| tl.minimum($a, $b)))
  | `(tritonExpr| tl.cumsum($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      expandScan expandExpr env "tl.cumsum" (← `(ScanOp.sum)) e kwargs
  | `(tritonExpr| tl.cumprod($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      expandScan expandExpr env "tl.cumprod" (← `(ScanOp.prod)) e kwargs
  -- Triton 3.7.1 takes `tl.associative_scan(input, axis, combine_fn)` with a
  -- `@triton.jit` combine function. `tl.associative_scan(x, max, axis=0)`
  -- passes the axis twice and Triton rejects it; combine functions are not
  -- modelled.
  | `(tritonExpr| tl.associative_scan($_:tritonExpr, $_:tritonScanOp $[, $_:tritonReduceKwarg]*)) =>
      (Macro.throwError "tl.associative_scan: Triton takes `(input, axis, combine_fn)` with a @triton.jit combine function and rejects `tl.associative_scan(x, op, axis=N)`; combine functions are not modelled. Use tl.cumsum or tl.cumprod" : MacroM EOut)
  | `(tritonExpr| tl.argmax($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      expandArgReduceKeeping expandExpr env "tl.argmax" (← `(Op.argMax)) e kwargs
  | `(tritonExpr| tl.argmin($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      expandArgReduceKeeping expandExpr env "tl.argmin" (← `(Op.argMin)) e kwargs
  | `(tritonExpr| tl.sort($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      expandSort expandExpr env e kwargs
  | `(tritonExpr| tl.sum($e:tritonExpr, axis=1, tree=$($tree:term), keep_dims=true)) => do
      let input ← expandExpr env e
      ensureDType .real input.dtype "ordered tl.sum"
      unless input.computeDType? == some .fp32 do
        Macro.throwError "ordered tl.sum requires explicit FP32 input precision"
      let .dims [row, _] := input.shape
        | Macro.throwError "ordered tl.sum requires a [1, N] tile"
      unless termIsOne row do
        Macro.throwError "ordered tl.sum requires a [1, N] tile"
      let inputTerm ← input.scopedFloatingTerm
      let term ← `(Op.full [1,1] (WelfordSource.sumExpression $inputTerm $tree))
      pure ⟨term, .real, .dims [← `(1), ← `(1)],
        some (← fp32ComputeExpr term), some .fp32⟩
  | `(tritonExpr| tl.sum($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      if let some sum ← integerSumForm? env e kwargs then return ← expandExpr env sum
      match ← expandReduceSumInteger? expandExpr env stx e kwargs with
      | some integer => pure integer
      | none => expandReduce expandExpr env "tl.sum" (← `(Op.reduceSum)) e kwargs
  | `(tritonExpr| tl.min($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      match ← expandReduceMinInteger? expandExpr env e kwargs with
      | some integer => pure integer
      | none =>
          -- Triton 3.7.1 standard.min converts a sub-32-bit floating input
          -- to fp32 before a value-only reduction, as standard.max does.
          let e' ← expandExpr env e
          if [DInfo.fp16, .bf16, .f8e4, .f8e5].contains e'.dtype then
            expandReduce expandExpr env "tl.min" (← `(Op.reduceMin))
              (← `(tritonExpr| ($e).to(tl.float32))) kwargs
          else expandReduce expandExpr env "tl.min" (← `(Op.reduceMin)) e kwargs
  | `(tritonExpr| tl.max($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      expandReduceMax expandExpr env e kwargs
  | `(tritonExpr| tl.softmax($x:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      -- Triton 3.7.1 `softmax(x, dim=None, keep_dims=False, ieee_rounding=False)`
      -- (`language/standard.py`) is the composite below with `dim` defaulting
      -- to 0, and compiles to the same PTX as it. Its last step,
      -- `math.fdiv(num, den, ieee_rounding)`, emits `div.full.f32` for either
      -- flag value, which is the DSL's `/`, so `ieee_rounding` changes nothing.
      -- `dim`: `inl n`, or `inr n` for `-n`.
      let mut dim? : Option (Nat ⊕ Nat) := none
      let mut keepDims? : Option Bool := none
      let mut ieeeSeen := Bool.false
      let mut positional := 0
      for kw in kwargs do
        match kw with
        | `(tritonReduceKwarg| $n:num) =>
            unless positional == 0 && dim?.isNone do
              Macro.throwError "tl.softmax: only `dim` may be given positionally"
            positional := positional + 1
            dim? := some (.inl n.getNat)
        | `(tritonReduceKwarg| - $n:num) =>
            unless positional == 0 && dim?.isNone do
              Macro.throwError "tl.softmax: only `dim` may be given positionally"
            positional := positional + 1
            dim? := some (.inr n.getNat)
        | `(tritonReduceKwarg| keep_dims = true) | `(tritonReduceKwarg| keep_dims = false)
        | `(tritonReduceKwarg| keep_dims = True) | `(tritonReduceKwarg| keep_dims = False)
        | `(tritonReduceKwarg| keep_dims=True) | `(tritonReduceKwarg| keep_dims=False) =>
            if keepDims?.isSome then Macro.throwError "tl.softmax: duplicate `keep_dims=` kwarg"
            keepDims? := some (match kw with
              | `(tritonReduceKwarg| keep_dims = true) | `(tritonReduceKwarg| keep_dims = True)
              | `(tritonReduceKwarg| keep_dims=True) => Bool.true
              | _ => Bool.false)
        | `(tritonReduceKwarg| $name:ident = $v:tritonExpr) =>
            match name.getId.eraseMacroScopes.toString with
            | "dim" =>
                if dim?.isSome then Macro.throwError "tl.softmax: duplicate `dim=` argument"
                match v with
                | `(tritonExpr| None) => dim? := some (.inl 0)
                | `(tritonExpr| $n:num) => dim? := some (.inl n.getNat)
                | `(tritonExpr| -$n:num) => dim? := some (.inr n.getNat)
                | _ => Macro.throwError "tl.softmax: `dim=` must be an integer constant or None"
            | "ieee_rounding" =>
                if ieeeSeen then Macro.throwError "tl.softmax: duplicate `ieee_rounding=` kwarg"
                ieeeSeen := Bool.true
                match v with
                | `(tritonExpr| True) | `(tritonExpr| False) | `(tritonExpr| true) | `(tritonExpr| false) => pure ()
                | _ => Macro.throwError "tl.softmax: `ieee_rounding=` must be True or False"
            | other =>
                Macro.throwError ("tl.softmax: unknown kwarg `" ++ other ++
                  "`. Triton 3.7.1 softmax takes `dim`, `keep_dims` and `ieee_rounding`.")
        | `(tritonReduceKwarg| axis = $_:num) | `(tritonReduceKwarg| axis = None) =>
            Macro.throwError ("tl.softmax: unknown kwarg `axis`. " ++
              "Triton 3.7.1 softmax takes `dim`, `keep_dims` and `ieee_rounding`.")
        | _ => Macro.throwError "tl.softmax: unsupported argument; Triton 3.7.1 softmax takes `dim`, `keep_dims` and `ieee_rounding`"
      let rank := match (← expandExpr env x).shape with | .dims ds => ds.length
      let dim ← match dim?.getD (.inl 0) with
        | .inl n => do
            unless n < rank do
              Macro.throwError s!"tl.softmax: dim `{n}` out of bounds for rank {rank}: Triton rejects this"
            pure n
        | .inr n => do
            unless 0 < n && n ≤ rank do
              Macro.throwError s!"tl.softmax: dim `-{n}` out of bounds for rank {rank}: Triton rejects this"
            pure (rank - n)
      let dimLit : TSyntax `num := Syntax.mkNumLit (toString dim)
      let keep := keepDims?.getD Bool.false
      let mx ← if keep then `(tritonExpr| tl.max($x:tritonExpr, axis = $dimLit, keep_dims = true))
        else `(tritonExpr| tl.max($x:tritonExpr, axis = $dimLit))
      let num ← `(tritonExpr| tl.exp(($x:tritonExpr) - ($mx:tritonExpr)))
      let den ← if keep then `(tritonExpr| tl.sum($num:tritonExpr, axis = $dimLit, keep_dims = true))
        else `(tritonExpr| tl.sum($num:tritonExpr, axis = $dimLit))
      expandExpr env (← `(tritonExpr| ($num:tritonExpr) / ($den:tritonExpr)))
  | _ => expandConversion env stx

/-- Hints on the values of a tensor, bit casts, casts and `float(…)`. -/
partial def expandConversion (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  match stx with
  -- Triton 3.7.1 takes one value for each axis. A single value `v` is `[v]`;
  -- `tl.multiple_of` takes it on a scalar too.
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, [$values:tritonExpr,*])) =>
      expandLayoutHint env "tl.multiple_of" e values.getElems
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, $value:tritonExpr)) =>
      expandLayoutHint env "tl.multiple_of" e #[value]
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, [$values:tritonExpr,*])) =>
      expandLayoutHint env "tl.max_contiguous" e values.getElems
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, $value:tritonExpr)) =>
      expandLayoutHint env "tl.max_contiguous" e #[value]
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, [$values:tritonExpr,*])) =>
      expandLayoutHint env "tl.max_constancy" e values.getElems
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, $value:tritonExpr)) =>
      expandLayoutHint env "tl.max_constancy" e #[value]
  | `(tritonExpr| tl.bitcast($e:tritonExpr, $dt:tritonDType)) => do
      -- Triton 3.7.1: "Cannot bitcast data-type of size 64 to data-type of
      -- size 32". A Python number is a tensor of its own type.
      let targetWidth ← match dtypeIntegerType? dt with
        | some (.tensor _ width) => pure (some width)
        | some .bool => pure (some 1)
        | _ => pure (floatTargetWidth? (← expandDType dt))
      let sourceWidth ← match operandInteger? env e with
        | some (.tensor _ width) => pure (some width)
        | some .bool => pure (some 1)
        | some .python => pure ((literalTensorType? e).map (·.2))
        | none =>
            if boolLiteralSyntax env e then pure (some 1)
            else if floatConstantSyntax e then pure (some 32)
            else floatSourceWidth? (← expandExpr env e)
      if let (some source, some target) := (sourceWidth, targetWidth) then
        if source != target then
          Macro.throwErrorAt stx s!"a bitcast from a type of {source} bits to one of {target} bits; Triton rejects this"
      if (← expandDType dt) == .f8e5 then
        let e' ← expandExpr env e
        unless e'.dtype == .int8 do
          Macro.throwError "tl.bitcast(..., tl.float8e5): requires a known int8 source width"
        ensureAlgorithmOnly "int8-to-float8e5 bitcast" e'
        return ⟨← `(Op.decodeFloat8E5 FloatDType.f8e5 $e'.term),
          .f8e5, e'.shape, none, none⟩
      let dst ← expandComputeDType dt
      let dstTerm ← dst.term
      match e with
      | `(tritonExpr| $n:num) =>
          let bits := n.getNat
          unless bits < 2^32 do
            Macro.throwError "tl.bitcast(...): literal does not fit 32 bits"
          let payload ← computeLiteralPayloadTerm .uint32 bits
          let op ←
            `(ComputeOp.bitcast ComputeDType.uint32 $dstTerm rfl
                (ComputeOp.const $payload))
          let algTerm ← computeLiteralAlgTerm dst bits
          pure ⟨algTerm, dst.algDType, SInfo.scalar,
            some (← `(ComputeExpr.compute $op)), none⟩
      | _ =>
          let e' ← expandExpr env e
          let src ← inferComputeSourceDType "tl.bitcast" e'.dtype
          let srcTerm ← src.term
          let algTerm ← dst.placeholderAlgTerm e'.shape
          let op ←
            `(ComputeOp.bitcast $srcTerm $dstTerm rfl
                (ComputeOp.alg $srcTerm $e'.term))
          pure ⟨algTerm, dst.algDType, e'.shape,
            some (← `(ComputeExpr.compute $op)), none⟩
  | `(tritonExpr| tl.cast($e:tritonExpr, $dt:tritonDType)) => do
      if [DInfo.f8e4, .f8e5].contains (← expandDType dt) &&
          ((operandInteger? env e).isSome || boolLiteralSyntax env e) then
        Macro.throwErrorAt stx "Triton has no conversion from an integer or a Bool to an 8-bit float; convert to tl.float32 first"
      let toBool ← match dt with | `(tritonDType| tl.int1) => pure Bool.true | _ => pure Bool.false
      -- A conversion to Bool is the comparison with zero, and a Bool converts
      -- to a floating type as 1 or 0, as in the method form.
      if operandInteger? env e == some .bool then
        if toBool then return ← expandExpr env e
        if [DInfo.fp16, .bf16, .fp32, .real].contains (← expandDType dt) then
          return ← expandExpr env (← `(tritonExpr| ($e).to($dt:tritonDType)))
      else
        let constant? ← if boolLiteralSyntax env e || compileTimeConstant env e then
            try pure (some (← expandExpr env e)) catch _ => pure none
          else pure none
        match constant?.filter (·.dtype == .bool) with
        | some value =>
            if toBool then return value
            let target ← expandDType dt
            if [DInfo.fp16, .bf16, .fp32, .real].contains target then
              return ← explicitFloatCast target
                ⟨← `(Op.boolToInt $value.term), .int, value.shape, none, none⟩ (width32 := Bool.true)
        | none =>
            if toBool then
              return ← expandExpr env (← if (operandInteger? env e).isSome then `(tritonExpr| ($e) != 0)
                else `(tritonExpr| ($e) != 0.0))
      -- `tl.cast` makes a tensor of a Python float first, which is fp32.
      if (← expandDType dt) == .real then
        let float? := match e with
          | `(tritonExpr| $x:scientific) => some (⟨x.raw⟩ : TSyntax `term)
          | _ => namedPythonFloat? e
        let float? ← match float?, e with
          | _, `(tritonExpr| -$x:scientific) =>
              let x : TSyntax `term := ⟨x.raw⟩
              some <$> `((-$x : ℝ))
          | found, _ => pure found
        if let some value := float? then
          return ← explicitFloatCast .real
            ⟨← `(Op.constFloat FloatDType.fp32 $value), .fp32, SInfo.scalar, none, none⟩
      -- Triton 3.7.1 casts an integer literal to an integer type by keeping
      -- its low bits: `tl.cast(3000000000, tl.int32)` is -1294967296 and
      -- `tl.cast(-1, tl.uint8)` is 255.
      let literal? : Option Int := match pythonConstant? e with
        | some (Bool.false, n, 1) => some n
        | _ => none
      let wrapped? : Option Int := match literal?, signedCastWidth? dt, unsignedCastWidth? dt with
        | some v, some w, _ =>
            let m := v % (2 ^ w : Int)
            some (if m ≥ (2 ^ (w - 1) : Int) then m - 2 ^ w else m)
        | some v, none, some w => some (v % (2 ^ w : Int))
        | _, _, _ => none
      if let (some v, some wv) := (literal?, wrapped?) then
        if v != wv then
          let n : TSyntax `num := Syntax.mkNumLit (toString wv.natAbs)
          let lit ← if wv < 0 then `(tritonExpr| -$n:num) else `(tritonExpr| $n:num)
          return ← expandExpr env (← `(tritonExpr| tl.cast($lit, $dt)))
      -- An integer literal is an integer constant here: as a real number it
      -- would be rounded to fp32 before the conversion.
      let e' : EOut ← match literal?, wrapped? with
        | some v, some _ =>
            let n : TSyntax `term := ⟨Syntax.mkNumLit (toString v.natAbs)⟩
            if v < 0 then pure ⟨← `(Op.constInt (-$n)), .int, SInfo.scalar, none, none⟩
            else pure ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
        | _, _ => expandExpr env e
      if let some cast ← machineIntegerCast? dt e'
          (srcUnsignedWidth := unsignedWidth? env e) then return cast
      let dst ← expandDType dt
      match dst with
      | .nat =>
          match e'.dtype with
          | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
              Macro.throwError "float-to-unsigned cast requires an explicit supported target width"
          | .int | .int8 | .int32 =>
              pure ⟨← `(Op.castIntToNat $e'.term), .nat, e'.shape, none, none⟩
          | .bool =>
              pure ⟨← `(Op.castIntToNat (Op.boolToInt $e'.term)), .nat, e'.shape, none, none⟩
          | _ => e'.convertible
      | .int =>
          match e'.dtype with
          | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
              Macro.throwError "float-to-signed cast requires an explicit supported target width"
          | .nat =>
              pure ⟨← `(Op.castNatToInt $e'.term), .int, e'.shape, none, none⟩
          | _ => return (← e'.convertible).integerIdentityCast dt
      | .fp32 =>
          explicitFloatCast .fp32 e'
      | .real =>
          explicitFloatCast .real e'
      | _ =>
          explicitFloatCast dst (← antiquoteCastOperand dst e e')
            (width32 := integerWidth32 env e)
  | `(tritonExpr| libdevice.llrint($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let realTerm ← realMathTerm "libdevice.llrint" e'
      let sh ← e'.shape.term
      let argCompute ←
        match e'.computeTerm with
        | some computeTerm => pure computeTerm
        | none => `(ComputeExpr.alg $realTerm)
      pure ⟨← `(Op.ref TileDType.int $sh "__compute_llrint_unprojected__"),
        .int, e'.shape, some (← `(ComputeExpr.llrint $argCompute)), none⟩
  | `(tritonExpr| float ($n:num)) => do
      unless n.getNat == 0 do
        Macro.throwError "float(integer): only the exact builtin literal float(0) is supported"
      expandExpr env (← `(tritonExpr| 0.0))
  | `(tritonExpr| - float ($arg:term)) => do
      let `(term| $value:str) := arg
        | Macro.throwError "float(...): expected a literal infinity string"
      if value.getString == "inf" then
        return ⟨← `(Op.negInf), .real, SInfo.scalar, none, none⟩
      if value.getString == "-inf" then
        let dtype := mkIdent `dtype
        return { ← expandExpr env (← `(tritonExpr|
          tl.bitcast(tl.full([], 2139095040, $dtype:ident=tl.uint32), tl.float32))) with term := ← `(Op.posInf) }
      if value.getString == "nan" then
        return ⟨← `(Op.nan), .real, SInfo.scalar, none, none⟩
      Macro.throwError "float(...): only literal inf, -inf and nan are supported"
  | `(tritonExpr| float ($arg:term)) => do
      let `(term| $value:str) := arg
        | Macro.throwError "float(...): expected a literal infinity string"
      if value.getString == "-inf" then
        return ⟨← `(Op.negInf), .real, SInfo.scalar, none, none⟩
      if value.getString == "inf" then
        -- An assignment keeps the infinity as its binary32 encoding; `term` is its
        -- value as an operand (`EOut.floatingTerm`).
        let dtype := mkIdent `dtype
        return { ← expandExpr env (← `(tritonExpr|
          tl.bitcast(tl.full([], 2139095040, $dtype:ident=tl.uint32), tl.float32))) with term := ← `(Op.posInf) }
      if value.getString == "nan" then
        return ⟨← `(Op.nan), .real, SInfo.scalar, none, none⟩
      Macro.throwError "float(...): only literal inf, -inf and nan are supported"
  | _ => expandDotAndMemory env stx

/-- `tl.dot`, block pointers and loads. -/
partial def expandDotAndMemory (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  match stx with
  | `(tritonExpr| tl.dot($a:tritonExpr, $b:tritonExpr)) => do
      expandDot expandExpr env a b
  | `(tritonExpr| tl.dot($a:tritonExpr, $b:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      -- Triton also takes the accumulator by keyword.
      let mut acc? : Option (TSyntax `tritonExpr) := none
      let mut rest : Array (TSyntax `tritonReduceKwarg) := #[]
      for kw in kwargs do
        match kw with
        | `(tritonReduceKwarg| $key:ident=$value:tritonExpr) =>
            if key.getId.toString == "acc" then
              if acc?.isSome then Macro.throwError "tl.dot: repeated option `acc`"
              acc? := some value
            else rest := rest.push kw
        | _ => rest := rest.push kw
      let (options, resultHint) ← expandDotOptions rest
      match acc? with
      | some acc =>
          if rest.isEmpty then expandDotAcc expandExpr env a b acc
          else expandDotAcc expandExpr env a b acc (some options) resultHint
      | none => expandDot expandExpr env a b (some options) resultHint
  | `(tritonExpr| tl.dot($a:tritonExpr, $b:tritonExpr, $acc:tritonExpr)) => do
      expandDotAcc expandExpr env a b acc
  | `(tritonExpr| tl.dot($a:tritonExpr, $b:tritonExpr, $acc:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      let (options, resultHint) ← expandDotOptions kwargs
      expandDotAcc expandExpr env a b acc (some options) resultHint
  | `(tritonExpr| tl.make_block_ptr($p:tritonExpr, $baseKw:ident=$base:tritonExpr,
        $shapeKw:ident=[$parentDims:tritonExpr,*], $stridesKw:ident=[$strideDims:tritonExpr,*],
        $offsetsKw:ident=[$offsetDims:tritonExpr,*], $blockShapeKw:ident=[$blockDims:tritonExpr,*])) => do
      unless baseKw.getId.toString == "base" &&
          shapeKw.getId.toString == "shape" &&
          stridesKw.getId.toString == "strides" &&
          offsetsKw.getId.toString == "offsets" &&
          blockShapeKw.getId.toString == "block_shape" do
        Macro.throwError "tl.make_block_ptr kwargs must be `base`, `shape`, `strides`, `offsets`, `block_shape` in that order"
      rejectBoolBlockPointer env p
      let sp ← expandStaticPtrExpr env p
      let (region, baseFromPtr?) ← match sp with
        | some sp =>
            pure (sp.region, if sp.baseOnly then none else some sp.offset)
        | none =>
            Macro.throwError "tl.make_block_ptr: first argument must be a region antiquote like `$(xReg)`"
      let base' ←
        match ← expandLeanAntiquoteAs? .nat base with
        | some out => pure out
        | none =>
            match base with
            | `(tritonExpr| $n:num) =>
                pure ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
            | _ => expandNatExpectedExpr env base
      ensureShape SInfo.scalar base'.shape "tl.make_block_ptr base"
      let (baseTerm, signedBase?) ←
        match baseFromPtr? with
        | none => pure (base'.term, (none : Option (TSyntax `term)))
        | some ptrBase => do
            let (bc, outShape) ← broadcastTerm SInfo.scalar SInfo.scalar "tl.make_block_ptr base"
            ensureShape SInfo.scalar outShape "tl.make_block_ptr base"
            -- A block pointer is a position, not an access: a signed prefix
            -- keeps its sign.
            match ← signedPointerOffset? ptrBase with
            | some inner =>
                pure (base'.term, some (← `(Op.add NumericDType.int $bc $inner
                  (Op.castNatToInt $base'.term))))
            | none => pure (← `(Op.add NumericDType.nat $bc $ptrBase $base'.term), none)
      blockPtrTerm env region baseTerm signedBase? parentDims strideDims offsetDims blockDims
  | `(tritonExpr| tl.make_block_ptr($baseKw:ident=$p:tritonExpr,
        $shapeKw:ident=($parentDims:tritonExpr,*), $stridesKw:ident=($strideDims:tritonExpr,*),
        $offsetsKw:ident=($offsetDims:tritonExpr,*), $blockShapeKw:ident=($blockDims:tritonExpr,*),
        $orderKw:ident=($order:num,*))) => do
      let orderValues := order.getElems.toList.map (·.getNat)
      unless orderValues.length == parentDims.getElems.size do
        Macro.throwError
          "tl.make_block_ptr: order must have the length of shape; Triton rejects this"
      unless (List.range orderValues.length).all orderValues.contains do
        Macro.throwError
          "tl.make_block_ptr: order must be a permutation of 0, 1, ..., rank - 1; Triton rejects this"
      unless baseKw.getId.toString == "base" &&
          shapeKw.getId.toString == "shape" &&
          stridesKw.getId.toString == "strides" &&
          offsetsKw.getId.toString == "offsets" &&
          blockShapeKw.getId.toString == "block_shape" &&
          orderKw.getId.toString == "order" do
        Macro.throwError "tl.make_block_ptr kwargs must be `base`, `shape`, `strides`, `offsets`, `block_shape`, optional `order` in that order"
      rejectBoolBlockPointer env p
      let sp ← expandStaticPtrExpr env p
      let (region, baseTerm, baseShape) ← match sp with
        | some sp => pure (sp.region, sp.offset, sp.shape)
        | none => Macro.throwErrorAt p "tl.make_block_ptr: the DSL needs `base=` written as an offset from a pointer \
            argument that the kernel has not assigned; it has no block pointer on a pointer variable"
      let signedBase? ← signedPointerOffset? baseTerm
      ensureShape SInfo.scalar baseShape "tl.make_block_ptr base"
      blockPtrTerm env region baseTerm signedBase? parentDims strideDims offsetDims blockDims
  | `(tritonExpr| tl.make_block_ptr($_:ident=$_:tritonExpr,
        $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
        $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*))) =>
      Macro.throwError "tl.make_block_ptr: `order` is a required argument; Triton rejects a call without it"
  | `(tritonExpr| tl.advance($p:tritonExpr, ($deltas:tritonExpr,*)))
  | `(tritonExpr| tl.advance($p:tritonExpr, [$deltas:tritonExpr,*])) => do
      let p' ← expandExpr env p
      withRef p <| ensureDType .blockPtr p'.dtype "tl.advance pointer"
      let (constants, ops, dynamic) ← blockPtrDeltas env deltas
      let term ← if dynamic then `(Op.advanceBlockPtrDyn $p'.term $ops)
        else `(Op.advanceBlockPtr $p'.term $constants)
      pure ⟨term, .blockPtr, p'.shape, none, none⟩
  | `(tritonExpr| tl.advance($p:tritonExpr, $offsetsKw:ident=($deltas:tritonExpr,*))) => do
      unless offsetsKw.getId.toString == "offsets" do
        Macro.throwError "tl.advance kwarg must be `offsets`"
      let p' ← expandExpr env p
      withRef p <| ensureDType .blockPtr p'.dtype "tl.advance pointer"
      let (constants, ops, dynamic) ← blockPtrDeltas env deltas
      let term ← if dynamic then `(Op.advanceBlockPtrDyn $p'.term $ops)
        else `(Op.advanceBlockPtr $p'.term $constants)
      pure ⟨term, .blockPtr, p'.shape, none, none⟩
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandLoad expandExpr expandStaticPtrExpr env p kwargs (positionalMask := some mask)
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => do
      let dst ← expandDType dt
      if dst == .bool && !readsBool env p then
        return ← expandExpr env (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*) != 0))
      -- With an explicit `dtype=` the storage is fixed, so a floating `.to`
      -- is a real conversion of the loaded value, as in Triton.
      if loadDTypeKwarg kwargs && floatingCastTarget dst then
        return ← expandExpr env (← `(tritonExpr|
          (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType)))
      let loaded ← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some dst) (positionalMask := some mask)
      if let some cast ← machineIntegerCast? dt loaded then return cast
      return loaded
  -- A target given by a name is read where `.to` of any expression is: it may
  -- be another variable's type, and a name that is no type is an error.
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) => do
      expandExpr env (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($target:ident)))
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) => do
      expandExpr env (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($base:ident.$field:ident)))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandLoad expandExpr expandStaticPtrExpr env p kwargs
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => do
      let dst ← expandDType dt
      if dst == .bool && !readsBool env p then
        return ← expandExpr env (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*) != 0))
      if loadDTypeKwarg kwargs && floatingCastTarget dst then
        return ← expandExpr env (← `(tritonExpr|
          (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType)))
      let loaded ← expandLoad expandExpr expandStaticPtrExpr env p kwargs (defaultDType := some dst)
      if let some cast ← machineIntegerCast? dt loaded then return cast
      return loaded
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) => do
      expandExpr env (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($target:ident)))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) => do
      expandExpr env (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($base:ident.$field:ident)))
  | _ => expandOperator env stx

/-- Python's operators. -/
partial def expandOperator (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  let operand := expandOperand expandExpr env
  match stx with
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) => do
      expandCmp expandExpr env "comparison" (← `(Op.lt)) a b
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) => do
      expandCmp expandExpr env "comparison" (← `(Op.le)) a b
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) => do
      expandCmp expandExpr env "comparison" (← `(Op.eq)) a b
  | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) => do
      expandCmp expandExpr env "comparison" (← `(Op.gt)) a b
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) => do
      expandCmp expandExpr env "comparison" (← `(Op.ge)) a b
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => do
      expandCmp expandExpr env "comparison" (← `(Op.ne)) a b
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) => do
      expandBoolOrNatBitwise expandExpr env "`&`" (← `(Op.boolAnd)) (← `(Op.bitAnd))
        (← operand a) (← operand b)
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) => do
      expandBoolOrNatBitwise expandExpr env "`|`" (← `(Op.boolOr)) (← `(Op.bitOr))
        (← operand a) (← operand b)
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) => do
      let x ← operand a
      let y ← operand b
      if x.out.dtype == .bool && y.out.dtype == .bool then
        return ← expandExpr env (← `(tritonExpr| (($a) & (not ($b))) | ((not ($a)) & ($b))))
      expandNatBitwise expandExpr env "`^`" (← `(Op.bitXor)) x y
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) => do
      let x ← operand a
      let y ← operand b
      let left := x.out
      -- A signed operand beside a uint32 or uint64 one is converted, and the
      -- shift is the unsigned one.
      if let some (a2, b2) ← convertSignedBesideUnsigned env "`<<`" a b left y.out then
        return ← expandExpr env (← `(tritonExpr| ($a2) << ($b2)))
      if left.dtype == .int8 || left.dtype == .int32 then
        return ← expandNatBitwise expandExpr env "`<<`" (← `(Op.shiftLeft)) x y
      -- Triton 3.7.1 lowers `<<` to LLVM `shl` at the operation's type: the
      -- low bits are kept in every configuration (`FitKind.wraps`), and a
      -- lane whose count is outside `[0, width)` is poison. A value with no
      -- recorded type is int32.
      let signedWidth := (signedWidthIn env stx).getD 32
      let signedTy ← intTypeTerm Bool.true signedWidth
      -- An int32 value held as a natural number: Triton's shift is the
      -- int32 one, whose result may be negative, so it is the signed shift.
      let left ← if (left.forgetStorageWidth.dtype == .nat || (pythonIntegerLiteralValue? a).isSome) &&
          left.forgetStorageWidth.dtype != .int && (unsignedWidth? env stx).isNone &&
          !pythonIntegerSyntax env stx then expandIntExpectedExpr env a else pure left
      if left.forgetStorageWidth.dtype == .int then
        let count := y.out.forgetStorageWidth
        let right ← if count.dtype == .int then pure count else expandNatExpectedExpr env b
        if let some out ← shiftByCount? "signed left shift" Bool.true signedWidth Bool.true left right then
          return out
        let (bc, shape) ← broadcastTerm left.shape right.shape "signed left shift"
        return ⟨← `(Op.intFit ⟨$signedTy, FitKind.wraps⟩ (Op.intShiftLeft $bc $left.term $right.term)),
          .int, shape, none, none⟩
      let width := unsignedWidth? env stx
      let python := pythonIntegerSyntax env stx
      let out ← expandNatBitwise expandExpr env "`<<`" (← `(Op.shiftLeft)) x y
        (unsignedWidth := width)
      match width with
      | some width => wrapUnsignedModulo width "unsigned shift" out
      | none =>
          if python then pure out
          -- A signed value held as a natural number: its low bits in the
          -- type; a negative result has no representation on this carrier.
          else pure { out with term := ← `(Op.natFit ⟨$signedTy, FitKind.wraps⟩ $out.term) }
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) => do
      -- A lane whose count is outside `[0, width)` is poison in LLVM `ashr` and `lshr`.
      let python := pythonIntegerSyntax env stx
      let signedWidth := (signedWidthIn env stx).getD 32
      let x ← operand a
      let y ← operand b
      let left := x.out
      -- An int32 value held as a natural number: a poison lane may be negative,
      -- so a shift that may have one is the signed shift.
      let count ← literalInIntegerContext .nat b y.out
      let left ← if left.dtype == .nat && (unsignedWidth? env stx).isNone && !python &&
          !literalShiftCount signedWidth count then
          pure { left with term := ← `(Op.castNatToInt $left.term), dtype := .int }
        else pure left
      -- A computed signed value such as `i - 100` has the mathematical
      -- `.int` type. Triton shifts it arithmetically (`arith.shrsi`), which
      -- is the floor division by `2^count` and needs no width, as `<<` above.
      if left.dtype == .int && (unsignedWidth? env b).isNone then
        let count := y.out.forgetStorageWidth
        let right ← if count.dtype == .int then pure count else expandNatExpectedExpr env b
        if let some out ← shiftByCount? "signed right shift" Bool.true signedWidth Bool.false left right then
          return out
        let (bc, shape) ← broadcastTerm left.shape right.shape "signed right shift"
        return ⟨← `(Op.intShiftRight $bc $left.term $right.term), .int, shape, none, none⟩
      expandNatBitwise expandExpr env "`>>`" (← `(Op.shiftRight)) x y
        (unsignedWidth := unsignedWidth? env stx)
  | `(tritonExpr| ~$a:tritonExpr) => do
      let a' ← expandExpr env a
      -- Two's-complement complement of a signed integer is `-x - 1`, which
      -- never leaves the type's range.
      if a'.dtype == .int32 || a'.dtype == .int8 || a'.dtype == .int then
        ensureAlgorithmOnly "~" a'
        let (bc, shape) ← broadcastTerm a'.shape SInfo.scalar "~"
        let (bc0, _) ← broadcastTerm SInfo.scalar a'.shape "~"
        return ⟨← `(Op.sub NumericDType.int $bc
          (Op.sub NumericDType.int $bc0 (Op.constInt 0) $a'.term) (Op.constInt 1)),
          a'.dtype, shape, none, none⟩
      -- The complement of an unsigned value is `2^width - 1 - u`.
      if let some width := unsignedWidth? env a then
        let (bc, shape) ← broadcastTerm SInfo.scalar a'.shape "~"
        let ones := Syntax.mkNumLit (toString (2 ^ width - 1))
        return ⟨← `(Op.sub NumericDType.nat $bc (Op.constNat $ones) $a'.term),
          .nat, shape, none, none⟩
      -- `~n` of a Python integer is `-n - 1`.
      if let some (Bool.false, n, _) := pythonConstant? ⟨stx⟩ then
        let size : TSyntax `num := Syntax.mkNumLit (toString n.natAbs)
        return ← expandExpr env (← if 0 ≤ n then `(tritonExpr| $size:num) else `(tritonExpr| -$size:num))
      let out ← expandBoolNot "boolean ~" a'
      rejectConstantBool env a
      pure out
  | `(tritonExpr| not $a:tritonExpr) => do
      if let some known := literalTruth? stx then
        return ⟨← if known then `(Op.constBool Bool.true) else `(Op.constBool Bool.false), .bool, SInfo.scalar,
          none, none⟩
      -- A name that is no number is a Bool, and so is a Lean term of that type.
      let bool := match withoutParentheses a with
        | `(tritonExpr| $i:ident) =>
            let name := i.getId.toString
            !(env.any (·.1 == name) || env.integerConstants.contains name || env.realConstants.contains name)
        | `(tritonExpr| $(($_:term : Bool))) => Bool.true
        | _ => Bool.false
      if !bool && (namedPythonInteger env a || pythonExpression env a) then
        return ← expandExpr env (← `(tritonExpr| $a == 0))
      expandBoolNot "boolean not" (← expandExpr env a)
  | `(tritonExpr| -$a:tritonExpr) => do
      -- Literal negation stays a constant; value negation is `0 - a` in Triton.
      match a with
      | `(tritonExpr| $n:num) =>
          return ⟨← `(Op.const (-$n)), .real, SInfo.scalar, none, none⟩
      | `(tritonExpr| $n:scientific) =>
          return ⟨← `(Op.const (-$n)), .real, SInfo.scalar, none, none⟩
      | _ => pure ()
      let a' := (← expandExpr env a).forgetStorageWidth
      -- The negation of an unsigned value is `0 - u`, a checked uint result
      -- below 64 bits (`exec` reduces it modulo 2^width); uint64 wraps:
      -- `(2^64 - u) mod 2^64`.
      if let some width := unsignedWidth? env a then
        let (bc, outShape) ← broadcastTerm SInfo.scalar a'.shape "unary -"
        if width < 64 then
          let ty ← intTypeTerm Bool.false width
          return ⟨← `(Op.castIntToNat (Op.intFit $ty
            (Op.sub NumericDType.int $bc (Op.constInt 0) (Op.castNatToInt $a'.term)))),
            .nat, outShape, none, none⟩
        let (bcMod, _) ← broadcastTerm outShape SInfo.scalar "unary -"
        let modulus := Syntax.mkNumLit (toString (2 ^ width))
        return ⟨← `(Op.mod IntegralDType.nat $bcMod
          (Op.sub NumericDType.nat $bc (Op.constNat $modulus) $a'.term) (Op.constNat $modulus)),
          .nat, outShape, none, none⟩
      match a'.dtype with
      | .int =>
          let (bc, outShape) ← broadcastTerm SInfo.scalar a'.shape "unary -"
          signedFit env "integer unary -" stx ⟨← `(Op.sub NumericDType.int $bc (Op.constInt 0) $a'.term),
            .int, outShape, none, none⟩
      -- A signed value held as a natural number (a program index, a range
      -- index): its negation is signed, checked at its type.
      | .nat =>
          ensureAlgorithmOnly "unary -" a'
          let (bc, outShape) ← broadcastTerm SInfo.scalar a'.shape "unary -"
          signedFit env "integer unary -" stx ⟨← `(Op.sub NumericDType.int $bc (Op.constInt 0)
            (Op.castNatToInt $a'.term)), .int, outShape, none, none⟩
      | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
          rejectFloat8 "unary -" a'.dtype
          let dtype ← a'.dtype.floatProof
          let term ← `(Op.negFloat $dtype $a'.term)
          match a'.computeDType? with
          | some .fp32 =>
              let child ← a'.scopedFloatingTerm
              let fp ← `(Op.negFloat $dtype $child)
              pure ⟨term, a'.dtype, a'.shape, some (← fp32ComputeExpr fp), some .fp32⟩
          | some .real =>
              let child ← a'.scopedFloatingTerm
              let fp ← `(Op.negFloat $dtype $child)
              pure ⟨term, a'.dtype, a'.shape, some (← fp64ComputeExpr fp), some .real⟩
          | _ =>
              if a'.computeTerm.isSome then
                let child ← a'.floatingTerm
                let fp ← `(Op.negFloat $dtype $child)
                pure ⟨term, a'.dtype, a'.shape, some (← `(ComputeExpr.alg $fp)), none⟩
              else pure ⟨term, a'.dtype, a'.shape, none, none⟩
      -- Triton negates a Bool tensor in one bit: `0 - c` modulo 2 is `c`.
      | .bool =>
          rejectConstantBool env a
          pure a'
      | _ => Macro.throwError s!"unary -: {a'.dtype.shown} has no negation"
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => do
      match ← expandStaticPtrExpr env stx with
      | some sp =>
          let (bc, _) ← broadcastTerm SInfo.scalar sp.shape "pointer arithmetic"
          pure ⟨← staticPointerTerm bc sp.region sp.offset, .ptr, sp.shape, none, none⟩
      | none =>
          let x ← operand a
          let y ← operand b
          let a' := x.out.forgetStorageWidth
          let b' := y.out.forgetStorageWidth
          match a'.dtype, b'.dtype with
          | .ptr, .nat =>
              ensureAlgorithmOnly "pointer arithmetic" a'
              ensureAlgorithmOnly "pointer arithmetic" b'
              let (bc, outShape) ← broadcastTerm a'.shape b'.shape "pointer arithmetic"
              pure ⟨← `(Op.ptrAdd $bc $a'.term $b'.term), .ptr, outShape, none, none⟩
          | .ptr, .int =>
              ensureAlgorithmOnly "pointer arithmetic" a'
              ensureAlgorithmOnly "pointer arithmetic" b'
              let (bc, outShape) ← broadcastTerm a'.shape b'.shape "pointer arithmetic"
              pure ⟨← pointerAddTerm bc a'.term b', .ptr, outShape, none, none⟩
          | .nat, .ptr =>
              ensureAlgorithmOnly "pointer arithmetic" a'
              ensureAlgorithmOnly "pointer arithmetic" b'
              let (bc, outShape) ← broadcastTerm b'.shape a'.shape "pointer arithmetic"
              pure ⟨← `(Op.ptrAdd $bc $b'.term $a'.term), .ptr, outShape, none, none⟩
          | .int, .ptr =>
              ensureAlgorithmOnly "pointer arithmetic" a'
              ensureAlgorithmOnly "pointer arithmetic" b'
              let (bc, outShape) ← broadcastTerm b'.shape a'.shape "pointer arithmetic"
              pure ⟨← pointerAddTerm bc b'.term a', .ptr, outShape, none, none⟩
          -- A Python literal beside a pointer is an element count.
          | .ptr, _ =>
              let b' ← expandNatExpectedExpr env b
              ensureAlgorithmOnly "pointer arithmetic" a'
              ensureAlgorithmOnly "pointer arithmetic" b'
              let (bc, outShape) ← broadcastTerm a'.shape b'.shape "pointer arithmetic"
              pure ⟨← pointerAddTerm bc a'.term b', .ptr, outShape, none, none⟩
          | _, .ptr =>
              let a' ← expandNatExpectedExpr env a
              ensureAlgorithmOnly "pointer arithmetic" a'
              ensureAlgorithmOnly "pointer arithmetic" b'
              let (bc, outShape) ← broadcastTerm b'.shape a'.shape "pointer arithmetic"
              pure ⟨← pointerAddTerm bc b'.term a', .ptr, outShape, none, none⟩
          | _, _ =>
              let op ← `(Op.add)
              arithResult env op stx a'.shape (← expandArith expandExpr env "arithmetic" op x y)
  | `(tritonExpr| $a:tritonExpr - float ($arg:term)) => do
      let argString := toString arg.raw
      unless argString.contains "inf" && !argString.contains "-inf" do
        Macro.throwError "float(...): subtraction shorthand only supports `float(\"inf\")`"
      expandExpr env (← `(tritonExpr| $a:tritonExpr + - float ($arg:term)))
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      let x ← operand a
      let a' := x.out
      if a'.dtype != .ptr then
        let op ← `(Op.sub)
        arithResult env op stx a'.shape (← expandArith expandExpr env "arithmetic" op x (← operand b))
      else
        match ← expandStaticPtrExpr env stx with
        | some sp =>
            let (bc, _) ← broadcastTerm SInfo.scalar sp.shape "pointer subtraction"
            pure ⟨← staticPointerTerm bc sp.region sp.offset, .ptr, sp.shape, none, none⟩
        | none =>
            ensureAlgorithmOnly "pointer subtraction" a'
            let step ← subtractedOffset env b (static := Bool.false)
            let offset := match step with | .add value | .sub value => value
            let (bc, outShape) ← broadcastTerm a'.shape offset.shape "pointer subtraction"
            let term ← match step with
              | .add value => pointerAddTerm bc a'.term value
              | .sub value => `(Op.ptrSub $bc $a'.term $value.term)
            pure ⟨term, .ptr, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
      let x ← operand a
      let y ← operand b
      match ← expandBoolMaskMul? expandExpr env x y with
      | some out => pure out
      | none =>
          let op ← `(Op.mul)
          arithResult env op stx x.out.shape (← expandArith expandExpr env "arithmetic" op x y)
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => do
      -- Triton's `/` is true division: two integer operands are both
      -- converted to fp32 and the quotient has type fp32.
      let x ← operand a
      let y ← operand b
      let a' := x.out
      let b' := y.out
      let divide := expandArith expandExpr env "arithmetic" (← `(Op.div))
      rejectSignedUnsignedDivision env "true division" a b a' b'
      let integral (d : DInfo) : Bool := d == .nat || d == .int || d == .int8 || d == .int32
      let literal (e : TSyntax `tritonExpr) : Bool := (pythonIntegerLiteralValue? e).isSome
      -- An integer literal beside an integer operand is an integer too; two
      -- literals are a Python constant and are left to the constant passes.
      let integerA := integral a'.dtype || literal a
      let integerB := integral b'.dtype || literal b
      -- The true quotient of a `tl.static_range` index is a Python double.
      let index := indexExpression env
      let number (e : TSyntax `tritonExpr) : Bool := literal e || index e || namedPythonInteger env e
      let python := (index a && number b) || (index b && number a)
      if integerA && integerB && !(literal a && literal b) && !python then
        divide (← x.rewrite expandExpr env (← `(tritonExpr| ($a:tritonExpr).to(tl.float32))))
          (← y.rewrite expandExpr env (← `(tritonExpr| ($b:tritonExpr).to(tl.float32))))
      else
        -- A bf16 or fp16 tensor divided by, or dividing, a Python number:
        -- Triton 3.7.1 extends the tensor to fp32, makes the number an fp32
        -- constant and divides in fp32, as with an explicit `.to(tl.float32)`.
        let narrow (e : EOut) : Bool := e.dtype == .bf16 || e.dtype == .fp16
        let number (stx : TSyntax `tritonExpr) : Bool :=
          match stx with
          | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific)
          | `(tritonExpr| $_:num) | `(tritonExpr| -$_:num) => Bool.true
          | _ => Bool.false
        if narrow a' && number b then
          divide (← x.rewrite expandExpr env (← `(tritonExpr| ($a:tritonExpr).to(tl.float32)))) y
        else if number a && narrow b' then
          divide x (← y.rewrite expandExpr env (← `(tritonExpr| ($b:tritonExpr).to(tl.float32))))
        else
          divide x y
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => do
      rejectFloatRemainder env "//" a b
      expandIntegralArith env "runtime integer division" (← `(Op.tritonDiv))
        (← operand a) (← operand b)

  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => do
      -- Triton lowers the fp32 remainder to `fma(-trunc(a / b), b, a)`: the
      -- quotient is the correctly rounded `div.rn.f32`, not the `div.full.f32`
      -- of `/`, so it is `tl.div_rn` here. It is truncated toward zero, and
      -- one fused operation follows. This is not the exact remainder. The
      -- truncation goes through a 64-bit integer; a quotient that int64 does
      -- not hold is an integer, an infinity or NaN, and is its own truncation.
      -- For an infinite `b` Triton selects `a`: the operands of the fused
      -- operation are then `0`, `1` and `a`.
      rejectFloatRemainder env "%" a b
      let a' ← expandExpr env a
      let b' ← expandExpr env b
      -- An integer beside a floating tensor is the fp32 value of that number.
      -- Triton has no integer outside int64 and uint64.
      let number (stx : TSyntax `tritonExpr) (e other : EOut) : MacroM (TSyntax `tritonExpr × EOut) := do
        let some value := literalInteger? stx | return (stx, e)
        unless [DInfo.real, .fp32, .bf16, .fp16].contains other.dtype &&
          -2 ^ 63 ≤ value && value < 2 ^ 64 do return (stx, e)
        let digits := Syntax.mkScientificLit (toString value.natAbs ++ ".0")
        let stx ← if value < 0 then `(tritonExpr| -$digits:scientific) else `(tritonExpr| $digits:scientific)
        return (stx, ← expandExpr env stx)
      let both := (literalInteger? a).isSome && (literalInteger? b).isSome
      let (a, a') ← if both then pure (a, a') else number a a' b'
      let (b, b') ← if both then pure (b, b') else number b b' a'
      let fp32 (e : EOut) : Bool := e.dtype == .real && e.computeDType? == some .fp32
      -- A bf16 or fp16 operand is widened to fp32 and the result is fp32,
      -- as for `/`. A Python float beside a floating operand is an fp32 constant.
      let narrow (e : EOut) : Bool := e.dtype == .bf16 || e.dtype == .fp16
      let literal (stx : TSyntax `tritonExpr) : Bool := floatConstantSyntax stx || (namedPythonFloat? stx).isSome
      let floating (stx : TSyntax `tritonExpr) (e : EOut) : Bool := fp32 e || narrow e || literal stx
      -- An integer beside a floating operand is converted to fp32.
      let integer (e : EOut) : Bool :=
        e.dtype == .nat || e.dtype == .int || e.dtype == .int8 || e.dtype == .int32
      let integerLiteral (stx : TSyntax `tritonExpr) : Bool := (literalInteger? stx).isSome
      let operand (stx : TSyntax `tritonExpr) (e : EOut) : Bool :=
        floating stx e || integer e || integerLiteral stx
      if (floating a a' || floating b b') && operand a a' && operand b b' &&
          !(literal a && literal b) then
        let widen (stx : TSyntax `tritonExpr) (e : EOut) : MacroM (TSyntax `tritonExpr) :=
          if narrow e || (integer e && !literal stx && !integerLiteral stx) then
            `(tritonExpr| tl.cast($stx:tritonExpr, tl.float32))
          else pure stx
        -- A finite number written in the kernel.
        let finite := literal b && (b.raw.find? fun node => node.isStrLit?.isSome).isNone
        -- A float outside the normal fp32 range takes the type of the tensor beside
        -- it here. As an operand of the functions below it would be an fp64 tensor.
        let fp32Number (stx : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
          if isFloat64Number stx then `(tritonExpr| tl.full([], $stx, tl.float32)) else pure stx
        let a ← fp32Number (← widen a a')
        let b ← fp32Number (← widen b b')
        let quotient ← `(tritonExpr| tl.div_rn($a:tritonExpr, $b:tritonExpr))
        let truncated ← `(tritonExpr| tl.where(tl.abs($quotient:tritonExpr) < 9223372036854775808.0,
          tl.cast(tl.cast($quotient:tritonExpr, tl.int64), tl.float32), $quotient:tritonExpr))
        if finite then
          return ← expandExpr env (← `(tritonExpr|
            tl.fma(-($truncated:tritonExpr), $b:tritonExpr, $a:tritonExpr)))
        -- Greater than the largest fp32 number: an infinity.
        let infinite ← `(tritonExpr| tl.abs($b:tritonExpr) > 3.4028234663852886e38)
        return ← expandExpr env (← `(tritonExpr|
          tl.fma(-(tl.where($infinite:tritonExpr, 0.0, $truncated:tritonExpr)),
            tl.where($infinite:tritonExpr, 1.0, $b:tritonExpr), $a:tritonExpr)))
      for (stx, e) in [(a, a'), (b, b')] do
        if e.dtype == .real && e.computeDType? == some .real && !integerLiteral stx then
          Macro.throwError "`%` is modeled for integers and for fp16, bf16 and fp32 values; convert this operand with .to(tl.float32)"
      expandIntegralArith env "runtime integer remainder" (← `(Op.tritonMod)) ⟨a, a'⟩ ⟨b, b'⟩
  | _ => expandShapeForm env stx

/-- `tl.where`, indexing and the forms that change a shape. -/
partial def expandShapeForm (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  match stx with
  | `(tritonExpr| tl.where($c:tritonExpr, $a:tritonExpr, $b:tritonExpr)) => do
      let c' ← expandExpr env c
      -- Triton 3.7.1 casts a floating condition to int1 with `cmpf une`
      -- against zero, the comparison `c != 0.0` lowers to.
      if [DInfo.real, .fp32, .fp16, .bf16].contains c'.dtype then
        return ← expandExpr env (← `(tritonExpr| tl.where(($c:tritonExpr) != 0.0, $a:tritonExpr, $b:tritonExpr)))
      expandWhereFromCond env c' (← expandOperand expandExpr env a) (← expandOperand expandExpr env b)
  | `(tritonExpr| $e:tritonExpr[$index:tritonIndex,*]) => do
      expandIndex expandExpr env e (← index.getElems.toList.mapM fun entry => match entry with
        | `(tritonIndex| None) => pure Bool.true
        | `(tritonIndex| :) => pure Bool.false
        | _ => Macro.throwErrorAt entry "an index entry is `:` or `None`")
  | `(tritonExpr| tl.expand_dims($e:tritonExpr, $kw:tritonReduceKwarg)) => do
      match kw with
      | `(tritonReduceKwarg| axis = $n:num) =>
          expandExpandDims expandExpr env e (axisIdx := n.getNat)
      | `(tritonReduceKwarg| axis = - $n:num) | `(tritonReduceKwarg| - $n:num) =>
          expandExpandDimsNegative expandExpr env e n.getNat
      | `(tritonReduceKwarg| $name:ident = $_) =>
          Macro.throwError
            ("tl.expand_dims: unknown kwarg `" ++ name.getId.toString ++
             "`. Only literal `axis = N` is supported.")
      | other => ErrorText.unsupported other.raw "argument"
  | `(tritonExpr| tl.expand_dims($e:tritonExpr, $n:num)) => do
      expandExpandDims expandExpr env e (axisIdx := n.getNat)
  | `(tritonExpr| tl.trans($e:tritonExpr)) => do
      -- `tl.trans(e)` — transpose the trailing two axes (`Op.transpose`).
      expandTranspose expandExpr env e
  | `(tritonExpr| tl.permute($e:tritonExpr, [$axes:num,*])) => do
      expandPermute expandExpr env e axes.getElems.toList
  | `(tritonExpr| tl.trans($e:tritonExpr, [$axes:num,*])) => do
      expandPermute expandExpr env e axes.getElems.toList
  | `(tritonExpr| tl.reshape($e:tritonExpr, [$dims:tritonExpr,*])) => do
      expandReshapeLike expandExpr env "tl.reshape" e dims.getElems
  | `(tritonExpr| tl.reshape($e:tritonExpr, ($dims:tritonExpr,*))) => do
      expandReshapeLike expandExpr env "tl.reshape" e dims.getElems
  | `(tritonExpr| tl.reshape($e:tritonExpr, [$dims:tritonExpr,*], can_reorder=$flag:ident)) => do
      unless flag.getId == `False do
        Macro.throwErrorAt flag "tl.reshape: only can_reorder=False is modeled; with can_reorder=True Triton 3.7.1 does not preserve the element order"
      expandReshapeLike expandExpr env "tl.reshape" e dims.getElems
  | `(tritonExpr| tl.broadcast_to($e:tritonExpr, [$dims:tritonExpr,*])) => do
      -- `tl.broadcast_to(e, [dims*])`: broadcast `e` to the literal target
      -- shape, reusing the mutual-broadcast machinery (`Op.broadcast` for a
      -- scalar source, `Op.remap` over `Broadcast.leftIndex` otherwise; an
      -- already-matching shape is the identity).
      rejectCompileTimeConstant env "tl.broadcast_to" e
      let e' ← expandExpr env e
      let (_, targetShape) ← expandShapeDims "tl.broadcast_to" dims.getElems
      -- Triton 3.7.1 broadcasts a scalar tensor to any shape and any other
      -- tensor only to a shape of its own rank.
      match e'.shape, targetShape with
      | .dims source, .dims target =>
          if !source.isEmpty && source.length != target.length then
            Macro.throwErrorAt e s!"tl.broadcast_to: rank mismatch: a tensor of rank {source.length} to a shape of rank {target.length}; Triton rejects this (index with `None` first)"
      let out ← coerceShape e'.term e'.shape targetShape "tl.broadcast_to"
      keepFloatingPrecision "tl.broadcast_to" out e' e'.dtype targetShape
  | `(tritonExpr| tl.view($_e:tritonExpr, [$_dims:tritonExpr,*])) => do
      -- Triton 3.7.1 `tl.view` is `reshape(..., can_reorder=True)`: the order
      -- of the elements in the result is chosen by the compiler.
      (Macro.throwError "tl.view: Triton 3.7.1 lowers this to reshape with can_reorder=True, which does not preserve the element order; use tl.reshape" : MacroM EOut)
  | `(tritonExpr| tl.ravel($e:tritonExpr)) => do
      expandRavel expandExpr env e
  | `(tritonExpr| tl.flip($e:tritonExpr, $ax:num)) => do
      expandFlip expandExpr env e (ax.getNat : Int)
  | `(tritonExpr| tl.flip($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      let ax ← parseFlipKwargs kwargs
      expandFlip expandExpr env e ax
  | `(tritonExpr| tl.join($a:tritonExpr, $b:tritonExpr)) => do
      expandJoin expandExpr env a b
  | `(tritonExpr| tl.unsqueeze($e:tritonExpr, $n:num)) => do
      -- Triton 3.7.1: `x.reshape(x.shape[:dim] + (1,) + x.shape[dim:])`.
      rejectCompileTimeConstant env "tl.unsqueeze" e
      let e' ← expandExpr env e
      rejectScalarTensor "tl.unsqueeze" e e'
      expandExpandDimsOf e' n.getNat
  | `(tritonExpr| tl.unsqueeze($e:tritonExpr, -$n:num)) => do
      -- The slices of a negative `dim` put the unit axis `n` places from the
      -- end, not `n - 1` as `tl.expand_dims` does: `-1` on `[4]` gives `[1, 4]`.
      rejectCompileTimeConstant env "tl.unsqueeze" e
      let e' ← expandExpr env e
      rejectScalarTensor "tl.unsqueeze" e e'
      let rank := match e'.shape with | .dims ds => ds.length
      expandExpandDimsOf e' (rank - n.getNat)
  | `(tritonExpr| tl.squeeze($e:tritonExpr, $n:num)) => do
      expandSqueeze expandExpr env e (n.getNat : Int)
  | `(tritonExpr| tl.squeeze($e:tritonExpr, -$n:num)) => do
      expandSqueeze expandExpr env e (-(n.getNat : Int))
  | `(tritonExpr| tl.cat($a:tritonExpr, $b:tritonExpr $[, can_reorder = $flag?]? $[, dim = $dim?]?)) => do
      -- Triton 3.7.1 `cat`: join the two tensors on a new last axis, move
      -- that axis in front of `dim`, and merge the two.
      if let some flag := flag? then
        unless flag.getId == `False do
          Macro.throwErrorAt flag "tl.cat: only can_reorder=False is modeled; with can_reorder=True Triton 3.7.1 does not preserve the element order"
      let a' ← expandExpr env a
      let b' ← expandExpr env b
      requireOneElementType env "tl.cat" a b a' b'
      let da := match a'.shape with | .dims ds => ds
      let db := match b'.shape with | .dims ds => ds
      let rank := da.length
      unless rank == db.length do
        Macro.throwError s!"tl.cat: tensors must have the same rank, got {rank} and {db.length}"
      let d := (dim?.map (·.getNat)).getD 0
      let some size := da[d]? |
        Macro.throwError s!"tl.cat: dim `{d}` out of bounds for rank {rank}"
      unless a'.shape.sameLengths b'.shape do
        Macro.throwError "tl.cat: the two tensors must have the same shape; Triton joins them before it merges the axis"
      let b' ← valueAtShape "tl.cat" b' a'.shape
      unless a'.dtype == b'.dtype && unsignedWidth? env a == unsignedWidth? env b
          && signedWidthIn env a == signedWidthIn env b do
        Macro.throwError "tl.cat: the two tensors have different types; Triton rejects this"
      let numLit (n : Nat) : TSyntax `num := ⟨Syntax.mkNumLit (toString n)⟩
      let order : Array (TSyntax `num) :=
        ((List.range rank).take d ++ [rank] ++ (List.range rank).drop d).toArray.map numLit
      let merged : TSyntax `tritonExpr ← match literalProduct? [size] with
        | some n =>
            let doubled := numLit (2 * n)
            `(tritonExpr| $doubled:num)
        | none =>
            let doubled ← `((2 * $size))
            `(tritonExpr| $($doubled))
      let mut dims : Array (TSyntax `tritonExpr) := #[]
      for k in [0:rank] do
        if k == d then dims := dims.push merged
        else
          let kept := da[k]!
          dims := dims.push (← `(tritonExpr| $($kept)))
      expandExpr env (← `(tritonExpr| tl.reshape(tl.permute(tl.join($a, $b), [$order,*]), [$dims,*])))
  | _ => expandTensorConstructor env stx

/-- The remaining tensor functions, `tl.full`, `tl.zeros` and `tl.zeros_like`. -/
partial def expandTensorConstructor (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  match stx with
  | `(tritonExpr| tl.to_tensor($e:tritonExpr)) => do
      -- Triton 3.7.1 `to_tensor`: a tensor is returned as it is; a Python
      -- integer becomes a constant of the first of int32, uint32, int64 and
      -- uint64 that holds it; a Python float an fp32 constant.
      match pythonConstant? e with
      | some (Bool.false, n, _) =>
          if -(2 : Int) ^ 31 ≤ n && n < (2 : Int) ^ 31 then
            expandExpr env (← `(tritonExpr| tl.full([], $e, tl.int32)))
          else if 0 ≤ n && n < (2 : Int) ^ 32 then
            expandExpr env (← `(tritonExpr| tl.full([], $e, tl.uint32)))
          else if -(2 : Int) ^ 63 ≤ n && n < (2 : Int) ^ 63 then
            expandExpr env (← `(tritonExpr| tl.full([], $e, tl.int64)))
          else if 0 ≤ n && n < (2 : Int) ^ 64 then
            expandExpr env (← `(tritonExpr| tl.full([], $e, tl.uint64)))
          else Macro.throwErrorAt e "tl.to_tensor: the integer has no 64-bit representation; Triton rejects it"
      | some (Bool.true, _, _) => expandExpr env (← `(tritonExpr| tl.full([], $e, tl.float32)))
      | none => expandExpr env e
  | `(tritonExpr| tl.umulhi($a:tritonExpr, $b:tritonExpr)) => do
      expandUmulhi expandExpr env a b
  | `(tritonExpr| tl.topk($e:tritonExpr, $k:num $[, dim = $dim?]?)) =>
      expandTopk expandExpr env e k dim?
  | `(tritonExpr| tl.histogram($e:tritonExpr, $n:num $[, mask = $mask?]?)) =>
      expandHistogram expandExpr env e n mask?
  | `(tritonExpr| tl.bitonic_merge($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) =>
      expandBitonicMerge expandExpr env e kwargs
  | `(tritonExpr| tl.gather($s:tritonExpr, $i:tritonExpr, $n:num)) =>
      expandGather expandExpr env s i n.getNat
  | `(tritonExpr| tl.gather($s:tritonExpr, $i:tritonExpr, - $n:num)) =>
      expandGather expandExpr env s i (-(n.getNat : Int))
  | `(tritonExpr| tl.xor_sum($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      -- A Bool tensor is reduced as 0 and 1 and stays Bool, as in Triton.
      if (← expandExpr env e).dtype == .bool then
        return ← expandExpr env
          (← `(tritonExpr| tl.xor_sum(($e).to(tl.uint8) $[, $kwargs:tritonReduceKwarg]*) != 0))
      if (← expandExpr env e).dtype == .int8 then
        return ← expandExpr env
          (← `(tritonExpr| tl.cast(tl.xor_sum(($e).to(tl.int32) $[, $kwargs:tritonReduceKwarg]*), tl.int8)))
      expandBitReduce expandExpr env "tl.xor_sum" (← `(BitReduceOp.xor)) e kwargs
  | `(tritonExpr| tl.reduce_or($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      if kwargs.isEmpty then
        Macro.throwErrorAt stx "tl.reduce_or: missing a required argument: 'axis'; Triton takes tl.reduce_or(x, axis)"
      if (← expandExpr env e).dtype == .bool then
        return ← expandExpr env
          (← `(tritonExpr| tl.reduce_or(($e).to(tl.uint8) $[, $kwargs:tritonReduceKwarg]*) != 0))
      if (← expandExpr env e).dtype == .int8 then
        return ← expandExpr env
          (← `(tritonExpr| tl.cast(tl.reduce_or(($e).to(tl.int32) $[, $kwargs:tritonReduceKwarg]*), tl.int8)))
      expandBitReduce expandExpr env "tl.reduce_or" (← `(BitReduceOp.or)) e kwargs
  | `(tritonExpr| tl.interleave($a:tritonExpr, $b:tritonExpr)) => do
      expandInterleave expandExpr env a b
  | `(tritonExpr| tl.__split_part($e:tritonExpr, $side:num)) => do
      expandSplit expandExpr env e side.getNat
  | `(tritonExpr| tl.full([$_dims:tritonExpr,*], $_v:tritonExpr)) =>
      (Macro.throwErrorAt stx "tl.full: missing a required argument: 'dtype'; Triton takes tl.full(shape, value, dtype)" : MacroM EOut)
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $dt:tritonDType)) => do
      -- The positional dtype is the same argument as `dtype=`.
      let keyword := mkIdent (Name.mkSimple "dtype")
      expandExpr env (← `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $keyword:ident=$dt:tritonDType)))
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $name:ident=$dt:tritonDType)) => do
      unless name.getId.getString! == "dtype" do
        Macro.throwError
          ("tl.full: unknown kwarg `" ++ name.getId.toString ++ "`. Only `dtype=` is recognized.")
      rejectInexactFP8Fill (← expandDType dt) ((← foldedPythonNumber? v).getD v)
      -- The fill value is a Python float, rounded to fp32 before a narrow type.
      let v ← narrowLiteralSyntax (← expandDType dt) ((← foldedPythonNumber? v).getD v)
      let v ← wrapIntegerFill dt v
      expandComputeFull expandExpr env dims.getElems v dt
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr,
      $name:ident=$ptr:ident.$dtype:ident.$elem:ident)) => do
      unless name.getId.getString! == "dtype" &&
          dtype.getId.getString! == "dtype" && elem.getId.getString! == "element_ty" do
        Macro.throwError "tl.full: expected `dtype=<ptr>.dtype.element_ty`"
      let dt ← requirePointerElement env ptr.getId
      expandExpr env (← `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $dt:tritonDType)))
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $name:ident=$dt:ident)) => do
      unless name.getId.getString! == "dtype" do
        Macro.throwError "tl.full: expected `dtype=`"
      let dtTerm : TSyntax `term := ⟨dt.raw⟩
      expandFullDTypeTerm expandExpr env dims.getElems v dtTerm
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $dtypeName:ident=$dt:tritonDType,
      $valueName:ident=$v:tritonExpr)) => do
      unless dtypeName.getId.getString! == "dtype" && valueName.getId.getString! == "value" do
        Macro.throwError "tl.full: expected kwargs `dtype=` and `value=`"
      expandExpr env (← `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $dt:tritonDType)))
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $valueName:ident=$v:tritonExpr,
      $dtypeName:ident=$dt:tritonDType)) => do
      unless valueName.getId.getString! == "value" && dtypeName.getId.getString! == "dtype" do
        Macro.throwError "tl.full: expected kwargs `value=` and `dtype=`"
      expandExpr env (← `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $dt:tritonDType)))
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $dtypeName:ident=$ptr:ident.$dtype:ident.$elem:ident,
      $valueName:ident=$v:tritonExpr)) => do
      unless dtypeName.getId.getString! == "dtype" &&
          valueName.getId.getString! == "value" &&
          dtype.getId.getString! == "dtype" && elem.getId.getString! == "element_ty" do
        Macro.throwError "tl.full: expected kwargs `dtype=<ptr>.dtype.element_ty` and `value=`"
      let dt ← requirePointerElement env ptr.getId
      expandExpr env (← `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $dt:tritonDType)))
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $valueName:ident=$v:tritonExpr,
      $dtypeName:ident=$ptr:ident.$dtype:ident.$elem:ident)) => do
      unless valueName.getId.getString! == "value" &&
          dtypeName.getId.getString! == "dtype" &&
          dtype.getId.getString! == "dtype" && elem.getId.getString! == "element_ty" do
        Macro.throwError "tl.full: expected kwargs `value=` and `dtype=<ptr>.dtype.element_ty`"
      let dt ← requirePointerElement env ptr.getId
      expandExpr env (← `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $dt:tritonDType)))
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $dtypeName:ident=$dt:ident,
      $valueName:ident=$v:tritonExpr)) => do
      unless dtypeName.getId.getString! == "dtype" &&
          valueName.getId.getString! == "value" do
        Macro.throwError "tl.full: expected kwargs `dtype=` and `value=`"
      let dtTerm : TSyntax `term := ⟨dt.raw⟩
      expandFullDTypeTerm expandExpr env dims.getElems v dtTerm
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $valueName:ident=$v:tritonExpr,
      $dtypeName:ident=$dt:ident)) => do
      unless valueName.getId.getString! == "value" &&
          dtypeName.getId.getString! == "dtype" do
        Macro.throwError "tl.full: expected kwargs `value=` and `dtype=`"
      let dtTerm : TSyntax `term := ⟨dt.raw⟩
      expandFullDTypeTerm expandExpr env dims.getElems v dtTerm
  | `(tritonExpr| tl.zeros([$_dims:tritonExpr,*])) =>
      (Macro.throwErrorAt stx "tl.zeros: missing a required argument: 'dtype'; Triton takes tl.zeros(shape, dtype)" : MacroM EOut)
  | `(tritonExpr| tl.zeros([$dims:tritonExpr,*], $dt:tritonDType)) => do
      expandComputeZeros expandExpr env dims.getElems dt
  | `(tritonExpr| tl.zeros([$dims:tritonExpr,*], $name:ident=$dt:tritonDType)) => do
      unless name.getId.getString! == "dtype" do
        Macro.throwError
          ("tl.zeros: unknown kwarg `" ++ name.getId.toString ++ "`. Only `dtype=` is recognized.")
      expandComputeZeros expandExpr env dims.getElems dt
  | `(tritonExpr| tl.zeros([$dims:tritonExpr,*], $name:ident=$dt:term)) => do
      unless name.getId.getString! == "dtype" do
        Macro.throwError
          ("tl.zeros: unknown kwarg `" ++ name.getId.toString ++ "`. Only `dtype=` is recognized.")
      expandZerosDTypeTerm expandExpr env dims.getElems dt
  | `(tritonExpr| tl.zeros_like($e:tritonExpr)) => do
      if compileTimeConstant env e then
        Macro.throwErrorAt e "tl.zeros_like: a Python number or a pointer argument is not a tensor; Triton rejects this"
      let e' ← expandExpr env e
      let zero ←
        match e'.dtype with
        | .real => `(Op.const 0.0)
        | .fp32 => `(Op.constFloat FloatDType.fp32 0.0)
        | .fp16 => `(Op.constFloat FloatDType.fp16 0.0)
        | .bf16 => `(Op.constFloat FloatDType.bf16 0.0)
        | .f8e4 => `(Op.constFloat FloatDType.f8e4 0.0)
        | .f8e5 => `(Op.constFloat FloatDType.f8e5 0.0)
        | .floatVar name => do
            let t : TSyntax `term := ⟨mkIdent (Name.mkSimple name)⟩
            `(Op.constFloat $t 0.0)
        | .nat => `(Op.constNat 0)
        | .int | .int8 | .int32 => `(Op.constInt 0)
        | .bool => `(Op.constBool Bool.false)
        | .ptr | .blockPtr =>
            Macro.throwError "tl.zeros_like: pointer-valued tensors are not supported"
      let shape ← e'.shape.term
      keepFloatingPrecision "tl.zeros_like" (← `(Op.full $shape $zero)) e' e'.dtype e'.shape
  | _ => ErrorText.unsupported stx.raw

/-- Triton 3.7.1 gives a Python integer the type of the integer tensor beside
it and rejects the program when that type cannot hold it. A literal is
checked when the kernel is written (`rejectPythonIntegerOutOfRange`). A named
integer, such as a constexpr parameter, has no value there, so it is given
the tensor's type by a fit that has no value in any machine configuration
when the integer is outside the type, and is the integer itself in `exec`. A
number computed from the index of a kept loop is checked in every iteration
where its values are known, and fitted like a named one where they are not
(`indexNeedsFit`). -/

partial def fitNamedInteger (env : Env) (stx : TSyntax `tritonExpr) (out : EOut) : MacroM EOut := do
  -- `subtractedOffset` checks the offset that a pointer is moved back by.
  if out.dtype == .ptr then if let `(tritonExpr| $_:tritonExpr - $_:tritonExpr) := stx then return out
  -- Where Triton makes the integer a tensor of its own type, that type is
  -- int32 (`namedIntegersOfOwnType`).
  let targets := (namedIntegerBesideTensor? env stx).toList ++
    (namedIntegersOfOwnType env stx).map fun constant => (constant, Bool.true, 32)
  if targets.isEmpty || (← typeNumberBesideUnsigned? env stx).isSome then return out
  -- The integer may have been expanded on either carrier.
  let mut term := out.term.raw
  let attempt (expand : MacroM EOut) : MacroM (Option EOut) :=
    try return some (← expand) catch _ => return none
  for (constant, signed, width) in targets do
    if indexExpression env constant || Constants.isChoice constant then
      let (low, high) := integerTypeRange signed width
      unless ← indexNeedsFit env constant low high do continue
    let ty ← intTypeTerm signed width
    let forms := [← attempt (expandNatExpectedExprCore env constant),
      ← attempt (expandIntExpectedExprCore env constant), ← attempt (expandExprCore env constant)]
    for c in forms.filterMap id do
      let fitted ← match storageCarrier c.dtype with
        | .nat => `(Op.natFit ⟨$ty, FitKind.undefined⟩ $c.term)
        | .int => `(Op.intFit ⟨$ty, FitKind.undefined⟩ $c.term)
        | _ => continue
      -- An operation that does not carry the integer as an operand of its own
      -- (a pointer offset, a shift count with its own check) is left as it is.
      term := replaceUnfitted c.term.raw fitted.raw term
  return { out with term := ⟨term⟩ }

partial def expandExpr : ExprExpander := expandOnce 0 fun env stx => withRef stx do
  -- An operation that has no expansion as written is tried with its signed
  -- operands written as the signed tensors they are.
  let core ← try expandExprCore env stx catch error =>
    match ← signedOperands? env stx with
    | some signed => expandExprCore env signed
    | none => throw error
  let out ← requireIntegerType env stx (← fitNamedInteger env stx core)
  return env.guessed "value" stx (fun _ => some out.describe) (value := out) fun type =>
    -- A literal is expanded as a number that takes the type beside it.
    out.agrees type || ((type matches .py _) && (literalInteger? stx).isSome && out.dtype == .real && out.computeDType?.isNone)

partial def expandNatExpectedExpr : ExprExpander := expandOnce 1 fun env stx => withRef stx do
  requireIntegerType env stx (← fitNamedInteger env stx (← expandNatExpectedExprCore env stx))

partial def expandIntExpectedExpr : ExprExpander := expandOnce 2 fun env stx => withRef stx do
  requireIntegerType env stx (← fitNamedInteger env stx (← expandIntExpectedExprCore env stx))

end

end VeriTile.Triton.DSL
