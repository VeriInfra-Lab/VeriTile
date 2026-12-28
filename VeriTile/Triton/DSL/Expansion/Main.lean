/-
VeriTile.Triton.DSL.Expansion

The expansion of a kernel body into the statements and expressions of the core
language. An author writes `triton (…) { … }` with Triton source inside; it is
read by `SourceBlock`, which hands the statements to the internal form
`lowered_triton { … }` that this module elaborates.

Example:

  def naiveSoftmaxKernel (xReg yReg : RegionName) (N : Nat) : ComputeKernel :=
    triton (xReg : *fp32, yReg : *fp32) {
      pid = tl.program_id(0)
      offs = pid * N + tl.arange(0, N)
      x = tl.load(xReg + offs)
      e = tl.exp(x)
      s = tl.sum(e)
      y = e / s
      tl.store(yReg + offs, y)
    }

Conventions:
  * A name that the kernel assigns is a register: `pid`, `x`, `e` become
    `Op.ref "pid"`, `Op.ref "x"`, …. Another name is a value of the surrounding
    Lean context: a region is a pointer argument, and a `Nat`, `Int`, `ℝ` or
    `Bool` is a constexpr argument.
  * An expression of constexpr arguments and literals is computed as Python
    computes it (`Constants`): `k // 2` rounds toward minus infinity. On
    tensors `//` and `%` are Triton's operations, which truncate toward zero.
  * A number becomes a constant of the type that Triton gives it beside the
    other operand. An ambiguous use is an error, not a guess.
  * `$( … )` around a Lean term is a mark of `lowered_triton` only; the text of
    a `triton` body has no such form.

Currently supported expressions: `tl.program_id(_)`,
`tl.arange(start, end)`, `tl.exp(_)`, `tl.exp2(_)`, `tl.log(_)`, `tl.log2(_)`,
`tl.sigmoid(_)`, `tl.sqrt(_)`, `tl.math.rsqrt(_)`/`tl.rsqrt(_)`, `libdevice.tanh(_)`, `tl.sin(_)`, `tl.cos(_)`,
`libdevice.tan(_)`, `libdevice.atan(_)`, `libdevice.cosh(_)`, `libdevice.sinh(_)`, `tl.erf(_)`,
`tl.extra.cuda.libdevice.erf(_)`, `tl.max(_)`, `tl.sum(_)`, `tl.load(ptrExpr)`,
binary `+ - * /`, parens, identifiers, numerals, antiquotation (`$(t)` for
Lean values in typed contexts / `RegionName` in pointer context).

`tl.arange(start, end)` lowers to `start + Op.arange (end - start)` at macro
time (no new AST constructor). The literal-0 case `tl.arange(0, e)` lowers to
`Op.arange e` directly, so existing proofs (e.g. via `scatter_readback`) remain
applicable verbatim. Triton 3.7.1 has no one-argument `tl.arange`, and the DSL
rejects it.

Currently supported statements: assignment (`name := expr`),
`tl.store(ptrExpr, value)`.

`Kernel.inputs` / `Kernel.outputs` are auto-populated by scanning the body for
`tl.load(...)` (input regions) and `tl.store(...)` (output regions). Order
follows body occurrence; no macro-time dedup since regions are Lean terms
(possibly equal at runtime but not statically). `Kernel.inputs/outputs` is
metadata only (not consumed by `exec`), so duplicates are harmless.
`ComputeKernel.withPorts [...] [...] <| triton (…) { … }` states the ordered
interface explicitly, including optional regions. It changes no memory
operation and does not establish memory safety. A call signature does the same
with `readPorts` and `writePorts`, which reach this module as `tl.ports`.

This module owns macro expansion only. Surface syntax, macro-time typing
helpers, and metadata scanning live in sibling `DSL.*` modules.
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
import VeriTile.Triton.DSL.Expansion.EvaluationOrder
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
import VeriTile.Triton.DSL.Expansion.Returns

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000
-- `expandExpr` is one match over every expression form; its elaboration
-- exceeds the default depth.
set_option maxRecDepth 1024

namespace VeriTile.Triton.DSL

/-! ## Expansion -/

def extractDTypeKwarg (kwargs : TSyntaxArray `tritonMemKwarg) :
    MacroM (Option DInfo) := do
  for kw in kwargs do
    match kw with
    | `(tritonMemKwarg| $name:ident = $dt:tritonDType) =>
        if name.getId.toString == "dtype" then
          return some (← expandDType dt)
    | _ => pure ()
  return none

/-- The keywords of `tl.max` / `tl.min` with `return_indices=True`. `ctx` is
the function name used in messages. -/
def parseMaxReturnIndicesKwargs (dims : List (TSyntax `term))
    (kwargs : TSyntaxArray `tritonReduceKwarg) (ctx : String := "tl.max") : MacroM Nat := do
  let mut seenAxis : Bool := Bool.false
  let mut seenReturn : Bool := Bool.false
  let mut axisIdx : Nat := 0
  for kw in (← wrapNegativeAxes ctx dims.length kwargs) do
    match kw with
    | `(tritonReduceKwarg| $n:num) =>
        if seenAxis then
          Macro.throwError (ctx ++ " return_indices: duplicate axis")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError (ctx ++ " return_indices: axis out of bounds")
        axisIdx := n.getNat
    | `(tritonReduceKwarg| axis = $n:num) =>
        if seenAxis then
          Macro.throwError (ctx ++ " return_indices: duplicate axis")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError (ctx ++ " return_indices: axis out of bounds")
        axisIdx := n.getNat
    | `(tritonReduceKwarg| return_indices=True)
    | `(tritonReduceKwarg| return_indices=true) =>
        if seenReturn then Macro.throwError (ctx ++ " return_indices: duplicate return_indices")
        seenReturn := Bool.true
    | `(tritonReduceKwarg| return_indices=False)
    | `(tritonReduceKwarg| return_indices=false) =>
        Macro.throwError (ctx ++ " tuple binding requires `return_indices=True`")
    | `(tritonReduceKwarg| keep_dims=False)
    | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) =>
        Macro.throwError (ctx ++ " return_indices: `keep_dims` is not supported")
    | `(tritonReduceKwarg| keep_dims=True)
    | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) =>
        Macro.throwError (ctx ++ " return_indices: `keep_dims` is not supported")
    | `(tritonReduceKwarg| $name:ident = $value:tritonExpr) =>
        let nm := name.getId.toString
        if nm == "return_indices_tie_break_left" then
          match value with
          | `(tritonExpr| True) | `(tritonExpr| true) => pure ()
          | _ => Macro.throwError (ctx ++ " return_indices: only literal True leftmost tie breaking is supported")
        else
          Macro.throwError
            ((ctx ++ " return_indices: unsupported kwarg `") ++ nm ++ "`")
    | _ => Macro.throwUnsupported
  unless seenReturn do
    Macro.throwError (ctx ++ " tuple binding requires `return_indices=True`")
  unless seenAxis do
    Macro.throwError (ctx ++ " return_indices requires an explicit axis")
  pure axisIdx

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
  | some _ =>
      pure ⟨term, dtype, shape,
        some (← `(ComputeExpr.opaque ("runtime compute value `" ++ $s ++ "`"))),
        lookupComputeDType? env name⟩
  | none =>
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
private def pointerAddTerm (bc ptr : TSyntax `term) (off : EOut) : MacroM (TSyntax `term) := do
  if off.dtype == .int then
    match ← nonnegativeIntTermAsNat? off.term with
    | some natTerm => `(Op.ptrAdd $bc $ptr $natTerm)
    | none => `(Op.ptrAddInt $bc $ptr $off.term)
  else
    `(Op.ptrAdd $bc $ptr $off.term)

/-- A pointer moved back by an offset. Triton adds the negated offset, and the
negation is the checked integer negation of the source expression `negated`. -/
private def pointerSubTerm (env : Env) (negated : TSyntax `tritonExpr)
    (bc ptr : TSyntax `term) (off : EOut) : MacroM (TSyntax `term) := do
  if off.dtype == .int then
    match ← nonnegativeIntTermAsNat? off.term with
    | some natTerm => `(Op.ptrSub $bc $ptr $natTerm)
    | none =>
        let (bcNeg, shape) ← broadcastTerm SInfo.scalar off.shape "pointer subtraction"
        let neg ← signedFit env "integer unary -" negated
          ⟨← `(Op.sub NumericDType.int $bcNeg (Op.constInt 0) $off.term), .int, shape, none, none⟩
        `(Op.ptrAddInt $bc $ptr $neg.term)
  else
    `(Op.ptrSub $bc $ptr $off.term)

/-- The pointer value of a statically resolved `region + offset`. -/
private def staticPointerTerm (bc region offset : TSyntax `term) : MacroM (TSyntax `term) := do
  match offset with
  | `(Op.castIntToNat $inner) => `(Op.ptrAddInt $bc (Op.ptrBase $region) $inner)
  | _ => `(Op.ptrAdd $bc (Op.ptrBase $region) $offset)

private def unsignedCastWidth? : TSyntax `tritonDType → Option Nat
  | `(tritonDType| tl.uint8) => some 8
  | `(tritonDType| tl.uint16) => some 16
  | `(tritonDType| tl.uint32) => some 32
  | `(tritonDType| tl.uint64) => some 64
  | _ => none

private def signedCastWidth? : TSyntax `tritonDType → Option Nat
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
private def loadDTypeKwarg (kwargs : TSyntaxArray `tritonMemKwarg) : Bool :=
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
private def machineIntegerCast? (dst : TSyntax `tritonDType) (src : EOut)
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

private def signedMachineCast (dt : TSyntax `tritonDType) : Bool :=
  match dt with
  | `(tritonDType| tl.int8) | `(tritonDType| tl.int16) | `(tritonDType| tl.int32) => Bool.true
  | _ => Bool.false

/-- A source literal may arrive through a typed antiquotation. Ignore only
parentheses and its type annotation; never evaluate a runtime expression. -/
private partial def rangeStepNumeral? (raw : Syntax) : Option Nat :=
  let term : TSyntax `term := ⟨raw⟩
  match term with
  | `($n:num) => some n.getNat
  | `(($value:term)) => rangeStepNumeral? value.raw
  | `(($value:term : $_type:term)) => rangeStepNumeral? value.raw
  | _ => none

/-- Control-flow classification must also see a direct cast of a constexpr
bound; no assigned register is available for the ordinary signed-name scan. -/
private partial def signedRangeBound (pins : List String) (value : TSyntax `tritonExpr) : Bool :=
  match value with
  | `(tritonExpr| ($inner:tritonExpr)) => signedRangeBound pins inner
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) =>
      signedRangeBound pins a || signedRangeBound pins b
  | `(tritonExpr| tl.cast($_:tritonExpr, $dtype:tritonDType)) =>
      (signedCastWidth? dtype).isSome
  | _ => Inference.isSignedExpr pins value ||
      (methodCast? value).any (fun cast => (signedCastWidth? cast.2).isSome)

/-- Facts about immutable, external constexpr parameters on the current path.
The optional string identifies a string-equality atom; `none` is a Bool atom.
Register bindings shadow these parameters, so facts are only consulted while
the corresponding name is absent from the register environment. -/
abbrev StaticBoolFacts := List ((Name × Option String) × Bool)

/-- The fact of a path that Triton may not visit. -/
private def unvisitedPath : Name × Option String := (.mkSimple "a path that Triton may not visit", none)


/-- The name of a variable that holds the operand of a returning atomic. -/
def atomicOperandPrefix : String := "__atomic_operand_"

/-- The name of a variable that holds the address of a returning atomic. -/
def atomicPointerPrefix : String := "__atomic_pointer_"

/-- The message with which a loop asks that a variable it carries be held as
a signed integer before the loop: the variable is a natural-number register
there and the body assigns it a signed value of the same Triton type. -/
def loopSignedCarryPrefix : String := "__loop_signed_carry:"

/-- The message with which a loop says that an `if` in its body assigns a block
pointer that the loop carries: no iteration can read the carried value. -/
def loopLostPointerPrefix : String := "__loop_lost_pointer:"

/-- The body of a `while` loop (`true`) or a `range` loop. -/
def loopSuite? (loop : Syntax) : Option (Bool × List (TSyntax `tritonStmt)) := do
  let args := loop.getArgs
  let word (raw : Syntax) : String := if raw.isAtom then raw.getAtomVal.trimAscii.toString else ""
  let first := word (args[0]?.getD .missing)
  guard (["for", "tl.for", "while"].contains first)
  guard !(args.any fun arg => (word arg).startsWith "tl.static_range")
  let place ← args.findIdx? (word · == "{")
  let suite ← args[place + 1]?
  return (first == "while", suite.getArgs.toList.map (⟨·⟩))

/-- Reject an atomic whose `mask` is a Python value: Triton makes no tensor of it. -/
def rejectKnownAtomicMask (env : Env) (call : Syntax) : MacroM Unit := do
  let name := if call[0].isAtom then call[0].getAtomVal.trimAscii.toString else ""
  unless name.startsWith "tl.atomic_" do return
  let rec masks (fuel : Nat) (raw : Syntax) : List Syntax := match fuel with
    | 0 => []
    | fuel + 1 =>
        if raw.isOfKind nullKind || raw.isOfKind groupKind then raw.getArgs.toList.flatMap (masks fuel)
        else if raw.getNumArgs == 3 && raw[0].isIdent && raw[0].getId.eraseMacroScopes == `mask then [raw[2]]
        else []
  for mask in call.getArgs.toList.flatMap (masks 4) do
    if !isNoneMask ⟨mask⟩ && compileTimeConstant env ⟨mask⟩ then
      Macro.throwErrorAt mask ((name.dropEnd 1).toString ++ ": the mask is known when the kernel is compiled; an \
        atomic takes a tensor, and Triton rejects this")

/-- Reject a loop that carries a block pointer which Triton cannot replace by its
offsets. `all` is for a `while` loop, where every carried one is such a pointer;
in a `range` loop it is one of `lost`. -/
def rejectCarriedPointer (env : Env) (all : Bool) (lost : List String) (loop : Syntax)
    (body rest : List (TSyntax `tritonStmt)) : MacroM Unit := do
  let written := (PythonForms.writtenNames loop).eraseDups.filter fun name => env.any (·.1 == name.toString)
  let (pointers, results) := written.partition fun name =>
    (env.find? (·.1 == name.toString)).any (·.2.1 == .blockPtr)
  for name in pointers do
    if (all || lost.contains name.toString) &&
        BlockPointers.carriedThrough (BlockPointers.pointerValue env) pointers body name &&
        BlockPointers.usesLoop results body rest then
      Macro.throwErrorAt loop ("`" ++ name.eraseMacroScopes.toString ++ "` is a block pointer that the loop carries \
        to its next iteration " ++ (if all then "of a `while` loop" else "after an `if` chose it") ++ "; Triton cannot \
        compile this. Make the block pointer inside the iteration and carry its offsets")

/-- The entry under which a lost block pointer may be read: the statement only
copies or moves it, and the variable that it assigns is lost in turn. -/
def lostPointerCopyKey : String := "copy of a lost block pointer"

/-- The variables that the suites of a loop assign, loop indices left out. -/
def assignedInLoop (loop : Syntax) : List String :=
  let rec indices (fuel : Nat) (raw : Syntax) : List Name := match fuel with
    | 0 => []
    | fuel + 1 =>
        let here := if raw.getNumArgs ≥ 2 && raw[0].isAtom && raw[1].isIdent &&
            ["for", "tl.for", "tl.static_range"].contains raw[0].getAtomVal.trimAscii.toString then [raw[1].getId] else []
        here ++ raw.getArgs.toList.flatMap (indices fuel)
  let loops := indices 64 loop
  ((Constants.suiteNames loop).filter (!loops.contains ·)).map (·.toString) |>.eraseDups

/-- Whether a statement is a `tl.static_range` loop, in either spelling. -/
def isStaticLoop (raw : Syntax) : Bool :=
  (raw.getNumArgs ≥ 1 && raw[0].isAtom && raw[0].getAtomVal.trimAscii.toString == "tl.static_range") ||
    (RangeForms.staticLoop? raw).isSome

/-- Whether a kept `tl.static_range` loop is short enough to be written out. -/
def isShortStaticLoop (st : TSyntax `tritonStmt) : Bool :=
  match st with
  | `(tritonStmt| tl.static_range $_:ident in $n:num { $_:tritonStmt* }) => n.getNat ≤ RangeForms.maxIterations
  | _ => Bool.false

/-- The names that a suite assigns, and whether Triton holds each at the end of
the suite as a constexpr, the index of a `tl.static_range` loop, or as a tensor. -/
partial def namesAfterSuite (suite : List Syntax) : List (Name × Bool) :=
  suite.foldl (init := []) fun known st =>
    let now := namesAfter st
    now ++ known.filter fun (name, _) => !now.any (·.1 == name)
where
  namesAfter (st : Syntax) : List (Name × Bool) :=
    let word := if st.getNumArgs ≥ 1 && st[0].isAtom then st[0].getAtomVal.trimAscii.toString else ""
    let suites := (List.range st.getNumArgs).filterMap fun i =>
      if i > 0 && st[i-1].isAtom && st[i-1].getAtomVal.trimAscii.toString == "{" then
        some (st[i].getArgs.toList) else none
    if word == "if" || word == "tl.if" then
      match literalTruth? ⟨st[1]⟩, suites with
      | some Bool.true, yes :: _ => namesAfterSuite yes
      | some Bool.false, _ :: no :: _ => namesAfterSuite no
      | some Bool.false, _ => []
      | _, _ => suites.flatMap namesAfterSuite
    else if ["for", "tl.for", "while", "tl.while", "tl.static_range"].contains word then
      let static := isStaticLoop st
      let body := suites.flatMap namesAfterSuite
      if word.endsWith "while" then body else
        let index := st[1].getId
        (index, static) :: body.filter (·.1 != index)
    else if st.isOfKind nullKind then namesAfterSuite st.getArgs.toList
    -- An unrolled loop gives its index a number.
    else (Constants.assignedNames st).map (·, st.getNumArgs == 3 && isPythonIndexLiteral st[2])

/-- Triton 3.7.1 lets no path of a runtime `if`, and no `for` or `while` loop,
turn a constexpr into a tensor or a tensor into a constexpr
(`visit_then_else_blocks`, `visit_For`, `visit_While`), except that an `if` may
make a tensor a constexpr on both paths. The one constexpr that a statement can
assign again is the index of a `tl.static_range` loop, which keeps its last value
after the loop. -/
def rejectConstexprRedefinition (env : Env) (st : TSyntax `tritonStmt) : MacroM Unit := do
  let word := if st.raw.getNumArgs ≥ 1 && st.raw[0].isAtom then st.raw[0].getAtomVal.trimAscii.toString else ""
  let branch := word == "if" || word == "tl.if"
  if branch then
    if compileTimeConstant env ⟨st.raw[1]⟩ || staticConditionSyntax env ⟨st.raw[1]⟩ then return
  else unless ["for", "tl.for", "while", "tl.while"].contains word && (RangeForms.staticLoop? st.raw).isNone do return
  let suites := (List.range st.raw.getNumArgs).filterMap fun i =>
    if i > 0 && st.raw[i-1].isAtom && st.raw[i-1].getAtomVal.trimAscii.toString == "{" then
      some (st.raw[i].getArgs.toList) else none
  let own := if word == "for" || word == "tl.for" then some st.raw[1].getId else none
  let place := if branch then "a path of a runtime `if`" else "a `for` or `while` loop"
  for suite in suites do
    for (name, constexpr) in namesAfterSuite suite do
      if own == some name then continue
      let key := name.toString
      let some before := envLoopIndexKind? env key <|>
          (if env.any (·.1 == key) then some (nameIsPythonInteger env key) else none) | continue
      if before then
        unless constexpr do
          Macro.throwErrorAt st s!"`{name}` is the index of a `tl.static_range` loop, and {place} makes it a \
            tensor; Triton rejects this. Use another name"
      else if constexpr && !(branch && suites.length == 2 &&
          suites.all fun suite => (namesAfterSuite suite).lookup name == some Bool.true) then
        Macro.throwErrorAt st s!"`{name}` is a tensor before {place}, which makes it the index of a \
          `tl.static_range` loop; Triton rejects this. Use another name"

/-- The fact that a loop's own index is assigned a signed value in its body. -/
def loopIndexRetypedPrefix : String := "loop index retyped: "

/-- The message of the internal exception a runtime `if` raises when one path
assigns a signed int32 value to a variable that is a natural int32 value
before the `if` and the other path leaves it alone. `expandStmts` converts the
variable before the `if`; in Triton both are the same integer type. -/
def branchSignedCarryPrefix : String := "__branch_signed_carry:"

/-- The name of a variable that holds the value an atomic returned. -/
def atomicValuePrefix : String := "__atomic_held_"

/-- The name of a variable that holds the mask of a returning atomic. -/
def atomicMaskPrefix : String := "__atomic_mask_"

/-- `tl.multiple_of` and `tl.max_contiguous` take a tensor and a constant
integer: Triton 3.7.1 asserts `values element 0 must have type constexpr[int]`. -/
def checkLayoutHint (env : Env) (ctx : String) (e value : TSyntax `tritonExpr) : MacroM Unit := do
  if writtenConstant env e then
    Macro.throwErrorAt e (ctx ++ ": a Python number is not a tensor; Triton rejects this")
  let named := match value with
    | `(tritonExpr| $i:ident) => env.any (·.1 == pointerArgumentKey i.getId.toString)
    | _ => Bool.false
  if named || floatConstantSyntax value || !compileTimeConstant env value then
    Macro.throwErrorAt value (ctx ++ ": the value must be an integer known when the kernel is compiled; Triton rejects this")

mutual

partial def expandNatExpectedExprCore (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM EOut := do
  if let some out ← expandIndexNatural env stx then return out
  if let some typed ← typeNumberBesideUnsigned? env stx then
    return ← expandNatExpectedExprCore env typed
  checkPythonIntegerBesideTensor env stx
  if stx.raw.getKind == ``tritonDottedIdentMethodCast then
    let args := stx.raw.getArgs
    if h : args.size = 4 then
      let i : TSyntax `ident := ⟨args[0]⟩
      match dottedToBaseName? i with
      | some name =>
          let dt : TSyntax `tritonDType := ⟨args[2]⟩
          let e' ← if (unsignedCastWidth? dt).isSome then expandExpr env stx
            else expandIdentRefByName env name
          ensureDType .nat e'.dtype "nat expression"
          pure e'
      | none => Macro.throwUnsupported
    else
      Macro.throwUnsupported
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
      Macro.throwUnsupported
  else
  match methodCast? stx with
  | some (e, dt) =>
      let dst ← expandDType dt
      if dst == .int then
        expandNatExpectedExpr env e
      else
        let e' ← expandExpr env stx
        ensureDType .nat e'.dtype "nat expression"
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
        ensureDType .nat dtype ("nat expression identifier `" ++ name ++ "`")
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
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "nat expression"
      let out : EOut := ⟨← `(Op.add NumericDType.nat $bc $a'.term $b'.term), .nat, outShape, none, none⟩
      match arithUnsignedWidth? env stx with
      | some width => wrapUnsigned width ("uint" ++ toString width ++ " arithmetic") out
      | none => signedFit env "integer +" stx out
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "nat expression"
      let out : EOut := ⟨← `(Op.sub NumericDType.nat $bc $a'.term $b'.term), .nat, outShape, none, none⟩
      match arithUnsignedWidth? env stx with
      | some width => wrapUnsignedSub width ("uint" ++ toString width ++ " arithmetic") a'.shape out
      | none => requireNaturalDifference out
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "nat expression"
      let out : EOut := ⟨← `(Op.mul NumericDType.nat $bc $a'.term $b'.term), .nat, outShape, none, none⟩
      match arithUnsignedWidth? env stx with
      | some width => wrapUnsigned width ("uint" ++ toString width ++ " arithmetic") out
      | none => signedFit env "integer *" stx out
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "nat expression"
      let b' ← requireNonzeroDivisor "nat expression" a' b'
      pure ⟨← `(Op.floorDiv IntegralDType.nat $bc $a'.term $b'.term),
        .nat, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => do
      let a' ← expandNatExpectedExpr env a
      let b' ← expandNatExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "nat expression"
      let b' ← requireNonzeroDivisor "nat expression" a' b'
      pure ⟨← `(Op.mod IntegralDType.nat $bc $a'.term $b'.term),
        .nat, outShape, none, none⟩
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some .nat) (some mask)
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => do
      let dst ← expandDType dt
      let e' ← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some dst) (some mask)
      ensureDType .nat e'.dtype "nat expression"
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
      ensureDType .nat e'.dtype "nat expression"
      pure e'
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) => do
      expandNatExpectedExpr env (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($target:ident)))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($base:ident.$field:ident)) => do
      expandNatExpectedExpr env (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($base:ident.$field:ident)))
  | _ => do
      let e' ← expandExpr env stx
      ensureDType .nat e'.dtype "nat expression"
      pure e'

partial def expandIntExpectedExprCore (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM EOut := do
  if let some out ← expandIndexInteger env stx then return out
  if let some typed ← typeNumberBesideUnsigned? env stx then
    return ← expandIntExpectedExprCore env typed
  checkPythonIntegerBesideTensor env stx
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
  let natToInt (e' : EOut) : MacroM EOut := do
    match e'.dtype with
    | .int | .int8 | .int32 => pure e'.forgetStorageWidth
    | .nat =>
        pure ⟨← `(Op.castNatToInt $e'.term), .int, e'.shape,
          e'.computeTerm, e'.computeDType?⟩
    | _ =>
        ensureDType .int e'.dtype "int expression"
        pure e'
  if stx.raw.getKind == ``tritonDottedIdentMethodCast then
    let args := stx.raw.getArgs
    if h : args.size = 4 then
      let i : TSyntax `ident := ⟨args[0]⟩
      match dottedToBaseName? i with
      | some name =>
          let dt : TSyntax `tritonDType := ⟨args[2]⟩
          if (unsignedCastWidth? dt).isSome || signedMachineCast dt then natToInt (← expandExpr env stx)
          else natToInt (← expandIdentRefByName env name)
      | none => Macro.throwUnsupported
    else
      Macro.throwUnsupported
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
      Macro.throwUnsupported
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
      let a' ← expandIntExpectedExpr env a
      let b' ← expandIntExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "int expression"
      signedFit env "integer +" stx ⟨← `(Op.add NumericDType.int $bc $a'.term $b'.term),
        .int, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      let a' ← expandIntExpectedExpr env a
      let b' ← expandIntExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "int expression"
      signedFit env "integer -" stx ⟨← `(Op.sub NumericDType.int $bc $a'.term $b'.term),
        .int, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
      let a' ← expandIntExpectedExpr env a
      let b' ← expandIntExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "int expression"
      signedFit env "integer *" stx ⟨← `(Op.mul NumericDType.int $bc $a'.term $b'.term),
        .int, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => do
      let a' ← expandIntExpectedExpr env a
      let b' ← expandIntExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "int expression"
      let b' ← requireNonzeroDivisor "int expression" a' b'
      pure ⟨← `(Op.truncDiv $bc $a'.term $b'.term),
        .int, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => do
      let a' ← expandIntExpectedExpr env a
      let b' ← expandIntExpectedExpr env b
      let (bc, outShape) ← broadcastTerm a'.shape b'.shape "int expression"
      let b' ← requireNonzeroDivisor "int expression" a' b'
      pure ⟨← `(Op.truncMod $bc $a'.term $b'.term),
        .int, outShape, none, none⟩
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some .int) (some mask)
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := some .int)
  | _ => do
      natToInt (← expandExpr env stx)

/-- The rand source profile determines an inline integer load's carrier.
Unsigned loads use Nat and then inject into Int; other operands retain the
existing exact mathematical integer expressions and checked source domain. -/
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
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
      let a' ← expandRandIntegerExpr env sourceType a
      let b' ← expandRandIntegerExpr env sourceType b
      let (bc, shape) ← broadcastTerm a'.shape b'.shape "tl.rand integer operand"
      return ⟨← `(Op.add NumericDType.int $bc $a'.term $b'.term), .int, shape, none, none⟩
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
      let a' ← expandRandIntegerExpr env sourceType a
      let b' ← expandRandIntegerExpr env sourceType b
      let (bc, shape) ← broadcastTerm a'.shape b'.shape "tl.rand integer operand"
      return ⟨← `(Op.mul NumericDType.int $bc $a'.term $b'.term), .int, shape, none, none⟩
  | _ => expandIntExpectedExpr env stx

private partial def valueTypedAntiquote? (stx : TSyntax `tritonExpr) : MacroM Bool := do
  match stx with
  | `(tritonExpr| $(($_:term : Nat))) => pure Bool.true
  | `(tritonExpr| $(($_:term : Int))) => pure Bool.true
  | `(tritonExpr| $(($_:term : Bool))) => pure Bool.true
  | `(tritonExpr| $(($_:term : ℝ))) => pure Bool.true
  | `(tritonExpr| $(($_:term : Real))) => pure Bool.true
  | _ => pure Bool.false

partial def expandStaticPtrExpr (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM (Option StaticPtrOut) := do
  if ← valueTypedAntiquote? stx then
    return none
  -- `n + 1` of a constexpr integer `n` is a number, not an address.
  if certainPythonInteger env stx then
    return none
  match stx with
  | `(tritonExpr| $($r:term)) =>
      let zero ← `(Op.constNat 0)
      match ← typedRegionAntiquote? r with
      | some (region, dtype) =>
          pure (some ⟨region, some dtype, zero, SInfo.scalar, Bool.true⟩)
      | none =>
          pure (some ⟨r, none, zero, SInfo.scalar, Bool.true⟩)
  | `(tritonExpr| $r:ident) =>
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
      match ← expandStaticPtrExpr env a with
      | some p =>
          let b0 := (← expandExpr env b).forgetStorageWidth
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
                let bNat ← if b0.dtype == .nat then pure b0 else expandNatExpectedExpr env b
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
              expandNatExpectedExpr env b
          if p.baseOnly then
            pure (some ⟨p.region, p.regionDType?, b'.term, b'.shape, Bool.false⟩)
          else
            let (bc, outShape) ← broadcastTerm p.shape b'.shape "pointer offset"
            let off := p.offset
            let bTerm := b'.term
            let nextOff ← `(Op.add NumericDType.nat $bc $off $bTerm)
            pure (some ⟨p.region, p.regionDType?, nextOff, outShape, Bool.false⟩)
      | none => pure (none : Option StaticPtrOut)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      match ← expandStaticPtrExpr env a with
      | some p =>
          -- Accumulate signed offsets before converting the final address:
          -- `base + 2 - 5 + 7` must retain the intermediate negative offset.
          let left ← match p.offset with
            | `(Op.castIntToNat $inner) => pure inner
            | _ => `(Op.castNatToInt $p.offset)
          let right ← expandIntExpectedExpr env b
          ensureAlgorithmOnly "pointer subtraction" right
          let (bc, outShape) ← broadcastTerm p.shape right.shape "pointer subtraction"
          let total ← `(Op.sub NumericDType.int $bc $left $right.term)
          let offset ← pointerOffsetIntAsNat ⟨total, .int, outShape, none, none⟩
          pure (some ⟨p.region, p.regionDType?, offset.term, outShape, Bool.false⟩)
      | none => pure (none : Option StaticPtrOut)
  | _ => pure (none : Option StaticPtrOut)

partial def expandWhereFromCond (env : Env) (c' : EOut)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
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
        return ← expandWhereFromCond env c' a2 b2
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  -- A Bool branch beside a branch of another type is converted to it:
  -- Python `True`/`False` become 1/0, and a Bool tensor beside an integer
  -- branch becomes int32.
  let boolLiteral? : TSyntax `tritonExpr → MacroM (Option (TSyntax `tritonExpr))
    | `(tritonExpr| True) | `(tritonExpr| true) => do return some (← `(tritonExpr| 1))
    | `(tritonExpr| False) | `(tritonExpr| false) => do return some (← `(tritonExpr| 0))
    | _ => pure none
  if a'.dtype == .bool && b'.dtype != .bool then
    if let some a2 ← boolLiteral? a then
      return ← expandWhereFromCond env c' a2 b
    if b'.dtype == .int || b'.dtype == .int32 || (pythonIntegerLiteralValue? b).isSome then
      return ← expandWhereFromCond env c' (← `(tritonExpr| ($a:tritonExpr).to(tl.int32))) b
  if b'.dtype == .bool && a'.dtype != .bool then
    if let some b2 ← boolLiteral? b then
      return ← expandWhereFromCond env c' a b2
    if a'.dtype == .int || a'.dtype == .int32 || (pythonIntegerLiteralValue? a).isSome then
      return ← expandWhereFromCond env c' a (← `(tritonExpr| ($b:tritonExpr).to(tl.int32)))
  if let some (a2, b2) ← narrowBesideIntegerTensor env a b a' b' Bool.false then
    return ← expandWhereFromCond env c' a2 b2
  -- Triton's result is unsigned when one branch is uint32 or uint64: a
  -- signed branch is converted.
  if let some (a2, b2) ← convertSignedBesideUnsigned env "tl.where" a b a' b' (minWidth := 8) then
    return ← expandWhereFromCond env c' a2 b2
  -- An integer branch beside a Python float or an fp32 branch is converted
  -- to fp32, and the result is fp32.
  if ← integerBesideFP32 a a' b b' then
    return ← expandWhereFromCond env c' (← `(tritonExpr| ($a:tritonExpr).to(tl.float32))) b
  if ← integerBesideFP32 b b' a a' then
    return ← expandWhereFromCond env c' a (← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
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
  unless a'.dtype == b'.dtype do
    Macro.throwError "tl.where: branch dtype mismatch"
  let (_, valueShape) ← broadcastTerm a'.shape b'.shape "tl.where branches"
  let (_, target) ← broadcastTerm c'.shape valueShape "tl.where condition"
  let cTerm ← coerceShape c'.term c'.shape target "tl.where condition"
  let aTerm ← coerceShape a'.term a'.shape target "tl.where then-branch"
  let bTerm ← coerceShape b'.term b'.shape target "tl.where else-branch"
  let algTerm ← `(Op.where $cTerm $aTerm $bTerm)
  let (computeTerm, precision) ← floatingComputeArith? "tl.where" algTerm a' b'
  pure ⟨algTerm, a'.dtype, target, computeTerm, precision⟩

partial def expandIteFromCond (env : Env) (c' : EOut)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  -- Two Python floats under a runtime condition are two fp32 constants in
  -- Triton, and the result is an fp32 value.
  let literalBranches := floatLiteralSyntax a && floatLiteralSyntax b
  let a ← if literalBranches then fp32AssignedLiteral a else pure a
  let b ← if literalBranches then fp32AssignedLiteral b else pure b
  let a' ← expandExpr env a
  let b' ← expandExpr env b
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
  unless a'.dtype == b'.dtype do
    Macro.throwError "conditional expression: branch dtype mismatch"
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
      if !env.any (fun entry => entry.1 == name || entry.1 == integerConstantKey name) then return e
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
      if env.any (fun entry => entry.1 == b.getId.toString || entry.1 == integerConstantKey b.getId.toString) then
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
    (constant : Bool := Bool.false) : MacroM Env := do
  let newOf (e : Env) : Env := e.take (e.length - base.length)
  let thenNew := newOf thenEnv
  let elseNew := newOf elseEnv
  let isVariable (name : String) : Bool := (name.splitOn ": ").length == 1
  let names := (((thenNew ++ elseNew).map (fun entry => entry.1)).filter isVariable).eraseDups
  -- The value of a conditional expression that runs an atomic is a variable of
  -- `EvaluationOrder`; its two types are compared like those of any other.
  let isInternal (name : String) : Bool :=
    name.startsWith "__" && !name.startsWith "__atomic_value_"
  let shown (name : String) : String :=
    if name.startsWith "__atomic_value_" then "a conditional expression or an `and` or `or` with an atomic"
    else "`" ++ name ++ "`"
  -- Of an `if` whose condition Triton knows it compiles the selected path only.
  let verdict := if constant then
      "Triton compiles only the path that the condition selects; the DSL does not evaluate this condition \
        when the kernel is written and needs one type on both paths"
    else "Triton rejects that"
  let mut dropped : List String := []
  let mut joined : List String := []
  let mut integerJoined : List String := []
  for name in names do
    -- Such a variable is assigned on both paths and has no earlier value.
    let base := if name.startsWith "__atomic_value_" then [] else base
    -- Triton 3.7.1 makes a Python integer int32 where the paths join, so a
    -- float on the other path is a type mismatch.
    if (envIsPythonInteger thenEnv name && envIsFloatingValue elseEnv name) ||
        (envIsPythonInteger elseEnv name && envIsFloatingValue thenEnv name) then
      Macro.throwError (ctx ++ ": " ++ shown name ++ " is an integer literal on one path through this `if` and a float on the other; " ++
        (if constant then verdict else "Triton makes the literal int32 and rejects that") ++ ". Write the literal as a float")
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
          -- A path whose value has no recorded precision (an fp64 fill) is
          -- not known to differ; the binding before the `if` stays.
          -- The compute tag of another dtype is not part of its Triton type.
          else if td != .real || tc.isNone || ec.isNone then dropped := name :: dropped
          -- fp32 and fp64 values share the `.real` register: their recorded
          -- precisions are the difference between their Triton types.
          else mismatch
          -- A variable bound before the `if` has that type on both paths.
          -- A literal before the `if` is not a Triton value there, and the
          -- integer widths are joined below.
          if !isInternal name && !envIsPythonInteger base name then
            if let some before := base.find? (fun entry => entry.1 == name) then
              if entryIsFloating before || entryIsFloating thenEntry || entryIsFloating elseEntry then
                for (path, label) in [(thenEntry, "then"), (elseEntry, "else")] do
                  unless bindingTypesAgree before path do
                    Macro.throwError (ctx ++ ": " ++ shown name ++ " has one type or shape before this `if` and its " ++ label ++ " path gives it another; " ++
                      (if constant then verdict else "Triton rejects that even when both paths agree") ++ ". Give it one type, for example with an explicit conversion")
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
    | _, _ => dropped := name :: dropped
  let kept (entry : String × DInfo × SInfo × Option DInfo) : Bool :=
    !(dropped.any fun name => entry.1 == name || entry.1.endsWith (": " ++ name)) &&
      -- What a variable is a copy of may differ between the paths.
      !entry.1.startsWith (BlockPointers.copyKey "") &&
      -- A name that one path defines is undefined after the `if`.
      !entry.1.startsWith (loopIndexKindKey "")
  let adjust (entry : String × DInfo × SInfo × Option DInfo) : String × DInfo × SInfo × Option DInfo :=
    if joined.contains entry.1 then (entry.1, entry.2.1, entry.2.2.1, some .fp32)
    else if integerJoined.contains entry.1 then (entry.1, .int, entry.2.2.1, none)
    else entry
  let elseOnly := elseNew.filter fun entry =>
    kept entry && !(thenNew.any fun t => t.1 == entry.1) &&
      (entry.1.startsWith "index of a finished loop: " || joined.contains entry.1)
  -- A literal assigned on one path is not the variable's value after the `if`.
  return suspendPythonIntegers ((thenNew.filter kept).map adjust ++ elseOnly.map adjust) ++ base

/-- The variables that are a natural int32 value (`tl.program_id`, an integer
argument, a `tl.arange` tile) on one path through an `if` and a signed int32
value on the other: an integer literal, which Triton 3.7.1 makes int32 where
the paths join, or a computed int32 value. Both are int32 in Triton. -/
partial def naturalBesideSignedNames (base branchEnv otherEnv : Env) : List String :=
  let new := branchEnv.take (branchEnv.length - base.length)
  (new.filterMap fun entry =>
    let name := entry.1
    if (name.splitOn ": ").length != 1 then none
    -- Only the binding that leaves the branch is compared.
    else match branchEnv.find? (fun binding => binding.1 == name) with
      | some (_, .nat, shape, _) =>
          if (envUnsignedWidth? branchEnv name).isSome then none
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
  let newOf (e : Env) : Env := e.take (e.length - base.length)
  let assigned (e : Env) (name : String) : Bool := (newOf e).any (fun entry => entry.1 == name)
  let candidate (branch other : Env) : Option String :=
    (newOf branch).findSome? fun entry =>
      let name := entry.1
      if (name.splitOn ": ").length != 1 then none
      else match branch.find? (fun binding => binding.1 == name), base.find? (fun binding => binding.1 == name) with
        | some (_, dtype, shape, _), some (_, .nat, baseShape, _) =>
            if (dtype == .int || dtype == .int32) && shape.sameLengths baseShape && !assigned other name &&
                (envUnsignedWidth? base name).isNone &&
                (envSignedWidth? branch name).all (· == 32) then some name
            else none
        | _, _ => none
  (candidate thenEnv elseEnv).orElse fun _ => candidate elseEnv thenEnv

/-- The assignments of `names` in `stmts`, at any depth, with their value
converted to int32. -/
partial def convertAssignmentsToInt32 (names : List String) (stmts : List (TSyntax `tritonStmt)) :
    MacroM (List (TSyntax `tritonStmt)) :=
  stmts.mapM fun st => do
    let raw ← st.raw.replaceM fun node => do
      match node with
      | `(tritonStmt| $i:ident = $e:tritonExpr) =>
          if names.contains i.getId.toString then
            return some (← `(tritonStmt| $i:ident = tl.cast($e, tl.int32))).raw
          else return none
      | `(tritonStmt| $i:ident := $e:tritonExpr) =>
          if names.contains i.getId.toString then
            return some (← `(tritonStmt| $i:ident := tl.cast($e, tl.int32))).raw
          else return none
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
iteration when its count is a literal. -/
partial def checkLoopCarried (entry exit : Env) : MacroM Unit := do
  let assigned := exit.take (exit.length - entry.length)
  -- Triton 3.7.1 makes a Python integer that a `range` loop carries int32,
  -- and rejects a body that assigns it a float. A `tl.static_range` loop is
  -- unrolled and accepts it.
  let staticRange := entry.head?.any fun fact => fact.1.startsWith "python integer index: "
  unless staticRange do
    for name in ((assigned.map (·.1)).filter fun name => (name.splitOn ": ").length == 1).eraseDups do
      if envIsPythonInteger entry name && envIsFloatingValue exit name then
        Macro.throwError ("loop: `" ++ name ++ "` is an integer literal before the loop and the body assigns it a float; Triton makes the literal int32 and rejects that. Write the literal as a float")
    for name in ((assigned.map (·.1)).filter fun name =>
        (name.splitOn ": ").length == 1 && !name.startsWith "__").eraseDups do
      if integerSignsDiffer [entry, exit] name then
          Macro.throwError ("loop: `" ++ name ++ "` enters the loop as an integer of one type and the body assigns it another; Triton rejects that. Convert it explicitly")
  -- A pointer that an inner loop lost has the mark alone.
  let lostMark := lostBlockPointerKey ""
  for name in (assigned.map fun entry =>
      if entry.1.startsWith lostMark then (entry.1.drop lostMark.length).toString else entry.1).eraseDups do
    if envIsLostBlockPointer exit name && !envIsLostBlockPointer entry name &&
        entry.any fun before => before.1 == name && before.2.1 == .blockPtr then
      throw (Macro.Exception.error Syntax.missing (loopLostPointerPrefix ++ name))
  -- Only the binding that leaves the body is carried to the next iteration.
  let mut seen : List String := []
  for binding in assigned do
    let name := binding.1
    if seen.contains name then continue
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
          let lift (e : String × DInfo × SInfo × Option DInfo) : String × DInfo × SInfo × Option DInfo :=
            (e.1, carrier e.2.1, e.2.2.1, e.2.2.2)
          -- Triton compares the types: int32 and int64 differ. The widths
          -- are compared when both are known. A variable that holds an
          -- integer literal has the type the literal gets as a tensor.
          let sameWidth := match variableIntegerType? entry name, variableIntegerType? exit name with
            | some (_, before), some (_, after) => before == after
            | _, _ => Bool.true
          -- Both are one Triton integer type; only the register differs.
          if carrier before.2.1 == .nat && carrier binding.2.1 == .int && sameWidth &&
              bindingTypesAgree (lift (before.1, .int, before.2.2.1, before.2.2.2)) (lift binding) then
            -- The index is bound anew by each iteration.
            if entry.any (fun e => e.1 == loopIndexRetypedPrefix ++ name) then continue
            throw (Macro.Exception.error Syntax.missing (loopSignedCarryPrefix ++ name))
          unless carrier binding.2.1 == carrier before.2.1 && sameWidth &&
              bindingTypesAgree (lift before) (lift binding) do
            Macro.throwError ("loop: `" ++ name ++ "` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop")
      | none => pure ()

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

private partial def knownStaticBool? (env : Env) (facts : StaticBoolFacts)
    (cond : TSyntax `tritonExpr) : Option Bool := do
  let (atom, positive) ← staticBoolAtom? env cond
  let (_, value) ← facts.find? (fun fact => fact.1 == atom)
  pure (value == positive)

private partial def withStaticBool (env : Env) (facts : StaticBoolFacts)
    (cond : TSyntax `tritonExpr) (value : Bool) : StaticBoolFacts :=
  let facts := if mayBeKnown env cond then (unvisitedPath, Bool.true) :: facts else facts
  match staticBoolAtom? env cond with
  | some (atom, positive) => (atom, value == positive) :: facts
  | none => facts

partial def mergeStaticBranchEnv (base thenEnv elseEnv : Env) : Env :=
  -- Retain rebinding history as well as newly introduced names. An enclosing
  -- constexpr branch must see a nested dtype change even when the name was
  -- already present before either branch. Divergent continuations are expanded
  -- separately by `expandStmts`, so this is not a runtime dtype join.
  thenEnv.take (thenEnv.length - base.length) ++
    elseEnv.take (elseEnv.length - base.length) ++ base

private partial def sameBranchBindingType
    (a b : String × DInfo × SInfo × Option DInfo) : Bool :=
  let (_, ad, ash, ac) := a
  let (_, bd, bsh, bc) := b
  ad == bd && ash.sameLengths bsh &&
    (ac == bc || (ad == .real &&
      ((ac == none && bc == some .fp32) || (ac == some .fp32 && bc == none))))

private partial def staticBranchChangesType (base thenEnv elseEnv : Env) : Bool :=
  let bindings := thenEnv.take (thenEnv.length - base.length) ++
    elseEnv.take (elseEnv.length - base.length)
  bindings.any fun binding =>
    (match base.find? (fun old => old.1 == binding.1) with
     | some old => !sameBranchBindingType old binding
     | none => Bool.false) ||
    bindings.any (fun other => other.1 == binding.1 &&
      !sameBranchBindingType binding other)

/-- Intermediate assignments within a straight-line arm are not alternative
exit types. For arms containing control flow we retain the conservative history:
it can encode distinct types at the exits of nested constexpr branches. -/
private partial def staticBranchExitEnv (base branch : Env)
    (stmts : List (TSyntax `tritonStmt)) : Env :=
  let linear := stmts.all fun st => match st with
    | `(tritonStmt| $_:ident = $_:tritonExpr) => Bool.true
    | `(tritonStmt| $_:ident := $_:tritonExpr) => Bool.true
    | _ => Bool.false
  if !linear then branch else
    let fresh := branch.take (branch.length - base.length)
    let rec latest : Env → Env
      | [] => []
      | binding :: rest => binding :: latest (rest.filter (fun other => other.1 != binding.1))
    latest fresh ++ base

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
  let signedNames := env.filterMap fun entry =>
    if entry.2.1 == DInfo.int || entry.2.1 == DInfo.int8 ||
        entry.2.1 == DInfo.int32 then some entry.1 else none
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
    | `(tritonExpr| $i:ident) => env.any (·.1 == pointerArgumentKey i.getId.toString)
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
      Macro.throwError "tl.randint requires source-profile preprocessing in a triton block"
  | `(tritonExpr| tl.randn($_:tritonExpr, $_:tritonExpr $[$_:tritonRoundsArg]?)) =>
      Macro.throwError "tl.randn requires source-profile preprocessing in a triton block"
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
  match namedIntegerBesideTensor? env stx with
  | some (_, Bool.true, _) => return none
  | some (number, Bool.false, width) => typed number (← integerDTypeSyntax Bool.false width)
  | none =>
      let unsigned := stx.raw.getArgs.any fun arg => !arg.isAtom && !arg.isIdent && (unsignedWidth? env ⟨arg⟩).isSome
      let [number] := namedIntegersOfOwnType env stx | return none
      if unsigned then typed number (← `(tritonDType| tl.int32)) else return none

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
    if (integerType? env stx).isNone then
      Macro.throwErrorAt stx ("library defect: this integer expression has no Triton integer type recorded: " ++
        (stx.raw.reprint.getD "").trimAscii.toString ++ " [" ++ stx.raw.getKind.toString ++ "]")
    -- The operands are integers: a value read through a pointer whose
    -- element type nothing names is int32 here.
    checkPythonIntegerBesideTensor env stx Bool.true
  pure out

/-- A bitwise operation, a shift or a complement whose operand is a signed
value the library holds as a natural number (the program index, `tl.arange`,
a loop index), or whose left operand is a negative Python integer: the same
operation with that operand written as the signed tensor it is in Triton.
Used when the operation as written has no expansion. -/
partial def signedOperands? (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  let width (e : TSyntax `tritonExpr) : Nat := (signedWidthIn env (fun _ => none) e).getD 32
  let heldNatural (e : TSyntax `tritonExpr) : Bool :=
    naturalCarrierSyntax env e && (signedWidthIn env (fun _ => none) e).isSome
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
      if let some otherWidth := signedWidthIn env (fun _ => none) other then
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
  if writtenConstant env e then return none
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

/-- The operands of `tl.fma(x, y, z)` converted as Triton 3.7.1 converts them:
each is a tensor first, then `x` and `y` are promoted, then `z` with each. So
an integer `x` beside an fp16 `y` is rounded to fp16 even when `z` is fp32.
`none` for the operands `expandFma` converts itself. -/
partial def promoteFma? (env : Env) (x y z : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  -- 0 is an integer or Bool, 1 bf16, 2 fp16, 3 fp32, 4 fp64.
  let rank (e : TSyntax `tritonExpr) : MacroM (Option Nat) := do
    if (operandInteger? env e).isSome || boolLiteralSyntax env e then return some 0
    if floatConstantSyntax e then return some 3
    return (← floatingType? env e).map (·.1 + 1)
  let some rx ← rank x | return none
  let some ry ← rank y | return none
  let some rz ← rank z | return none
  let ranks := [(x, rx), (y, ry), (z, rz)]
  let integerTensor := ranks.any fun (e, r) => r == 0 && !writtenConstant env e
  let narrow := ranks.any fun (_, r) => r == 1 || r == 2
  let written := ranks.any fun (e, r) => r == 3 && writtenConstant env e
  let boolean := ranks.any fun (e, _) => boolLiteralSyntax env e
  let double := ranks.any (·.2 == 4)
  unless (integerTensor && (narrow || written)) || boolean || (double && ranks.any (·.2 != 4)) do return none
  let join (r s : Nat) : Option Nat :=
    if r == 0 && s == 0 then none
    else if (r == 0 && s == 1) || (r == 1 && s == 0) then some 3
    else some (max r s)
  let some first := join rx ry | return none
  let some second := join rz first | return none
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
    if writtenConstant env e then return ← `(tritonExpr| tl.cast($e:tritonExpr, $type:tritonDType))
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
    let target? : Option (TSyntax `tritonDType) ← match type with
      | some (.tensor signed width) => pure (some (← integerDTypeSyntax signed width))
      | some .python => if literal e then pure none else pure (some (← `(tritonDType| tl.int32)))
      | some .bool => pure none
      | none =>
          if floatConstantSyntax other then
            if literal e then pure none else pure (some (← `(tritonDType| tl.float32)))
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
  let some number ← integerBesideFloat? env e other | return none
  unless (← floatingType? env other).any (·.1 == 1) do return some number
  let some (term, natural) ← namedPythonInteger? env e | return none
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

/-- `promotePair?` at the operations that need it. -/
partial def promoteOperands? (env : Env) (stx : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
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
      match operandInteger? env a, operandInteger? env b with
      | some .bool, some (.tensor signed width) =>
          let type ← integerDTypeSyntax signed width
          let a ← if boolLiteralSyntax env a then
              (if literalTruth? a == some Bool.true then `(tritonExpr| 1) else `(tritonExpr| 0))
            else `(tritonExpr| ($a).to($type:tritonDType))
          return some (← `(tritonExpr| tl.cdiv($a, $b)))
      | some .bool, some .python =>
          if boolLiteralSyntax env a || staticConditionSyntax env a then return none
          return some (← `(tritonExpr| tl.cdiv(($a).to(tl.int32), $b)))
      | some (.tensor signed width), some .bool =>
          if boolLiteralSyntax env b then return none
          if (promoteIntegerTypes (signed, width) (Bool.true, 32)).1 then
            Macro.throwErrorAt stx ("tl.cdiv: with a Bool divisor the dividend becomes a signed integer, and " ++
              "Triton rejects a signed integer divided by a Bool. Convert the divisor with .to(...)")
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
        if width ≥ 32 && a.raw.getKind != choiceKind && (literalInteger? a).isSome then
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
      let some (a, b) ← promotePair? env a b | return none
      return some (← `(tritonExpr| min($a, $b)))
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) =>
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

/-- An operand that is `x if c else 3` for a constexpr `c` and an int32 tensor
`x` has type int32 on one path and is a Python integer on the other. Beside an
operand of another integer type the two give different results. -/
partial def checkStaticChoiceOperand (env : Env) (stx : TSyntax `tritonExpr) : MacroM Unit := do
  let rec mixed : TSyntax `tritonExpr → Bool
    | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
        staticConditionSyntax env c &&
          (operandInteger? env a == some .python) != (operandInteger? env b == some .python)
    | `(tritonExpr| ($e:tritonExpr)) => mixed e
    | _ => Bool.false
  let operands := stx.raw.getArgs.toList.filterMap fun arg =>
    if arg.isAtom then none else some (⟨arg⟩ : TSyntax `tritonExpr)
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
      some <$> expandMinMax expandExpr env "max" (← `(Op.gt)) a b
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
        match integerTypeIn env none (fun _ => none) (fun _ => none) a,
            integerTypeIn env none (fun _ => none) (fun _ => none) b with
        | some x, some y =>
            unless x.asTensor a == y.asTensor b do
              Macro.throwErrorAt a ("conditional expression: under a condition that is a tensor the " ++
                "two branches must have one integer type; Triton rejects this (inconsistent types)")
        | _, _ => pure ()
      let c' ← expandBoolCondition env c
      if staticConditionSyntax env c then
        if let some out ← staticIntegerChoice? env c' a b then return some out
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
      unless staticConditionSyntax env c do
        let first ← expandExpr env a2
        if first.dtype == .blockPtr && !env.any (·.1 == lostPointerCopyKey) &&
            BlockPointers.lostValue (BlockPointers.pointerValue env) (fun _ => Bool.false) (staticConditionSyntax env) stx then
          Macro.throwErrorAt a ("conditional expression: Triton cannot compile a choice between two block " ++
            "pointers under a condition that is a tensor. Make one block pointer and choose its offsets")
        unless first.shape.sameLengths (← expandExpr env b2).shape do
          Macro.throwErrorAt a ("conditional expression: under a condition that is a tensor the " ++
            "two branches must have one shape; Triton rejects this (inconsistent types)")
        let floatRank (e : TSyntax `tritonExpr) : MacroM (Option Nat) := do
          if floatConstantSyntax e then return some 2 else return (← floatingType? env e).map (·.1)
        if let (some x, some y) := (← floatRank a2, ← floatRank b2) then
          unless x == y do
            Macro.throwErrorAt a ("conditional expression: under a condition that is a tensor the " ++
              "two branches must have one float type; Triton rejects this (inconsistent types)")
      some <$> expandIteFromCond env c' a2 b2
  | _ => return none

partial def expandExprCore (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  rejectIntegerFunctionArgument env stx
  rejectConstantMember env stx
  checkStaticChoiceOperand env stx
  if let some random ← expandRandomLibraryExpr? env stx then return random
  if let some out ← expandIndexNumber env stx then return out
  if let `(tritonExpr| tl.__python_integer($number:tritonExpr, $dtype:tritonDType)) := stx then
    return ← expandTypedNumber env number dtype
  if let some typed ← typeNumberBesideUnsigned? env stx then return ← expandExprCore env typed
  checkPythonIntegerBesideTensor env stx
  -- Triton 3.7.1 makes both operands of a comparison, `tl.maximum` and
  -- `tl.minimum` tensors and promotes them, and so it does for a Python
  -- integer beside a Bool tensor. A written integer of an unsigned type
  -- (2^31 and above) converts a signed, a narrower or a Bool operand to that
  -- type: the conversion is written here so that the operation is the
  -- unsigned one.
  let unsignedLiteral (e : TSyntax `tritonExpr) : Option Nat :=
    if integerType? env e == some .python then
      match literalTensorType? e with
      | some (Bool.false, width) => some width
      | _ => none
    else none
  let convertBeside (literal other : TSyntax `tritonExpr) (boolOnly : Bool) :
      MacroM (Option (TSyntax `tritonExpr)) := do
    let some width := unsignedLiteral literal | return none
    let convert : Bool := match integerType? env other with
      | some (.tensor signed otherWidth) =>
          !boolOnly && (promoteIntegerTypes (signed, otherWidth) (Bool.false, width) != (signed, otherWidth))
      | some .bool => Bool.true
      | _ => Bool.false
    if !convert then return none
    let target := match integerType? env other with
      | some (.tensor signed otherWidth) => promoteIntegerTypes (signed, otherWidth) (Bool.false, width)
      | _ => (Bool.false, width)
    let dtype ← integerDTypeSyntax target.1 target.2
    return some (← `(tritonExpr| (($other)).to($dtype:tritonDType)))
  let promoted? : Option (TSyntax `tritonExpr) ← (do
    match stx with
    | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.false then return some (← `(tritonExpr| $a2 < $b))
        if let some b2 ← convertBeside a b Bool.false then return some (← `(tritonExpr| $a < $b2))
        return none
    | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.false then return some (← `(tritonExpr| $a2 > $b))
        if let some b2 ← convertBeside a b Bool.false then return some (← `(tritonExpr| $a > $b2))
        return none
    | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.false then return some (← `(tritonExpr| $a2 <= $b))
        if let some b2 ← convertBeside a b Bool.false then return some (← `(tritonExpr| $a <= $b2))
        return none
    | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.false then return some (← `(tritonExpr| $a2 >= $b))
        if let some b2 ← convertBeside a b Bool.false then return some (← `(tritonExpr| $a >= $b2))
        return none
    | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.false then return some (← `(tritonExpr| $a2 == $b))
        if let some b2 ← convertBeside a b Bool.false then return some (← `(tritonExpr| $a == $b2))
        return none
    | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.false then return some (← `(tritonExpr| $a2 != $b))
        if let some b2 ← convertBeside a b Bool.false then return some (← `(tritonExpr| $a != $b2))
        return none
    | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr)) =>
        if let some a2 ← convertBeside b a Bool.false then return some (← `(tritonExpr| tl.maximum($a2, $b)))
        if let some b2 ← convertBeside a b Bool.false then return some (← `(tritonExpr| tl.maximum($a, $b2)))
        return none
    | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr)) =>
        if let some a2 ← convertBeside b a Bool.false then return some (← `(tritonExpr| tl.minimum($a2, $b)))
        if let some b2 ← convertBeside a b Bool.false then return some (← `(tritonExpr| tl.minimum($a, $b2)))
        return none
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.true then return some (← `(tritonExpr| $a2 + $b))
        if let some b2 ← convertBeside a b Bool.true then return some (← `(tritonExpr| $a + $b2))
        return none
    | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.true then return some (← `(tritonExpr| $a2 - $b))
        if let some b2 ← convertBeside a b Bool.true then return some (← `(tritonExpr| $a - $b2))
        return none
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
        if let some a2 ← convertBeside b a Bool.true then return some (← `(tritonExpr| $a2 * $b))
        if let some b2 ← convertBeside a b Bool.true then return some (← `(tritonExpr| $a * $b2))
        return none
    -- `tl.umulhi` makes a Python integer a tensor of its own type and
    -- promotes the two operands.
    | `(tritonExpr| tl.umulhi($a:tritonExpr, $b:tritonExpr)) =>
        for operand in [a, b] do
          let accepted : Bool := match operandInteger? env operand with
            | some (.tensor _ width) => decide (width ≥ 32)
            | some .bool => Bool.false
            | _ => Bool.true
          unless accepted do
            Macro.throwErrorAt operand "tl.umulhi: Triton takes int32, int64, uint32 and uint64 operands"
        let typed (tensor literal : TSyntax `tritonExpr) :
            MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
          if integerType? env literal != some .python then return none
          let some own := literalTensorType? literal | return none
          let some other := tensorIntegerType? env tensor | return none
          let target := promoteIntegerTypes other own
          let ownDType ← integerDTypeSyntax own.1 own.2
          let targetDType ← integerDTypeSyntax target.1 target.2
          let literal2 ← if own == target then `(tritonExpr| tl.full([], $literal, $ownDType:tritonDType))
            else `(tritonExpr| (tl.full([], $literal, $ownDType:tritonDType)).to($targetDType:tritonDType))
          let tensor2 ← if other == target then pure tensor
            else `(tritonExpr| (($tensor)).to($targetDType:tritonDType))
          return some (tensor2, literal2)
        if let some (a2, b2) ← typed a b then return some (← `(tritonExpr| tl.umulhi($a2, $b2)))
        if let some (b2, a2) ← typed b a then return some (← `(tritonExpr| tl.umulhi($a2, $b2)))
        return none
    | _ => return none)
  if let some promoted := promoted? then return ← expandExprCore env promoted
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
    let signed? := signedWidthIn env (fun _ => none) value
    let unsigned? := unsignedWidthIn env (fun _ => none) value
    let word := value'.dtype == .int32 ||
      (value'.dtype == .int && signed? == some 32 && unsigned?.isNone) ||
      (value'.dtype == .nat && unsigned? == some 32)
    unless word do
      Macro.throwError "tl.inline_asm_elementwise: an operand that is not a 32-bit integer; the assembly adds its bit pattern, which is modelled only for int32 and uint32 operands"
    return value'
  if let `(tritonExpr| tl.implicit_store_cast($value:tritonExpr, $dtype:tritonDType)) := stx then
    let value' ← expandExpr env value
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
              | _ => pure e'
          | .int =>
              match e'.dtype with
              | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
                  Macro.throwError "float-to-signed cast requires an explicit supported target width"
              | .nat =>
                  pure ⟨← `(Op.castNatToInt $e'.term), .int, e'.shape, none, none⟩
              | _ => pure (e'.integerIdentityCast dt)
          | .fp32 =>
              explicitFloatCast .fp32 e'
          | .real =>
              explicitFloatCast .real e'
          | _ =>
              explicitFloatCast dst e' (width32 := (envUnsignedWidth? env name).any (· ≤ 32) || (envSignedWidth? env name).any (· ≤ 32))
      | none => Macro.throwUnsupported
    else
      Macro.throwUnsupported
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
              explicitFloatCast dst (← expandExpr env e) (width32 := integerWidth32 env e)
          | _ => expandExpr env e
      | none => expandExpr env e
    else
      Macro.throwUnsupported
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
            | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
                pure (some (← expandLoad expandExpr expandStaticPtrExpr env p kwargs (some .bool) (some mask)))
            | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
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
              pure (e'.integerIdentityCast dt)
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
  | `(tritonExpr| tl.__unsigned_add_profiled($width:num, $lt:term, $rt:term,
      $left:tritonExpr, $right:tritonExpr)) => do
      unless width.getNat == 32 || width.getNat == 64 do
        Macro.throwError "unsupported internal unsigned arithmetic width"
      let some leftType := RandomProfile.integerTypeTerm? lt |
        Macro.throwError "malformed internal unsigned lhs profile"
      let some rightType := RandomProfile.integerTypeTerm? rt |
        Macro.throwError "malformed internal unsigned rhs profile"
      expandDirectUnsignedArithmetic width.getNat Bool.false
        (← expandRandIntegerExpr env leftType left) (← expandRandIntegerExpr env rightType right)
  | `(tritonExpr| tl.__unsigned_mul_profiled($width:num, $lt:term, $rt:term,
      $left:tritonExpr, $right:tritonExpr)) => do
      unless width.getNat == 32 || width.getNat == 64 do
        Macro.throwError "unsupported internal unsigned arithmetic width"
      let some leftType := RandomProfile.integerTypeTerm? lt |
        Macro.throwError "malformed internal unsigned lhs profile"
      let some rightType := RandomProfile.integerTypeTerm? rt |
        Macro.throwError "malformed internal unsigned rhs profile"
      expandDirectUnsignedArithmetic width.getNat Bool.true
        (← expandRandIntegerExpr env leftType left) (← expandRandIntegerExpr env rightType right)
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
      (Macro.throwError "tl.rand requires source-profile preprocessing in a triton block" : MacroM EOut)
  | `(tritonExpr| tl.fdiv($a:tritonExpr, $b:tritonExpr, $name:ident = $_:tritonExpr)) => do
      unless name.getId.eraseMacroScopes.toString == "ieee_rounding" do
        Macro.throwError "tl.fdiv: the only keyword is `ieee_rounding`"
      -- Triton 3.7.1 ignores `ieee_rounding`: the division is `div.full.f32`
      -- on fp32 either way.
      expandExpr env (← `(tritonExpr| tl.fdiv($a, $b)))
  | `(tritonExpr| tl.fdiv($a:tritonExpr, $b:tritonExpr)) => do
      -- Triton 3.7.1's `fdiv` converts both operands to tensors, requires
      -- floating types and emits the same instruction as `/`: `div.full.f32`
      -- on fp32 and `div.rn.f64` on fp64. fp16 and bf16 do not compile, and a
      -- Python integer becomes an int32 tensor, which is rejected.
      let a' ← expandExpr env a
      let b' ← expandExpr env b
      let floatLiteral (stx : TSyntax `tritonExpr) : Bool :=
        match stx with
        | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) => Bool.true
        | _ => Bool.false
      let precision (stx : TSyntax `tritonExpr) (e : EOut) : Option DInfo :=
        if floatLiteral stx then none
        else if e.dtype == .real then e.computeDType? else some e.dtype
      let pa := precision a a'
      let pb := precision b b'
      let ok (p : Option DInfo) : Bool := p == some .fp32 || p == some .real
      -- A Python float becomes an fp32 tensor first; beside fp32 that is the
      -- constant `/` uses, so only that pairing is accepted for a literal.
      let accepted :=
        (ok pa && pa == pb) ||
        (floatLiteral a && pb == some .fp32) || (floatLiteral b && pa == some .fp32)
      unless accepted do
        Macro.throwError "tl.fdiv: operands must both be fp32 or both fp64 (a Python float beside fp32); Triton rejects integer operands and does not compile fp16 or bf16"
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
  | `(tritonExpr| libdevice.exp($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.exp($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.exp" e'
      let term ← `(Op.libdeviceExp $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.exp" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.log($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.log($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.log" e'
      let term ← `(Op.libdeviceLog $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.log" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.expm1($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.expm1($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.expm1" e'
      let term ← `(Op.libdeviceExpm1 $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.expm1" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.log1p($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.log1p($e:tritonExpr)) => do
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
  | `(tritonExpr| tl.math.exp2($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.math.exp2" e'
      let term ← `(Op.exp2 $eTerm)
      let (ct, cp) ← floatingComputeArith? "exp2" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.extra.cuda.libdevice.pow($e:tritonExpr, $b:tritonExpr)) =>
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
  | `(tritonExpr| tl.math.log2($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.math.log2" e'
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
  | `(tritonExpr| tl.math.rsqrt($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.math.rsqrt" e'
      let term ← `(Op.rsqrt $eTerm)
      let (ct, cp) ← floatingComputeArith? "tl.math.rsqrt" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.rsqrt($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.rsqrt" e'
      let term ← `(Op.rsqrt $eTerm)
      let (ct, cp) ← floatingComputeArith? "tl.rsqrt" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| libdevice.rsqrt($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.rsqrt($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.rsqrt" e'
      let term ← `(Op.libdeviceRsqrt $eTerm)
      let (ct, cp) ← floatingComputeArith? "libdevice.rsqrt" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.tanh($_e:tritonExpr)) =>
      (Macro.throwError "tl.tanh does not exist in Triton; use libdevice.tanh" : MacroM EOut)
  | `(tritonExpr| libdevice.tanh($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.tanh($e:tritonExpr)) => do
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
  | `(tritonExpr| tl.math.sin($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.math.sin" e'
      let term ← `(Op.sin $eTerm)
      let (ct, cp) ← floatingComputeArith? "tl.math.sin" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.cos($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.cos" e'
      let term ← `(Op.cos $eTerm)
      let (ct, cp) ← floatingComputeArith? "cos" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.tan($_e:tritonExpr)) =>
      (Macro.throwError "tl.tan does not exist in Triton; use libdevice.tan" : MacroM EOut)
  | `(tritonExpr| libdevice.tan($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.tan($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.tan" e'
      let term ← `(Op.tan $eTerm)
      let (ct, cp) ← floatingComputeArith? "tan" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.atan($_e:tritonExpr)) =>
      (Macro.throwError "tl.atan does not exist in Triton; use libdevice.atan" : MacroM EOut)
  | `(tritonExpr| libdevice.atan($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.atan($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.atan" e'
      let term ← `(Op.atan $eTerm)
      let (ct, cp) ← floatingComputeArith? "atan" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.cosh($_e:tritonExpr)) =>
      (Macro.throwError "tl.cosh does not exist in Triton; use libdevice.cosh" : MacroM EOut)
  | `(tritonExpr| libdevice.cosh($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.cosh($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "libdevice.cosh" e'
      let term ← `(Op.cosh $eTerm)
      let (ct, cp) ← floatingComputeArith? "cosh" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.sinh($_e:tritonExpr)) =>
      (Macro.throwError "tl.sinh does not exist in Triton; use libdevice.sinh" : MacroM EOut)
  | `(tritonExpr| libdevice.sinh($e:tritonExpr))
  | `(tritonExpr| tl.extra.cuda.libdevice.sinh($e:tritonExpr)) => do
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
  | `(tritonExpr| tl.extra.cuda.libdevice.erf($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let eTerm ← realMathTerm "tl.extra.cuda.libdevice.erf" e'
      let term ← `(Op.erf $eTerm)
      let (ct, cp) ← floatingComputeArith? "erf" term e' e'
      pure ⟨term, .real, e'.shape, ct, cp⟩
  | `(tritonExpr| tl.floor($x:tritonExpr)) => do
      -- Triton emits `cvt.rmi.ftz.f32.f32`: rounding toward minus infinity,
      -- with a subnormal input flushed to zero first. With `t` the value
      -- truncated toward zero, the floor is `t - 1` when `x < t` and `x` is
      -- not subnormal, and `t` otherwise; `t - 1` is exact there, since
      -- `x < t` leaves `|t|` below 2^24. The bound is 2^-126, the smallest
      -- normal fp32 magnitude. The truncation goes through a 64-bit integer,
      -- so a larger value has no value here.
      let x' ← expandExpr env x
      -- For fp64 Triton emits `cvt.rmi.f64.f64`, which does not flush a
      -- subnormal input: `t - 1` when `x < t`, else `t`.
      if x'.dtype == .real && x'.computeDType? == some .real then
        return ← expandExpr env (← `(tritonExpr|
          tl.where(($x:tritonExpr) < tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64),
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64) - 1.0,
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64))))
      unless x'.dtype == .real && x'.computeDType? == some .fp32 do
        Macro.throwError "tl.floor: Triton accepts fp32 or fp64 operands only"
      expandExpr env (← `(tritonExpr|
        tl.where(($x:tritonExpr) < tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32),
          tl.where(($x:tritonExpr) <= -1.1754943508222875e-38,
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32) - 1.0,
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32)),
          tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32))))
  | `(tritonExpr| tl.ceil($x:tritonExpr)) => do
      -- Triton emits `cvt.rpi.ftz.f32.f32`: `t + 1` when `x > t` and `x` is
      -- not subnormal, else `t`.
      let x' ← expandExpr env x
      -- For fp64 Triton emits `cvt.rpi.f64.f64`, which does not flush a
      -- subnormal input: `t + 1` when `x > t`, else `t`.
      if x'.dtype == .real && x'.computeDType? == some .real then
        return ← expandExpr env (← `(tritonExpr|
          tl.where(($x:tritonExpr) > tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64),
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64) + 1.0,
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float64))))
      unless x'.dtype == .real && x'.computeDType? == some .fp32 do
        Macro.throwError "tl.ceil: Triton accepts fp32 or fp64 operands only"
      expandExpr env (← `(tritonExpr|
        tl.where(($x:tritonExpr) > tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32),
          tl.where(($x:tritonExpr) >= 1.1754943508222875e-38,
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32) + 1.0,
            tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32)),
          tl.cast(tl.cast($x:tritonExpr, tl.int64), tl.float32))))
  | `(tritonExpr| tl.clamp($x:tritonExpr, $lo:tritonExpr, $hi:tritonExpr)) => do
      -- Triton 3.7.1 emits one `tt.clampf` with `propagateNan = none`. Off
      -- NaN it equals a maximum followed by a minimum, whose result type it
      -- takes; it accepts floating results only. `semantic.clamp` first makes
      -- tensors of the bounds, so an integer `x` beside a floating bound is
      -- converted to fp32 (`semantic.py#L397`).
      if [x, lo, hi].all fun e => (operandInteger? env e).isSome || boolLiteralSyntax env e then
        Macro.throwError "tl.clamp: Triton clamps floating values only; an integer operand needs a floating bound or .to(tl.float32)"
      let x' ← expandExpr env x
      let floatingBound (stx : TSyntax `tritonExpr) : MacroM Bool := do
        match stx with
        | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) => pure Bool.true
        | `(tritonExpr| $_:num) | `(tritonExpr| -$_:num) => pure Bool.false
        | _ =>
          let e ← expandExpr env stx
          pure (match e.dtype with
            | .real | .fp32 | .fp16 | .bf16 | .floatVar _ => Bool.true
            | _ => Bool.false)
      -- A constexpr integer is an int32 tensor there, and Triton computes a
      -- bf16 tensor beside it in fp32.
      if x'.dtype == .bf16 && ((← namedPythonInteger? env lo).isSome || (← namedPythonInteger? env hi).isSome) then
        return ← expandExpr env (← `(tritonExpr| tl.clamp(tl.cast($x, tl.float32), $lo, $hi)))
      match x'.dtype with
      | .real | .fp32 | .fp16 | .bf16 | .floatVar _ =>
          expandExpr env (← `(tritonExpr| tl.minimum(tl.maximum($x, $lo), $hi)))
      | .nat | .int | .int8 | .int32 =>
          if (← floatingBound lo) || (← floatingBound hi) then
            expandExpr env (← `(tritonExpr|
              tl.minimum(tl.maximum(tl.cast($x, tl.float32), $lo), $hi)))
          else
            Macro.throwError "tl.clamp: Triton clamps floating values only; an integer operand needs a floating bound or .to(tl.float32)"
      | _ => Macro.throwError "tl.clamp: an integer operand is not supported; convert it with .to(tl.float32)"
  | `(tritonExpr| tl.abs($e:tritonExpr)) => do
      let e' ← expandExpr env e
      -- Integer absolute value is `math.absi`, which is not checked for
      -- overflow: the most negative value of the type is its own absolute
      -- value, as the low bits of its negation.
      if e'.dtype == .nat then return e'
      if e'.dtype == .int || e'.dtype == .int8 || e'.dtype == .int32 then
        let x := e'.forgetStorageWidth
        let (bc, _) ← broadcastTerm x.shape SInfo.scalar "tl.abs"
        let (negBc, _) ← broadcastTerm SInfo.scalar x.shape "tl.abs"
        let magnitude ← `(Op.where (Op.lt ComparableDType.int $bc $x.term (Op.constInt 0))
          (Op.sub NumericDType.int $negBc (Op.constInt 0) $x.term) $x.term)
        -- `math.absi` is not checked: the least value is its own absolute
        -- value, as its type keeps it (`FitKind.wraps`).
        let width := (signedWidthIn env (fun _ => none) e).getD 32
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
  | `(tritonExpr| tl.logical_and($a:tritonExpr, $b:tritonExpr)) => do
      expandBoolBin expandExpr env "tl.logical_and" (← `(Op.boolAnd)) a b
  | `(tritonExpr| tl.logical_or($a:tritonExpr, $b:tritonExpr)) => do
      expandBoolBin expandExpr env "tl.logical_or" (← `(Op.boolOr)) a b
  | `(tritonExpr| tl.logical_not($a:tritonExpr)) => do
      expandBoolNot expandExpr env "tl.logical_not" a
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) => do
      expandCdiv expandExpr env a b
  | `(tritonExpr| tl.max($e:tritonExpr, $n:num)) => do
      expandReduceMax expandExpr env e #[← `(tritonReduceKwarg| $n:num)]
  | `(tritonExpr| tl.max($a:tritonExpr, $b:tritonExpr)) => do
      match b with
      | `(tritonExpr| $n:num) =>
          expandReduceMax expandExpr env a #[← `(tritonReduceKwarg| $n:num)]
      | _ =>
          -- `tl.max(input, axis=None, ...)`: Triton 3.7.1 reads the second
          -- positional argument as the reduction axis and rejects a tensor
          -- or float there. The element-wise maximum is `tl.maximum`.
          Macro.throwErrorAt b "tl.max: Triton 3.7.1 reads the second positional argument as the reduction axis, which must be an integer constant; the element-wise maximum of two tensors is tl.maximum(a, b)"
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
      expandMinMax expandExpr env "min" (← `(Op.lt)) a b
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
      let mut dim? : Option Nat := none
      let mut keepDims? : Option Bool := none
      let mut ieeeSeen := Bool.false
      let mut positional := 0
      for kw in kwargs do
        match kw with
        | `(tritonReduceKwarg| $n:num) =>
            unless positional == 0 && dim?.isNone do
              Macro.throwError "tl.softmax: only `dim` may be given positionally"
            positional := positional + 1
            dim? := some n.getNat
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
                | `(tritonExpr| None) => dim? := some 0
                | `(tritonExpr| $n:num) => dim? := some n.getNat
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
      let dimLit : TSyntax `num := Syntax.mkNumLit (toString (dim?.getD 0))
      let keep := keepDims?.getD Bool.false
      let mx ← if keep then `(tritonExpr| tl.max($x:tritonExpr, axis = $dimLit, keep_dims = true))
        else `(tritonExpr| tl.max($x:tritonExpr, axis = $dimLit))
      let num ← `(tritonExpr| tl.exp(($x:tritonExpr) - ($mx:tritonExpr)))
      let den ← if keep then `(tritonExpr| tl.sum($num:tritonExpr, axis = $dimLit, keep_dims = true))
        else `(tritonExpr| tl.sum($num:tritonExpr, axis = $dimLit))
      expandExpr env (← `(tritonExpr| ($num:tritonExpr) / ($den:tritonExpr)))
  -- Triton 3.7.1 takes one value for each axis. A single value `v` is `[v]`;
  -- `tl.multiple_of` takes it on a scalar too.
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, [$values:tritonExpr,*])) =>
      expandLayoutHint env "tl.multiple_of" e values.getElems
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, ($value:tritonExpr, $values:tritonExpr,*))) =>
      expandLayoutHint env "tl.multiple_of" e (#[value] ++ values.getElems)
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, $value:tritonExpr)) =>
      expandLayoutHint env "tl.multiple_of" e #[value]
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, [$values:tritonExpr,*])) =>
      expandLayoutHint env "tl.max_contiguous" e values.getElems
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, ($value:tritonExpr, $values:tritonExpr,*))) =>
      expandLayoutHint env "tl.max_contiguous" e (#[value] ++ values.getElems)
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, $value:tritonExpr)) =>
      expandLayoutHint env "tl.max_contiguous" e #[value]
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, [$values:tritonExpr,*])) =>
      expandLayoutHint env "tl.max_constancy" e values.getElems
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, ($value:tritonExpr, $values:tritonExpr,*))) =>
      expandLayoutHint env "tl.max_constancy" e (#[value] ++ values.getElems)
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
      else if toBool && !boolLiteralSyntax env e then
        return ← expandExpr env (← if (operandInteger? env e).isSome then `(tritonExpr| ($e) != 0)
          else `(tritonExpr| ($e) != 0.0))
      -- `tl.cast` makes a tensor of a Python float first, which is fp32.
      if (← expandDType dt) == .real then
        let float? := match e with
          | `(tritonExpr| $x:scientific) => some (⟨x.raw⟩ : TSyntax `term)
          | _ => namedPythonFloat? e
        let float? ← match float?, e with
          | none, `(tritonExpr| -$x:scientific) =>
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
          | _ => pure e'
      | .int =>
          match e'.dtype with
          | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
              Macro.throwError "float-to-signed cast requires an explicit supported target width"
          | .nat =>
              pure ⟨← `(Op.castNatToInt $e'.term), .int, e'.shape, none, none⟩
          | _ => pure (e'.integerIdentityCast dt)
      | .fp32 =>
          explicitFloatCast .fp32 e'
      | .real =>
          explicitFloatCast .real e'
      | _ =>
          explicitFloatCast dst (← antiquoteCastOperand dst e e')
            (width32 := integerWidth32 env e)
  | `(tritonExpr| tl.extra.cuda.libdevice.llrint($e:tritonExpr)) => do
      let e' ← expandExpr env e
      let realTerm ← realMathTerm "tl.extra.cuda.libdevice.llrint" e'
      let sh ← e'.shape.term
      let argCompute ←
        match e'.computeTerm with
        | some computeTerm => pure computeTerm
        | none => `(ComputeExpr.alg $realTerm)
      pure ⟨← `(Op.ref TileDType.int $sh "__compute_llrint_unprojected__"),
        .int, e'.shape, some (← `(ComputeExpr.llrint $argCompute)), some .int⟩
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
        return ← expandExpr env (← `(tritonExpr|
          tl.bitcast(tl.full([], 2139095040, $dtype:ident=tl.uint32), tl.float32)))
      if value.getString == "nan" then
        return ⟨← `(Op.nan), .real, SInfo.scalar, none, none⟩
      Macro.throwError "float(...): only literal inf, -inf and nan are supported"
  | `(tritonExpr| float ($arg:term)) => do
      let `(term| $value:str) := arg
        | Macro.throwError "float(...): expected a literal infinity string"
      if value.getString == "-inf" then
        return ⟨← `(Op.negInf), .real, SInfo.scalar, none, none⟩
      if value.getString == "inf" then
        -- Infinity has an exact binary32 encoding. Use the existing literal
        -- backend, with no finite Real proxy or numerical identity assumption.
        let dtype := mkIdent `dtype
        return ← expandExpr env (← `(tritonExpr|
          tl.bitcast(tl.full([], 2139095040, $dtype:ident=tl.uint32), tl.float32)))
      if value.getString == "nan" then
        return ⟨← `(Op.nan), .real, SInfo.scalar, none, none⟩
      Macro.throwError "float(...): only literal inf, -inf and nan are supported"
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
      let sp ← expandStaticPtrExpr env p
      let (region, baseTerm, baseShape) ← match sp with
        | some sp => pure (sp.region, sp.offset, sp.shape)
        | none => Macro.throwError "tl.make_block_ptr: `base=` must start from a region expression"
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
      ensureDType .blockPtr p'.dtype "tl.advance pointer"
      let (constants, ops, dynamic) ← blockPtrDeltas env deltas
      let term ← if dynamic then `(Op.advanceBlockPtrDyn $p'.term $ops)
        else `(Op.advanceBlockPtr $p'.term $constants)
      pure ⟨term, .blockPtr, p'.shape, none, none⟩
  | `(tritonExpr| tl.advance($p:tritonExpr, $offsetsKw:ident=($deltas:tritonExpr,*))) => do
      unless offsetsKw.getId.toString == "offsets" do
        Macro.throwError "tl.advance kwarg must be `offsets`"
      let p' ← expandExpr env p
      ensureDType .blockPtr p'.dtype "tl.advance pointer"
      let (constants, ops, dynamic) ← blockPtrDeltas env deltas
      let term ← if dynamic then `(Op.advanceBlockPtrDyn $p'.term $ops)
        else `(Op.advanceBlockPtr $p'.term $constants)
      pure ⟨term, .blockPtr, p'.shape, none, none⟩
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandLoad expandExpr expandStaticPtrExpr env p kwargs (positionalMask := some mask)
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => do
      let dst ← expandDType dt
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
      expandBoolOrNatBitwise expandExpr env "`&`" (← `(Op.boolAnd)) (← `(Op.bitAnd)) a b
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) => do
      expandBoolOrNatBitwise expandExpr env "`|`" (← `(Op.boolOr)) (← `(Op.bitOr)) a b
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) => do
      if (← expandExpr env a).dtype == .bool && (← expandExpr env b).dtype == .bool then
        return ← expandExpr env (← `(tritonExpr| (($a) & ~($b)) | (~($a) & ($b))))
      expandNatBitwise expandExpr env "`^`" (← `(Op.bitXor)) a b
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) => do
      let left ← expandExpr env a
      -- A signed operand beside a uint32 or uint64 one is converted, and the
      -- shift is the unsigned one.
      if let some (a2, b2) ← convertSignedBesideUnsigned env "`<<`" a b left (← expandExpr env b) then
        return ← expandExpr env (← `(tritonExpr| ($a2) << ($b2)))
      if left.dtype == .int8 || left.dtype == .int32 then
        return ← expandNatBitwise expandExpr env "`<<`" (← `(Op.shiftLeft)) a b
      -- Triton 3.7.1 lowers `<<` to LLVM `shl` at the operation's type: the
      -- low bits are kept in every configuration (`FitKind.wraps`), and a
      -- count of the width or more is poison (`FitKind.undefined`). Both are
      -- read by the integer modes; `exec` keeps the exact shift. A value with
      -- no recorded type is int32.
      let signedWidth := (signedWidthIn env (fun _ => none) stx).getD 32
      let signedTy ← intTypeTerm Bool.true signedWidth
      -- An int32 value held as a natural number: Triton's shift is the
      -- int32 one, whose result may be negative, so it is the signed shift.
      let left ← if (left.forgetStorageWidth.dtype == .nat || (pythonIntegerLiteralValue? a).isSome) &&
          left.forgetStorageWidth.dtype != .int && (unsignedWidth? env stx).isNone &&
          !pythonIntegerSyntax env stx then expandIntExpectedExpr env a else pure left
      if left.forgetStorageWidth.dtype == .int then
        -- A count that is a signed value: negative, it is the width or more
        -- as LLVM reads it and the shift has no value.
        let right ← try expandNatExpectedExpr env b catch error => do
          let count := (← expandExpr env b).forgetStorageWidth
          unless count.dtype == .int do throw error
          let (countBc, _) ← broadcastTerm count.shape SInfo.scalar "signed left shift"
          pure ⟨← `(Op.castIntToNat (Op.intRequire
            (Op.ge ComparableDType.int $countBc $count.term (Op.constInt 0)) $count.term)),
            .nat, count.shape, none, none⟩
        let right ← shiftCountInRange "signed left shift" signedWidth none right
          (machine := Bool.true)
        let (bc, shape) ← broadcastTerm left.shape right.shape "signed left shift"
        return ⟨← `(Op.intFit ⟨$signedTy, FitKind.wraps⟩ (Op.intShiftLeft $bc $left.term $right.term)),
          .int, shape, none, none⟩
      let width := unsignedWidth? env stx
      let python := pythonIntegerSyntax env stx
      let out ← expandNatBitwise expandExpr env "`<<`" (← `(Op.shiftLeft)) a b
        (unsignedWidth := width)
        (machineCountWidth := if width.isNone && !python then some signedWidth else none)
      match width with
      | some width => wrapUnsignedModulo width "unsigned shift" out
      | none =>
          if python then pure out
          -- A signed value held as a natural number: its low bits in the
          -- type; a negative result has no representation on this carrier.
          else pure { out with term := ← `(Op.natFit ⟨$signedTy, FitKind.wraps⟩ $out.term) }
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) => do
      -- A count of the width or more is poison in LLVM `ashr` and `lshr`.
      let python := pythonIntegerSyntax env stx
      let signedWidth := (signedWidthIn env (fun _ => none) stx).getD 32
      let left ← expandExpr env a
      -- A natural-held int32 value shifted by a signed count is the signed shift.
      let left ← if left.dtype == .nat && (unsignedWidth? env stx).isNone && !python &&
          (← expandExpr env b).forgetStorageWidth.dtype == .int then expandIntExpectedExpr env a
        else pure left
      -- A computed signed value such as `i - 100` has the mathematical
      -- `.int` type. Triton shifts it arithmetically (`arith.shrsi`), which
      -- is the floor division by `2^count` and needs no width, as `<<` above.
      if left.dtype == .int && (unsignedWidth? env b).isNone then
        -- A count that is a signed value: negative, it is the width or more
        -- as LLVM reads it and the shift has no value.
        let right ← try expandNatExpectedExpr env b catch error => do
          let count := (← expandExpr env b).forgetStorageWidth
          unless count.dtype == .int do throw error
          let (countBc, _) ← broadcastTerm count.shape SInfo.scalar "signed right shift"
          pure ⟨← `(Op.castIntToNat (Op.intRequire
            (Op.ge ComparableDType.int $countBc $count.term (Op.constInt 0)) $count.term)),
            .nat, count.shape, none, none⟩
        let right ← shiftCountInRange "signed right shift" signedWidth none right
          (machine := Bool.true)
        let (bc, shape) ← broadcastTerm left.shape right.shape "signed right shift"
        return ⟨← `(Op.intShiftRight $bc $left.term $right.term), .int, shape, none, none⟩
      expandNatBitwise expandExpr env "`>>`" (← `(Op.shiftRight)) a b
        (unsignedWidth := unsignedWidth? env stx)
        (machineCountWidth := if python then none else some signedWidth)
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
      expandBoolNot expandExpr env "boolean ~" a
  | `(tritonExpr| not $a:tritonExpr) => do
      if let some known := literalTruth? stx then
        return ⟨← if known then `(Op.constBool Bool.true) else `(Op.constBool Bool.false), .bool, SInfo.scalar,
          none, none⟩
      -- A name that is no number is a Bool, and so is a Lean term of that type.
      let bool := match withoutParentheses a with
        | `(tritonExpr| $i:ident) =>
            let name := i.getId.toString
            !env.any fun entry => entry.1 == name || entry.1 == integerConstantKey name || entry.1 == realConstantKey name
        | `(tritonExpr| $(($_:term : Bool))) => Bool.true
        | _ => Bool.false
      if !bool && (namedPythonInteger env a || pythonExpression env a) then
        return ← expandExpr env (← `(tritonExpr| $a == 0))
      expandBoolNot expandExpr env "boolean not" a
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
      -- Triton negates a Bool in one bit: `0 - c` modulo 2 is `c`.
      | .bool => pure a'
      | _ => Macro.throwError "unary -: dtype mismatch"
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => do
      match ← expandStaticPtrExpr env stx with
      | some sp =>
          let (bc, _) ← broadcastTerm SInfo.scalar sp.shape "pointer arithmetic"
          pure ⟨← staticPointerTerm bc sp.region sp.offset, .ptr, sp.shape, none, none⟩
      | none =>
          let a' := (← expandExpr env a).forgetStorageWidth
          let b' := (← expandExpr env b).forgetStorageWidth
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
              let out ← expandArith expandExpr env "arithmetic" (← `(Op.add)) a b
              match arithUnsignedWidth? env stx with
                | some width => wrapUnsigned width ("uint" ++ toString width ++ " arithmetic") out
                | none => signedNaturalArith env "integer +" stx out
  | `(tritonExpr| $a:tritonExpr - float ($arg:term)) => do
      let argString := toString arg.raw
      unless argString.contains "inf" && !argString.contains "-inf" do
        Macro.throwError "float(...): subtraction shorthand only supports `float(\"inf\")`"
      expandExpr env (← `(tritonExpr| $a:tritonExpr + - float ($arg:term)))
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      let a' ← expandExpr env a
      if a'.dtype != .ptr then
        let out ← expandArith expandExpr env "arithmetic" (← `(Op.sub)) a b
        match arithUnsignedWidth? env stx with
        | some width => wrapUnsignedSub width ("uint" ++ toString width ++ " arithmetic") a'.shape out
        | none =>
            -- A difference on the natural carrier lies in the type when it
            -- exists; a signed one is checked.
            if storageCarrier out.dtype == .int then signedFit env "integer -" stx out
            else signedNaturalDifference env "integer -" stx out
      else
        match ← expandStaticPtrExpr env stx with
        | some sp =>
            let (bc, _) ← broadcastTerm SInfo.scalar sp.shape "pointer subtraction"
            pure ⟨← staticPointerTerm bc sp.region sp.offset, .ptr, sp.shape, none, none⟩
        | none =>
            let b0 := (← expandExpr env b).forgetStorageWidth
            let b' ← match b0.dtype with
              | .nat | .int => pure b0
              | _ => expandNatExpectedExpr env b
            ensureAlgorithmOnly "pointer subtraction" a'
            ensureAlgorithmOnly "pointer subtraction" b'
            let (bc, outShape) ← broadcastTerm a'.shape b'.shape "pointer subtraction"
            pure ⟨← pointerSubTerm env (← `(tritonExpr| -($b:tritonExpr))) bc a'.term b',
              .ptr, outShape, none, none⟩
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
      match ← expandBoolMaskMul? expandExpr env a b with
      | some out => pure out
      | none =>
          let out ← expandArith expandExpr env "arithmetic" (← `(Op.mul)) a b
          match arithUnsignedWidth? env stx with
                | some width => wrapUnsigned width ("uint" ++ toString width ++ " arithmetic") out
                | none => signedNaturalArith env "integer *" stx out
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => do
      -- Triton's `/` is true division: two integer operands are both
      -- converted to fp32 and the quotient has type fp32.
      let a' ← expandExpr env a
      let b' ← expandExpr env b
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
        expandArith expandExpr env "arithmetic" (← `(Op.div))
          (← `(tritonExpr| ($a:tritonExpr).to(tl.float32)))
          (← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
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
          expandArith expandExpr env "arithmetic" (← `(Op.div))
            (← `(tritonExpr| ($a:tritonExpr).to(tl.float32))) b
        else if number a && narrow b' then
          expandArith expandExpr env "arithmetic" (← `(Op.div))
            a (← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
        else
          expandArith expandExpr env "arithmetic" (← `(Op.div)) a b
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => do
      expandIntegralArith expandExpr env "runtime integer division" (← `(Op.tritonDiv)) a b

  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => do
      -- Triton lowers the fp32 remainder to `fma(-trunc(a / b), b, a)`: the
      -- quotient is the correctly rounded `div.rn.f32`, not the `div.full.f32`
      -- of `/`, so it is `tl.div_rn` here. It is truncated toward zero, and
      -- one fused operation follows. This is not the exact remainder. The
      -- truncation goes through a 64-bit integer, so a quotient outside that
      -- range has no value here. Triton also selects `a` when `b` is infinite;
      -- this lowering omits that selection.
      let a' ← expandExpr env a
      let b' ← expandExpr env b
      let fp32 (e : EOut) : Bool := e.dtype == .real && e.computeDType? == some .fp32
      -- A bf16 or fp16 operand is widened to fp32 and the result is fp32,
      -- as for `/`. A Python float beside a floating operand is an fp32 constant.
      let narrow (e : EOut) : Bool := e.dtype == .bf16 || e.dtype == .fp16
      let literal := floatConstantSyntax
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
        let a ← widen a a'
        let b ← widen b b'
        return ← expandExpr env (← `(tritonExpr|
          tl.fma(-(tl.cast(tl.cast(tl.div_rn($a:tritonExpr, $b:tritonExpr), tl.int64), tl.float32)),
            $b:tritonExpr, $a:tritonExpr)))
      expandIntegralArith expandExpr env "runtime integer remainder" (← `(Op.tritonMod)) a b
  | `(tritonExpr| tl.where($c:tritonExpr, $a:tritonExpr, $b:tritonExpr)) => do
      let c' ← expandExpr env c
      -- Triton 3.7.1 casts a floating condition to int1 with `cmpf une`
      -- against zero, the comparison `c != 0.0` lowers to.
      if [DInfo.real, .fp32, .fp16, .bf16].contains c'.dtype then
        return ← expandExpr env (← `(tritonExpr| tl.where(($c:tritonExpr) != 0.0, $a:tritonExpr, $b:tritonExpr)))
      expandWhereFromCond env c' a b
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
      | _ => Macro.throwUnsupported
  | `(tritonExpr| tl.expand_dims($e:tritonExpr, $n:num)) => do
      expandExpandDims expandExpr env e (axisIdx := n.getNat)
  | `(tritonExpr| tl.trans($e:tritonExpr)) => do
      -- `tl.trans(e)` — transpose the trailing two axes (`Op.transpose`).
      expandTranspose expandExpr env e
  | `(tritonExpr| tl.permute($e:tritonExpr, [$axes:num,*])) => do
      expandPermute expandExpr env e axes.getElems.toList
  | `(tritonExpr| tl.permute($e:tritonExpr, $a:num, $rest:num,*)) => do
      expandPermute expandExpr env e (a :: rest.getElems.toList)
  | `(tritonExpr| tl.permute($e:tritonExpr, ($a:num, $rest:num,*))) => do
      expandPermute expandExpr env e (a :: rest.getElems.toList)
  | `(tritonExpr| tl.trans($e:tritonExpr, $a:num, $rest:num,*)) => do
      expandPermute expandExpr env e (a :: rest.getElems.toList)
  | `(tritonExpr| tl.trans($e:tritonExpr, ($a:num, $rest:num,*))) => do
      expandPermute expandExpr env e (a :: rest.getElems.toList)
  | `(tritonExpr| tl.reshape($e:tritonExpr, [$dims:tritonExpr,*])) => do
      expandReshapeLike expandExpr env "tl.reshape" e dims.getElems
  | `(tritonExpr| tl.reshape($e:tritonExpr, ($dims:tritonExpr,*))) => do
      expandReshapeLike expandExpr env "tl.reshape" e dims.getElems
  | `(tritonExpr| tl.reshape($e:tritonExpr, ($d:tritonExpr,))) => do
      expandReshapeLike expandExpr env "tl.reshape" e #[d]
  | `(tritonExpr| tl.reshape($e:tritonExpr, $n:num)) => do
      expandReshapeLike expandExpr env "tl.reshape" e #[← `(tritonExpr| $n:num)]
  | `(tritonExpr| tl.reshape($e:tritonExpr, $d:tritonExpr, $rest:tritonExpr,*)) => do
      expandReshapeLike expandExpr env "tl.reshape" e (#[d] ++ rest.getElems)
  | `(tritonExpr| tl.reshape($e:tritonExpr, [$dims:tritonExpr,*], can_reorder=$flag:ident)) => do
      unless flag.getId == `False do
        Macro.throwErrorAt flag "tl.reshape: only can_reorder=False is modeled; with can_reorder=True Triton 3.7.1 does not preserve the element order"
      expandReshapeLike expandExpr env "tl.reshape" e dims.getElems
  | `(tritonExpr| tl.reshape($e:tritonExpr, ($dims:tritonExpr,*), can_reorder=$flag:ident)) => do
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
  | `(tritonExpr| tl.unsqueeze($e:tritonExpr, $n:num))
  | `(tritonExpr| tl.unsqueeze($e:tritonExpr, dim = $n:num)) => do
      -- Triton 3.7.1: `x.reshape(x.shape[:dim] + (1,) + x.shape[dim:])`.
      rejectCompileTimeConstant env "tl.unsqueeze" e
      let e' ← expandExpr env e
      rejectScalarTensor "tl.unsqueeze" e e'
      expandExpandDimsOf e' n.getNat
  | `(tritonExpr| tl.unsqueeze($e:tritonExpr, -$n:num))
  | `(tritonExpr| tl.unsqueeze($e:tritonExpr, dim = -$n:num)) => do
      -- The slices of a negative `dim` put the unit axis `n` places from the
      -- end, not `n - 1` as `tl.expand_dims` does: `-1` on `[4]` gives `[1, 4]`.
      rejectCompileTimeConstant env "tl.unsqueeze" e
      let e' ← expandExpr env e
      rejectScalarTensor "tl.unsqueeze" e e'
      let rank := match e'.shape with | .dims ds => ds.length
      expandExpandDimsOf e' (rank - n.getNat)
  | `(tritonExpr| tl.squeeze($e:tritonExpr, $n:num))
  | `(tritonExpr| tl.squeeze($e:tritonExpr, dim = $n:num)) => do
      expandSqueeze expandExpr env e (n.getNat : Int)
  | `(tritonExpr| tl.squeeze($e:tritonExpr, -$n:num))
  | `(tritonExpr| tl.squeeze($e:tritonExpr, dim = -$n:num)) => do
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
          && signedWidthIn env (fun _ => none) a == signedWidthIn env (fun _ => none) b do
        Macro.throwError "tl.cat: dtype mismatch; Triton rejects this"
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
  | `(tritonExpr| tl.gather($s:tritonExpr, $i:tritonExpr, $n:num))
  | `(tritonExpr| tl.gather($s:tritonExpr, $i:tritonExpr, axis = $n:num)) =>
      expandGather expandExpr env s i n.getNat
  | `(tritonExpr| tl.gather($s:tritonExpr, $i:tritonExpr, - $n:num))
  | `(tritonExpr| tl.gather($s:tritonExpr, $i:tritonExpr, axis = - $n:num)) =>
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
      expandFull expandExpr env dims.getElems v
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $v:tritonExpr, $name:ident=$dt:ident)) => do
      unless name.getId.getString! == "dtype" do
        Macro.throwError "tl.full: expected `dtype=`"
      let dtTerm : TSyntax `term := ⟨dt.raw⟩
      expandFullDTypeTerm expandExpr env dims.getElems v dtTerm
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $dtypeName:ident=$dt:tritonDType,
      $valueName:ident=$v:tritonExpr)) => do
      unless dtypeName.getId.getString! == "dtype" && valueName.getId.getString! == "value" do
        Macro.throwError "tl.full: expected kwargs `dtype=` and `value=`"
      let v ← wrapIntegerFill dt v
      expandComputeFull expandExpr env dims.getElems v dt
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $valueName:ident=$v:tritonExpr,
      $dtypeName:ident=$dt:tritonDType)) => do
      unless valueName.getId.getString! == "value" && dtypeName.getId.getString! == "dtype" do
        Macro.throwError "tl.full: expected kwargs `value=` and `dtype=`"
      let v ← wrapIntegerFill dt v
      expandComputeFull expandExpr env dims.getElems v dt
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $dtypeName:ident=$ptr:ident.$dtype:ident.$elem:ident,
      $valueName:ident=$v:tritonExpr)) => do
      unless dtypeName.getId.getString! == "dtype" &&
          valueName.getId.getString! == "value" &&
          dtype.getId.getString! == "dtype" && elem.getId.getString! == "element_ty" do
        Macro.throwError "tl.full: expected kwargs `dtype=<ptr>.dtype.element_ty` and `value=`"
      expandFull expandExpr env dims.getElems v
  | `(tritonExpr| tl.full([$dims:tritonExpr,*], $valueName:ident=$v:tritonExpr,
      $dtypeName:ident=$ptr:ident.$dtype:ident.$elem:ident)) => do
      unless valueName.getId.getString! == "value" &&
          dtypeName.getId.getString! == "dtype" &&
          dtype.getId.getString! == "dtype" && elem.getId.getString! == "element_ty" do
        Macro.throwError "tl.full: expected kwargs `value=` and `dtype=<ptr>.dtype.element_ty`"
      expandFull expandExpr env dims.getElems v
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
  | _ => (Macro.throwUnsupported : MacroM EOut)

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

partial def expandExpr (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  -- An operation that has no expansion as written is tried with its signed
  -- operands written as the signed tensors they are.
  let core ← try expandExprCore env stx catch error =>
    match ← signedOperands? env stx with
    | some signed => expandExprCore env signed
    | none => throw error
  requireIntegerType env stx (← fitNamedInteger env stx core)

partial def expandNatExpectedExpr (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  requireIntegerType env stx (← fitNamedInteger env stx (← expandNatExpectedExprCore env stx))

partial def expandIntExpectedExpr (env : Env) (stx : TSyntax `tritonExpr) : MacroM EOut := do
  requireIntegerType env stx (← fitNamedInteger env stx (← expandIntExpectedExprCore env stx))

end

/-- Explicit value conversions can establish a new type for a reused source
name, including when the conversion is nested inside an arithmetic expression.
The caller still checks the expanded result type before overriding a pin. -/
private partial def containsExplicitConversion (env : Env) (raw : Syntax) : Bool :=
  let e : TSyntax `tritonExpr := ⟨raw⟩
  (methodCast? e).isSome || (methodCastRegisterDType? env e).isSome ||
    (match e with
      | `(tritonExpr| tl.cast($_:tritonExpr, $_:tritonDType)) => Bool.true
      | _ => Bool.false) || raw.getArgs.any (containsExplicitConversion env)

/-- Carry known floating and int32 storage into nested load expressions, and
preserve integer storage underneath unsigned casts. This is
internal elaboration metadata: the surface source and its operations stay the
same. Unknown roots and explicit load dtypes are left unchanged. -/
partial def annotateFloatingLoadStorage (regions : Inference.RegionDTypes)
    (pointers : Inference.PtrElems) (raw : Syntax) : MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args => do
        let args ← args.mapM (annotateFloatingLoadStorage regions pointers)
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
    let dtype ← match Inference.pointerElementDType? regions pointers p with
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

/-- Floating storage evidence is separate from ordinary dtype inference.
An unknown binding shadows older evidence, including a same-named region. -/
abbrev FPPtrProvenance := List (String × Option DInfo)

/-- Storage-profile presence is a property of the complete source, not of the
current pointer map. Only unprofiled mathematical surfaces retain their legacy
pointer-element cast interpretation. -/
structure FPSourceContext where
  regions : Inference.RegionDTypes
  legacyPointerCasts : Bool
  callSignature : Bool := Bool.false


/-- Normalize only the syntax inspected for floating provenance. A mathematical
`Region.real` annotation supplies no fp64 evidence; a named root must obtain
that evidence from an explicit region declaration. Emitted source is unchanged. -/
private partial def fpProvenanceSyntax (raw : Syntax) : MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM fpProvenanceSyntax))
    | other => pure other
  let term : TSyntax `term := ⟨raw⟩
  match term with
  | `(($inner:term : Region .real))
  | `(($inner:term : Region TileDType.real)) => return inner.raw
  | _ => pure ()
  let expr : TSyntax `tritonExpr := ⟨raw⟩
  match expr with
  | `(tritonExpr| $($name:ident)) => return (← `(tritonExpr| $name:ident)).raw
  | _ => return raw

private def fpPointerDType? (regions : Inference.RegionDTypes)
    (pointers : FPPtrProvenance) (p : TSyntax `tritonExpr) : MacroM (Option DInfo) := do
  let regions := regions.filter fun entry =>
    !(pointers.any fun binding => binding.1 == entry.1)
  let known := pointers.filterMap fun (name, dtype) => dtype.map (name, ·)
  Inference.pointerElementDType? regions known ⟨← fpProvenanceSyntax p.raw⟩ |> pure

/-- Names assigned under control flow lose evidence after that statement. This
conservative join never infers fp64 from just one branch or a possibly empty loop. -/
private partial def fpAssignedNames (raw : Syntax) : List String :=
  let st : TSyntax `tritonStmt := ⟨raw⟩
  match st with
  | `(tritonStmt| $name:ident = $_:tritonExpr)
  | `(tritonStmt| $name:ident := $_:tritonExpr) => [name.getId.toString]
  | _ => raw.getArgs.toList.flatMap fpAssignedNames

/-- Resolve a pointer element cast from storage evidence at this program point.
This changes only internal syntax; explicit source `.to(p.dtype.element_ty)`
still contributes its storage conversion to the compute program. -/
private partial def annotatePointerElementCasts (regions : Inference.RegionDTypes)
    (legacyPointerCasts : Bool) (pointers : FPPtrProvenance) (env : Env) (raw : Syntax) :
    MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM (annotatePointerElementCasts regions legacyPointerCasts pointers env)))
    | other => pure other
  unless raw.getKind == ``tritonMethodCastElementTy ||
      raw.getKind == ``tritonMethodCastDTypeIdent ||
      raw.getKind == ``tritonMethodCastElementTyIdent ||
      raw.getKind == ``tritonIdentMethodCastDTypeIdent ||
      raw.getKind == ``tritonIdentMethodCastDTypeIdentSpaced ||
      raw.getKind == ``tritonIdentMethodCastElementTyIdent ||
      raw.getKind == ``tritonIdentMethodCastElementTyIdentSpaced do
    return raw
  let expr : TSyntax `tritonExpr := ⟨raw⟩
  let some (.str (.str pointer field) "element_ty") := methodCastTargetName? expr
    | return raw
  unless field == "dtype" || field == "type" do return raw
  let p : Ident := mkIdent pointer
  let dtype ← match ← fpPointerDType? regions pointers (← `(tritonExpr| $p:ident)) with
    | some .real => `(tritonDType| tl.float64)
    | some .fp32 => `(tritonDType| tl.float32)
    | some .fp16 => `(tritonDType| tl.float16)
    | some .bf16 => `(tritonDType| tl.bfloat16)
    | some .f8e4 => `(tritonDType| tl.float8e4nv)
    | some .f8e5 => `(tritonDType| tl.float8e5)
    | some (.floatVar "dtype") => `(tritonDType| DTYPE)
    | some (.floatVar "out_dtype") => `(tritonDType| OUT_DTYPE)
    | some (.floatVar name) => do
        let name := mkIdent (Name.mkSimple name)
        `(tritonDType| storage_dtype($name:ident))
    | some .bool => `(tritonDType| tl.int1)
    | _ =>
        -- `h.type.element_ty` of a float tensor `h` is resolved as `h.dtype` is.
        if (methodCastRegisterDType? env expr).isSome then return raw
        if field == "type" && !legacyPointerCasts then
          Macro.throwError "pointer .type.element_ty cast requires known supported storage provenance"
        return raw
  let args := raw.getArgs
  if h : 0 < args.size then
    let value : TSyntax `tritonExpr := ⟨args[0]⟩
    return (← `(tritonExpr| ($value:tritonExpr).to($dtype:tritonDType))).raw
  return raw

/-- A dimension of a tensor as a source expression. It is kept as `(n : Nat)`,
the form a written one gets again. -/
private partial def dimensionExpr (dim : TSyntax `term) : MacroM (TSyntax `tritonExpr) := do
  match inner dim with
  | `($n:num) => `(tritonExpr| $n:num)
  | dim => `(tritonExpr| $($dim))
where
  inner (dim : TSyntax `term) : TSyntax `term := match dim with
    | `(($e:term)) | `(($e:term : $_:term)) => inner e
    | _ => dim

/-- The two results of `tl.broadcast(a, b)`: each operand at the common shape. -/
private def broadcastedOperands (env : Env) (a b : TSyntax `tritonExpr) : MacroM (EOut × EOut) := do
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

/-- `x.shape[k]` is a compile-time integer, and `x.shape` as a shape stands
for the dimensions of `x`. -/
private partial def resolveShapes (env : Env) (raw : Syntax) : MacroM Syntax := do
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let shapeOf? (e : Syntax) : Option (List (TSyntax `term)) :=
    match (⟨e⟩ : TSyntax `tritonExpr) with
    | `(tritonExpr| $i:ident) => match i.getId.eraseMacroScopes with
        | .str tensor "shape" => (env.find? (·.1 == tensor.toString)).map fun entry =>
            match entry.2.2.1 with | .dims dims => dims
        | _ => none
    | _ => none
  let dimension := dimensionExpr
  if let `(tritonExpr| $x:tritonExpr[$k:num]) := (⟨raw⟩ : TSyntax `tritonExpr) then
    if let some dims := shapeOf? x.raw then
      let some dim := dims[k.getNat]? | Macro.throwErrorAt raw "tuple index out of range"
      return (← dimension dim).raw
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

/-- Write the type in place of a query that names an integer or Bool type:
`x.to(i.dtype)` for an int32 tensor `i` is `x.to(tl.int32)`. -/
private partial def annotateIntegerCastTargets (env : Env) (regions : Inference.RegionDTypes)
    (ptrElems : Inference.PtrElems) (raw : Syntax) : MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM (annotateIntegerCastTargets env regions ptrElems)))
    | other => pure other
  unless raw.getKind == ``tritonMethodCastElementTy ||
      raw.getKind == ``tritonMethodCastDTypeIdent ||
      raw.getKind == ``tritonMethodCastElementTyIdent ||
      raw.getKind == ``tritonIdentMethodCastDTypeIdent ||
      raw.getKind == ``tritonIdentMethodCastDTypeIdentSpaced ||
      raw.getKind == ``tritonIdentMethodCastElementTyIdent ||
      raw.getKind == ``tritonIdentMethodCastElementTyIdentSpaced do
    return raw
  let some target := methodCastTargetName? ⟨raw⟩ | return raw
  let value : TSyntax `tritonExpr := ⟨raw[0]⟩
  let some dtype ← integerCastTarget? env (Inference.regionUnsignedWidth? regions)
      (Inference.regionSignedWidth? regions)
      (fun name => (ptrElems.find? (·.1 == name)).map (·.2) <|>
        (regions.find? (·.1 == name)).map (·.2)) target
    | return raw
  return (← withRef raw `(tritonExpr| ($value:tritonExpr).to($dtype:tritonDType))).raw

/-- A loop-carried binding cannot use evidence from only its first iteration.
Assignments earlier in the loop body may establish fresh evidence normally. -/
private def fpBodyProvenance (regions : Inference.RegionDTypes) (pointers : FPPtrProvenance)
    (bound : List String) (stmts : List (TSyntax `tritonStmt)) : FPPtrProvenance :=
  let assigned := bound ++ stmts.flatMap (fun st => fpAssignedNames st.raw)
  -- A fresh local is still unbound on the zero-iteration/untaken path.
  -- Only existing bindings and shadowed source regions need unknown markers.
  let shadowed := assigned.filter (fun name =>
    pointers.any (fun p => p.1 == name) || (Inference.lookupRegionDType regions name).isSome)
  shadowed.map (·, none) ++ pointers.filter (fun p => !(assigned.contains p.1))

private def fpLoopProvenance (regions : Inference.RegionDTypes) (pointers : FPPtrProvenance) (index : Ident)
    (stmts : List (TSyntax `tritonStmt)) : FPPtrProvenance :=
  fpBodyProvenance regions pointers [index.getId.toString] stmts

/-- Definite evidence drives precision. Possible evidence is retained only
inside a control-flow analysis to reject conflicting typed-pointer bindings
even when one nested arm leaves the register unbound. -/
private abbrev FPPtrFlow := FPPtrProvenance × FPPtrProvenance

private def fpFlowLookup (regions : Inference.RegionDTypes)
    (pointers : FPPtrProvenance) (name : String) : Option (Option DInfo) :=
  match pointers.find? (fun p => p.1 == name) with
  | some p => some p.2
  | none => (Inference.lookupRegionDType regions name).map some

private def fpJoinFlows (regions : Inference.RegionDTypes)
    (base left right : FPPtrFlow) (assigned : List String) : MacroM FPPtrFlow := do
  let mut definite := base.1.filter (fun p => !(assigned.contains p.1))
  let mut possible := base.2.filter (fun p => !(assigned.contains p.1))
  for name in assigned do
    let ld := (fpFlowLookup regions left.1 name).join
    let rd := (fpFlowLookup regions right.1 name).join
    definite := (name, if ld == rd then ld else none) :: definite
    let lp := fpFlowLookup regions left.2 name
    let rp := fpFlowLookup regions right.2 name
    let choices ← match lp, rp with
      | some (some a), some (some b) =>
          if a == b then pure (some (some a))
          else Macro.throwError ("pointer storage dtype conflict across branches: " ++ name)
      | some (some _), some none | some none, some (some _) =>
          Macro.throwError ("pointer storage dtype is unknown on a bound branch: " ++ name)
      | none, other | other, none => pure other
      | some none, some none => pure (some none)
    -- An unbound fp64 arm cannot silently become a default-fp32 real load.
    -- Narrow channels still carry their dtype in ordinary inference, and a
    -- missing pointer register still fails dynamically. Wide partial joins
    -- require a future path-sensitive continuation and are rejected here.
    if choices == some (some DInfo.real) && (ld.isNone || rd.isNone) then
      Macro.throwError ("fp64 pointer storage is not established on every branch: " ++ name)
    if let some dtype := choices then
      possible := (name, dtype) :: possible
  return (definite, possible)

mutual

private partial def fpFlowAfterStmts (regions : Inference.RegionDTypes)
    (flow : FPPtrFlow) (stmts : List (TSyntax `tritonStmt)) : MacroM FPPtrFlow :=
  stmts.foldlM (fpFlowAfterStmt regions) flow

private partial def fpFlowAfterStmt (regions : Inference.RegionDTypes)
    (flow : FPPtrFlow) (st : TSyntax `tritonStmt) : MacroM FPPtrFlow := do
  match st with
  | `(tritonStmt| $name:ident = $e:tritonExpr)
  | `(tritonStmt| $name:ident := $e:tritonExpr) =>
      let dtype ← fpPointerDType? regions flow.1 e
      let possible ← fpPointerDType? regions flow.2 e
      let key := name.getId.toString
      return ((key, dtype) :: flow.1.filter (fun p => p.1 != key),
        (key, possible) :: flow.2.filter (fun p => p.1 != key))
  | `(tritonStmt| if $_:tritonExpr { $ts:tritonStmt* } else { $es:tritonStmt* })
  | `(tritonStmt| tl.if $_:tritonExpr { $ts:tritonStmt* } else { $es:tritonStmt* }) =>
      let left ← fpFlowAfterStmts regions flow ts.toList
      let right ← fpFlowAfterStmts regions flow es.toList
      fpJoinFlows regions flow left right (fpAssignedNames st.raw)
  | `(tritonStmt| if $_:tritonExpr { $ts:tritonStmt* })
  | `(tritonStmt| tl.if $_:tritonExpr { $ts:tritonStmt* }) =>
      let left ← fpFlowAfterStmts regions flow ts.toList
      fpJoinFlows regions flow left flow (fpAssignedNames st.raw)
  | _ =>
      let assigned := fpAssignedNames st.raw
      return (assigned.map (·, none) ++ flow.1.filter (fun p => !(assigned.contains p.1)),
        assigned.map (·, none) ++ flow.2.filter (fun p => !(assigned.contains p.1)))

end

/-- Triton 3.7.1 rejects a `range` or `while` loop whose body leaves a pointer
to another element type in a pointer variable. It unrolls `tl.static_range`,
which may do so. -/
private def checkLoopPointers (regionDTypes : Inference.RegionDTypes) (ptrElems : Inference.PtrElems)
    (fpRegions : Inference.RegionDTypes) (fpPtrElems : FPPtrProvenance)
    (st : TSyntax `tritonStmt) : MacroM Unit := do
  let args := st.raw.getArgs
  let word (x : Syntax) : String := if x.isAtom then x.getAtomVal.trimAscii.toString else ""
  let some head := args[0]? | return
  unless ["for", "tl.for", "while"].contains (word head) do return
  let some brace := args.findIdx? fun arg => word arg == "{" | return
  if (args.extract 0 brace).any fun arg =>
      (arg.find? fun node => (word node).startsWith "tl.static_range").isSome then return
  let some block := args[brace + 1]? | return
  let body : List (TSyntax `tritonStmt) := block.getArgs.toList.map (⟨·⟩)
  let elements := body.foldl (Inference.ptrElemsAfterStmt regionDTypes) ptrElems
  -- A body whose branches disagree is reported where the branches meet.
  let storage : FPPtrProvenance ←
    try pure (← fpFlowAfterStmts fpRegions (fpPtrElems, fpPtrElems) body).1 catch _ => pure fpPtrElems
  for name in (body.flatMap fun inner => fpAssignedNames inner.raw).eraseDups do
    let x := mkIdent (Name.mkSimple name)
    let x ← `(tritonExpr| $x:ident)
    let differ (before after : Option DInfo) : Bool := match before, after with
      | some before, some after => before != after
      | _, _ => Bool.false
    if differ (Inference.rootedPtrDType regionDTypes ptrElems x) (Inference.rootedPtrDType regionDTypes elements x) ||
        differ (← fpPointerDType? fpRegions fpPtrElems x) (← fpPointerDType? fpRegions storage x) then
      Macro.throwError ("loop: `" ++ name ++ "` is a pointer to elements of one type before the loop and of another after its body; Triton rejects that")

private def fpProvenanceAfterStmt (regions : Inference.RegionDTypes)
    (pointers : FPPtrProvenance) (st : TSyntax `tritonStmt) : MacroM FPPtrProvenance := do
  return (← fpFlowAfterStmt regions (pointers, pointers) st).1

/-- Explicit wide storage provenance supplies load compute precision, independently
of the mathematical real carrier used by unannotated source kernels. -/
partial def annotateWideFloatingLoadStorage (regions : Inference.RegionDTypes)
    (pointers : FPPtrProvenance) (raw : Syntax) (allStorage : Bool := Bool.false) : MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args => do
        let args ← args.mapM (fun arg => annotateWideFloatingLoadStorage regions pointers arg allStorage)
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
    let dtype ← match ← fpPointerDType? regions pointers p with
      | some .real => `(tritonDType| tl.float64)
      | some .fp32 => `(tritonDType| tl.float32)
      | some dtype =>
          unless allStorage do return none
          match dtype with
          | .fp16 => `(tritonDType| tl.float16)
          | .bf16 => `(tritonDType| tl.bfloat16)
          | .f8e4 => `(tritonDType| tl.float8e4nv)
          | .f8e5 => `(tritonDType| tl.float8e5)
          | .int32 => `(tritonDType| tl.int32)
          | .int8 => `(tritonDType| tl.int8)
          | .int => `(tritonDType| tl.int64)
          | .nat => `(tritonDType| tl.uint64)
          | .bool => `(tritonDType| tl.int1)
          | .floatVar name =>
              let name := mkIdent (Name.mkSimple name)
              `(tritonDType| storage_dtype($name:ident))
          | _ => return none
      | _ => return none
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

/-- Annotate only unsigned-load casts at a statement's current program point.
Do not annotate whole branch bodies with pointer evidence from before them. -/
private partial def annotateMachineLoadCasts (regions : Inference.RegionDTypes)
    (pointers : Inference.PtrElems) (raw : Syntax) : MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM (annotateMachineLoadCasts regions pointers)))
    | other => pure other
  let expr : TSyntax `tritonExpr := ⟨raw⟩
  let dtype? := match expr with
    | `(tritonExpr| tl.load($_p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => some dt
    | `(tritonExpr| tl.load($_p:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => some dt
    | `(tritonExpr| tl.cast($_e:tritonExpr, $dt:tritonDType)) => some dt
    | _ => (methodCast? expr).map Prod.snd
  if let some dtype := dtype? then
    if (unsignedCastWidth? dtype).isSome || signedMachineCast dtype then
      return ← annotateFloatingLoadStorage regions pointers raw
  return raw

/-- A load inside an expression reads its region's declared integer type.
Without this a `tl.load` of `tl.uint32`, `tl.uint64`, `tl.int64` or `tl.int8`
storage used as an operand would be read through the floating channel. -/
private partial def annotateIntegerLoads (regions : Inference.RegionDTypes)
    (pointers : Inference.PtrElems) (unsignedWidth : TSyntax `tritonExpr → Option Nat)
    (raw : Syntax) : MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM (annotateIntegerLoads regions pointers unsignedWidth)))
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
      match unsignedWidth p with
      | some 8 => `(tritonDType| tl.uint8)
      | some 16 => `(tritonDType| tl.uint16)
      | some 32 => `(tritonDType| tl.uint32)
      | some _ => `(tritonDType| tl.uint64)
      | none => match Inference.pointerElementDType? regions pointers p with
        | some .nat => `(tritonDType| tl.natural_view)
        | some .int =>
            if (unsignedPointerWidth? [] (Inference.regionInt16Width? regions) p).isSome then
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
partial def rewriteFunctionalArith (stx : Syntax) : MacroM Syntax := do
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
  let propagatesAll (flag : TSyntax `tritonPropagateNanArg) : Bool :=
    flag.raw.getArgs.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "tl.PropagateNan.ALL"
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
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr, $flag:tritonPropagateNanArg)) => do
      if propagatesAll flag then
        return (← `(tritonExpr| tl.where((($a) == ($a)),
          tl.where((($b) == ($b)), tl.maximum($a, $b), ($b)), ($a)))).raw
      return (← `(tritonExpr| tl.maximum($a, $b))).raw
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr, $flag:tritonPropagateNanArg)) => do
      if propagatesAll flag then
        return (← `(tritonExpr| tl.where((($a) == ($a)),
          tl.where((($b) == ($b)), tl.minimum($a, $b), ($b)), ($a)))).raw
      return (← `(tritonExpr| tl.minimum($a, $b))).raw
  | `(tritonExpr| tl.clamp($x:tritonExpr, $lo:tritonExpr, $hi:tritonExpr, $flag:tritonPropagateNanArg)) => do
      if propagatesAll flag then
        return (← `(tritonExpr| tl.where((($x) == ($x)), tl.clamp($x, $lo, $hi), ($x)))).raw
      return (← `(tritonExpr| tl.clamp($x, $lo, $hi))).raw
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
partial def expandSwizzleBindings (stx : Syntax) : MacroM Syntax := do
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

/-- A variable that holds a tuple is one variable for each component.
`t = tl.swizzle2d(…)`, `t = tl.max(x, axis, return_indices=True)`, `t = a, b`
and `t = u` (another tuple) bind the components; `t[k]` reads one and
`a, b = t` unpacks them. The statements are read in source order, as Python
binds names; the state is each tuple variable with its length. -/
partial def expandTupleVariables (stx : Syntax) : StateT (List (String × Nat)) MacroM Syntax := do
  let sub (e : TSyntax `tritonExpr) : StateT (List (String × Nat)) MacroM (TSyntax `tritonExpr) := do
    return ⟨← expandTupleVariables e.raw⟩
  let bind (t : Ident) (n : Nat) : StateT (List (String × Nat)) MacroM (Array Ident) := do
    let name := t.getId.toString
    modify fun vars => (name, n) :: vars.filter (·.1 != name)
    return (Array.range n).map (tupleSlot name)
  let unbind (t : Ident) : StateT (List (String × Nat)) MacroM Unit :=
    modify fun vars => vars.filter (·.1 != t.getId.toString)
  let lengthOf (t : Ident) : StateT (List (String × Nat)) MacroM (Option Nat) := do
    return (← get).lookup t.getId.toString
  -- `targets = values`, component by component, all values read first.
  let parallel (targets : Array Ident) (values : Array (TSyntax `tritonExpr)) :
      StateT (List (String × Nat)) MacroM Syntax := do
    let a := targets[0]!
    let b := targets[1]!
    let more := targets.extract 2 targets.size
    let x := values[0]!
    let y := values[1]!
    let rest := values.extract 2 values.size
    return (← `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)).raw
  let readSlots (t : Ident) (n : Nat) : StateT (List (String × Nat)) MacroM (Array (TSyntax `tritonExpr)) :=
    (Array.range n).mapM fun k => do
      let slot := tupleSlot t.getId.toString k
      `(tritonExpr| $slot:ident)
  let literal (t : Ident) (values : Array (TSyntax `tritonExpr)) :
      StateT (List (String × Nat)) MacroM Syntax := do
    let values ← values.mapM sub
    parallel (← bind t values.size) values
  -- `return_indices=True`, in any of its spellings.
  let rec atomsOf (raw : Syntax) : String :=
    if raw.isAtom then raw.getAtomVal.trimAscii.toString
    else if raw.isIdent then raw.getId.toString
    else raw.getArgs.foldl (fun text arg => text ++ atomsOf arg) ""
  let returnsIndices (kwarg : TSyntax `tritonReduceKwarg) : Bool :=
    (atomsOf kwarg.raw).toLower == "return_indices=true"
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
          unless n == targets.size do
            Macro.throwErrorAt stx s!"{targets.size} names for a tuple of {n} values: Python rejects this"
          let values ← readSlots t n
          for target in targets do unbind target
          parallel targets values
      | none => Macro.throwErrorAt stx s!"`{t.getId}` is not a tuple: Triton rejects unpacking a tensor"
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
            return (← `(tritonStmt| $a:ident, $b:ident = tl.max($x $[, $kwargs:tritonReduceKwarg]*))).raw
      | `(tritonExpr| tl.min($x:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) =>
          if kwargs.any returnsIndices then
            let x ← sub x
            let slots ← bind t 2
            let (a, b) := (slots[0]!, slots[1]!)
            return (← `(tritonStmt| $a:ident, $b:ident = tl.min($x $[, $kwargs:tritonReduceKwarg]*))).raw
      | _ => pure ()
      let value ← sub value
      unbind t
      return (← `(tritonStmt| $t:ident = $value:tritonExpr)).raw
  | _ =>
  let component (x : TSyntax `tritonExpr) (index : Nat → Option Nat) :
      StateT (List (String × Nat)) MacroM (Option Syntax) := do
    let `(tritonExpr| $t:ident) := x | return none
    let some n := ← lengthOf t | return none
    let some k := index n |
      Macro.throwErrorAt stx s!"index out of range for the tuple `{t.getId}` of {n} values"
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
      if (← lengthOf t).isSome then
        Macro.throwErrorAt stx s!"the tuple `{t.getId}` used as a value: read a component with `{t.getId}[0]` or unpack it"
  | _ => pure ()
  match stx with
  | .node info kind args =>
      let mut out : Array Syntax := #[]
      for arg in args do
        out := out.push (← expandTupleVariables arg)
      return .node info kind out
  | other => return other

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
def descriptorCreation? (st : Syntax) :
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
        stmts := stmts.push (← `(tritonStmt| $t:ident = tl.to_tensor($stride).to(tl.int64))).raw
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
and in source order. -/
partial def expandDescriptorForms (stx : Syntax) : StateT (Array DescriptorInfo) MacroM Syntax := do
  match stx with
  | .node info kind args =>
      let mut out : Array Syntax := #[]
      for arg in args do
        match ← descriptorCreation? arg with
        | some stmts => out := out ++ stmts
        | none => out := out.push (← descriptorUse (← expandDescriptorForms arg))
      return .node info kind out
  | other => return other

/-- Signed-use propagation must not turn arithmetic on an already typed
floating register into integer arithmetic merely because its other operand
is an invocation integer. -/
private partial def hasFloatingRegister (env : Env) (raw : Syntax) : Bool :=
  if raw.isIdent then
    env.any (fun entry =>
      (entry.1 == raw.getId.toString || entry.1 == raw.getId.eraseMacroScopes.toString) &&
      match entry.2.1 with
      | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => Bool.true
      | _ => Bool.false)
  else raw.getArgs.any (hasFloatingRegister env)

/-- `tl.region` declarations of concrete element types, with the declared type. -/
private partial def declaredRegionTypes (raw : Syntax) : List (String × TSyntax `tritonDType) :=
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

/-- `X - e` for a declared region `X`. A bare name on the left of `-` is
otherwise read as a number, so the declaration decides: the name is written
as the pointer `X + 0`, and the subtraction is then the pointer subtraction,
which keeps the signed offset. -/
private partial def markDeclaredRegionSubtraction
    (regions : List (String × TSyntax `tritonDType)) (raw : Syntax) : MacroM Syntax := do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM (markDeclaredRegionSubtraction regions)))
    | other => pure other
  let rec isRegion (e : TSyntax `tritonExpr) : Bool :=
    match e with
    | `(tritonExpr| $r:ident) => regions.any (fun entry => entry.1 == r.getId.toString)
    | `(tritonExpr| ($inner:tritonExpr)) => isRegion inner
    | _ => Bool.false
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) =>
      if isRegion a then
        return (← `(tritonExpr| ($a:tritonExpr + 0) - $b:tritonExpr)).raw
      else return raw
  | _ => return raw

/-- The region a load reads when its pointer is a declared region plus or minus
offsets. -/
private partial def loadRegionRoot? (e : TSyntax `tritonExpr) : Option String :=
  match e with
  | `(tritonExpr| $r:ident) => some r.getId.toString
  | `(tritonExpr| ($inner:tritonExpr)) => loadRegionRoot? inner
  | `(tritonExpr| $a:tritonExpr + $_:tritonExpr) => loadRegionRoot? a
  | `(tritonExpr| $a:tritonExpr - $_:tritonExpr) => loadRegionRoot? a
  | _ => none

/-- A load of a region declared with a concrete element type gets that type as a
generated `dtype=` before any inference pass reads the body. Several passes read
only such an annotation: the ones that decide whether index arithmetic is signed,
the fp32 compute annotation of mixed arithmetic, and the storage type of a load
inside `tl.cast`. A declared region therefore gives the same kernel as the former
source spelling with `dtype=`. The
generated keyword has no source position and is not rejected. -/
private partial def annotateDeclaredRegionLoads
    (regions : List (String × TSyntax `tritonDType)) (raw : Syntax) : MacroM Syntax := do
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

mutual

/-- In Triton 3.7.1 a load's element type is the pointer's element type;
`tl.load` and `tl.store` have no `dtype` parameter, so a `dtype=` written in
the source is rejected (`rejectDTypeKeyword`). This runs on the source before
the annotation passes add their own `dtype=`, which the later comparison
against a declared floating region type still checks. -/
private partial def checkExplicitLoadDTypes (regions : Inference.RegionDTypes)
    (pointers : Inference.PtrElems) (fpRegions : Inference.RegionDTypes)
    (fpPointers : FPPtrProvenance) (raw : Syntax) (root : Bool := Bool.true) : MacroM Unit := do
  -- A nested statement (a loop or branch body) is checked when it is expanded,
  -- against the pointer bindings in force there.
  if !root && (raw.getKind.toString.splitOn "tritonStmt").length > 1 then return
  for arg in raw.getArgs do
    checkExplicitLoadDTypes regions pointers fpRegions fpPointers arg (root := Bool.false)
  -- Only floating element types are compared: integer `dtype=` tags also
  -- name raw-byte storage (for example int8 bytes under an fp8 bitcast), a
  -- DSL convention that does not map one-to-one onto region tags.
  let floating := [DInfo.real, .fp32, .fp16, .bf16, .f8e4, .f8e5]
  let compare (given declared : DInfo) : MacroM Unit := do
    if floating.contains given && floating.contains declared then
        unless given == declared do
          Macro.throwErrorAt raw "tl.load: `dtype=` differs from the region's declared element type; Triton loads the pointer's element type"
  let check (p : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg) : MacroM Unit := do
    let some declared := Inference.pointerElementDType? regions pointers p | return
    -- An untyped `RegionName` is the real carrier, not declared fp64 storage.
    if declared == .real && (← fpPointerDType? fpRegions fpPointers p) != some .real then return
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


/-- `v, i = tl.min(e, axis, return_indices=True)`. Triton 3.7.1
(`standard.min`) promotes bf16 to fp32 and then reduces the value and its
index together, keeping the leftmost index on ties. In the exact model that
pair is the ordinary minimum and the smallest-index argmin along the same
axis, so this lowers to `tl.min(e, axis=N)` and `tl.argmin(e, axis=N)`.
Triton keeps an fp16 or 8-bit floating operand narrow in this branch, which
the index-carrying minimum does not model yet, so those are rejected. -/
partial def expandMinReturnIndices (env : Env) (valueName indexName : TSyntax `ident)
    (e : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonReduceKwarg) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let original ← expandExpr env e
  let e ← if original.dtype == .bf16 then `(tritonExpr| ($e:tritonExpr).to(tl.float32))
    else pure e
  match original.dtype with
  | .real | .bf16 => pure ()
  | .fp16 | .f8e4 | .f8e5 =>
      Macro.throwError ("tl.min return_indices: Triton 3.7.1 keeps this operand in its own " ++
        "narrow type, which is not modeled; convert it with .to(tl.float32)")
  | _ => Macro.throwError "tl.min return_indices: unsupported or unspecialized storage dtype"
  let dims := match original.shape with | .dims ds => ds
  let axisIdx ← parseMaxReturnIndicesKwargs dims kwargs "tl.min"
  let axisLit : TSyntax `num := ⟨Syntax.mkNumLit (toString axisIdx)⟩
  let value ← expandExpr env (← `(tritonExpr| tl.min($e:tritonExpr, axis = $axisLit:num)))
  let index ← expandExpr env (← `(tritonExpr| tl.argmin($e:tritonExpr, axis = $axisLit:num)))
  let valueLit ← identAsStr valueName
  let indexLit ← identAsStr indexName
  let vdt ← value.dtype.term
  let vsh ← value.shape.term
  let idt ← index.dtype.term
  let ish ← index.shape.term
  let valueExpr ← match value.computeTerm with
    | some x => pure x
    | none => `(ComputeExpr.alg $value.term)
  let indexExpr ← match index.computeTerm with
    | some x => pure x
    | none => `(ComputeExpr.alg $index.term)
  let entries (n : TSyntax `ident) (o : EOut) : Env :=
    [(n.getId.eraseMacroScopes.toString, o.dtype, o.shape, o.computeDType?),
     (n.getId.getString!, o.dtype, o.shape, o.computeDType?),
     (n.getId.toString, o.dtype, o.shape, o.computeDType?)]
  let env' := entries indexName index ++ entries valueName value ++ env
  pure (← `(Stmt.ifThen (Op.constBool Bool.true)
            [Stmt.assign $vdt $vsh $valueLit $value.term, Stmt.assign $idt $ish $indexLit $index.term]),
    ← `(ComputeStmt.ifThen (Op.constBool Bool.true)
            [ComputeStmt.assign $vdt $vsh $valueLit $valueExpr,
             ComputeStmt.assign $idt $ish $indexLit $indexExpr]),
    env', value.computeTerm.isSome || index.computeTerm.isSome)

partial def expandStmt (env : Env) (pinned intPinned : List String)
    (regionDTypes : Inference.RegionDTypes) (ptrElems : Inference.PtrElems)
    (fpSource : FPSourceContext) (fpPtrElems : FPPtrProvenance)
    (facts : StaticBoolFacts) (stx : TSyntax `tritonStmt) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  checkExplicitLoadDTypes regionDTypes ptrElems fpSource.regions fpPtrElems stx.raw
  let annotate (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
    checkExplicitLoadDTypes regionDTypes ptrElems fpSource.regions fpPtrElems e.raw
    let raw ← annotateIntegerCastTargets env regionDTypes ptrElems e.raw
    let raw ← annotatePointerElementCasts fpSource.regions fpSource.legacyPointerCasts fpPtrElems env raw
    let raw ← if fpSource.callSignature then
        annotateWideFloatingLoadStorage fpSource.regions fpPtrElems raw Bool.true
      else pure raw
    let raw ← annotateMachineLoadCasts regionDTypes ptrElems raw
    let raw ← annotateFloatingLoadStorage regionDTypes ptrElems raw
    return ⟨← annotateIntegerLoads regionDTypes ptrElems
      (unsignedPointerWidth? env (Inference.regionUnsignedWidth? regionDTypes)) raw⟩
  let expandExpr (env : Env) (e : TSyntax `tritonExpr) : MacroM EOut := do
    expandExpr env (← annotate e)
  let expandBoolCondition (env : Env) (e : TSyntax `tritonExpr) : MacroM EOut := do
    expandBoolCondition env (← annotate e)
  let expandNatExpectedExpr (env : Env) (e : TSyntax `tritonExpr) : MacroM EOut := do
    withRef e <| expandNatExpectedExpr env (← annotate e)
  let expandIntExpectedExpr (env : Env) (e : TSyntax `tritonExpr) : MacroM EOut := do
    expandIntExpectedExpr env (← annotate e)
  -- An earlier signed ABI binding must not override a later unsigned cast.
  -- Consult the most recent register binding before the flow-insensitive pins
  -- or older shadowed entries select a signed loop counter.
  let signedNames := (intPinned ++ env.filterMap (fun entry =>
    if entry.2.1 == DInfo.int || entry.2.1 == DInfo.int8 ||
        entry.2.1 == DInfo.int32 then some entry.1 else none)).filter fun name =>
      match env.find? (fun entry => entry.1 == name) with
      | some current => current.2.1 != DInfo.nat
      | none => Bool.true
  -- A bound written with a difference of int32 values may be negative, and
  -- then the loop runs no iteration: it is the signed loop.
  let rec differenceBound (value : TSyntax `tritonExpr) : Bool :=
    match value with
    | `(tritonExpr| ($inner:tritonExpr)) => differenceBound inner
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => differenceBound a || differenceBound b
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => differenceBound a || differenceBound b
    | `(tritonExpr| $a:num - $b:num) => a.getNat < b.getNat
    | `(tritonExpr| $_:tritonExpr - $_:tritonExpr) => (arithUnsignedWidth? env value).isNone
    | _ => Bool.false
  let signedBounds (start stop : TSyntax `tritonExpr) : MacroM Bool := do
    if signedRangeBound signedNames start || signedRangeBound signedNames stop ||
        differenceBound start || differenceBound stop then return Bool.true
    -- A bound that is a computed int32 value is signed.
    let signed (bound : TSyntax `tritonExpr) : MacroM Bool :=
      try pure ((← expandExpr env bound).forgetStorageWidth.dtype == DInfo.int) catch _ => pure Bool.false
    return (← signed start) || (← signed stop)
  -- Triton gives the index of a `range` loop the promoted type of its bounds
  -- (`integer_promote_impl` over start, stop and step, each made a tensor
  -- first, so a Python integer counts as int32): uint64 bounds give a uint64
  -- index, whose arithmetic wraps at 64 bits, and an int64 bound gives an
  -- int64 index.
  let markRangeIndex (bounds : List (TSyntax `tritonExpr)) (indexEnv : Env) : Env :=
    let unsignedWidth := Inference.regionUnsignedWidth? regionDTypes
    let signedWidth := Inference.regionSignedWidth? regionDTypes
    let typeOf (e : TSyntax `tritonExpr) : Option Nat × Nat :=
      (unsignedWidthIn env unsignedWidth e, (signedWidthIn env signedWidth e).getD 32)
    let join (a b : Option Nat × Nat) : Option Nat × Nat :=
      let signedOf (t : Option Nat × Nat) : Nat := if t.1.isSome then 0 else t.2
      (joinUnsignedWidth a.1 b.1 Bool.false Bool.false (some a.2) (some b.2),
        max (signedOf a) (signedOf b))
    match bounds.map typeOf with
    | [] => markTensorIndex indexEnv
    | first :: rest =>
        match rest.foldl join first with
        | (some width, _) => markUnsigned width indexEnv
        | (none, width) => markWideIndex (width == 64) (markTensorIndex indexEnv)
  -- Three int8 or three int16 tensors give an index of that type.
  let rejectNarrowIndex (bounds : List (TSyntax `tritonExpr)) : MacroM Unit := do
    let widths := bounds.map fun bound =>
      signedWidthIn env (Inference.regionSignedWidth? regionDTypes) bound
    if widths.all (·.any (· < 32)) then
      Macro.throwErrorAt stx "range: with three int8 or int16 tensors Triton gives the index \
        that narrow type, which is not modeled; convert a bound with .to(tl.int32)"
  -- The two paths of an `if`. When the condition is a runtime value, a
  -- variable that is a natural int32 value on one path and a signed int32
  -- value on the other is int32 on both in Triton: the natural assignment is
  -- converted, and a variable that only one path assigns is converted
  -- before the `if` (`expandStmts` does that on `branchSignedCarryPrefix`).
  let expandIfBranches (cond : TSyntax `tritonExpr) (thenList elseList : List (TSyntax `tritonStmt)) :
      MacroM ((Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) ×
        (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool)) := do
    let expandBranches (thenList elseList : List (TSyntax `tritonStmt)) := do
      let thenResult ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems
        (withStaticBool env facts cond Bool.true) thenList
      let elseResult ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems
        (withStaticBool env facts cond Bool.false) elseList
      pure (thenResult, elseResult)
    let mut branches ← expandBranches thenList elseList
    if !staticBoolCond? env cond then
      let thenNames := naturalBesideSignedNames env branches.1.2.2.1 branches.2.2.2.1
      let elseNames := naturalBesideSignedNames env branches.2.2.2.1 branches.1.2.2.1
      if !thenNames.isEmpty || !elseNames.isEmpty then
        branches ← expandBranches (← convertAssignmentsToInt32 thenNames thenList)
          (← convertAssignmentsToInt32 elseNames elseList)
      if let some name := branchSignedCarry? env branches.1.2.2.1 branches.2.2.2.1 then
        throw (Macro.Exception.error Syntax.missing (branchSignedCarryPrefix ++ name))
    pure branches
  -- The variables after the two paths of an `if`.
  let joinBranches (ctx : String) (cond : TSyntax `tritonExpr) (thenList elseList : List (TSyntax `tritonStmt))
      (thenEnv elseEnv : Env) : MacroM Env := do
    if staticBoolCond? env cond then return mergeStaticBranchEnv env thenEnv elseEnv
    let constant := compileTimeConstant env cond
    let returns := (thenList ++ elseList).any (Returns.ends ·.raw)
    let (firstLeaves, secondLeaves) := (← Returns.leaves thenList, ← Returns.leaves elseList)
    if constant && returns then
      -- Triton compiles one of the paths, and only one that goes on is of use.
      if firstLeaves then return elseEnv
      if secondLeaves then return thenEnv
    let joined ← joinRuntimeBranchEnv ctx env thenEnv elseEnv constant
    if constant then return joined
    let value := BlockPointers.pointerValue env
    let here ← if returns then BlockPointers.lostAfterReturn value thenList elseList firstLeaves secondLeaves
      else pure (BlockPointers.lostAfter value thenList elseList)
    let names := here.map (·.toString) ++
      (joined.map (·.1)).filter fun name => (!firstLeaves && envIsLostBlockPointer thenEnv name) ||
        (!secondLeaves && envIsLostBlockPointer elseEnv name)
    return names.eraseDups.foldl (init := joined) fun joined name =>
      if joined.any fun entry => entry.1 == name && entry.2.1 == .blockPtr then markLostBlockPointer joined name
      else joined
  -- `tensorStep`: the step is a signed tensor, whose sign is known only when
  -- the kernel runs. Triton 3.7.1 emits the loop `for (i = start; i < stop;
  -- i += step)` for it, whatever its sign: nothing runs when `start >= stop`,
  -- and otherwise a step of zero or below never reaches `stop`. So the loop
  -- stands under `if start < stop`, and a step that is not positive has no
  -- value there (it is the step 0 of `forRangeInt`).
  -- A step that is a tensor: not a Python integer (a written integer, a
  -- constant of the kernel, arithmetic on these).
  let tensorRangeStep (step : TSyntax `tritonExpr) : Bool := !pythonIntegerSyntax env step
  let expandSignedRange (i : Ident) (start stop stride : TSyntax `tritonExpr)
      (stmts : TSyntaxArray `tritonStmt) (tensorStep : Bool := Bool.false) :
      MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    let nameLit ← identAsStr i
    let start' ← expandIntExpectedExpr env start
    let stop' ← expandIntExpectedExpr env stop
    -- A step written as a positive constant in a signed type needs no guard.
    let positiveConstant := match stride with
      | `(tritonExpr| tl.cast($value:tritonExpr, $_:tritonDType)) =>
          match value with
          | `(tritonExpr| $_:num) | `(tritonExpr| $($_:term)) => Bool.true
          | _ => Bool.false
      | _ => Bool.false
    let tensorStep := tensorStep && !positiveConstant
    let stride' ← match stride with
      | `(tritonExpr| tl.cast($value:tritonExpr, $dtype:tritonDType)) => do
        let number := match value with
          | `(tritonExpr| $n:num) => some n.getNat
          | `(tritonExpr| $($value:term)) => rangeStepNumeral? value.raw
          | _ => none
        match signedCastWidth? dtype,number with
        | some width,some n =>
          unless 0 < n && n < 2^(width-1) do
            Macro.throwErrorAt stride "signed range requires a positive representable constant step"
          let integer ← expandIntExpectedExpr env stride
          pure ⟨← `(Op.castIntToNat $integer.term),.nat,integer.shape,none,none⟩
        | _,_ => expandNatExpectedExpr env stride
      | _ =>
        if tensorStep then
          let integer ← expandIntExpectedExpr env stride
          pure ⟨← `(Op.castIntToNat $integer.term),.nat,integer.shape,none,none⟩
        else expandNatExpectedExpr env stride
    ensureShape SInfo.scalar start'.shape "signed range start"
    ensureShape SInfo.scalar stop'.shape "signed range stop"
    ensureShape SInfo.scalar stride'.shape "signed range stride"
    let bodyEnv := (i.getId.toString, DInfo.int, SInfo.scalar, none) :: env
    -- Triton gives the index the promoted type of the bounds: int64 when one
    -- is int64, int32 when every bound is int32 or narrower or a Python integer.
    let boundWidths := [start, stop, stride].map fun bound =>
      (signedWidthIn env (Inference.regionSignedWidth? regionDTypes) bound,
        pythonIntegerSyntax env bound)
    let bodyEnv :=
      if boundWidths.any (·.1 == some 64) then markSigned 64 bodyEnv else markSigned 32 bodyEnv
    let (algBody, computeBody, loopExitEnv, bodyHasCompute) ←
      expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
    checkLoopCarried bodyEnv loopExitEnv
    if tensorStep then
      let nonEmpty ← `(Op.lt ComparableDType.int Broadcast.nil $start'.term $stop'.term)
      return (← `(Stmt.ifThen $nonEmpty
            [Stmt.forRangeInt $nameLit $start'.term $stop'.term $stride'.term [$algBody,*]]),
        ← `(ComputeStmt.ifThen $nonEmpty
            [ComputeStmt.forRangeInt $nameLit $start'.term $stop'.term $stride'.term [$computeBody,*]]),
        env, bodyHasCompute)
    pure (← `(Stmt.forRangeInt $nameLit $start'.term $stop'.term $stride'.term [$algBody,*]),
      ← `(ComputeStmt.forRangeInt $nameLit $start'.term $stop'.term $stride'.term [$computeBody,*]),
      env, bodyHasCompute)
  -- `range(start, stop, -step)`: the index counts down from `start` while it
  -- is above `stop`. `negatedStop` says the stop was written `-stop`.
  let expandReverseRange (i : Ident) (start stop step : TSyntax `tritonExpr) (negatedStop : Bool)
      (stmts : TSyntaxArray `tritonStmt) :
      MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    let nameLit ← identAsStr i
    let name := i.getId.toString
    let revName := "__rev_" ++ name
    let revNameLit : TSyntax `term := Syntax.mkStrLit revName
    let start' ← expandIntExpectedExpr env start
    let stop' ← expandIntExpectedExpr env stop
    let step' ← expandNatExpectedExpr env step
    ensureShape SInfo.scalar start'.shape "reverse range start"
    ensureShape SInfo.scalar stop'.shape "reverse range stop"
    ensureShape SInfo.scalar step'.shape "reverse range step"
    -- Triton gives the index the promoted type of the bounds.
    let wide := [start, stop, step].any fun bound =>
      signedWidthIn env (Inference.regionSignedWidth? regionDTypes) bound == some 64
    let bodyEnv := markSigned (if wide then 64 else 32)
      ((name, DInfo.int, SInfo.scalar, none) ::
        (revName, DInfo.int, SInfo.scalar, none) :: env)
    let (algBody, computeBody, loopExitEnv, bodyHasCompute) ←
      expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
      (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
    checkLoopCarried bodyEnv loopExitEnv
    -- Mirror the signed interval: j = -i runs from -start to -stop.
    -- The interpreter captures all bounds once, including for an empty loop.
    let zero ← `(Op.constInt 0)
    let lower ← `(Op.sub NumericDType.int Broadcast.nil $zero $start'.term)
    -- The mirrored stop: the written `-stop` itself, or the negation of a
    -- stop written without a sign.
    let upper ← if negatedStop then pure stop'.term
      else `(Op.sub NumericDType.int Broadcast.nil $zero $stop'.term)
    let revRef ← `(Op.ref TileDType.int [] $revNameLit)
    let idxTerm ← `(Op.sub NumericDType.int Broadcast.nil $zero $revRef)
    let idxAssign ← `(Stmt.assign TileDType.int [] $nameLit $idxTerm)
    let computeIdxAssign ←
      `(ComputeStmt.assign TileDType.int [] $nameLit (ComputeExpr.alg $idxTerm))
    let loop ← `(Stmt.forRangeInt $revNameLit $lower $upper $step'.term [$idxAssign, $algBody,*])
    let computeLoop ← `(ComputeStmt.forRangeInt $revNameLit $lower $upper $step'.term
            [$computeIdxAssign, $computeBody,*])
    pure (loop, computeLoop, env, bodyHasCompute)
  -- `sem` and `scope` choose the memory ordering and do not change a value.
  -- Triton 3.7.1 gives `tl.atomic_cas` no `mask`. `tl.atomic_xchg` has one.
  -- The value it returns on a masked-off lane is read from shared memory
  -- that lane never wrote, so it is not defined: `Stmt.atomicRMW` draws it
  -- from the state's unspecified-value oracle, as a masked load without
  -- `other` does.
  let atomicKwargs (op : String) (kwargs : TSyntaxArray `tritonMemKwarg) :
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
          unless isNoneMask value do mask := some value
      | _ => Macro.throwError (op ++ ": the keywords are `mask`, `sem` and `scope`")
    return mask
  -- The atomics kept as opaque markers take `mask`, `sem` and `scope`; Triton
  -- rejects any other keyword.
  -- Whether an atomic on `p` acts on fp32 or declared fp64 storage, where a
  -- Python float operand is an fp32 constant first.
  let atomicFP32Literal (p : TSyntax `tritonExpr) : MacroM Bool := do
    let elem? ← match ← expandStaticPtrExpr env p with
      | some sp =>
          match regionTermName sp.region with
          | some name => pure (Inference.lookupRegionDType regionDTypes name)
          | none => pure none
      | none => pure (Inference.pointerElementDType? regionDTypes ptrElems p)
    if elem? == some .fp32 then return Bool.true
    return (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real
  let expandAtomicRMWCore (opName : String) (opTerm : TSyntax `term)
      (dest : Option Ident) (p input : TSyntax `tritonExpr)
      (extraInput : Option (TSyntax `tritonExpr))
      (mask : Option (TSyntax `tritonExpr) := none) :
      MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    let mask' ← match mask with
      | none => pure none
      | some m => do
          let m' ← expandExpr env m
          ensureDType .bool m'.dtype (opName ++ " mask")
          pure (some m')
    -- On fp32 or fp64 storage a float literal operand is the fp32 constant.
    let fp32Literal ← atomicFP32Literal p
    let round (e : EOut) : MacroM EOut := if fp32Literal then literalThroughFP32 e else pure e
    -- An RMW's returned value comes from memory, not from its input operand.
    -- Operand storage provenance must not become provenance of that result.
    let input' ← round (← expandExpr env input).forgetStorageWidth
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
          let e ← round (← expandExpr env extra).forgetStorageWidth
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
      let alg ←
        `(Stmt.atomicRMW $opTerm $dt $sh $memTerm $inputTerm $extraAlgTerm
            $maskTerm $destTerm)
      let compute ←
        `(ComputeStmt.atomicRMW $opTerm $dt $sh $memTerm
            (ComputeExpr.alg $inputTerm) $extraComputeTerm $maskTerm $destTerm)
      let nextEnv :=
        match dest with
        | none => env
        | some ident => (ident.getId.toString, input'.dtype, targetShape, none) :: env
      pure (alg, compute, nextEnv, Bool.false)
    match ← expandStaticPtrExpr env p with
    | some sp =>
        mkTerms (fun mask? => do
          let off ← accessOffsetTerm sp.offset mask?
          `(MemAccess.region $sp.region $off)) sp.shape
    | none =>
        let p' ← expandExpr env p
        ensureDType .ptr p'.dtype (opName ++ " pointer")
        mkTerms (fun _ => `(MemAccess.ptr $p'.term)) p'.shape
  -- A store through a region declared `tl.float64`, named directly.
  let float64Pointer (p : TSyntax `tritonExpr) : MacroM Bool := do
    match ← expandStaticPtrExpr env p with
    | some sp =>
        match regionTermName sp.region with
        | some name => pure (Inference.regionIsFloat64 regionDTypes name)
        | none => pure Bool.false
    | none => pure Bool.false
  let pointerDTypeHint (p : TSyntax `tritonExpr) : MacroM (Option DInfo) := do
    match ← expandStaticPtrExpr env p with
    | some sp =>
        match regionTermName sp.region with
        | some name => pure (Inference.lookupRegionDType regionDTypes name)
        | none => pure none
    | none =>
        pure (Inference.pointerElementDType? regionDTypes ptrElems p)
  -- Triton 3.7.1 converts a stored value to the element type of the pointer.
  -- Into an unsigned region a wider unsigned value is truncated and an
  -- integer literal keeps its low bits: 300 stored into uint8 is 44, -1 is 255.
  let unsignedStoredValue (p v : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
    let some width := unsignedPointerWidth? env (Inference.regionUnsignedWidth? regionDTypes) p |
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
    match unsignedWidthIn env (Inference.regionUnsignedWidth? regionDTypes) v with
    | some source =>
        if source > width then `(tritonExpr| tl.cast($v:tritonExpr, $target:tritonDType))
        else pure v
    | none =>
        -- A floating value is converted to the region's own unsigned type,
        -- not to uint32: only values that fit it have a result.
        if width == 32 then return v
        let v' ← expandExpr env v
        if [DInfo.real, .fp32, .bf16, .fp16, .f8e4, .f8e5].contains v'.dtype then
          `(tritonExpr| tl.cast($v:tritonExpr, $target:tritonDType))
        else pure v
  -- A `tl.int1` region is a region of bytes. Triton 3.7.1 stores the value
  -- converted to int8 and a load reads "the byte is not zero": the int32
  -- value 256 stored there reads back False, and the fp32 value 0.5 too.
  let boolStoredValue (hint : Option DInfo) (v : TSyntax `tritonExpr) :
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
    let v' ← expandExpr env v
    if v'.dtype == .bool then pure v
    else if v'.dtype == .nat then `(tritonExpr| tl.cast($v:tritonExpr, tl.uint8) != 0)
    else if [DInfo.int, .int8, .int32].contains v'.dtype then
      `(tritonExpr| tl.cast($v:tritonExpr, tl.int8) != 0)
    else if [DInfo.real, .fp32, .bf16, .fp16, .f8e4, .f8e5].contains v'.dtype then
      `(tritonExpr| tl.cast($v:tritonExpr, tl.int8) != 0)
    else pure v
  -- The operand of an atomic, as Triton 3.7.1 types it. The operand is
  -- converted to the pointer's element type. Atomics exist for fp32, fp64 and
  -- the 32-bit and 64-bit integers; `tl.atomic_add` also for fp16 and bf16.
  -- Triton rejects every other element type.
  let atomicOperand (op : String) (p v : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
    let width? := unsignedPointerWidth? env (Inference.regionUnsignedWidth? regionDTypes) p
    if width? == some 8 || width? == some 16 ||
        (unsignedPointerWidth? [] (Inference.regionInt16Width? regionDTypes) p).isSome then
      Macro.throwError (op ++ ": an 8-bit or 16-bit integer element type: Triton rejects this")
    let some elem ← pointerDTypeHint p | return v
    if elem == .int8 || elem == .bool then
      Macro.throwError (op ++ ": an int8 or Bool element type: Triton rejects this")
    let narrow := [DInfo.bf16, .fp16, .f8e4, .f8e5].contains elem
    if narrow && op != "tl.atomic_add" then
      Macro.throwError (op ++ ": a bf16, fp16 or 8-bit floating element type: Triton rejects this (only tl.atomic_add accepts bf16 and fp16)")
    if op == "tl.atomic_cas" then
      -- Triton 3.7.1 converts neither operand of tl.atomic_cas: the comparand
      -- and the new value must already have the pointer's element type and
      -- shape, or the compiler rejects the kernel.
      let p' ← expandExpr env p
      let v' ← expandExpr env v
      unless v'.shape.sameLengths p'.shape do
        Macro.throwError (op ++ ": an operand whose shape differs from the pointer's: Triton neither broadcasts nor converts the operands of tl.atomic_cas")
      -- The operand's own Triton type. A written integer is the first of
      -- int32, uint32, int64 and uint64 that holds it; a written float is
      -- fp32; an index value (`tl.program_id`, `tl.arange`) is int32.
      let integer? : Option (Bool × Nat) :=
        match (integerTypeIn env none (Inference.regionSignedWidth? regionDTypes)
            (Inference.regionUnsignedWidth? regionDTypes) v).map (IntegerType.asTensor v) with
        | some (IntegerType.tensor signed width) => some (signed, width)
        | _ => none
      let rec floatLiteral : TSyntax `tritonExpr → Bool
        | `(tritonExpr| $_:scientific) => Bool.true
        | `(tritonExpr| -$e:tritonExpr) | `(tritonExpr| ($e:tritonExpr)) => floatLiteral e
        | _ => Bool.false
      let written := (integerLiteral? v).isSome
      let integral := [DInfo.int, .int32, .nat].contains v'.dtype || written
      let floatWidth ← floatSourceWidth? v'
      let same : Bool := match elem with
        | .int32 => integral && integer? == some (Bool.true, 32)
        | .int => integral && integer? == some (Bool.true, 64)
        | .nat => integral && width?.isSome && integer? == width?.map (fun w => (Bool.false, w))
        | .fp32 => floatWidth == some 32 || floatLiteral v
        | .real => floatWidth == some 64
        | other => v'.dtype == other
      unless same do
        Macro.throwError (op ++ ": an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas")
      -- The operand already has the element type. The model carries a
      -- written integer and an index value differently from a loaded one, so
      -- both operands are put on the carrier of the element type.
      if elem == .int32 && !(v'.dtype == .int || v'.dtype == .int32) then
        return ← `(tritonExpr| tl.cast($v:tritonExpr, tl.int32))
      if elem == .int && v'.dtype != .int then
        return ← `(tritonExpr| tl.cast($v:tritonExpr, tl.int64))
      return v
    if width?.isSome then return ← unsignedStoredValue p v
    let v' ← expandExpr env v
    let integer := [DInfo.int, .int8, .int32, .nat, .bool].contains v'.dtype
    let floating := [DInfo.real, .fp32, .bf16, .fp16, .f8e4, .f8e5].contains v'.dtype
    match elem with
    | .bf16 => if v'.dtype == .bf16 then pure v else `(tritonExpr| ($v:tritonExpr).to(tl.bfloat16))
    | .fp16 => if v'.dtype == .fp16 then pure v else `(tritonExpr| ($v:tritonExpr).to(tl.float16))
    | .fp32 =>
        if integer || v'.dtype == .bf16 || v'.dtype == .fp16 then `(tritonExpr| ($v:tritonExpr).to(tl.float32))
        else pure v
    -- A region declared fp64: the operand becomes fp64, exactly for a float.
    | .real =>
        let wide : TSyntax `tritonDType ←
          if ← float64Pointer p then `(tritonDType| tl.float64) else `(tritonDType| tl.float32)
        if integer || v'.dtype == .bf16 || v'.dtype == .fp16 then `(tritonExpr| ($v:tritonExpr).to($wide:tritonDType))
        else pure v
    | .int32 =>
        let v ← wrapIntegerLiteral 32 v
        if floating then `(tritonExpr| ($v:tritonExpr).to(tl.int32))
        else
          -- Triton converts the operand to the element type: a wider integer
          -- is truncated, an unsigned one of the same width reinterpreted,
          -- and a Python integer outside the range keeps its low bits.
          let signed? := signedWidthIn env (Inference.regionSignedWidth? regionDTypes) v
          let unsigned? := unsignedWidthIn env (Inference.regionUnsignedWidth? regionDTypes) v
          let narrows : Bool := match signed?, unsigned? with
            | some source, _ => decide (32 < source)
            | none, some source => decide (32 ≤ source)
            | none, none => Bool.false
          if narrows then `(tritonExpr| tl.cast($v:tritonExpr, tl.int32))
          else pure v
    | .int => if floating then `(tritonExpr| ($v:tritonExpr).to(tl.int64)) else pure v
    | _ => pure v
  -- The operand of a returning atomic, converted. One computed from a
  -- variable is not expanded here: the statement loop assigns it to a
  -- variable first and gives the atomic that variable, so the operand is
  -- evaluated at the precision and integer width of the model. The request
  -- reaches the loop as an error that carries the converted operand.
  let heldOperand (op : String) (place : Nat) (p v : TSyntax `tritonExpr) :
      MacroM (TSyntax `tritonExpr) := do
    -- The address likewise: a pointer that is not a variable, or a region
    -- with a variable or constant offset, is assigned to a variable first.
    let pointerHeld ← match ← expandStaticPtrExpr env p with
      | some sp => pure (match sp.offset with
          | `(Op.ref $_ $_ $_) => Bool.true
          | `(Op.constNat $_) => Bool.true
          | _ => Bool.false)
      | none => pure Bool.false
    unless pointerHeld || p.raw[0].isIdent do
      throw (Macro.Exception.error p.raw atomicPointerPrefix)
    let converted ← atomicOperand op p v
    let alreadyHeld := v.raw[0].isIdent &&
      v.raw[0].getId.toString.startsWith atomicOperandPrefix
    let mut namesRead := 0
    for node in converted.raw.topDown do
      if node.isIdent then namesRead := namesRead + 1
    if namesRead > 0 && !converted.raw[0].isIdent && !alreadyHeld then
      throw (Macro.Exception.error converted.raw (atomicOperandPrefix ++ toString place))
    pure converted
  -- `tl.atomic_max`, `min`, `and`, `or` and `xor`: the cell is combined with
  -- the operand, and the value returned is the one the cell held.
  let expandCombiningAtomic (op : String) (opTerm : TSyntax `term) (bitwise : Bool)
      (dest : Option Ident) (p v : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg) :
      MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    let mask ← atomicKwargs op kwargs
    let v ← heldOperand op 3 p v
    if bitwise then
      let operand := (← expandExpr env v).forgetStorageWidth
      unless operand.dtype == DInfo.int || operand.dtype == DInfo.nat do
        Macro.throwError (op ++ ": a floating element type: Triton combines the bit patterns of the floats, which the DSL does not model")
    expandAtomicRMWCore op opTerm dest p v none mask
  -- A value read by assignment from a region declared `tl.uint32` is recorded
  -- as unsigned 32-bit in the environment.
  let markUnsignedLoad (p : TSyntax `tritonExpr)
      (out : TSyntax `term × TSyntax `term × Env × Bool) :
      MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    if let some width := unsignedPointerWidth? env (Inference.regionUnsignedWidth? regionDTypes) p then
      return (out.1, out.2.1, markUnsigned width out.2.2.1, out.2.2.2)
    match ← expandStaticPtrExpr env p with
    | some sp =>
        match regionTermName sp.region with
        | some name =>
            match Inference.regionUnsignedWidth? regionDTypes name with
            | some width => pure (out.1, out.2.1, markUnsigned width out.2.2.1, out.2.2.2)
            | none => pure out
        | none => pure out
    | none => pure out
  let loadDTypeHint (dest : Ident) (p : TSyntax `tritonExpr) : MacroM (Option DInfo) := do
    let regionHint ← pointerDTypeHint p
    let pinHint : Option DInfo :=
      if intPinned.contains dest.getId.toString then some .int
      else if pinned.contains dest.getId.toString then some .nat
      else none
    pure (regionHint.orElse (fun _ => pinHint))
  -- The result of an int1 cast is Bool, but an explicitly integer mask buffer
  -- must still be read through the integer memory channel. As with tl.where,
  -- integer truthiness is a nonzero comparison, not a bool-typed load.
  let integerBoolLoadCast (p : TSyntax `tritonExpr)
      (kwargs : TSyntaxArray `tritonMemKwarg)
      (mask : Option (TSyntax `tritonExpr)) : MacroM (Option EOut) := do
    let hint ← pointerDTypeHint p
    if hint != some DInfo.int && hint != some DInfo.int32 then return none
    let loaded := (← expandLoad expandExpr expandStaticPtrExpr env p kwargs
      (defaultDType := hint) (positionalMask := mask)).forgetStorageWidth
    ensureDType .int loaded.dtype "integer load cast to int1"
    let zero ← coerceShape (← `(Op.constInt 0)) SInfo.scalar loaded.shape
      "integer load cast to int1"
    let (bc, _) ← broadcastTerm loaded.shape loaded.shape "integer load cast to int1"
    return some ⟨← `(Op.ne ComparableDType.int $bc $loaded.term $zero),
      .bool, loaded.shape, none, none⟩
  let integerBoolLoadCast? (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
    match e with
    | `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to(tl.int1))
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to(tl.int1)) =>
        integerBoolLoadCast p kwargs (some mask)
    | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to(tl.int1))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to(tl.int1)) =>
        integerBoolLoadCast p kwargs none
    | _ => return none
  -- Preserve signed source storage and apply explicit i32 narrowing before
  -- assignment inference. Same-width i32 casts retain their existing AST.
  let signedLoadCast? (dest : Ident) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
    match e with
    | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to(tl.int32))
    | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to(tl.int64))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to(tl.int32))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to(tl.int64)) =>
        let hint ← loadDTypeHint dest p
        if hint == some DInfo.int || hint == some DInfo.int32 then
          let loaded ← expandLoad expandExpr expandStaticPtrExpr env p kwargs
            (defaultDType := hint)
          let same32 := match e with
            | `(tritonExpr| (tl.load($_ $[, $_:tritonMemKwarg]*)).to(tl.int32))
            | `(tritonExpr| tl.load($_ $[, $_:tritonMemKwarg]*).to(tl.int32)) => Bool.true
            | _ => Bool.false
          if same32 then
            if let some cast ← machineIntegerCast? (← `(tritonDType| tl.int32)) loaded then
              return some cast
          return some loaded.forgetStorageWidth
        return none
    | _ => return none
  -- Read integer cells at their source dtype before applying a machine
  -- destination cast. In particular, int64 seeds remain signed loads.
  let machineLoadCast? (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
    let cast? ← match e with
      | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
          pure (some (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)), dt))
      | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
          pure (some (← `(tritonExpr| tl.load($p $[, $kwargs:tritonMemKwarg]*)), dt))
      | `(tritonExpr| tl.cast($a:tritonExpr, $dt:tritonDType)) => pure (some (a, dt))
      | _ => pure (methodCast? e)
    let some (a, dt) := cast? | return none
    if (unsignedCastWidth? dt).isNone && !signedMachineCast dt then return none
    let rec loadInteger (a : TSyntax `tritonExpr) : MacroM (Option EOut) := do
      match a with
      | `(tritonExpr| ($inner:tritonExpr)) => loadInteger inner
      | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
          let hint ← pointerDTypeHint p
          if hint != some DInfo.int && hint != some DInfo.int32 &&
              hint != some DInfo.int8 && hint != some DInfo.nat then return none
          return ← machineIntegerCast? dt (← expandLoad expandExpr expandStaticPtrExpr
            env p kwargs (defaultDType := hint) (positionalMask := some mask))
      | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
          let hint ← pointerDTypeHint p
          if hint != some DInfo.int && hint != some DInfo.int32 &&
              hint != some DInfo.int8 && hint != some DInfo.nat then return none
          return ← machineIntegerCast? dt (← expandLoad expandExpr expandStaticPtrExpr
            env p kwargs (defaultDType := hint))
      | _ => return none
    loadInteger a
  -- Keep the pointer's known floating storage type through a load/cast
  -- assignment. The cast target describes the result, not the memory cell.
  -- Ordinary fp32/real loads already use the real carrier; preserve their
  -- existing expansion and handle the distinct storage channels here.
  let floatLoadCast (dest : Ident) (p : TSyntax `tritonExpr)
      (kwargs : TSyntaxArray `tritonMemKwarg) (mask : Option (TSyntax `tritonExpr))
      (dt : TSyntax `tritonDType) : MacroM (Option EOut) := do
    let hint ← loadDTypeHint dest p
    let dst ← expandDType dt
    match hint with
    | some .fp16 | some .bf16 | some .f8e4 | some .f8e5 | some (.floatVar _) => pure ()
    | some .real =>
        -- The mathematical real carrier alone is not fp64 storage evidence.
        -- Only explicit floating provenance enables this load/cast repair.
        if (← fpPointerDType? fpSource.regions fpPtrElems p) != some .real then return none
        if dst != .real && dst != .fp32 then return none
    | _ => return none
    match dst with
    | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => pure ()
    | _ => return none
    let loaded ← expandLoad expandExpr expandStaticPtrExpr env p kwargs
      (defaultDType := hint) (positionalMask := mask)
    let loaded ← if hint == some DInfo.real then do
      let ct ← fp64ComputeExpr loaded.term
      pure { loaded with computeTerm := some ct, computeDType? := some .real }
      else pure loaded
    return some (← explicitFloatCast dst loaded)
  let floatLoadCast? (dest : Ident) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
    match e with
    | `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
        floatLoadCast dest p kwargs (some mask) dt
    | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
        floatLoadCast dest p kwargs none dt
    | _ => return none
  -- An in-place arithmetic update has the same load/cast operand as an
  -- ordinary assignment. Resolve its storage from the pointer at this program
  -- point; the target of `.to` must not become the load's storage dtype.
  let expandUpdateOperand (dest : Ident) (e : TSyntax `tritonExpr) : MacroM EOut := do
    if let some loaded ← machineLoadCast? e then return loaded
    if let some loaded ← floatLoadCast? dest e then return loaded
    if let some loaded ← signedLoadCast? dest e then return loaded
    -- A machine cast establishes the signed result before address-use
    -- inference. Keep its negative values until the final address projection.
    let signedCast := match e with
      | `(tritonExpr| tl.cast($_:tritonExpr, $dt:tritonDType)) => (signedCastWidth? dt).isSome
      | _ => (methodCast? e).any (fun pair => (signedCastWidth? pair.2).isSome)
    if signedCast then
      let inferred ← expandExpr env e
      if inferred.dtype == .int32 || inferred.dtype == .int then return inferred
    let e : TSyntax `tritonExpr := ⟨← annotateFloatingLoadStorage regionDTypes ptrElems e.raw⟩
    let e : TSyntax `tritonExpr := ⟨← annotateWideFloatingLoadStorage fpSource.regions fpPtrElems e.raw⟩
    expandExpr env e
  -- A load inside a stored value reads its own region's storage type, as it
  -- does on the right of an assignment.
  let storedValueLoads (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
    let e : TSyntax `tritonExpr := ⟨← annotateFloatingLoadStorage regionDTypes ptrElems e.raw⟩
    return ⟨← annotateWideFloatingLoadStorage fpSource.regions fpPtrElems e.raw⟩
  let expandAssignment (dest : Ident) (e : TSyntax `tritonExpr) : MacroM EOut := do
    -- This source operation must be materialized in a Bool register before
    -- algorithm-layer composition. Do not add an expandExpr fallback that
    -- would let where/if silently discard its compute-only child.
    match e with
    | `(tritonExpr| tl.__finite_helper_resolved($argument:tritonExpr)) =>
        let input ← expandExpr env argument
        if ← finiteHelperIsFP64 input then
          return ← explicitFiniteClassifier .fp64 input
        else
          -- Keep the helper's explicit cast even for an already-fp32 operand.
          return ← explicitFiniteClassifier .fp32 (← explicitFloatCast .fp32 input)
    | `(tritonExpr| tl.extra.cuda.libdevice.finitef($input:tritonExpr))
    | `(tritonExpr| libdevice.finitef($input:tritonExpr)) =>
        return ← explicitFiniteClassifier .fp32 (← expandExpr env input)
    | `(tritonExpr| tl.extra.cuda.libdevice.isfinited($input:tritonExpr))
    | `(tritonExpr| libdevice.isfinited($input:tritonExpr)) =>
        return ← explicitFiniteClassifier .fp64 (← expandExpr env input)
    | _ => pure ()
    if let some loaded ← machineLoadCast? e then return loaded
    if let some loaded ← integerBoolLoadCast? e then return loaded
    if let some loaded ← floatLoadCast? dest e then return loaded
    if let some loaded ← signedLoadCast? dest e then return loaded
    -- A machine cast establishes the signed result before address-use
    -- inference. Keep its negative values until the final address projection.
    let signedCast := match e with
      | `(tritonExpr| tl.cast($_:tritonExpr, $dt:tritonDType)) => (signedCastWidth? dt).isSome
      | _ => (methodCast? e).any (fun pair => (signedCastWidth? pair.2).isSome)
    if signedCast then
      let inferred ← expandExpr env e
      if inferred.dtype == .int32 || inferred.dtype == .int then return inferred
    let e : TSyntax `tritonExpr := ⟨← annotateFloatingLoadStorage regionDTypes ptrElems e.raw⟩
    let e : TSyntax `tritonExpr := ⟨← annotateWideFloatingLoadStorage fpSource.regions fpPtrElems e.raw⟩
    -- A name may first hold a packed integer and later its dequantized float.
    -- A whole-body address/bitwise pin must not override this explicit cast.
    let explicitConversion := containsExplicitConversion env e.raw
    if explicitConversion then
      let inferred ← expandExpr env e
      match inferred.dtype with
      | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => return inferred
      | _ => pure ()
    if intPinned.contains dest.getId.toString then
      -- An unsigned value keeps its type and its wrap.
      if let some (.tensor Bool.false _) := integerType? env e then return ← expandExpr env e
      -- A value of a floating type stays floating, whether it reads a floating
      -- variable or makes a floating tensor itself.
      let floating ← if hasFloatingRegister env e.raw then pure Bool.true
        else try pure (← floatingType? env e).isSome catch _ => pure Bool.false
      if floating then
        let inferred ← expandExpr env e
        match inferred.dtype with
        | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => return inferred
        | _ => pure ()
      -- A packed signed word keeps its machine width through shifts and bit
      -- operations. Address inference must not turn it into an unbounded Int
      -- before the next bitwise operation or bitcast.
      let wordOperation := match e with
        | `(tritonExpr| $_:tritonExpr << $_:tritonExpr)
        | `(tritonExpr| $_:tritonExpr >> $_:tritonExpr)
        | `(tritonExpr| $_:tritonExpr & $_:tritonExpr)
        | `(tritonExpr| $_:tritonExpr | $_:tritonExpr)
        | `(tritonExpr| $_:tritonExpr ^ $_:tritonExpr) => Bool.true
        | _ => Bool.false
      if wordOperation then
        let inferred ← expandExpr env e
        if inferred.dtype == .int8 || inferred.dtype == .int32 then return inferred
      -- Signed offset propagation can also reach a named pointer binding.
      -- Keep its pointer dtype: only the offset is an integer expression.
      if (Inference.pointerElementDType? regionDTypes ptrElems e).isSome then
        let inferred ← expandExpr env e
        if inferred.dtype == DInfo.ptr then return inferred
      return ← expandIntExpectedExpr env e
    -- Propagate a signed register learned from a typed load, even when a
    -- later address use caused the preliminary scan to request Nat. Pointer
    -- expressions retain their ordinary pointer expansion.
    -- Per-call propagation may replace a signed argument by its explicit cast.
    -- Recognize that cast inside cdiv as well as a signed register reference;
    -- address-use pins must not turn the resulting quotient into Nat.
    if signedRangeBound signedNames e then
      let inferred ← expandExpr env e
      if inferred.forgetStorageWidth.dtype == DInfo.int then return inferred
    -- A name used as an address or a range bound is a natural number when
    -- its value is one; a signed value keeps its own type.
    if pinned.contains dest.getId.toString then
      -- An int32 value that is computed is signed whatever uses it: the
      -- address conversion happens where the address is formed.
      let own? ← try pure (some (← expandExpr env e)) catch _ => pure none
      if let some own := own? then
        if own.forgetStorageWidth.dtype == DInfo.int then return own
      return ← expandNatExpectedExpr env e
    expandExpr env e
  let preserveWideLoad (p : TSyntax `tritonExpr) (e : EOut) : MacroM EOut := do
    if e.dtype == .real && (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real then
      let ct ← fp64ComputeExpr e.term
      return { e with computeTerm := some ct, computeDType? := some .real }
    return e
  let emitAssign (dest : Ident) (e' : EOut) : MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    let nameLit ← identAsStr dest
    let dt ← e'.dtype.term
    let sh ← e'.shape.term
    let exprTerm ←
      match e'.computeTerm with
      | some ce => pure ce
      | none => `(ComputeExpr.alg $e'.term)
    pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
      ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
      (dest.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env,
      e'.computeTerm.isSome)
  let expandLoadSubAssign (dest : Ident) (p : TSyntax `tritonExpr)
      (kwargs : TSyntaxArray `tritonMemKwarg) (rhs : TSyntax `tritonExpr) :
      MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    let hint ← loadDTypeHint dest p
    let load' := (← expandLoad expandExpr expandStaticPtrExpr env p kwargs (defaultDType := hint)).forgetStorageWidth
    ensureAlgorithmOnly "arithmetic" load'
    let rhs' ←
      match ← expandLeanAntiquoteAs? load'.dtype rhs with
      | some out => pure out
      | none => expandExpr env rhs
    ensureAlgorithmOnly "arithmetic" rhs'
    -- Loaded storage widths do not change the mathematical integer carrier.
    -- Normalize both operands, including a previously bound int32 register,
    -- before comparing dtypes; mixed natural offsets widen to signed Int.
    let (load', rhs') ← coerceNatIntOperands "arithmetic" load' rhs'
    ensureDType load'.dtype rhs'.dtype "arithmetic"
    let np ← load'.dtype.numericProof
    let (bc, outShape) ← broadcastTerm load'.shape rhs'.shape "arithmetic"
    let term ← `(Op.sub $np $bc $load'.term $rhs'.term)
    let out : EOut := { term := term, dtype := load'.dtype, shape := outShape, computeTerm := none }
    let regionWidth := Inference.regionUnsignedWidth? regionDTypes
    let width := joinUnsignedWidth (unsignedPointerWidth? env regionWidth p)
      (unsignedWidthIn env regionWidth rhs) Bool.false (pythonIntegerSyntax env rhs)
    if out.dtype == .int then
      let source ← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*) - $rhs)
      return ← emitAssign dest (← signedFit env "integer -" source out)
    match width with
    | some width =>
        emitAssign dest (← wrapUnsignedSub width ("uint" ++ toString width ++ " arithmetic") load'.shape out)
    | none =>
        let source ← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*) - $rhs)
        emitAssign dest (← signedNaturalDifference env "integer -" source out)
  let expandSelfAddAssign (dest old : Ident) (rhs : TSyntax `tritonExpr) :
      MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
    if dest.getId.getString! != old.getId.getString! then
      let sumExpr : TSyntax `tritonExpr ← `(tritonExpr| $old:ident + $rhs:tritonExpr)
      -- This is an ordinary assignment, so use its full type inference.
      -- Address pins must not override an already signed induction variable.
      let e' ← expandAssignment dest sumExpr
      emitAssign dest e'
    else
      let rawName := old.getId.toString
      let userName := old.getId.getString!
      let erasedName := old.getId.eraseMacroScopes.toString
      let some (envName, lhsDType, lhsShape, lhsComputeDType?) :=
          env.find? (fun entry =>
            entry.1 == rawName || entry.1 == userName || entry.1 == erasedName)
        | do
            let nameLit ← identAsStr dest
            -- The first source self-add binds an external pointer just as a
            -- later self-add updates a pointer register. Keep signed source
            -- arithmetic through the complete displacement in either case.
            let rhs0 := (← expandExpr env rhs).forgetStorageWidth
            let rhs' ← match rhs0.dtype with
              | .nat => pure rhs0
              | .int => pure rhs0
              | _ => expandNatExpectedExpr env rhs
            ensureAlgorithmOnly "pointer rebind assignment" rhs'
            let region : TSyntax `term := ⟨old.raw⟩
            let lhsTerm ← `(Op.ptrBase $region)
            let (bc, outShape) ← broadcastTerm SInfo.scalar rhs'.shape "pointer rebind assignment"
            let outShapeTerm ← outShape.term
            let term ← pointerAddTerm bc lhsTerm rhs'
            return (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
              ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
              (dest.getId.toString, .ptr, outShape, none) :: env,
              Bool.false)
      let nameLit : TSyntax `term := Syntax.mkStrLit envName
      if lhsDType == .ptr then
        let rhs0 := (← expandExpr env rhs).forgetStorageWidth
        let rhs' ←
          match rhs0.dtype with
          | .nat => pure rhs0
          | .int => pure rhs0
          | _ => expandNatExpectedExpr env rhs
        ensureAlgorithmOnly "pointer rebind assignment" rhs'
        let lhsShapeTerm ← lhsShape.term
        let lhsTerm ← `(Op.ref TileDType.ptr $lhsShapeTerm $nameLit)
        let (bc, outShape) ← broadcastTerm lhsShape rhs'.shape "pointer rebind assignment"
        let outShapeTerm ← outShape.term
        let term ← pointerAddTerm bc lhsTerm rhs'
        return (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
          ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
          (dest.getId.toString, .ptr, outShape, none) ::
            (envName, .ptr, outShape, none) :: env,
          Bool.false)
      let lhsShapeTerm ← lhsShape.term
      let lhsDTypeTerm ← lhsDType.term
      let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
      let lhsComputeTerm? ←
        match lhsComputeDType? with
        | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
        | some .real => pure (some (← fp64ComputeExpr lhsTerm))
        | some _ =>
            Macro.throwError
              ("identifier `" ++ envName ++ "` has unsupported compute dtype annotation")
        | none => pure none
      let lhs : EOut :=
        { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
          computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
      let rhs0 ←
        if lhsDType == .nat then
          expandNatExpectedExpr env rhs
        else
          expandExpr env rhs
      let rhs' ←
        if lhs.dtype == .real && rhs0.dtype == .nat then
          match ← expandLeanAntiquoteAs? .real rhs with
          | some out => pure out
          | none => pure rhs0
        else
          pure rhs0
      let (lhs, rhs') ← coerceNatIntOperands "self add assignment" lhs rhs'
      let (lhs, rhs') ← coerceRealArithOperands "self add assignment" lhs rhs'
      ensureComputeArithComposable "self add assignment lhs" lhs
      ensureComputeArithComposable "self add assignment rhs" rhs'
      unless lhs.dtype == rhs'.dtype do
        Macro.throwError "self add assignment: dtype mismatch"
      let np ← lhs.dtype.numericProof
      let (bc, outShape) ← broadcastTerm lhs.shape rhs'.shape "self add assignment"
      let eTerm ← `(Op.add $np $bc $lhs.term $rhs'.term)
      let (computeTerm?, computeDType?) ← floatingComputeArith? "self add assignment" eTerm lhs rhs'
      let e' : EOut :=
        { term := eTerm, dtype := lhs.dtype, shape := outShape,
          computeTerm := computeTerm?, computeDType? := computeDType? }
      -- Integer updates are checked like the binary operators they abbreviate.
      let e' ← signedNaturalArith env "integer +" (← `(tritonExpr| $old:ident + $rhs:tritonExpr)) e'
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (dest.getId.toString, e'.dtype, e'.shape, e'.computeDType?) ::
          (envName, e'.dtype, e'.shape, e'.computeDType?) :: env,
        e'.computeTerm.isSome)
  match stx with
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.__philox_profiled($cfg:term, $seed:tritonExpr, $c0:tritonExpr,
        $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr)) => do
      let some types := RandomProfile.directConfigTypes? cfg |
        Macro.throwError "tl.philox: malformed internal source profile"
      let operands := #[seed, c0, c1, c2, c3]
      let mut expanded : Array EOut := #[]
      for index in [:5] do
        expanded := expanded.push (← expandRandIntegerExpr env types[index]! operands[index]!)
      expandDirectPhilox env #[r0, r1, r2, r3] cfg (← `((10 : Nat))) expanded
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.__philox_rounds_profiled($rounds:term, $cfg:term, $seed:tritonExpr, $c0:tritonExpr,
        $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr)) => do
      let some types := RandomProfile.directConfigTypes? cfg |
        Macro.throwError "tl.philox: malformed internal source profile"
      let operands := #[seed, c0, c1, c2, c3]
      let mut expanded : Array EOut := #[]
      for index in [:5] do
        expanded := expanded.push (← expandRandIntegerExpr env types[index]! operands[index]!)
      expandDirectPhilox env #[r0, r1, r2, r3] cfg rounds expanded
  | `(tritonStmt| $_:ident, $_:ident, $_:ident, $_:ident =
      tl.philox($_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) =>
      Macro.throwError "tl.philox requires source-profile preprocessing in a triton block"
  | `(tritonStmt| $valueName:ident, $indexName:ident = tl.max($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      let original ← expandExpr env e
      rejectFloat8 "tl.max return_indices" original.dtype
      -- Triton 3.7.1 promotes bf16 before either max branch; fp16 is
      -- retained specifically when indices are requested.
      let e' ← if original.dtype == .bf16 then do
          let term ← widenedMathTerm "tl.max return_indices" original
          pure (⟨term, .real, original.shape, some (← fp32ComputeExpr term), some .fp32⟩ : EOut)
        else pure original
      match e'.dtype with
      | .real | .fp32 | .fp16 | .f8e4 | .f8e5 => pure ()
      | _ => Macro.throwError "tl.max return_indices: unsupported or unspecialized storage dtype"
      let outDType ← e'.dtype.term
      let dims := match e'.shape with | .dims ds => ds
      let axisIdx ← parseMaxReturnIndicesKwargs dims kwargs
      let outDims ← eraseNth dims axisIdx
      let outShape := SInfo.dims outDims
      let outShapeTerm ← outShape.term
      let axisAt ← axisTerm axisIdx dims.length
      let valueLit ← identAsStr valueName
      let indexLit ← identAsStr indexName
      let (valueOp, indexOp) ← if e'.dtype == .real then
          let value ← if e'.computeDType?.isSome then
              `(Op.indexedMaxValue FloatDType.real $axisAt $e'.term)
            else `(Op.reduceMax $axisAt Bool.false $e'.term)
          let index ← match e'.computeDType? with
            | some .fp32 => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp32))
            | some .real => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp64))
            | _ => `(Op.argMax $axisAt $e'.term)
          pure (value, index)
        else do
          let fp ← e'.dtype.floatProof
          pure (← `(Op.indexedMaxValue $fp $axisAt $e'.term),
            ← `(Op.argMaxTyped $fp $axisAt $e'.term))
      let valueStmt ← `(Stmt.assign $outDType $outShapeTerm $valueLit $valueOp)
      let indexStmt ← `(Stmt.assign TileDType.nat $outShapeTerm $indexLit $indexOp)
      let (valueExpr?, precision?) ← floatingComputeArith? "tl.max return_indices" valueOp e' e'
      let valueExpr ← match valueExpr? with
        | some x => pure x
        | none => `(ComputeExpr.alg $valueOp)
      let indexExpr ← `(ComputeExpr.alg $indexOp)
      let valueCompute ← `(ComputeStmt.assign $outDType $outShapeTerm $valueLit $valueExpr)
      let indexCompute ← `(ComputeStmt.assign TileDType.nat $outShapeTerm $indexLit $indexExpr)
      let env' :=
        (indexName.getId.eraseMacroScopes.toString, DInfo.nat, outShape, none) ::
        (indexName.getId.getString!, DInfo.nat, outShape, none) ::
          (indexName.getId.toString, DInfo.nat, outShape, none) ::
          (valueName.getId.eraseMacroScopes.toString, e'.dtype, outShape, precision?) ::
          (valueName.getId.getString!, e'.dtype, outShape, precision?) ::
          (valueName.getId.toString, e'.dtype, outShape, precision?) :: env
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$valueStmt, $indexStmt]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$valueCompute, $indexCompute]),
        env', valueExpr?.isSome)
  | `(tritonStmt| $valueName:ident, $indexName:ident := tl.max($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      let original ← expandExpr env e
      rejectFloat8 "tl.max return_indices" original.dtype
      -- Triton 3.7.1 promotes bf16 before either max branch; fp16 is
      -- retained specifically when indices are requested.
      let e' ← if original.dtype == .bf16 then do
          let term ← widenedMathTerm "tl.max return_indices" original
          pure (⟨term, .real, original.shape, some (← fp32ComputeExpr term), some .fp32⟩ : EOut)
        else pure original
      match e'.dtype with
      | .real | .fp32 | .fp16 | .f8e4 | .f8e5 => pure ()
      | _ => Macro.throwError "tl.max return_indices: unsupported or unspecialized storage dtype"
      let outDType ← e'.dtype.term
      let dims := match e'.shape with | .dims ds => ds
      let axisIdx ← parseMaxReturnIndicesKwargs dims kwargs
      let outDims ← eraseNth dims axisIdx
      let outShape := SInfo.dims outDims
      let outShapeTerm ← outShape.term
      let axisAt ← axisTerm axisIdx dims.length
      let valueLit ← identAsStr valueName
      let indexLit ← identAsStr indexName
      let (valueOp, indexOp) ← if e'.dtype == .real then
          let value ← if e'.computeDType?.isSome then
              `(Op.indexedMaxValue FloatDType.real $axisAt $e'.term)
            else `(Op.reduceMax $axisAt Bool.false $e'.term)
          let index ← match e'.computeDType? with
            | some .fp32 => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp32))
            | some .real => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp64))
            | _ => `(Op.argMax $axisAt $e'.term)
          pure (value, index)
        else do
          let fp ← e'.dtype.floatProof
          pure (← `(Op.indexedMaxValue $fp $axisAt $e'.term),
            ← `(Op.argMaxTyped $fp $axisAt $e'.term))
      let valueStmt ← `(Stmt.assign $outDType $outShapeTerm $valueLit $valueOp)
      let indexStmt ← `(Stmt.assign TileDType.nat $outShapeTerm $indexLit $indexOp)
      let (valueExpr?, precision?) ← floatingComputeArith? "tl.max return_indices" valueOp e' e'
      let valueExpr ← match valueExpr? with
        | some x => pure x
        | none => `(ComputeExpr.alg $valueOp)
      let indexExpr ← `(ComputeExpr.alg $indexOp)
      let valueCompute ← `(ComputeStmt.assign $outDType $outShapeTerm $valueLit $valueExpr)
      let indexCompute ← `(ComputeStmt.assign TileDType.nat $outShapeTerm $indexLit $indexExpr)
      let env' :=
        (indexName.getId.eraseMacroScopes.toString, DInfo.nat, outShape, none) ::
        (indexName.getId.getString!, DInfo.nat, outShape, none) ::
          (indexName.getId.toString, DInfo.nat, outShape, none) ::
          (valueName.getId.eraseMacroScopes.toString, e'.dtype, outShape, precision?) ::
          (valueName.getId.getString!, e'.dtype, outShape, precision?) ::
          (valueName.getId.toString, e'.dtype, outShape, precision?) :: env
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$valueStmt, $indexStmt]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$valueCompute, $indexCompute]),
        env', valueExpr?.isSome)
  | `(tritonStmt| $valueName:ident, $indexName:ident = tl.min($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      expandMinReturnIndices env valueName indexName e kwargs
  | `(tritonStmt| $valueName:ident, $indexName:ident := tl.min($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      expandMinReturnIndices env valueName indexName e kwargs
  | `(tritonStmt| $lhs0:ident, $lhs1:ident = tl.broadcast($a:tritonExpr, $b:tritonExpr)) => do
      rejectCompileTimeConstant env "tl.broadcast" a
      rejectCompileTimeConstant env "tl.broadcast" b
      let (aOut, b') ← broadcastedOperands env a b
      let mkAssign (name : Ident) (e' : EOut) : MacroM (TSyntax `term × TSyntax `term) := do
        let nameLit ← identAsStr name
        let dt ← e'.dtype.term
        let sh ← e'.shape.term
        let exprTerm ←
          match e'.computeTerm with
          | some ce => pure ce
          | none => `(ComputeExpr.alg $e'.term)
        pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
          ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm))
      let (aStmt, aCompute) ← mkAssign lhs0 aOut
      let (bStmt, bCompute) ← mkAssign lhs1 b'
      let env' :=
        (lhs1.getId.toString, b'.dtype, b'.shape, b'.computeDType?) ::
        (lhs0.getId.toString, aOut.dtype, aOut.shape, aOut.computeDType?) :: env
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$aStmt, $bStmt]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$aCompute, $bCompute]),
        env', aOut.computeTerm.isSome || b'.computeTerm.isSome)
  | `(tritonStmt| $lhs0:ident, _ = tl.broadcast($a:tritonExpr, $b:tritonExpr)) => do
      rejectCompileTimeConstant env "tl.broadcast" a
      rejectCompileTimeConstant env "tl.broadcast" b
      let (aOut, _) ← broadcastedOperands env a b
      let nameLit ← identAsStr lhs0
      let dt ← aOut.dtype.term
      let sh ← aOut.shape.term
      let exprTerm ←
        match aOut.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $aOut.term)
      let stmt ← `(Stmt.assign $dt $sh $nameLit $aOut.term)
      let compute ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm)
      let env' := (lhs0.getId.toString, aOut.dtype, aOut.shape, aOut.computeDType?) :: env
      pure (stmt, compute, env', aOut.computeTerm.isSome)
  | `(tritonStmt| $lhs0:ident, $lhs1:ident := tl.broadcast($a:tritonExpr, $b:tritonExpr)) => do
      rejectCompileTimeConstant env "tl.broadcast" a
      rejectCompileTimeConstant env "tl.broadcast" b
      let (aOut, b') ← broadcastedOperands env a b
      let mkAssign (name : Ident) (e' : EOut) : MacroM (TSyntax `term × TSyntax `term) := do
        let nameLit ← identAsStr name
        let dt ← e'.dtype.term
        let sh ← e'.shape.term
        let exprTerm ←
          match e'.computeTerm with
          | some ce => pure ce
          | none => `(ComputeExpr.alg $e'.term)
        pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
          ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm))
      let (aStmt, aCompute) ← mkAssign lhs0 aOut
      let (bStmt, bCompute) ← mkAssign lhs1 b'
      let env' :=
        (lhs1.getId.toString, b'.dtype, b'.shape, b'.computeDType?) ::
        (lhs0.getId.toString, aOut.dtype, aOut.shape, aOut.computeDType?) :: env
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$aStmt, $bStmt]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$aCompute, $bCompute]),
        env', aOut.computeTerm.isSome || b'.computeTerm.isSome)
  | `(tritonStmt| $lhs0:ident, _ := tl.broadcast($a:tritonExpr, $b:tritonExpr)) => do
      rejectCompileTimeConstant env "tl.broadcast" a
      rejectCompileTimeConstant env "tl.broadcast" b
      let (aOut, _) ← broadcastedOperands env a b
      let nameLit ← identAsStr lhs0
      let dt ← aOut.dtype.term
      let sh ← aOut.shape.term
      let exprTerm ←
        match aOut.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $aOut.term)
      let stmt ← `(Stmt.assign $dt $sh $nameLit $aOut.term)
      let compute ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm)
      let env' := (lhs0.getId.toString, aOut.dtype, aOut.shape, aOut.computeDType?) :: env
      pure (stmt, compute, env', aOut.computeTerm.isSome)
  | `(tritonStmt| $outMean:ident, $outM2:ident, $outWeight:ident = triton_helpers.welford_reduce($x:tritonExpr, $mean:tritonExpr, $m2:tritonExpr, $weight:tritonExpr, $first:tritonExpr)) => do
      let values ← #[x, mean, m2, weight].mapM (expandExpr env)
      for value in values do
        ensureDType .real value.dtype "welford_reduce"
        ensureShape values[0]!.shape value.shape "welford_reduce"
        unless value.computeDType? == some .fp32 do
          Macro.throwError "welford_reduce requires explicit FP32 operands"
      let targets := [outMean.getId.toString, outM2.getId.toString, outWeight.getId.toString]
      unless targets.eraseDups.length == 3 do
        Macro.throwError "welford_reduce requires three distinct targets"
      let rec mentionsReduce (stx : Syntax) : Bool :=
        (stx.isIdent && targets.contains stx.getId.toString) || stx.getArgs.any mentionsReduce
      if (#[x, mean, m2, weight, first]).any (fun expr => mentionsReduce expr.raw) then
        Macro.throwError "welford_reduce targets must be separate from its input expressions"
      let .dims dims := values[0]!.shape
      let shape ← dims.toArray.mapM (fun dim => `(tritonExpr| $($dim:term)))
      let dtypeName := mkIdent `dtype
      let (alg, compute, nextEnv, hasCompute) ←
        expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
        (← `(tritonStmt| if $first:tritonExpr {
          $outWeight:ident = tl.full([$shape,*], 1.0, $dtypeName:ident=tl.float32)
          $outMean:ident = $x:tritonExpr
          $outM2:ident = tl.zeros([$shape,*], tl.float32)
        } else {
          $outWeight:ident = $weight:tritonExpr + 1.0
          $outMean:ident = $mean:tritonExpr + ($x:tritonExpr - $mean:tritonExpr) / $outWeight:ident
          $outM2:ident = $m2:tritonExpr + ($x:tritonExpr - $mean:tritonExpr) * ($x:tritonExpr - $outMean:ident)
        }))
      -- Shape annotations emitted through the inline source can contain an
      -- extra `(dim : Nat)` wrapper. Both branches have the checked input
      -- shape definitionally; keep that original macro-time shape key.
      let nextEnv := targets.foldl (fun result name =>
        (name, DInfo.real, values[0]!.shape, some DInfo.fp32) :: result) nextEnv
      pure (alg, compute, nextEnv, hasCompute)
  | `(tritonStmt| $outMean:ident, $outM2:ident, $outWeight:ident = triton_helpers.welford($mean:tritonExpr, $m2:tritonExpr, $weight:tritonExpr, 1, tree=$($tree:term))) => do
      let values ← #[mean, m2, weight].mapM (expandExpr env)
      for value in values do
        ensureDType .real value.dtype "welford"
        ensureShape values[0]!.shape value.shape "welford"
        unless value.computeDType? == some .fp32 do
          Macro.throwError "welford requires explicit FP32 operands"
      let .dims [row, _] := values[0]!.shape
        | Macro.throwError "welford requires [1, N] tiles and axis 1"
      unless termIsOne row do
        Macro.throwError "welford requires [1, N] tiles and axis 1"
      let targets := [outMean.getId.toString, outM2.getId.toString, outWeight.getId.toString]
      unless targets.eraseDups.length == 3 do
        Macro.throwError "welford requires three distinct targets"
      let rec mentionsTree (stx : Syntax) : Bool :=
        (stx.isIdent && targets.contains stx.getId.toString) || stx.getArgs.any mentionsTree
      if (#[mean, m2, weight]).any (fun expr => mentionsTree expr.raw) then
        Macro.throwError "welford targets must be separate from its input expressions"
      let meanTerm ← values[0]!.scopedFloatingTerm
      let m2Term ← values[1]!.scopedFloatingTerm
      let weightTerm ← values[2]!.scopedFloatingTerm
      let triple ← `(WelfordSource.expressions $meanTerm $m2Term $weightTerm $tree)
      let exprs : Array (TSyntax `term) := #[← `(Op.full [1] ($triple).mean),
        ← `(Op.full [1] ($triple).m2), ← `(Op.full [1] ($triple).weight)]
      let mut alg : Array (TSyntax `term) := #[]
      let mut compute : Array (TSyntax `term) := #[]
      let mut nextEnv := env
      for (name, expr) in #[outMean, outM2, outWeight].zip exprs do
        let nameLit ← identAsStr name
        alg := alg.push (← `(Stmt.assign .real [1] $nameLit $expr))
        compute := compute.push (← `(ComputeStmt.assign TileDType.real [1] $nameLit
          (ComputeExpr.compute (ComputeOp.alg ComputeDType.fp32 $expr))))
        nextEnv := (name.getId.toString, DInfo.real, .dims [← `(1)], some DInfo.fp32) :: nextEnv
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$alg,*]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$compute,*]), nextEnv, Bool.true)
  | `(tritonStmt| $_outMean:ident, $_outM2:ident, $_outWeight:ident = triton_helpers.welford($_mean:tritonExpr, $_m2:tritonExpr, $_weight:tritonExpr, $_axis:num, tree=$($_tree:term))) =>
      Macro.throwError "welford requires [1, N] tiles and axis 1"
  | `(tritonStmt| $_lhs0:ident, $_lhs1:ident = $fn:ident($_args:tritonExpr,*)) =>
      unknownTupleCall fn
  | `(tritonStmt| $_lhs0:ident, $_lhs1:ident, $_lhs2:ident = $fn:ident($_args:tritonExpr,*)) =>
      unknownTupleCall fn
  | `(tritonStmt| $_lhs0:ident, $_lhs1:ident, _ = $fn:ident($_args:tritonExpr,*)) =>
      unknownTupleCall fn
  | `(tritonStmt| $lhs0:ident, $lhs1:ident $[, $lhsRest:ident]* = $rhs0:tritonExpr, $rhs1:tritonExpr $[, $rhsRest:tritonExpr]*) => do
      let lhs := #[lhs0, lhs1] ++ lhsRest
      let rhs := #[rhs0, rhs1] ++ rhsRest
      unless lhs.size == rhs.size do
        Macro.throwError
          ("multiple assignment: left side has " ++ toString lhs.size ++
           " targets but right side has " ++ toString rhs.size ++ " values")
      let mut algStmts : Array (TSyntax `term) := #[]
      let mut computeStmts : Array (TSyntax `term) := #[]
      let mut env' := env
      let mut hasCompute := Bool.false
      let mut expanded : Array EOut := #[]
      for expr in rhs do
        let e' ← expandExpr env expr
        expanded := expanded.push e'
        hasCompute := hasCompute || e'.computeTerm.isSome
      for idx in [:lhs.size] do
        let name := lhs[idx]!
        let e' := expanded[idx]!
        let nameLit ← identAsStr name
        let dt ← e'.dtype.term
        let sh ← e'.shape.term
        let exprTerm ←
          match e'.computeTerm with
          | some ce => pure ce
          | none => `(ComputeExpr.alg $e'.term)
        algStmts := algStmts.push (← `(Stmt.assign $dt $sh $nameLit $e'.term))
        computeStmts := computeStmts.push
          (← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm))
        env' := (name.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env'
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$algStmts,*]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$computeStmts,*]),
        env', hasCompute)
  | `(tritonStmt| $lhs0:ident, $lhs1:ident $[, $lhsRest:ident]* := $rhs0:tritonExpr, $rhs1:tritonExpr $[, $rhsRest:tritonExpr]*) => do
      let lhs := #[lhs0, lhs1] ++ lhsRest
      let rhs := #[rhs0, rhs1] ++ rhsRest
      unless lhs.size == rhs.size do
        Macro.throwError
          ("multiple assignment: left side has " ++ toString lhs.size ++
           " targets but right side has " ++ toString rhs.size ++ " values")
      let mut algStmts : Array (TSyntax `term) := #[]
      let mut computeStmts : Array (TSyntax `term) := #[]
      let mut env' := env
      let mut hasCompute := Bool.false
      let mut expanded : Array EOut := #[]
      for expr in rhs do
        let e' ← expandExpr env expr
        expanded := expanded.push e'
        hasCompute := hasCompute || e'.computeTerm.isSome
      for idx in [:lhs.size] do
        let name := lhs[idx]!
        let e' := expanded[idx]!
        let nameLit ← identAsStr name
        let dt ← e'.dtype.term
        let sh ← e'.shape.term
        let exprTerm ←
          match e'.computeTerm with
          | some ce => pure ce
          | none => `(ComputeExpr.alg $e'.term)
        algStmts := algStmts.push (← `(Stmt.assign $dt $sh $nameLit $e'.term))
        computeStmts := computeStmts.push
          (← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm))
        env' := (name.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env'
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$algStmts,*]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$computeStmts,*]),
        env', hasCompute)
  | `(tritonStmt| $i:ident = tl.max($e:tritonExpr, $n:num)) => do
      let nameLit ← identAsStr i
      let e' ← expandReduceMax expandExpr env e
        #[← `(tritonReduceKwarg| $n:num)]
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      let env' :=
        (i.getId.eraseMacroScopes.toString, e'.dtype, e'.shape, e'.computeDType?) ::
        (i.getId.getString!, e'.dtype, e'.shape, e'.computeDType?) ::
        (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        env', e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident := tl.max($e:tritonExpr, $n:num)) => do
      let nameLit ← identAsStr i
      let e' ← expandReduceMax expandExpr env e
        #[← `(tritonReduceKwarg| $n:num)]
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      let env' :=
        (i.getId.eraseMacroScopes.toString, e'.dtype, e'.shape, e'.computeDType?) ::
        (i.getId.getString!, e'.dtype, e'.shape, e'.computeDType?) ::
        (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        env', e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident := tl.atomic_xchg($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let mask ← atomicKwargs "tl.atomic_xchg" kwargs
      let v ← heldOperand "tl.atomic_xchg" 3 p v
      expandAtomicRMWCore "tl.atomic_xchg" (← `(RMWOp.xchg)) (some i) p v none mask
  | `(tritonStmt| $i:ident := tl.atomic_cas($p:tritonExpr, $cmp:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      discard <| atomicKwargs "tl.atomic_cas" kwargs
      let cmp ← heldOperand "tl.atomic_cas" 3 p cmp
      let v ← heldOperand "tl.atomic_cas" 5 p v
      expandAtomicRMWCore "tl.atomic_cas" (← `(RMWOp.cas)) (some i) p cmp (some v)
  | `(tritonStmt| $i:ident = tl.atomic_max($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_max" (← `(RMWOp.max)) Bool.false (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_min($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_min" (← `(RMWOp.min)) Bool.false (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_and($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_and" (← `(RMWOp.and)) Bool.true (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_or($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_or" (← `(RMWOp.or)) Bool.true (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_xor($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_xor" (← `(RMWOp.xor)) Bool.true (some i) p v kwargs
  | `(tritonStmt| $i:ident = tl.atomic_xchg($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let mask ← atomicKwargs "tl.atomic_xchg" kwargs
      let v ← heldOperand "tl.atomic_xchg" 3 p v
      expandAtomicRMWCore "tl.atomic_xchg" (← `(RMWOp.xchg)) (some i) p v none mask
  | `(tritonStmt| $i:ident = tl.atomic_cas($p:tritonExpr, $cmp:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      discard <| atomicKwargs "tl.atomic_cas" kwargs
      let cmp ← heldOperand "tl.atomic_cas" 3 p cmp
      let v ← heldOperand "tl.atomic_cas" 5 p v
      expandAtomicRMWCore "tl.atomic_cas" (← `(RMWOp.cas)) (some i) p cmp (some v)
  | `(tritonStmt| $i:ident := tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*) - $rhs:tritonExpr) => do
      expandLoadSubAssign i p kwargs rhs
  | `(tritonStmt| $i:ident = tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*) - $rhs:tritonExpr) => do
      expandLoadSubAssign i p kwargs rhs
  | `(tritonStmt| $i:ident := tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let hint ← loadDTypeHint i p
      let loaded ← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := hint) (positionalMask := some mask)
        (fp64Storage := (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real)
      markUnsignedLoad p (← emitAssign i (← preserveWideLoad p loaded))
  | `(tritonStmt| $i:ident = tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let hint ← loadDTypeHint i p
      let loaded ← expandLoad expandExpr expandStaticPtrExpr env p kwargs
        (defaultDType := hint) (positionalMask := some mask)
        (fp64Storage := (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real)
      markUnsignedLoad p (← emitAssign i (← preserveWideLoad p loaded))
  | `(tritonStmt| $i:ident := tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let nameLit ← identAsStr i
      let hint ← loadDTypeHint i p
      let loaded ← expandLoad expandExpr expandStaticPtrExpr env p kwargs (defaultDType := hint)
        (fp64Storage := (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real)
      let e' ← preserveWideLoad p loaded
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      markUnsignedLoad p (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident = tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let nameLit ← identAsStr i
      let hint ← loadDTypeHint i p
      let loaded ← expandLoad expandExpr expandStaticPtrExpr env p kwargs (defaultDType := hint)
        (fp64Storage := (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real)
      let e' ← preserveWideLoad p loaded
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      markUnsignedLoad p (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident = $j:ident + $rhs:tritonExpr) => do
      expandSelfAddAssign i j rhs
  | `(tritonStmt| $i:ident := $j:ident + $rhs:tritonExpr) => do
      expandSelfAddAssign i j rhs
  | `(tritonStmt| $i:ident % $e:tritonExpr) => do
      discard <| expandExpr env (← `(tritonExpr| $i:ident % $e:tritonExpr))
      let alg ← `(Stmt.ifThen (Op.constBool Bool.true) ([] : List Stmt))
      let compTerm ←
        `(ComputeStmt.ifThen (Op.constBool Bool.true) ([] : List ComputeStmt))
      pure (alg, compTerm, env, Bool.false)
  | `(tritonStmt| $i:ident := $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let e' ← expandAssignment i e
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident = $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let e' ← expandAssignment i e
      -- A variable assigned an integer literal is a Python integer, which
      -- takes its type where it is used; those uses read the literal. Where
      -- an `if` or a loop carries the variable, Triton makes it an int32
      -- tensor, so the register it leaves behind is an integer one.
      let floatingRegister := match env with
        | entry :: _ => entry.1 == floatingLiteralRegisterKey i.getId.toString
        | [] => Bool.false
      let e' ← match e'.dtype, (if floatingRegister then none else pythonIntegerLiteralValue? e) with
        | .real, some value =>
            let magnitude := Syntax.mkNumLit (toString value.natAbs)
            let term ← if value < 0 then `(Op.constInt (-($magnitude : Int)))
              else `(Op.constInt $magnitude)
            pure (⟨term, .int, e'.shape, none, none⟩ : EOut)
        | _, _ => pure e'
      -- An assigned named integer is an int32 tensor (`to_tensor`), which
      -- Triton makes of a value below 2^31. A variable that
      -- `tl.source_integer` declares holds a runtime argument instead.
      let own ← if indexExpression env e || Constants.isChoice e then
          indexNeedsFit env e (integerTypeRange Bool.true 32).1 (integerTypeRange Bool.true 32).2
        else pure (namedPythonInteger env e)
      let e' ← if own && e'.computeTerm.isNone &&
            !env.any (·.1 == runtimeIntegerKey i.getId.toString) then
          let fitted := match e'.term with
            | `(Op.natFit $_ $_) | `(Op.intFit $_ $_) => Bool.true
            | _ => Bool.false
          if fitted then pure e'
          else if storageCarrier e'.dtype == .nat then
            pure { e' with term := ← `(Op.natFit ⟨IntType.i32, FitKind.undefined⟩ $e'.term) }
          else if storageCarrier e'.dtype == .int then
            pure { e' with term := ← `(Op.intFit ⟨IntType.i32, FitKind.undefined⟩ $e'.term) }
          else pure e'
        else pure e'
      if (pythonDoubleMarker? e'.term).isSome then
        Macro.throwErrorAt e "a Python float computed from a tl.static_range index stays a Python constant in Triton and takes its type where it is used; write the expression where the tensor uses it"
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      -- `tl.program_id`, `tl.num_programs` and a copy of a `range` index are
      -- int32 tensors in Triton, never Python integers.
      let newEnv := (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: env
      let newEnv :=
        if e'.dtype == .nat && tensorScalarSource env e then markTensorIndex newEnv else newEnv
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        newEnv,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident += $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let name := i.getId.toString
      if env.any (fun entry => entry.1 == name) then
        let (lhsDType, lhsShape) ← lookupEnv env name
        match lhsDType with
        | .ptr =>
            let rhs0 := (← expandExpr env e).forgetStorageWidth
            let rhs ←
              match rhs0.dtype with
              | .nat => pure rhs0
              | .int => pure rhs0
              | _ => expandNatExpectedExpr env e
            ensureAlgorithmOnly "`+=` pointer offset" rhs
            let lhsShapeTerm ← lhsShape.term
            let lhsTerm ← `(Op.ref TileDType.ptr $lhsShapeTerm $nameLit)
            let (bc, outShape) ← broadcastTerm lhsShape rhs.shape "`+=` pointer offset"
            let outShapeTerm ← outShape.term
            let term ← pointerAddTerm bc lhsTerm rhs
            pure (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
              ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
              (name, .ptr, outShape, none) :: env,
              Bool.false)
        | _ =>
            let lhsShapeTerm ← lhsShape.term
            let lhsDTypeTerm ← lhsDType.term
            let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
            let lhsComputeDType? := lookupComputeDType? env name
            let lhsComputeTerm? ←
              match lhsComputeDType? with
              | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
              | some .real => pure (some (← fp64ComputeExpr lhsTerm))
              | some _ =>
                  Macro.throwError
                    ("identifier `" ++ name ++ "` has unsupported compute dtype annotation")
              | none => pure none
            let lhs : EOut :=
              { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
                computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
            let rhs0 ← expandUpdateOperand i e
            let rhs ←
              if lhs.dtype == .real && rhs0.dtype == .nat then
                match ← expandLeanAntiquoteAs? .real e with
                | some out => pure out
                | none => pure rhs0
              else
                pure rhs0
            let (lhs, rhs) ← coerceRealArithOperands "`+=`" lhs rhs
            ensureComputeArithComposable "`+=` lhs" lhs
            ensureComputeArithComposable "`+=` rhs" rhs
            unless lhs.dtype == rhs.dtype do
              Macro.throwError "`+=`: dtype mismatch"
            let np ← lhs.dtype.numericProof
            let (bc, outShape) ← broadcastTerm lhs.shape rhs.shape "`+=`"
            let eTerm ← `(Op.add $np $bc $lhs.term $rhs.term)
            let (computeTerm?, computeDType?) ← floatingComputeArith? "`+=`" eTerm lhs rhs
            let e' : EOut :=
              { term := eTerm, dtype := lhs.dtype, shape := outShape,
                computeTerm := computeTerm?, computeDType? := computeDType? }
            -- Integer updates are checked like the binary operators they abbreviate.
            let e' ← signedNaturalArith env "integer +" (← `(tritonExpr| $i:ident + $e:tritonExpr)) e'
            let dt ← e'.dtype.term
            let sh ← e'.shape.term
            let exprTerm ←
              match e'.computeTerm with
              | some ce => pure ce
              | none => `(ComputeExpr.alg $e'.term)
            pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
              ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
              (name, e'.dtype, e'.shape, e'.computeDType?) :: env,
              e'.computeTerm.isSome)
      else
          let rhs0 := (← expandExpr env e).forgetStorageWidth
          let rhs ←
            match rhs0.dtype with
            | .nat => pure rhs0
            | .int => pure rhs0
            | _ => expandNatExpectedExpr env e
          ensureAlgorithmOnly "`+=` pointer offset" rhs
          let region : TSyntax `term := ⟨i.raw⟩
          let lhsTerm ← `(Op.ptrBase $region)
          let (bc, outShape) ← broadcastTerm SInfo.scalar rhs.shape "`+=` pointer offset"
          let outShapeTerm ← outShape.term
          let term ← pointerAddTerm bc lhsTerm rhs
          pure (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
            ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
            (name, .ptr, outShape, none) :: env,
            Bool.false)
  | `(tritonStmt| $i:ident -= $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let name := i.getId.toString
      unless env.any (fun entry => entry.1 == name) do
        Macro.throwError ("`-=`: unknown identifier `" ++ name ++ "`")
      let (lhsDType, lhsShape) ← lookupEnv env name
      if lhsDType == .ptr then
        let rhs0 := (← expandExpr env e).forgetStorageWidth
        let rhs ←
          match rhs0.dtype with
          | .nat => pure rhs0
          | .int => pure rhs0
          | _ => expandNatExpectedExpr env e
        ensureAlgorithmOnly "`-=` pointer offset" rhs
        let lhsShapeTerm ← lhsShape.term
        let lhsTerm ← `(Op.ref TileDType.ptr $lhsShapeTerm $nameLit)
        let (bc, outShape) ← broadcastTerm lhsShape rhs.shape "`-=` pointer offset"
        let outShapeTerm ← outShape.term
        let term ← pointerSubTerm env (← `(tritonExpr| -($e:tritonExpr))) bc lhsTerm rhs
        pure (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
          ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
          (name, .ptr, outShape, none) :: env,
          Bool.false)
      else if lhsDType == .blockPtr then
        Macro.throwError "`-=`: block pointer subtraction is not supported"
      else
      let lhsShapeTerm ← lhsShape.term
      let lhsDTypeTerm ← lhsDType.term
      let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
      let lhsComputeDType? := lookupComputeDType? env name
      let lhsComputeTerm? ←
        match lhsComputeDType? with
        | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
        | some .real => pure (some (← fp64ComputeExpr lhsTerm))
        | some _ =>
            Macro.throwError
              ("identifier `" ++ name ++ "` has unsupported compute dtype annotation")
        | none => pure none
      let lhs : EOut :=
        { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
          computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
      let rhs0 ← expandUpdateOperand i e
      let rhs ←
        if lhs.dtype == .real && rhs0.dtype == .nat then
          match ← expandLeanAntiquoteAs? .real e with
          | some out => pure out
          | none => pure rhs0
        else
          pure rhs0
      let (lhs, rhs) ← coerceRealArithOperands "`-=`" lhs rhs
      ensureComputeArithComposable "`-=` lhs" lhs
      ensureComputeArithComposable "`-=` rhs" rhs
      unless lhs.dtype == rhs.dtype do
        Macro.throwError "`-=`: dtype mismatch"
      let np ← lhs.dtype.numericProof
      let (bc, outShape) ← broadcastTerm lhs.shape rhs.shape "`-=`"
      let eTerm ← `(Op.sub $np $bc $lhs.term $rhs.term)
      let (computeTerm?, computeDType?) ← floatingComputeArith? "`-=`" eTerm lhs rhs
      let e' : EOut :=
        { term := eTerm, dtype := lhs.dtype, shape := outShape,
          computeTerm := computeTerm?, computeDType? := computeDType? }
      -- Integer updates are checked like the binary operators they abbreviate.
      let e' ← if e'.dtype == .nat then
          signedNaturalDifference env "integer -" (← `(tritonExpr| $i:ident - $e:tritonExpr)) e'
        else signedFit env "integer -" (← `(tritonExpr| $i:ident - $e:tritonExpr)) e'
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (name, e'.dtype, e'.shape, e'.computeDType?) :: env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident *= $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let name := i.getId.toString
      unless env.any (fun entry => entry.1 == name) do
        Macro.throwError ("`*=`: unknown identifier `" ++ name ++ "`")
      let (lhsDType, lhsShape) ← lookupEnv env name
      if lhsDType == .ptr || lhsDType == .blockPtr then
        Macro.throwError "`*=`: pointer multiplication is not supported"
      let lhsShapeTerm ← lhsShape.term
      let lhsDTypeTerm ← lhsDType.term
      let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
      let lhsComputeDType? := lookupComputeDType? env name
      let lhsComputeTerm? ←
        match lhsComputeDType? with
        | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
        | some .real => pure (some (← fp64ComputeExpr lhsTerm))
        | some _ =>
            Macro.throwError
              ("identifier `" ++ name ++ "` has unsupported compute dtype annotation")
        | none => pure none
      let lhs : EOut :=
        { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
          computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
      let rhs0 ← expandUpdateOperand i e
      let rhs ←
        if lhs.dtype == .real && rhs0.dtype == .nat then
          match ← expandLeanAntiquoteAs? .real e with
          | some out => pure out
          | none => pure rhs0
        else
          pure rhs0
      let (lhs, rhs) ← coerceRealArithOperands "`*=`" lhs rhs
      ensureComputeArithComposable "`*=` lhs" lhs
      ensureComputeArithComposable "`*=` rhs" rhs
      unless lhs.dtype == rhs.dtype do
        Macro.throwError "`*=`: dtype mismatch"
      let np ← lhs.dtype.numericProof
      let (bc, outShape) ← broadcastTerm lhs.shape rhs.shape "`*=`"
      let eTerm ← `(Op.mul $np $bc $lhs.term $rhs.term)
      let (computeTerm?, computeDType?) ← floatingComputeArith? "`*=`" eTerm lhs rhs
      let e' : EOut :=
        { term := eTerm, dtype := lhs.dtype, shape := outShape,
          computeTerm := computeTerm?, computeDType? := computeDType? }
      -- Integer updates are checked like the binary operators they abbreviate.
      let e' ← signedNaturalArith env "integer *" (← `(tritonExpr| $i:ident * $e:tritonExpr)) e'
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (name, e'.dtype, e'.shape, e'.computeDType?) :: env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident /= $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let name := i.getId.toString
      unless env.any (fun entry => entry.1 == name) do
        Macro.throwError ("`/=`: unknown identifier `" ++ name ++ "`")
      let (lhsDType, lhsShape) ← lookupEnv env name
      if lhsDType == .ptr || lhsDType == .blockPtr then
        Macro.throwError "`/=`: pointer division is not supported"
      let lhsShapeTerm ← lhsShape.term
      let lhsDTypeTerm ← lhsDType.term
      let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
      let lhsComputeDType? := lookupComputeDType? env name
      let lhsComputeTerm? ←
        match lhsComputeDType? with
        | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
        | some .real => pure (some (← fp64ComputeExpr lhsTerm))
        | some _ =>
            Macro.throwError
              ("identifier `" ++ name ++ "` has unsupported compute dtype annotation")
        | none => pure none
      let lhs : EOut :=
        { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
          computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
      let rhs0 ← expandUpdateOperand i e
      let rhs ←
        if lhs.dtype == .real && rhs0.dtype == .nat then
          match ← expandLeanAntiquoteAs? .real e with
          | some out => pure out
          | none => pure rhs0
        else
          pure rhs0
      let (lhs, rhs) ← coerceRealArithOperands "`/=`" lhs rhs
      ensureComputeArithComposable "`/=` lhs" lhs
      ensureComputeArithComposable "`/=` rhs" rhs
      unless lhs.dtype == rhs.dtype do
        Macro.throwError "`/=`: dtype mismatch"
      let np ← lhs.dtype.numericProof
      let (bc, outShape) ← broadcastTerm lhs.shape rhs.shape "`/=`"
      let eTerm ← `(Op.div $np $bc $lhs.term $rhs.term)
      let (computeTerm?, computeDType?) ← floatingComputeArith? "`/=`" eTerm lhs rhs
      let e' : EOut :=
        { term := eTerm, dtype := lhs.dtype, shape := outShape,
          computeTerm := computeTerm?, computeDType? := computeDType? }
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (name, e'.dtype, e'.shape, e'.computeDType?) :: env,
        e'.computeTerm.isSome)
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let signedWidth? := signedWidthIn env (Inference.regionSignedWidth? regionDTypes) v
      let unsignedWidth? := unsignedWidthIn env (Inference.regionUnsignedWidth? regionDTypes) v
      let v ← unsignedStoredValue p v
      let v ← boolStoredValue (← pointerDTypeHint p) v
      let v ← storedValueLoads v
      expandStore expandExpr expandStaticPtrExpr env p v kwargs (positionalMask := some mask)
        (destinationDType? := ← pointerDTypeHint p)
        (destinationUnsignedWidth? :=
          unsignedPointerWidth? env (Inference.regionUnsignedWidth? regionDTypes) p)
        (valueUnsignedWidth? := unsignedWidthIn env (Inference.regionUnsignedWidth? regionDTypes) v)
        (destinationInt16 :=
          (unsignedPointerWidth? [] (Inference.regionInt16Width? regionDTypes) p).isSome)
        (destinationFP64 := (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real)
        (sourceSignedWidth? := signedWidth?)
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr, $kw0:tritonMemKwarg $[, $kwargs:tritonMemKwarg]*)) => do
      let signedWidth? := signedWidthIn env (Inference.regionSignedWidth? regionDTypes) v
      let unsignedWidth? := unsignedWidthIn env (Inference.regionUnsignedWidth? regionDTypes) v
      let v ← unsignedStoredValue p v
      let v ← boolStoredValue (← pointerDTypeHint p) v
      let v ← storedValueLoads v
      expandStore expandExpr expandStaticPtrExpr env p v (#[kw0] ++ kwargs)
        (destinationDType? := ← pointerDTypeHint p)
        (destinationUnsignedWidth? :=
          unsignedPointerWidth? env (Inference.regionUnsignedWidth? regionDTypes) p)
        (valueUnsignedWidth? := unsignedWidthIn env (Inference.regionUnsignedWidth? regionDTypes) v)
        (destinationInt16 :=
          (unsignedPointerWidth? [] (Inference.regionInt16Width? regionDTypes) p).isSome)
        (destinationFP64 := (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real)
        (sourceSignedWidth? := signedWidth?)
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr)) => do
      let signedWidth? := signedWidthIn env (Inference.regionSignedWidth? regionDTypes) v
      let unsignedWidth? := unsignedWidthIn env (Inference.regionUnsignedWidth? regionDTypes) v
      let v ← unsignedStoredValue p v
      let v ← boolStoredValue (← pointerDTypeHint p) v
      let v ← storedValueLoads v
      expandStore expandExpr expandStaticPtrExpr env p v #[]
        (destinationDType? := ← pointerDTypeHint p)
        (destinationUnsignedWidth? :=
          unsignedPointerWidth? env (Inference.regionUnsignedWidth? regionDTypes) p)
        (valueUnsignedWidth? := unsignedWidthIn env (Inference.regionUnsignedWidth? regionDTypes) v)
        (destinationInt16 :=
          (unsignedPointerWidth? [] (Inference.regionInt16Width? regionDTypes) p).isSome)
        (destinationFP64 := (← fpPointerDType? fpSource.regions fpPtrElems p) == some .real)
        (sourceSignedWidth? := signedWidth?)
  | `(tritonStmt| tl.atomic_add($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let v ← atomicOperand "tl.atomic_add" p v
      -- The integer element type the sum is written to, when the pointer's
      -- storage records one: a declared uint32 or uint64 region, an int32
      -- element, or the int64 carrier `.int`.
      let width : Option (TSyntax `term) ←
        match unsignedPointerWidth? env (Inference.regionUnsignedWidth? regionDTypes) p with
        | some w =>
            let wl : TSyntax `num := Syntax.mkNumLit (toString w)
            pure (some (← `((⟨⟨Bool.false, $wl⟩, FitKind.wraps⟩ : IntCheck))))
        | none =>
            match ← pointerDTypeHint p with
            | some .int32 => pure (some (← `((⟨IntType.i32, FitKind.wraps⟩ : IntCheck))))
            | some .int => pure (some (← `((⟨IntType.i64, FitKind.wraps⟩ : IntCheck))))
            | _ => pure none
      expandAtomicAdd expandExpr expandStaticPtrExpr env p v kwargs width
        (fp32Literal := ← atomicFP32Literal p)
  | `(tritonStmt| tl.atomic_max($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_max" (← `(RMWOp.max)) Bool.false none p v kwargs
  | `(tritonStmt| tl.atomic_min($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_min" (← `(RMWOp.min)) Bool.false none p v kwargs
  | `(tritonStmt| tl.atomic_and($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_and" (← `(RMWOp.and)) Bool.true none p v kwargs
  | `(tritonStmt| tl.atomic_or($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_or" (← `(RMWOp.or)) Bool.true none p v kwargs
  | `(tritonStmt| tl.atomic_xor($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      expandCombiningAtomic "tl.atomic_xor" (← `(RMWOp.xor)) Bool.true none p v kwargs
  | `(tritonStmt| tl.atomic_xchg($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let mask ← atomicKwargs "tl.atomic_xchg" kwargs
      let v ← heldOperand "tl.atomic_xchg" 3 p v
      expandAtomicRMWCore "tl.atomic_xchg" (← `(RMWOp.xchg)) none p v none mask
  | `(tritonStmt| tl.atomic_cas($p:tritonExpr, $cmp:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      discard <| atomicKwargs "tl.atomic_cas" kwargs
      let cmp ← heldOperand "tl.atomic_cas" 3 p cmp
      let v ← heldOperand "tl.atomic_cas" 5 p v
      expandAtomicRMWCore "tl.atomic_cas" (← `(RMWOp.cas)) none p cmp (some v)
  | `(tritonStmt| tl.async_copy($dst:tritonExpr, $src:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) => do
      discard <| expandExpr env dst
      discard <| expandExpr env src
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.effectMarker "tl.async_copy"), env, Bool.true)
  | `(tritonStmt| tl.async_wait()) =>
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.effectMarker "tl.async_wait"), env, Bool.true)
  | `(tritonStmt| tl.debug_barrier()) =>
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.effectMarker "tl.debug_barrier"), env, Bool.true)
  | `(tritonStmt| tl.static_print($_msg:term)) =>
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.false) []), env,
        Bool.false)
  | `(tritonStmt| tl.device_assert($cond:tritonExpr $[, $_msg:str]? $[, mask = $mask?]?)) => do
      -- With the default `debug=False`, Triton 3.7.1 emits no `tt.assert`
      -- and no trap for `tl.device_assert` (offline sm_90 compile); only
      -- `debug=True` keeps the check. The model assumes the default, so the
      -- statement has no effect. Its operands are still expanded, so a
      -- malformed condition or mask is rejected.
      discard <| expandExpr env cond
      if let some mask := mask? then discard <| expandExpr env mask
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.alg (Stmt.ifThen (Op.constBool Bool.false) [])), env,
        Bool.false)
  | `(tritonStmt| $f:ident($_:tritonMethodArg,*)) =>
      Macro.throwErrorAt f ("`" ++ f.getId.eraseMacroScopes.toString ++
        "(…)` is not a statement: only the methods of a tensor descriptor bound by `d = tl.make_tensor_descriptor(…)` are")
  | `(tritonStmt| tl.__descriptor_write($kind:str, $last:tritonExpr, $p:tritonExpr,
      $mask:tritonExpr, $v:tritonExpr $[, $rows?:tritonExpr]?)) => do
      -- A tensor-descriptor `store`, `scatter` or atomic update, as the
      -- masked statement on the block's lanes: Triton 3.7.1 skips the lanes
      -- outside the tensor.
      let method := kind.getString
      let ctx := "tensor descriptor " ++ method
      let maskId := mkIdent `mask
      let otherId := mkIdent `other
      let probe ← `(tritonExpr| tl.load($p, $maskId:ident = $mask:tritonExpr, $otherId:ident = 0))
      let probe' ← expandExpr env probe
      let realBits := if ← float64Pointer p then 64 else 32
      let element ← descriptorElement env ctx probe' (← annotate probe) last (some realBits)
      if let some rows := rows? then
        checkDescriptorRows ctx (← expandExpr env rows) element last
      let v' ← expandExpr env v
      unless v'.shape.sameLengths probe'.shape do
        Macro.throwError (ctx ++ ": the value must have the descriptor's block shape; Triton rejects another")
      if method != "store" && method != "scatter" then
        -- Triton casts a stored value to the element type, and rejects an
        -- atomic operand of another type.
        let vAnnotated ← annotate v
        let valueElement ← descriptorElement env ctx v' vAnnotated (← `(tritonExpr| 1024))
        let valueElement := if v'.dtype == .real && v'.computeDType?.isNone then none else valueElement
        let sameKind := (v'.dtype == probe'.dtype) ||
          ([DInfo.int, .int32, .int8].contains v'.dtype && [DInfo.int, .int32, .int8].contains probe'.dtype)
        unless sameKind && (valueElement.isNone || element.isNone || valueElement == element) do
          Macro.throwError (ctx ++ ": the value must have the descriptor's element type; Triton rejects another")
        if let some (cls, bits) := element then
          let allowed : Bool :=
            if method == "atomic_add" then
              [("u", 32), ("i", 32), ("u", 64), ("f", 32), ("f", 16)].contains (cls, bits)
            else cls != "f" && (bits == 32 || bits == 64)
          unless allowed do
            if method != "atomic_add" && cls == "f" && bits == 16 then
              Macro.throwError (ctx ++ ": a 16-bit floating element type needs native TMA support in Triton, which depends on the target; it is not supported")
            Macro.throwError (ctx ++ ": Unsupported dtype; Triton rejects this element type")
      let stmt ← match method with
        | "store" | "scatter" => `(tritonStmt| tl.store($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_add" => `(tritonStmt| tl.atomic_add($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_min" => `(tritonStmt| tl.atomic_min($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_max" => `(tritonStmt| tl.atomic_max($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_and" => `(tritonStmt| tl.atomic_and($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_or" => `(tritonStmt| tl.atomic_or($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_xor" => `(tritonStmt| tl.atomic_xor($p, $v, $maskId:ident = $mask:tritonExpr))
        | _ => Macro.throwError (ctx ++ ": internal error: unknown descriptor statement")
      expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts stmt
  | `(tritonStmt| tl.assume($cond:tritonExpr)) => do
      -- Triton 3.7.1 emits `llvm.assume`: a program that reaches it with a
      -- false condition has no defined behaviour. The statement changes no
      -- value and has no execution when the condition is false.
      let known := match cond with
        | `(tritonExpr| $i:ident) => env.any (·.1 == i.getId.toString)
        | _ => Bool.true
      if writtenConstant env cond && !boolLiteralSyntax env cond ||
          (known && (← expandExpr env cond).dtype != .bool) then
        Macro.throwErrorAt cond "tl.assume: the condition must be a Bool; Triton does not compile a number here"
      let cond' ← expandBoolCondition env cond
      ensureDType .bool cond'.dtype "tl.assume condition"
      ensureShape SInfo.scalar cond'.shape "tl.assume condition"
      ensureAlgorithmOnly "tl.assume" cond'
      let stmt ← `(Stmt.ifThen (Op.lt ComparableDType.nat Broadcast.nil
        (Op.natRequire $cond'.term (Op.constNat 1)) (Op.constNat 0)) [])
      pure (stmt, ← `(ComputeStmt.alg $stmt), env, Bool.false)
  | `(tritonStmt| tl.device_print($_prefix:str $[, $args:tritonExpr]* $[, hex = $_hex?]?)) => do
      -- Printing changes no value. The operands are still expanded, so a
      -- malformed one is rejected.
      for arg in args do discard <| expandExpr env arg
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.alg (Stmt.ifThen (Op.constBool Bool.false) [])), env,
        Bool.false)
  | `(tritonStmt| tl.static_assert($cond:tritonExpr $[, $_msg:str]?)) => do
      -- Triton 3.7.1 rejects an assertion that is false, one that is a bare
      -- integer, and one that reads the launch. Those written with literals
      -- only are decided here.
      if literalCondition? cond == some Bool.false then
        Macro.throwErrorAt cond "tl.static_assert: the condition is false; Triton rejects this"
      if (literalInteger? cond).isSome then
        Macro.throwErrorAt cond
          "tl.static_assert: an integer is not a compile-time condition; Triton rejects this"
      let pointer := match cond with
        | `(tritonExpr| $i:ident) => env.any (·.1 == pointerArgumentKey i.getId.toString)
        | _ => Bool.false
      if pointer || floatConstantSyntax cond || certainPythonInteger env cond then
        Macro.throwErrorAt cond "tl.static_assert: a number or a pointer is not a compile-time condition; Triton rejects this"
      if let some name := runtimeName? env cond.raw then
        Macro.throwErrorAt cond
          s!"tl.static_assert: `{name}` has no value when the kernel is compiled; Triton rejects this"
      if readsLaunch cond.raw then
        Macro.throwErrorAt cond
          "tl.static_assert: the condition depends on the launch and cannot be decided at compile time; Triton rejects this"
      -- A condition on the constexpr arguments is a proposition about them: a
      -- kernel whose assertion fails does not compile, so it has no execution.
      let cond' ← expandBoolCondition env cond
      if literalCondition? cond == some Bool.true then
        return (← `(Stmt.ifThen (Op.constBool Bool.false) []),
          ← `(ComputeStmt.alg (Stmt.ifThen (Op.constBool Bool.false) [])), env, Bool.false)
      ensureDType .bool cond'.dtype "tl.static_assert condition"
      ensureShape SInfo.scalar cond'.shape "tl.static_assert condition"
      let stmt ← `(Stmt.ifThen (Op.lt ComparableDType.nat Broadcast.nil
        (Op.natRequire $cond'.term (Op.constNat 1)) (Op.constNat 0)) [])
      pure (stmt, ← `(ComputeStmt.alg $stmt), env, Bool.false)
  | `(tritonStmt| tl.for $i:ident in $($n:term) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      -- The index is an int32 tensor, as that of `for i in range(n)`.
      let bodyEnv := markTensorIndex ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| tl.for $i:ident in $n:num { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      -- The index is an int32 tensor, as that of `for i in range(n)`.
      let bodyEnv := markTensorIndex ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in range($stop:tritonExpr) { $stmts:tritonStmt* }) => do
      let startExpr ← `(tritonExpr| 0)
      if ← signedBounds startExpr stop then
        return ← expandSignedRange i startExpr stop (← `(tritonExpr| 1)) stmts
      let nameLit ← identAsStr i
      -- A bound that is a signed value, such as an int64 sum or
      -- `pid + -1`, makes the loop the signed one.
      let natural? ← try pure (some (← expandNatExpectedExpr env stop)) catch _ => pure none
      let some stop' := natural? |
        return ← expandSignedRange i startExpr stop (← `(tritonExpr| 1)) stmts
      ensureShape SInfo.scalar stop'.shape "range stop"
      let bodyEnv := markRangeIndex [startExpr, stop] ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      let zero ← `(Op.constNat 0)
      let one ← `(Op.constNat 1)
      pure (← `(Stmt.forRangeDyn $nameLit $zero $stop'.term $one [$algBody,*]),
        ← `(ComputeStmt.forRangeDyn $nameLit $zero $stop'.term $one [$computeBody,*]),
        env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in range($($start:term), $($stop:term), $($step:term)) { $stmts:tritonStmt* }) => do
      let startExpr ← `(tritonExpr| $($start:term))
      let stopExpr ← `(tritonExpr| $($stop:term))
      if ← signedBounds startExpr stopExpr then
        return ← expandSignedRange i startExpr stopExpr (← `(tritonExpr| $($step:term))) stmts
      let nameLit ← identAsStr i
      let bodyEnv := markTensorIndex ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forRange $nameLit $start $stop $step [$algBody,*]),
        ← `(ComputeStmt.forRange $nameLit $start $stop $step [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr) { $stmts:tritonStmt* }) => do
      if ← signedBounds start stop then
        return ← expandSignedRange i start stop (← `(tritonExpr| 1)) stmts
      -- A bound that is a signed value and not a natural number.
      let signedBound ← try
          discard <| expandNatExpectedExpr env start
          discard <| expandNatExpectedExpr env stop
          pure Bool.false
        catch _ => pure Bool.true
      if signedBound then
        return ← expandSignedRange i start stop (← `(tritonExpr| 1)) stmts
      let nameLit ← identAsStr i
      let start' ← expandNatExpectedExpr env start
      let stop' ← expandNatExpectedExpr env stop
      ensureShape SInfo.scalar start'.shape "range start"
      ensureShape SInfo.scalar stop'.shape "range stop"
      let bodyEnv := markRangeIndex [start, stop] ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      let one ← `(Op.constNat 1)
      pure (← `(Stmt.forRangeDyn $nameLit $start'.term $stop'.term $one [$algBody,*]),
        ← `(ComputeStmt.forRangeDyn $nameLit $start'.term $stop'.term $one [$computeBody,*]),
        env, bodyHasCompute)
  -- Triton counts down only for a step that is a negative Python integer.
  -- `-t` for a tensor `t` is a tensor: the loop counts up by it.
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, -$stop:tritonExpr, -$step:tritonExpr) { $stmts:tritonStmt* }) => do
      rejectNarrowIndex [start, (← `(tritonExpr| -$stop)), (← `(tritonExpr| -$step))]
      if tensorRangeStep step then
        return ← expandSignedRange i start (← `(tritonExpr| -$stop)) (← `(tritonExpr| -$step)) stmts Bool.true
      expandReverseRange i start stop step Bool.true stmts
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, -$step:tritonExpr) { $stmts:tritonStmt* }) => do
      rejectNarrowIndex [start, stop, (← `(tritonExpr| -$step))]
      if tensorRangeStep step then
        return ← expandSignedRange i start stop (← `(tritonExpr| -$step)) stmts Bool.true
      expandReverseRange i start stop step Bool.false stmts
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $step:tritonExpr) { $stmts:tritonStmt* }) => do
      rejectNarrowIndex [start, stop, step]
      -- A tensor step that is not a natural-number value: a signed tensor.
      let signedStep ← if tensorRangeStep step then
          try discard <| expandNatExpectedExpr env step; pure Bool.false
          catch _ => pure Bool.true
        else pure Bool.false
      if signedStep then
        return ← expandSignedRange i start stop step stmts Bool.true
      if ← signedBounds start stop then
        return ← expandSignedRange i start stop step stmts
      -- A bound that is a signed value and not a natural number.
      let signedBound ← try
          discard <| expandNatExpectedExpr env start
          discard <| expandNatExpectedExpr env stop
          pure Bool.false
        catch _ => pure Bool.true
      if signedBound then
        return ← expandSignedRange i start stop step stmts
      let nameLit ← identAsStr i
      let start' ← expandNatExpectedExpr env start
      let stop' ← expandNatExpectedExpr env stop
      let step' ← expandNatExpectedExpr env step
      ensureShape SInfo.scalar start'.shape "range start"
      ensureShape SInfo.scalar stop'.shape "range stop"
      ensureShape SInfo.scalar step'.shape "range step"
      let bodyEnv := markRangeIndex [start, stop, step] ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forRangeDyn $nameLit $start'.term $stop'.term $step'.term [$algBody,*]),
        ← `(ComputeStmt.forRangeDyn $nameLit $start'.term $stop'.term $step'.term [$computeBody,*]),
        env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in tl.static_range($($n:term)) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env) (fromZero := Bool.true)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in tl.static_range($n:num) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
        (fromZero := Bool.true) (count := some n.getNat)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in $($start:term), $($stop:term), $($step:term) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forRange $nameLit $start $stop $step [$algBody,*]),
        ← `(ComputeStmt.forRange $nameLit $start $stop $step [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in ascending $($start:term), $($stop:term), $($step:term) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex ((i.getId.toString, DInfo.int, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forRangeInt $nameLit (Op.constInt $start) (Op.constInt $stop) (Op.constNat $step) [$algBody,*]),
        ← `(ComputeStmt.forRangeInt $nameLit (Op.constInt $start) (Op.constInt $stop) (Op.constNat $step)
              [$computeBody,*]),
        env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in descending $($start:term), $($stop:term), $($step:term) { $stmts:tritonStmt* }) => do
      -- Counting down from `start` to above `stop` is counting `-i` up from
      -- `-start` to below `-stop`, as for a descending `range`.
      let nameLit ← identAsStr i
      let name := i.getId.toString
      let revName := "__rev_" ++ name
      let revNameLit : TSyntax `term := Syntax.mkStrLit revName
      let bodyEnv := markPythonIndex ((name, DInfo.int, SInfo.scalar, none) ::
        (revName, DInfo.int, SInfo.scalar, none) :: env)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      let revRef ← `(Op.ref TileDType.int [] $revNameLit)
      let idxTerm ← `(Op.sub NumericDType.int Broadcast.nil (Op.constInt 0) $revRef)
      let idxAssign ← `(Stmt.assign TileDType.int [] $nameLit $idxTerm)
      let computeIdxAssign ←
        `(ComputeStmt.assign TileDType.int [] $nameLit (ComputeExpr.alg $idxTerm))
      pure (← `(Stmt.forRangeInt $revNameLit (Op.constInt (-$start)) (Op.constInt (-$stop)) (Op.constNat $step)
              [$idxAssign, $algBody,*]),
        ← `(ComputeStmt.forRangeInt $revNameLit (Op.constInt (-$start)) (Op.constInt (-$stop)) (Op.constNat $step)
              [$computeIdxAssign, $computeBody,*]),
        env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in $($n:term) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env) (fromZero := Bool.true)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in $n:num { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex ((i.getId.toString, DInfo.nat, SInfo.scalar, none) :: env)
        (fromZero := Bool.true) (count := some n.getNat)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts bodyEnv pinned intPinned regionDTypes ptrElems fpSource
        (fpLoopProvenance fpSource.regions fpPtrElems i stmts.toList) facts stmts.toList
      checkLoopCarried bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| tl.if $cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) => do
      let cond' ← expandBoolCondition env cond
      ensureDType .bool cond'.dtype "tl.if condition"
      ensureShape SInfo.scalar cond'.shape "tl.if condition"
      let ((algThen, computeThen, thenEnv, thenHasCompute), (algElse, computeElse, elseEnv, elseHasCompute)) ←
        expandIfBranches cond thenStmts.toList elseStmts.toList
      let nextEnv ← joinBranches "tl.if" cond thenStmts.toList elseStmts.toList thenEnv elseEnv
      pure (← `(Stmt.ifThenElse $cond'.term [$algThen,*] [$algElse,*]),
        ← `(ComputeStmt.ifThenElse $cond'.term [$computeThen,*] [$computeElse,*]),
        nextEnv,
        cond'.computeTerm.isSome || thenHasCompute || elseHasCompute)
  | `(tritonStmt| tl.if $cond:tritonExpr { $stmts:tritonStmt* }) => do
      let cond' ← expandBoolCondition env cond
      ensureDType .bool cond'.dtype "tl.if condition"
      ensureShape SInfo.scalar cond'.shape "tl.if condition"
      let ((algBody, computeBody, bodyEnv, bodyHasCompute), _) ← expandIfBranches cond stmts.toList []
      let bodyEnv ← joinBranches "tl.if" cond stmts.toList [] bodyEnv env
      pure (← `(Stmt.ifThen $cond'.term [$algBody,*]),
        ← `(ComputeStmt.ifThen $cond'.term [$computeBody,*]),
        bodyEnv,
        bodyHasCompute)
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } else { $se:tritonStmt* }) =>
      expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { $se:tritonStmt* } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } else { $se:tritonStmt* }) =>
      expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { if $c2:tritonExpr { $s2:tritonStmt* } else { $se:tritonStmt* } } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } elif $c3:tritonExpr { $s3:tritonStmt* } else { $se:tritonStmt* }) =>
      expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { if $c2:tritonExpr { $s2:tritonStmt* } else { if $c3:tritonExpr { $s3:tritonStmt* } else { $se:tritonStmt* } } } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* }) =>
      expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* }) =>
      expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { if $c2:tritonExpr { $s2:tritonStmt* } } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } elif $c3:tritonExpr { $s3:tritonStmt* }) =>
      expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { if $c2:tritonExpr { $s2:tritonStmt* } else { if $c3:tritonExpr { $s3:tritonStmt* } } } }))
  | `(tritonStmt| if $cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) => do
      let cond' ← expandBoolCondition env cond
      ensureDType .bool cond'.dtype "if condition"
      ensureShape SInfo.scalar cond'.shape "if condition"
      let ((algThen, computeThen, thenEnv, thenHasCompute), (algElse, computeElse, elseEnv, elseHasCompute)) ←
        expandIfBranches cond thenStmts.toList elseStmts.toList
      let nextEnv ← joinBranches "if" cond thenStmts.toList elseStmts.toList thenEnv elseEnv
      pure (← `(Stmt.ifThenElse $cond'.term [$algThen,*] [$algElse,*]),
        ← `(ComputeStmt.ifThenElse $cond'.term [$computeThen,*] [$computeElse,*]),
        nextEnv,
        cond'.computeTerm.isSome || thenHasCompute || elseHasCompute)
  | `(tritonStmt| if $cond:tritonExpr { $stmts:tritonStmt* }) => do
      let cond' ← expandBoolCondition env cond
      ensureDType .bool cond'.dtype "if condition"
      ensureShape SInfo.scalar cond'.shape "if condition"
      let ((algBody, computeBody, bodyEnv, bodyHasCompute), _) ← expandIfBranches cond stmts.toList []
      let bodyEnv ← joinBranches "if" cond stmts.toList [] bodyEnv env
      pure (← `(Stmt.ifThen $cond'.term [$algBody,*]),
        ← `(ComputeStmt.ifThen $cond'.term [$computeBody,*]),
        bodyEnv,
        bodyHasCompute)
  | `(tritonStmt| while $cond:tritonExpr { $stmts:tritonStmt* }) => do
      -- Triton 3.7.1 needs a run-time Bool scalar as its condition.
      if compileTimeConstant env cond || boolLiteralSyntax env cond then
        Macro.throwErrorAt cond "while: the condition is known when the kernel is compiled; Triton rejects this"
      if (← expandExpr env cond).dtype != .bool then
        Macro.throwErrorAt cond "while: the condition must be a Bool; Triton rejects a number here"
      let cond' ← expandBoolCondition env cond
      ensureDType .bool cond'.dtype "while condition"
      ensureShape SInfo.scalar cond'.shape "while condition"
      -- A block pointer that the body assigns can be read only after the
      -- assignment, in the same iteration.
      let carried := (PythonForms.writtenNames stx.raw).map (·.toString) |>.eraseDups |>.filter fun name =>
        (env.find? (·.1 == name)).any (·.2.1 == .blockPtr)
      let env := carried.foldl markLostBlockPointer env
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← expandStmts env pinned intPinned
        regionDTypes ptrElems fpSource
        (fpBodyProvenance fpSource.regions fpPtrElems [] stmts.toList) facts stmts.toList
      checkLoopCarried env loopExitEnv
      pure (← `(Stmt.whileLoop $cond'.term [$algBody,*]),
        ← `(ComputeStmt.whileLoop $cond'.term [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| return) =>
      Macro.throwError "`return` is not supported at this place"
  | _ => Macro.throwUnsupported

private partial def isReturnStmt (st : TSyntax `tritonStmt) : MacroM Bool := do
  pure (st.raw.getKind == ``tritonReturn)

private partial def ifReturnCond? (st : TSyntax `tritonStmt) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  match st with
  | `(tritonStmt| if $cond:tritonExpr { $stmts:tritonStmt* }) => do
      match stmts.toList with
      | [st] =>
          if ← isReturnStmt st then
            pure (some cond)
          else
            pure none
      | _ => pure none
  | _ => pure none

private partial def staticIfParts? (env : Env) (st : TSyntax `tritonStmt) :
    Option (TSyntax `tritonExpr × List (TSyntax `tritonStmt) × List (TSyntax `tritonStmt)) :=
  let parts := match st with
    | `(tritonStmt| if $cond:tritonExpr { $ts:tritonStmt* } else { $es:tritonStmt* }) =>
        some (cond, ts.toList, es.toList)
    | `(tritonStmt| tl.if $cond:tritonExpr { $ts:tritonStmt* } else { $es:tritonStmt* }) =>
        some (cond, ts.toList, es.toList)
    | `(tritonStmt| if $cond:tritonExpr { $ts:tritonStmt* }) =>
        some (cond, ts.toList, [])
    | `(tritonStmt| tl.if $cond:tritonExpr { $ts:tritonStmt* }) =>
        some (cond, ts.toList, [])
    | _ => none
  parts.filter (fun (cond, _, _) => staticBoolCond? env cond)

partial def expandStmts (env : Env) (pinned intPinned : List String)
    (regionDTypes : Inference.RegionDTypes) (ptrElems : Inference.PtrElems)
    (fpSource : FPSourceContext) (fpPtrElems : FPPtrProvenance)
    (facts : StaticBoolFacts) (stmts : List (TSyntax `tritonStmt)) :
    MacroM (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) := do
  match stmts with
  | [] => pure (#[], #[], env, Bool.false)
  | st :: rest => do
      let entryEnv := env
      -- The index of an unrolled `tl.static_range` loop is a number here, and
      -- Python evaluates the arithmetic on it before Triton sees the statement.
      let st ← resolveStatement env st
      if Returns.isReturn st.raw then return (#[], #[], env, Bool.false)
      -- A statement with a block is rewritten statement by statement, with
      -- the variables known there.
      let st ← if st.raw.getArgs.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{" then
          pure st
        else pure ⟨← annotateIntegerCastTargets env regionDTypes ptrElems (← resolveShapes env st.raw)⟩
      if Inference.isRegionDirective st || st.raw.getKind == ``tritonCallSignature then
        return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts rest
      -- The program as written is expanded once more to be checked
      -- (`Returns.needsCheck`). There a `return` only ends its suite.
      let checking := env.any (·.1 == Returns.checkKey)
      rejectFloatConditions env st.raw
      -- Triton reads the condition before it chooses a path. In a path that it
      -- may not visit such a number has no value.
      let visited := !facts.any (·.1 == unvisitedPath)
      if st.raw.getNumArgs ≥ 2 && st.raw[0].isAtom &&
          ["if", "tl.if"].contains st.raw[0].getAtomVal.trimAscii.toString then
        if visited then rejectZeroDivision env st.raw[1]
        rejectDroppedDivision env st.raw[1]
      if Returns.ends st.raw && (← ifReturnCond? st).isNone then
        if !checking && (← Returns.paths (st :: rest) 1) > Returns.maxPaths then
          Macro.throwErrorAt st "`return`: the paths through this kernel that go on after an `if` with a \
            `return` are too many to write out"
        if let some iterations ← Returns.unroll? st then
          return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
            (iterations ++ rest)
      if checking && Returns.ends st.raw then
        if let some (cond, yes, no) ← Returns.ifParts? st then
          if let some chosen := literalTruth? cond then
            return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
              (Returns.untilReturn (if chosen then yes else no) ++ rest)
      -- Triton visits the path of an `if` that a known condition selects, and
      -- no other.
      if (← ifReturnCond? st).isNone then
        if let some (cond, yes, no) ← Returns.ifParts? st then
          if let some chosen := literalTruth? cond then
            return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
              ((if chosen then yes else no) ++ rest)
      rejectConstexprRedefinition env st
      checkLoopPointers regionDTypes ptrElems fpSource.regions fpPtrElems st
      -- `first` changes the register of `name` and is no statement of the
      -- kernel: the index of an unrolled loop stays a constexpr in Triton.
      let withRetyped (env : Env) (name : String) (first : TSyntax `tritonStmt) :
          MacroM (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) := do
        let (algFirst, computeFirst, firstEnv, firstHasCompute) ←
          expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts [first]
        let firstEnv := if nameIsPythonInteger env name then markLoopIndexKind firstEnv name Bool.true else firstEnv
        let (algRest, computeRest, restEnv, restHasCompute) ←
          expandStmts firstEnv pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts (st :: rest)
        return (algFirst ++ algRest, computeFirst ++ computeRest, restEnv, firstHasCompute || restHasCompute)
      -- A loop that assigns a signed value to a variable held as a natural
      -- number: the variable is converted before the loop. In Triton both
      -- are the same integer type.
      if st.raw.getNumArgs ≥ 1 && st.raw[0].isAtom &&
          ["for", "tl.for"].contains st.raw[0].getAtomVal.trimAscii.toString then
        let carried : Option String ←
          try
            discard <| expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts st
            pure none
          catch
            | .error _ message =>
                if message.startsWith loopSignedCarryPrefix then
                  pure (some (message.drop loopSignedCarryPrefix.length).toString)
                else pure none
            | _ => pure none
        if let some name := carried then
          unless env.any (fun e => e.1 == name) do
            return ← expandStmts ((loopIndexRetypedPrefix ++ name, DInfo.nat, SInfo.scalar, none) :: env)
              pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts (st :: rest)
          let x := mkIdent (Name.mkSimple name)
          let first ← if envSignedWidth? env name == some 64 then
              `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int64))
            else `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int32))
          return ← withRetyped env name first
      -- Triton unrolls `tl.static_range`: each iteration is the body with the
      -- index bound to a Python integer, so a variable may change type from
      -- one iteration to the next and is still defined after the loop. The
      -- DSL keeps the loop as a loop over typed registers when that is
      -- possible, and otherwise expands the iterations one after another.
      if let `(tritonStmt| for $i:ident in tl.static_range($n:num) { $body:tritonStmt* }) := st then
        let loop ← `(tritonStmt| tl.static_range $i:ident in $n:num { $body:tritonStmt* })
        let leavesType : Macro.Exception → Bool
          | .error _ message => message.startsWith indexRangePrefix
          | _ => Bool.false
        if n.getNat > RangeForms.maxIterations then
          try
            return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
              (loop :: rest)
          catch failure =>
            if let .error _ message := failure then
              if message.startsWith indexRangePrefix then
                let limit := (message.drop indexRangePrefix.length).toString
                Macro.throwErrorAt st (if limit.isEmpty then indexRangeMessage else limit)
            throw failure
        else
          let unrolled ← RangeForms.iterations i ((List.range n.getNat).map Int.ofNat) body
          -- A name the body assigns for the first time, and the index, are
          -- read after the loop only in the unrolled form.
          let rec assignedIn (raw : Syntax) : List String :=
            let here :=
              if raw.getNumArgs ≥ 2 && raw[0].isIdent && raw[1].isAtom &&
                  ["=", ":=", "+=", "-=", "*=", "/=", ">>="].contains raw[1].getAtomVal.trimAscii.toString then
                [raw[0].getId.toString]
              else []
            raw.getArgs.foldl (fun acc child => acc ++ assignedIn child) here
          let firstAssigned := i.getId.toString ::
            ((body.toList.flatMap fun st => assignedIn st.raw).filter fun name =>
              !env.any fun entry => entry.1 == name)
          let readAfter := rest.any fun st =>
            (st.raw.find? fun node => node.isIdent && firstAssigned.contains node.getId.toString).isSome
          -- An index of an outer loop that this body assigns is a variable
          -- from that iteration on.
          let reassigned := (assignedInLoop st.raw).any fun name => (envPythonInteger? env name).isSome
          if readAfter || reassigned then
            return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
              (unrolled.toList ++ rest)
          try
            return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
              (loop :: rest)
          catch asLoop =>
            try
              return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
                (unrolled.toList ++ rest)
            catch inIteration =>
              -- What Triton says of a number that leaves its type is said of
              -- the iteration in which it does.
              throw (if leavesType asLoop || leavesType inIteration then inIteration else asLoop)
      if let `(tritonStmt| tl.param $name:ident : $dt:tritonDType) := st then
        let key := name.getId.toString
        if env.any (fun binding => binding.1 == key) then
          Macro.throwError ("tl.param: register already bound: " ++ key)
        let binding ← match dt with
          | `(tritonDType| tl.int64) =>
              pure (key, DInfo.int, SInfo.scalar, none)
          | _ => do
              let precision ← expandDType dt
              unless precision == .fp32 || precision == .real do
                Macro.throwError "tl.param: only FP32, FP64 and Int64 scalar arguments are supported"
              pure (key, DInfo.real, SInfo.scalar, some precision)
        let nextEnv := if binding.2.1 == DInfo.int then markSigned 64 (binding :: env) else binding :: env
        return ← expandStmts nextEnv pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts rest
      -- An atomic inside a larger expression runs before the statement.
      if let some statements ← EvaluationOrder.computeAtomicsFirst? env st then
        return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
          (statements ++ rest)
      if !checking && Returns.ends st.raw && (← ifReturnCond? st).isNone then
        if let some (cond, yes, no) ← Returns.ifParts? st then
          let known := match literalTruth? cond with
            | some value => some value
            | none => knownStaticBool? env facts cond
          if let some chosen := known then
            return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
              ((if chosen then yes else no) ++ rest)
          let test : TSyntax `tritonExpr := ⟨← annotateMachineLoadCasts regionDTypes ptrElems cond.raw⟩
          let test' ← expandBoolCondition env test
          ensureDType .bool test'.dtype "if condition"
          ensureShape SInfo.scalar test'.shape "if condition"
          let path (taken : Bool) (suite : List (TSyntax `tritonStmt)) :=
            expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems
              (withStaticBool env facts cond taken) (suite ++ rest)
          let (algYes, computeYes, _, computesYes) ← path Bool.true yes
          let (algNo, computeNo, exitEnv, computesNo) ← path Bool.false no
          let computes := test'.computeTerm.isSome || computesYes || computesNo
          if algNo.isEmpty then
            return (#[← `(Stmt.ifThen $test'.term [$algYes,*])],
              #[← `(ComputeStmt.ifThen $test'.term [$computeYes,*])], exitEnv, computes)
          if algYes.isEmpty then
            let negated ← `(Op.boolNot $test'.term)
            return (#[← `(Stmt.ifThen $negated [$algNo,*])],
              #[← `(ComputeStmt.ifThen $negated [$computeNo,*])], exitEnv, computes)
          return (#[← `(Stmt.ifThenElse $test'.term [$algYes,*] [$algNo,*])],
            #[← `(ComputeStmt.ifThenElse $test'.term [$computeYes,*] [$computeNo,*])], exitEnv, computes)
      match ← ifReturnCond? st with
      | some cond => do
          if let some value := knownStaticBool? env facts cond then
            if value then
              return (#[], #[], env, Bool.false)
            else
              return ← expandStmts env pinned intPinned regionDTypes ptrElems
                fpSource fpPtrElems facts rest
          let cond : TSyntax `tritonExpr :=
            ⟨← annotateMachineLoadCasts regionDTypes ptrElems cond.raw⟩
          let cond' ← expandBoolCondition env cond
          ensureDType .bool cond'.dtype "return condition"
          ensureShape SInfo.scalar cond'.shape "return condition"
          let (algRest, computeRest, restEnv, restHasCompute) ←
            expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts rest
          let negCond ← `(Op.boolNot $cond'.term)
          pure (#[
              ← `(Stmt.ifThen $negCond [$algRest,*])
            ], #[
              ← `(ComputeStmt.ifThen $negCond [$computeRest,*])
            ], restEnv, cond'.computeTerm.isSome || restHasCompute)
      | none => do
          -- A repeated constexpr test inside an already selected path has
          -- only one reachable arm. Expand that arm before dtype checking:
          -- the other arm may mention bindings that do not exist on this path.
          if let some (cond, thenStmts, elseStmts) := staticIfParts? env st then
            if let some value := knownStaticBool? env facts cond then
              return ← expandStmts env pinned intPinned regionDTypes ptrElems
                fpSource fpPtrElems facts ((if value then thenStmts else elseStmts) ++ rest)
          -- A constexpr cast may change the register carrier or arithmetic
          -- precision on just one path. Expand the remaining source under
          -- each path's bindings instead of reading the true-arm register on
          -- both paths. Keep the original condition and every source action.
          -- Nested branches retain their rebinding history for the same check.
          if !rest.isEmpty then
            if let some (cond, thenStmts, elseStmts) := staticIfParts? env st then
              let (_, _, thenEnv, _) ← expandStmts env pinned intPinned regionDTypes
                ptrElems fpSource fpPtrElems (withStaticBool env facts cond Bool.true) thenStmts
              let (_, _, elseEnv, _) ← expandStmts env pinned intPinned regionDTypes
                ptrElems fpSource fpPtrElems (withStaticBool env facts cond Bool.false) elseStmts
              if staticBranchChangesType env
                  (staticBranchExitEnv env thenEnv thenStmts)
                  (staticBranchExitEnv env elseEnv elseStmts) then
                let thenTail := (thenStmts ++ rest).toArray
                let elseTail := (elseStmts ++ rest).toArray
                let branched ← `(tritonStmt| if $cond { $thenTail* } else { $elseTail* })
                let (alg, compute, nextEnv, hasCompute) ← expandStmt env pinned intPinned
                  regionDTypes ptrElems fpSource fpPtrElems facts branched
                return (#[alg], #[compute], nextEnv, hasCompute)
          -- A `tl.static_range` loop that stays a loop cannot assign the index
          -- of an unrolled one.
          if isStaticLoop st.raw then
            if let some name := (assignedInLoop st.raw).find? fun name =>
                (envPythonInteger? env name).isSome || envIsPythonIndex env name then
              Macro.throwErrorAt st s!"`{name}` is the index of a `tl.static_range` loop, and a loop inside it \
                assigns it; the DSL supports that only where the count of the inner loop is a number of at \
                most {RangeForms.maxIterations}"
          -- The register of a small integer literal: floating when the next
          -- statement that assigns the variable is a `tl.static_range` loop
          -- whose first iteration, read with the literal as Triton reads it,
          -- gives the variable a floating type. Small literals are exact in
          -- every floating type.
          let env ← match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) =>
                match pythonIntegerLiteralValue? e with
                | some value =>
                    let name := i.getId.toString
                    let rec assigns (raw : Syntax) : Bool :=
                      (raw.getNumArgs ≥ 2 && raw[0].isIdent && raw[0].getId.toString == name &&
                        raw[1].isAtom &&
                        ["=", ":=", "+=", "-=", "*=", "/=", ">>="].contains raw[1].getAtomVal.trimAscii.toString) ||
                      raw.getArgs.any assigns
                    match rest.findIdx? (fun later => assigns later.raw) with
                    | some index =>
                        let iteration : Option (Ident × Array (TSyntax `tritonStmt)) :=
                          match rest[index]! with
                          | `(tritonStmt| for $j:ident in tl.static_range($_:num) { $body:tritonStmt* }) =>
                              some (j, body)
                          | `(tritonStmt| for $j:ident in tl.static_range($($_:term)) { $body:tritonStmt* }) =>
                              some (j, body)
                          | _ => none
                        match iteration with
                        | some (j, body) =>
                            if value.natAbs ≤ 8 then
                              try
                                let zero := Syntax.mkNumLit "0" pythonIndexLiteralInfo
                                let first ← `(tritonStmt| $j:ident = $zero:num)
                                let (_, _, trial, _) ← expandStmts env pinned intPinned regionDTypes
                                  ptrElems fpSource fpPtrElems facts
                                  (st :: rest.take index ++ [first] ++ body.toList)
                                let floating : Bool := match trial.find? (fun entry => entry.1 == name) with
                                  | some (_, dtype, _, _) =>
                                      dtype == .real || dtype == .fp32 || dtype == .fp16 ||
                                        dtype == .bf16 || dtype == .f8e4 || dtype == .f8e5
                                  | none => Bool.false
                                if floating == Bool.true then
                                  pure ((floatingLiteralRegisterKey name, DInfo.real, SInfo.scalar, none) :: env)
                                else pure env
                              catch _ => pure env
                            else pure env
                        | none => pure env
                    | none => pure env
                | none => pure env
            | _ => pure env
          -- A negative literal added to a pointer is a subtraction.
          -- A pointer expression: a pointer name and offsets added to it,
          -- with no call in it.
          let namesPointer (node : Syntax) : Bool :=
            (node.find? fun n => n.isIdent &&
              (regionDTypes.any (·.1 == n.getId.toString) || ptrElems.any (·.1 == n.getId.toString))).isSome &&
            (node.find? fun n => n.isAtom && n.getAtomVal.trimAscii.toString.endsWith "(" &&
              n.getAtomVal.trimAscii.toString != "(").isNone
          let st : TSyntax `tritonStmt := ⟨← st.raw.replaceM fun node => do
            match (⟨node⟩ : TSyntax `tritonExpr) with
            | `(tritonExpr| $p:tritonExpr + -$n:num) | `(tritonExpr| $p:tritonExpr + (-$n:num)) =>
                if namesPointer p.raw && n.getNat ≤ 2 ^ 63 then return some (← `(tritonExpr| $p - $n:num)).raw
                else return none
            | _ => return none⟩
          -- An operand of a returning atomic that is computed from a variable
          -- is assigned to a variable first, converted to the element type as
          -- Triton converts it (see `heldOperand`).
          let returningAtomics := ["tl.atomic_xchg(", "tl.atomic_max(", "tl.atomic_min(",
            "tl.atomic_and(", "tl.atomic_or(", "tl.atomic_xor(", "tl.atomic_cas("]
          let atomicCall? : Option Syntax := match st with
            | `(tritonStmt| $_:ident = $value:tritonExpr) => some value.raw
            | _ => some st.raw
          if let some call := atomicCall? then
            rejectKnownAtomicMask env call
            -- A tensor-descriptor atomic is the pointer atomic on its lanes;
            -- its operand is the fifth argument of the internal statement.
            let descriptorWrite := call.getNumArgs ≥ 10 && call[0].isAtom &&
              call[0].getAtomVal.trimAscii.toString == "tl.__descriptor_write("
            if descriptorWrite || (call.getNumArgs ≥ 4 && call[0].isAtom &&
                returningAtomics.contains call[0].getAtomVal.trimAscii.toString) then
              let request : Option (Syntax × Nat) ←
                try
                  discard <| expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts st
                  pure none
                catch
                  | .error converted message =>
                      if message.startsWith atomicOperandPrefix then
                        pure (some (converted, (message.drop atomicOperandPrefix.length).toString.toNat!))
                      else pure none
                  | _ => pure none
              let pointerRequest ←
                try
                  discard <| expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts st
                  pure Bool.false
                catch
                  | .error _ message => pure (message == atomicPointerPrefix)
                  | _ => pure Bool.false
              if pointerRequest then
                let pointer := if descriptorWrite then call[5] else call[1]
                let earlier := (env.filter fun entry => entry.1.startsWith atomicPointerPrefix).length
                let held := mkIdent (Name.mkSimple (atomicPointerPrefix ++ toString earlier))
                let heldValue ← `(tritonExpr| $held:ident)
                let pointerSyntax : TSyntax `tritonExpr := ⟨pointer⟩
                let first ← `(tritonStmt| $held:ident = $pointerSyntax:tritonExpr)
                let second : TSyntax `tritonStmt := ⟨← st.raw.replaceM fun node =>
                  if node == pointer then return some heldValue.raw else return none⟩
                return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
                  (first :: second :: rest)
              if let some (converted, place) := request then
                let operand := if descriptorWrite then call[9] else call[place]
                let converted : TSyntax `tritonExpr := ⟨converted⟩
                let earlier := (env.filter fun entry => entry.1.startsWith atomicOperandPrefix).length
                let held := mkIdent (Name.mkSimple (atomicOperandPrefix ++ toString earlier))
                let heldValue ← `(tritonExpr| $held:ident)
                let first ← `(tritonStmt| $held:ident = $converted:tritonExpr)
                let second : TSyntax `tritonStmt := ⟨← st.raw.replaceM fun node =>
                  if node == operand then return some heldValue.raw else return none⟩
                return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
                  (first :: second :: rest)
              -- A computed `mask=` likewise.
              -- A descriptor's mask is the fourth argument of its statement; it
              -- is hoisted for the atomics that return a value.
              let descriptorReturning := descriptorWrite && call[1].isStrLit?.any fun method =>
                ["atomic_min", "atomic_max", "atomic_and", "atomic_or", "atomic_xor"].contains method
              if !descriptorWrite || descriptorReturning then
                let mut maskExpr? : Option Syntax := if descriptorWrite then some call[7] else none
                for node in call.topDown do
                  if maskExpr?.isNone && node.getNumArgs == 3 && node[0].isIdent &&
                      node[0].getId == `mask && node[1].isAtom then
                    maskExpr? := some node[2]
                if let some maskExpr := maskExpr? then
                  let mut maskNames := 0
                  for node in maskExpr.topDown do
                    if node.isIdent then maskNames := maskNames + 1
                  if maskNames > 0 && !maskExpr[0].isIdent then
                    let earlier := (env.filter fun entry => entry.1.startsWith atomicMaskPrefix).length
                    let held := mkIdent (Name.mkSimple (atomicMaskPrefix ++ toString earlier))
                    let heldValue ← `(tritonExpr| $held:ident)
                    let maskSyntax : TSyntax `tritonExpr := ⟨maskExpr⟩
                    let first ← `(tritonStmt| $held:ident = $maskSyntax:tritonExpr)
                    let second : TSyntax `tritonStmt := ⟨← st.raw.replaceM fun node =>
                      if node == maskExpr then return some heldValue.raw else return none⟩
                    return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
                      (first :: second :: rest)
          -- `v = tl.atomic_add(P, x)`: the value is the one the cell held. The
          -- cell is read, then the sum is written, as two statements: one
          -- program runs alone in the model, so nothing comes between them.
          -- The sum keeps the integer wrap and float rounding of the
          -- statement `tl.atomic_add`.
          if let `(tritonStmt| $target:ident = tl.atomic_add($p:tritonExpr, $v:tritonExpr
              $[, $kwargs:tritonMemKwarg]*)) := st then
            let earlier := (env.filter fun entry => entry.1.startsWith atomicValuePrefix).length
            let held := mkIdent (Name.mkSimple (atomicValuePrefix ++ toString earlier))
            let maskKwarg? := kwargs.find? fun kwarg =>
              kwarg.raw.getNumArgs == 3 && kwarg.raw[0].isIdent && kwarg.raw[0].getId == `mask
            let first ← match maskKwarg? with
              | some maskKwarg => `(tritonStmt| $held:ident = tl.load($p:tritonExpr, $maskKwarg:tritonMemKwarg))
              | none => `(tritonStmt| $held:ident = tl.load($p:tritonExpr))
            let second ← `(tritonStmt| tl.atomic_add($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*))
            let third ← `(tritonStmt| $target:ident = $held:ident)
            return ← expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts
              (first :: second :: third :: rest)
          let st ← unsignedAssignment env st (Inference.regionUnsignedWidth? regionDTypes)
          -- Triton 3.7.1 rejects a kernel with a `return` that it compiles
          -- inside a `for` or `while` loop. One under a constexpr condition
          -- that does not hold is not compiled there.
          let loopHead := st.raw.getNumArgs ≥ 1 && st.raw[0].isAtom &&
            ["for", "tl.for", "while", "tl.while"].contains st.raw[0].getAtomVal.trimAscii.toString
          if loopHead && (st.raw.find? (fun node =>
              node.isAtom && node.getAtomVal.trimAscii.toString == "return")).isSome then
            Macro.throwErrorAt st "`return` inside a `for` or `while` loop: Triton rejects this, unless a constexpr condition leaves the `return` out, which the DSL does not support"
          let st ← signedAssignment env st
          let st ← wrapUnsignedOther env (Inference.regionUnsignedWidth? regionDTypes) st
          -- A float literal assigned to a variable is an fp32 tensor in
          -- Triton: the variable holds the literal's fp32 value.
          let st ← match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) => do
                -- Python evaluates arithmetic on literals first.
                let value := (← foldedPythonNumber? e).getD e
                if floatLiteralSyntax value then do
                  let value ← fp32AssignedLiteral value
                  `(tritonStmt| $i:ident = $value:tritonExpr)
                else if (pythonIntegerLiteralValue? value).isSome && value != e then
                  `(tritonStmt| $i:ident = $value:tritonExpr)
                else pure st
            | _ => pure st
          -- `a op= e` is `a = a op e` in Python.
          let st ← (do
            let raw := st.raw
            let operation? : Option String :=
              if raw.isOfKind ``tritonAugFloorDiv then some "//"
              else if raw.isOfKind ``tritonAugMod then some "%"
              else if raw.isOfKind ``tritonAugAnd then some "&"
              else if raw.isOfKind ``tritonAugOr then some "|"
              else if raw.isOfKind ``tritonAugXor then some "^"
              else if raw.isOfKind ``tritonAugShl then some "<<"
              else if raw.isOfKind ``tritonAugShr then some ">>"
              else none
            match operation? with
            | none => pure st
            | some operation =>
                let i : Ident := ⟨raw[0]⟩
                let e : TSyntax `tritonExpr := ⟨raw[raw.getNumArgs - 1]⟩
                -- A written integer stays one; any other operand is one
                -- operand whatever operators it holds.
                let e : TSyntax `tritonExpr ←
                  if (writtenIntegerValue? e).isSome then pure e else `(tritonExpr| ($e))
                match operation with
                | "//" => `(tritonStmt| $i:ident = $i:ident // $e)
                | "%" => `(tritonStmt| $i:ident = $i:ident % $e)
                | "&" => `(tritonStmt| $i:ident = $i:ident & $e)
                | "|" => `(tritonStmt| $i:ident = $i:ident | $e)
                | "^" => `(tritonStmt| $i:ident = $i:ident ^ $e)
                | "<<" => `(tritonStmt| $i:ident = $i:ident << $e)
                | _ => `(tritonStmt| $i:ident = $i:ident >> $e))
          -- A Python integer a statement assigns, stores or loops over is
          -- made a tensor.
          let pointer (name : String) : Bool := regionDTypes.any (·.1 == name) || ptrElems.any (·.1 == name)
          rejectNonrepresentableInteger env pointer st.raw
          if visited then rejectZeroDivision env st.raw
          rejectDroppedDivision env st.raw
          checkIndexNumbers env pointer st.raw
          let loopBody? := loopSuite? st.raw
          if let some (whileLoop, body) := loopBody? then
            rejectCarriedPointer env whileLoop
              ((env.map (·.1)).filter (envIsLostBlockPointer env)) st.raw body rest
          -- A statement that only copies, moves or chooses a lost block
          -- pointer makes another lost one.
          let pointerCopy? : Option (String × TSyntax `tritonExpr) := match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) =>
                if BlockPointers.copies e then some (i.getId.toString, e) else none
            | _ => none
          let lostCopy := pointerCopy?.any fun (_, e) =>
            BlockPointers.lostValue (BlockPointers.pointerValue env) (fun name => envIsLostBlockPointer env name.toString)
              (staticConditionSyntax env) e
          let lostMark := lostBlockPointerKey ""
          let heldMark := "held " ++ lostMark
          let env : Env := if !lostCopy then env else
            (lostPointerCopyKey, .nat, .dims [], none) :: env.map fun entry =>
              if entry.1.startsWith lostMark then ("held " ++ entry.1, entry.2) else entry
          let readable (env : Env) : Env := if !lostCopy then env else
            (env.filter (·.1 != lostPointerCopyKey)).map fun entry =>
              if entry.1.startsWith heldMark then ((entry.1.drop 5).toString, entry.2) else entry
          -- A runtime `if` that assigns a signed int32 value to a variable
          -- held as a natural int32 value on one path only: the variable is
          -- converted before the `if`. In Triton both are the same type.
          let expanded ←
            try
              pure (Sum.inl (← expandStmt env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts st))
            catch failure =>
              match failure with
              | .error _ message =>
                  if message.startsWith branchSignedCarryPrefix then
                    pure (Sum.inr (Bool.false, (message.drop branchSignedCarryPrefix.length).toString))
                  -- The same for a loop that reaches this point in another
                  -- spelling than `for` (a `while` loop, a lowered one).
                  else if message.startsWith loopSignedCarryPrefix then
                    pure (Sum.inr (Bool.true, (message.drop loopSignedCarryPrefix.length).toString))
                  -- A loop with a named count is not written out, and neither
                  -- is a loop around it.
                  else if message.startsWith indexRangePrefix && isStaticLoop st.raw && !isShortStaticLoop st &&
                      !env.any (·.1.startsWith (pythonIndexKey "")) then
                    let limit := (message.drop indexRangePrefix.length).toString
                    Macro.throwErrorAt st (if limit.isEmpty then indexRangeMessage else limit)
                  -- No iteration can read the pointer that the loop carries.
                  else if message.startsWith loopLostPointerPrefix &&
                      !envIsLostBlockPointer entryEnv (message.drop loopLostPointerPrefix.length).toString then
                    if let some (_, body) := loopBody? then
                      rejectCarriedPointer env Bool.false [(message.drop loopLostPointerPrefix.length).toString]
                        st.raw body rest
                    return ← expandStmts (markLostBlockPointer entryEnv (message.drop loopLostPointerPrefix.length).toString)
                      pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts (st :: rest)
                  else throw failure
              | _ => throw failure
          let (algTerm, computeTerm, nextEnv, stmtHasCompute) ← match expanded with
            | .inl result => pure result
            | .inr (loop, name) =>
                if loop && !entryEnv.any (fun e => e.1 == name) then
                  return ← expandStmts ((loopIndexRetypedPrefix ++ name, DInfo.nat, SInfo.scalar, none) :: entryEnv)
                    pinned intPinned regionDTypes ptrElems fpSource fpPtrElems facts (st :: rest)
                let x := mkIdent (Name.mkSimple name)
                let first ← if envSignedWidth? entryEnv name == some 64 then
                    `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int64))
                  else `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int32))
                return ← withRetyped entryEnv name first
          -- The uint32 record follows the value through arithmetic and through
          -- pointer variables.
          -- So does the width of a signed integer, which the carrier drops.
          -- An argument of the kernel has the type declared for it.
          let nextEnv := match boundRuntimeInteger? env st with
            | some (name, signed, width) =>
                if signed then insertRecord (signedValueKey width name, .int, .dims [], none) name nextEnv
                else insertRecord (unsignedValueKey width name, .nat, .dims [], none) name nextEnv
            | none => followSigned env
                (followUnsigned env nextEnv (Inference.regionUnsignedWidth? regionDTypes) st)
                (Inference.regionSignedWidth? regionDTypes) st
          -- A variable assigned a literal is a Python number in Triton.
          let nextEnv := match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) =>
                -- The index of an iteration has no tensor type.
                let nextEnv := if isPythonIndexLiteral e.raw then
                    nextEnv.dropWhile (·.1.endsWith (": " ++ i.getId.toString))
                  else nextEnv
                match nextEnv with
                | entry :: _ =>
                    if entry.1 != i.getId.toString then nextEnv
                    else match pythonIntegerLiteralValue? e with
                      | some value =>
                          if entry.2.1 == .real || entry.2.1 == .nat || entry.2.1 == .int then
                            -- Triton makes an assigned integer literal an
                            -- int32 tensor: its uses read the register. Only
                            -- the index of an unrolled `tl.static_range` loop
                            -- is a Python integer whose uses are the literal.
                            if isPythonIndexLiteral e.raw then markPythonInteger value nextEnv
                            else markIntegerLiteralTensor value nextEnv
                          else nextEnv
                      | none =>
                          if floatLiteralSyntax e then
                            -- Triton makes the assigned float an fp32
                            -- tensor: arithmetic on the variable is fp32.
                            let typed : Env := match nextEnv with
                              | (name, .real, shape, none) :: rest =>
                                  (name, .real, shape, some .fp32) :: rest
                              | other => other
                            markFloatLiteral typed
                          else nextEnv
                | [] => nextEnv
            | _ => nextEnv
          -- Every assigned integer variable has a Triton type.
          let nextEnv := recordAssignedIntegerTypes env nextEnv st
          let nextEnv := readable nextEnv
          let nextEnv := match pointerCopy? with
            | some (name, e) =>
                if (nextEnv.find? (·.1 == name)).any (·.2.1 == .blockPtr) then
                  if lostCopy then markLostBlockPointer nextEnv name
                  else match withoutParentheses e with
                    | `(tritonExpr| $source:ident) =>
                        BlockPointers.markCopy name (BlockPointers.pointerValue env source.getId) nextEnv
                    | _ => nextEnv
                else nextEnv
            | none => nextEnv
          -- After a `range` loop its index name is undefined in Triton.
          let nextEnv :=
            let raw := st.raw
            if raw.getNumArgs ≥ 2 && raw[0].isAtom &&
                ["for", "tl.for"].contains raw[0].getAtomVal.trimAscii.toString && raw[1].isIdent &&
                !(raw.find? (fun n => n.isAtom && n.getAtomVal.trimAscii.toString == "tl.static_range")).isSome then
              markFinishedLoopIndex nextEnv raw[1].getId.toString
            else nextEnv
          let nextEnv :=
            let raw := st.raw
            if raw.getNumArgs ≥ 2 && raw[0].isAtom && raw[1].isIdent then
              let word := raw[0].getAtomVal.trimAscii.toString
              if ["for", "tl.for", "tl.static_range"].contains word then
                markLoopIndexKind nextEnv raw[1].getId.toString (isStaticLoop raw)
              else nextEnv
            else nextEnv
          -- Thread the pointer element-dtype map the same way `env` is threaded:
          -- prepend this statement's bindings so the *rest* of the block resolves
          -- a pointer name to its most recent binding, not the body's last one.
          let nextPtrElems := Inference.ptrElemsAfterStmt regionDTypes ptrElems st
          -- Storage evidence after the final statement is never consumed.
          -- Enclosing control-flow continuations analyze their full source
          -- block separately, so their branch-conflict checks remain intact.
          let nextFPPtrElems ← if rest.isEmpty then pure fpPtrElems
            else fpProvenanceAfterStmt fpSource.regions fpPtrElems st
          let (algRest, computeRest, restEnv, restHasCompute) ←
            expandStmts nextEnv pinned intPinned regionDTypes nextPtrElems fpSource nextFPPtrElems facts rest
          pure (#[algTerm] ++ algRest, #[computeTerm] ++ computeRest,
            restEnv, stmtHasCompute || restHasCompute)

end

/-! ## Block elaborator -/

private def dInfoOfTileDTypeExpr? (e : Expr) : MetaM (Option DInfo) := do
  let e ← whnf e
  if e.isConstOf ``TileDType.real then
    pure (some .real)
  else if e.isConstOf ``TileDType.fp32 then
    pure (some .fp32)
  else if e.isConstOf ``TileDType.fp16 then
    pure (some .fp16)
  else if e.isConstOf ``TileDType.bf16 then
    pure (some .bf16)
  else if e.isConstOf ``TileDType.f8e4 then
    pure (some .f8e4)
  else if e.isConstOf ``TileDType.f8e5 then
    pure (some .f8e5)
  else if e.isConstOf ``TileDType.int then
    pure (some .int)
  else if e.isConstOf ``TileDType.nat then
    pure (some .nat)
  else if e.isConstOf ``TileDType.bool then
    pure (some .bool)
  else
    pure none

private def regionDTypeOfLocalType? (type : Expr) : MetaM (Option DInfo) := do
  let type ← whnf type
  match type with
  | Expr.app fn d =>
      if fn.isConstOf ``Region then
        dInfoOfTileDTypeExpr? d
      else
        pure none
  | _ => pure none

private def collectFiniteSourceExternalNames : TermElabM (List String) := do
  let mut names : List String := []
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail do
      names := names ++ [decl.userName.eraseMacroScopes.toString]
  return names

private def collectLocalRegionDTypes : TermElabM Inference.RegionDTypes := do
  let mut out : Inference.RegionDTypes := []
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail do
      match ← regionDTypeOfLocalType? decl.type with
      | some dtype => out := out ++ [(decl.userName.toString, dtype)]
      | none => pure ()
  pure out

/-- Names that a hygienic macro made, as plain names. A local of the context is
renamed with its uses; the other names of the body are the kernel's own. The
passes below compare names and write them into the kernel. -/
private partial def withPlainNames (stmts : Array (TSyntax `tritonStmt))
    (act : Array (TSyntax `tritonStmt) → TermElabM Expr) : TermElabM Expr := do
  let rec names (raw : Syntax) : List Name :=
    if raw.isIdent then (if raw.getId.hasMacroScopes then [raw.getId] else []) else raw.getArgs.toList.flatMap names
  let marked := (stmts.toList.flatMap fun st => names st.raw).eraseDups
  if marked.isEmpty then return ← act stmts
  let mut context ← getLCtx
  let mut renamed : List (Name × Name) := []
  for name in marked do
    if let some decl := context.findFromUserName? name then
      let plain := name.eraseMacroScopes
      let plain := if (context.findFromUserName? plain).isSome then plain.appendAfter s!" ({renamed.length})" else plain
      context := context.setUserName decl.fvarId plain
      renamed := (name, plain) :: renamed
  let rec rename (inTerm : Bool) (raw : Syntax) : Syntax := match raw with
    | .ident info _ name resolved =>
        if !name.hasMacroScopes then raw else
        match renamed.lookup name with
        | some plain => mkIdentFrom raw plain
        | none => if inTerm then raw else .ident info name.eraseMacroScopes.toString.toRawSubstring name.eraseMacroScopes resolved
    | .node info kind args =>
        .node info kind (args.mapIdx fun i arg => rename (inTerm || isLeanTerm args i) arg)
    | other => other
  Meta.withLCtx context (← Meta.getLocalInstances) <| act (stmts.map fun st => ⟨rename Bool.false st.raw⟩)

/-- The numbers and flags of the surrounding Lean context, which are the
constexpr arguments of the kernel, and its pointer arguments. -/
private def collectLocalConstants (pointers : List String) : TermElabM Env := do
  let mut out : Env := pointers.map fun name => (pointerArgumentKey name, DInfo.nat, SInfo.scalar, none)
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail || pointers.contains decl.userName.toString do
      let type ← whnfR (← instantiateMVars decl.type)
      let key? := if type.isConstOf ``Nat || type.isConstOf ``Int then some integerConstantKey
        else if type.isConstOf ``Real then some realConstantKey
        else if type.isConstOf ``Bool then some boolConstantKey else none
      if let some key := key? then
        out := (key decl.userName.toString, DInfo.nat, SInfo.scalar, none) :: out
  return out

/-- The run-time arguments that the body declares (`tl.param x : tl.float32`).
A Lean value of that name is what the caller passes, no constexpr: Triton
computes with the argument in its declared type. -/
private def runtimeArguments (stmts : Array (TSyntax `tritonStmt)) : List Name :=
  stmts.toList.filterMap fun st => match st with
    | `(tritonStmt| tl.param $id:ident : $_:tritonDType) => some id.getId
    | _ => none

/-- The constexpr names of the kernel with their types. An assigned name is a
variable of the kernel, and so is a run-time argument. -/
private def localNumberKinds (assigned : List Name) : TermElabM (List (String × Constants.Kind)) := do
  let mut out := []
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail do
      let name := decl.userName
      -- A later declaration hides an earlier one of the same name.
      out := out.filter fun (entry : String × Constants.Kind) => entry.1 != name.toString
      unless assigned.contains name do
        let type ← whnfR (← instantiateMVars decl.type)
        let kind? : Option Constants.Kind := if type.isConstOf ``Nat then some .nat
          else if type.isConstOf ``Int then some .int
          else if type.isConstOf ``Real then some .real
          else if type.isConstOf ``Bool then some .bool else none
        if let some kind := kind? then out := (name.toString, kind) :: out
  return out

private def localNatFVarName? (e : Expr) : TermElabM (Option String) := do
  let e ← whnf e
  match e with
  | Expr.fvar fvarId =>
      match (← getLCtx).find? fvarId with
      | some decl => pure (some decl.userName.toString)
      | none => pure none
  | _ => pure none

private def natEqAliasOfLocalType? (type : Expr) :
    TermElabM (Option (String × String)) := do
  let type ← whnf type
  let args := type.getAppArgs
  if type.getAppFn.isConstOf ``Eq && args.size == 3 then
    let α ← whnf args[0]!
    if α.isConstOf ``Nat then
      match (← localNatFVarName? args[1]!), (← localNatFVarName? args[2]!) with
      | some lhs, some rhs => pure (some (lhs, rhs))
      | _, _ => pure none
    else
      pure none
  else
    pure none

private def collectLocalNatEqAliases : TermElabM (List (String × String)) := do
  let mut out : List (String × String) := []
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail do
      match ← natEqAliasOfLocalType? decl.type with
      | some pair => out := out ++ [pair]
      | none => pure ()
  pure out

partial def rewriteIdentAliases (aliases : List (String × String)) (stx : Syntax) :
    Syntax :=
  if stx.isIdent then
    let key := stx.getId.eraseMacroScopes.toString
    match aliases.find? (fun pair => pair.1 == key) with
    | some (_, target) => mkIdentFrom stx (Name.mkSimple target)
    | none => stx
  else
    match stx with
    | Syntax.node info kind args =>
        Syntax.node info kind (args.map (rewriteIdentAliases aliases))
    | other => other

/-! ### Tensor methods

Triton 3.7.1 defines each tensor member with `_tensor_member_fn`, so
`x.f(args)` is `tl.f(x, args)`. The `triton { }` elaborator renders a method
call as that function call and reparses it before expansion; a nested method
call is rendered inside its receiver or arguments. -/

/-- Tensor members whose function form the DSL expands, and `sort`, which is an
empty method in Triton 3.7.1 and is rejected. `logical_and` and
`logical_or` are members only (`tl.logical_and` does not exist in Triton
3.7.1); they render as the DSL's internal function spelling. -/
def tensorMethodNames : List String :=
  ["abs", "advance", "argmax", "argmin", "associative_scan", "broadcast_to", "cast",
   "cdiv", "ceil", "cos", "cumprod", "cumsum", "erf", "exp", "exp2", "expand_dims",
   "flip", "floor", "gather", "histogram", "log", "log2", "logical_and", "logical_or",
   "max", "min", "permute", "ravel", "reduce", "reduce_or", "reshape", "rsqrt",
   "sigmoid", "sin", "softmax", "sort", "split", "sqrt", "sqrt_rn", "sum", "trans",
   "view", "xor_sum"]

/-- Members that are statements, not expressions. -/
def tensorStatementMethodNames : List String :=
  ["store", "atomic_add", "atomic_and", "atomic_cas", "atomic_max", "atomic_min",
   "atomic_or", "atomic_xchg", "atomic_xor"]

/-- Module prefixes whose dotted calls are functions, not tensor methods. -/
def tensorMethodModulePrefixes : List String :=
  ["tl", "triton", "libdevice", "triton_helpers", "math"]

/-- A dotted call `x.f` whose last component is a tensor member, split into the
receiver text and the member name. -/
def dottedTensorMethod? (id : Syntax) : Option (String × String) :=
  if !id.isIdent then none else
  let parts := id.getId.eraseMacroScopes.components.map toString
  match parts.reverse with
  | name :: recvRev@(_ :: _) =>
      -- The source text of the receiver keeps the marks of a reserved name.
      let recv := match id with
        | .ident _ text _ _ => (text.toString.splitOn ".").dropLast
        | _ => recvRev.reverse
      if tensorMethodModulePrefixes.contains recv.head! then none
      -- `x.to(...)` keeps its dedicated forms, including helper calls that a
      -- prepass resolves (`x.to(out.type.element_ty)`).
      else if tensorMethodNames.contains name || tensorStatementMethodNames.contains name then
        some (".".intercalate recv, name)
      else none
  | _ => none

/-- The names bound by `d = tl.make_tensor_descriptor(…)`, at any depth. A
method of such a name is a tensor-descriptor method, not a tensor member. -/
partial def tensorDescriptorNames (stx : Syntax) : List String :=
  match stx with
  | .node _ _ args =>
      let here :=
        if args.size ≥ 3 && args[0]!.isIdent &&
            (args.any fun a => a.getKind == ``tritonMakeTensorDescriptor ||
              a.getKind == ``tritonMakeTensorDescriptorPositional) then
          [args[0]!.getId.eraseMacroScopes.toString]
        else []
      here ++ args.toList.flatMap tensorDescriptorNames
  | _ => []

private def isTensorMethodNode (descriptors : List String) (stx : Syntax) : Bool :=
  match stx with
  | .node _ kind args =>
      kind == ``tritonTensorMethodCall ||
      ((kind == ``tritonDottedTensorMethodCall || kind == ``tritonSourceHelperCall ||
          kind == ``tritonSourceIsFP64Dotted) &&
        match dottedTensorMethod? args[0]! with
        | some (recv, _) => !descriptors.contains recv
        | none => Bool.false)
  | _ => Bool.false

private def tensorMethodCallText (ref : Syntax) (name recv inner close : String) :
    TermElabM String := do
  if tensorStatementMethodNames.contains name then
    throwErrorAt ref m!"tensor method .{name}(...): this member is a statement in Triton 3.7.1; write tl.{name}(x, ...) as a statement"
  if name == "sort" then
    throwErrorAt ref m!"tensor method .sort(...): it returns None in Triton 3.7.1; write tl.sort(x, ...)"
  if name == "to" then
    throwErrorAt ref m!"tensor method .to(...): this form of the conversion is not supported; see the .to forms in TritonSubset.md"
  unless tensorMethodNames.contains name do
    throwErrorAt ref m!"tensor method .{name}(...): Triton 3.7.1 tensors have no member {name}"
  let inner := inner.trimAscii.toString
  let sep := if inner.isEmpty then "" else ", "
  return s!"tl.{name}({recv.trimAsciiEnd}{sep}{inner}{close}"

/-- Source text of a subtree, with every tensor method rendered as the
corresponding `tl.f(x, ...)` call. -/
partial def renderTensorMethods (descriptors : List String) (stx : Syntax) : TermElabM String := do
  let concat (args : Array Syntax) : TermElabM String :=
    args.foldlM (fun acc a => do return acc ++ (← renderTensorMethods descriptors a)) ""
  match stx with
  | .node _ kind args =>
      if kind == choiceKind then
        renderTensorMethods descriptors args[0]!
      -- A call that broke off in a syntax error, which is reported already.
      else if kind == ``tritonTensorMethodCall && args.size < 6 then throwAbortTerm
      else if kind == ``tritonTensorMethodCall then
        let recv ← renderTensorMethods descriptors args[0]!
        let name := args[2]!.getId.eraseMacroScopes.toString
        tensorMethodCallText stx name recv (← renderTensorMethods descriptors args[4]!)
          (← renderTensorMethods descriptors args[5]!)
      else if isTensorMethodNode descriptors stx then
        let some (recv, name) := dottedTensorMethod? args[0]! | concat args
        -- `ident ( args )`: the arguments sit between the parentheses.
        let inner ← concat (args.extract 2 (args.size - 1))
        tensorMethodCallText stx name recv inner (← renderTensorMethods descriptors args.back!)
      else concat args
  | other => return other.reprint.getD ""

private partial def setTensorMethodInfo (ref : Syntax) : Syntax → Syntax
  | .node _ kind args => .node (SourceInfo.fromRef ref) kind (args.map (setTensorMethodInfo ref))
  | .atom _ val => .atom (SourceInfo.fromRef ref) val
  | .ident _ raw val pre => .ident (SourceInfo.fromRef ref) raw val pre
  | .missing => .missing

/-- `receiver` as `method`, a name `receiver.f`, writes it: with the marks of a
reserved name. -/
private def writtenName (method : Ident) (receiver : Name) : String :=
  match method.raw with
  | .ident _ text _ _ => ".".intercalate (text.toString.splitOn ".").dropLast
  | _ => receiver.toString

/-- Rewrite every tensor method call in a statement to its function form. -/
partial def desugarTensorMethods (descriptors : List String) (stx : Syntax) : TermElabM Syntax := do
  if stx.getKind == ``tritonCastBitcast || stx.getKind == ``tritonCastBitcastLower then
    let x : TSyntax `tritonExpr := ⟨← desugarTensorMethods descriptors stx[1]⟩
    let dt : TSyntax `tritonDType := ⟨stx[3]⟩
    return (← withRef stx `(tritonExpr| tl.bitcast($x, $dt))).raw
  -- `x.to(y.dtype)`: `x.to` is also a legal qualified identifier, and the call
  -- then reads as a call of a function `x.to`.
  if let `(tritonExpr| $method:ident($target:ident)) := (⟨stx⟩ : TSyntax `tritonExpr) then
    if let .str receiver "to" := method.getId.eraseMacroScopes then
      let name := target.getId.eraseMacroScopes
      if !receiver.isAnonymous && !name.isAtomic then
        match Parser.runParserCategory (← getEnv) `tritonExpr s!"({writtenName method receiver}).to({name})" with
        | .ok parsed => return setTensorMethodInfo stx parsed
        | .error err => throwErrorAt stx m!".to({name}): {err}"
  if isTensorMethodNode descriptors stx then
    let text ← renderTensorMethods descriptors stx
    match Parser.runParserCategory (← getEnv) `tritonExpr text with
    | .ok parsed => return setTensorMethodInfo stx parsed
    | .error err =>
        throwErrorAt stx m!"tensor method: the function form `{text.trimAscii}` is not supported by the DSL ({err})"
  match stx with
  | .node info kind args => return .node info kind (← args.mapM (desugarTensorMethods descriptors))
  | other => return other

elab_rules : term
  | `(lowered_triton { $stmts:tritonStmt* }) => withPlainNames stmts fun stmts => do
      for st in stmts do rejectNumberMembers st.raw
      let stmts ← PythonForms.lower stmts
      let stmts ← liftMacroM <| lowerSplitStatements stmts
      let pointers := (stmts.toList.flatMap fun st => declaredPointerNames st.raw).map (·.getId)
      let stmts ← liftMacroM <| stmts.mapM fun st =>
        return (⟨← namePointers pointers (← PythonForms.pointersFirst pointers st.raw)⟩ : TSyntax `tritonStmt)
      let descriptors := stmts.toList.flatMap fun st => tensorDescriptorNames st.raw
      let stmts : Array (TSyntax `tritonStmt) ←
        stmts.mapM fun st => do return ⟨← desugarTensorMethods descriptors st.raw⟩
      -- Pre-pass: scan the body for identifiers that appear in `.nat`-pinning
      -- positions (offsets of static-ptr-add chains). The `expandStmt` cases
      -- for `name = tl.load(p)` / `name := tl.load(p)` consult this list
      -- when no explicit `dtype=` kwarg is given, defaulting to `.nat`
      -- instead of `.real` so that `name` participates correctly in pointer
      -- arithmetic downstream.
      let localRegionDTypes ← collectLocalRegionDTypes
      let natEqAliases ← collectLocalNatEqAliases
      let constants ← collectLocalConstants (pointers.map (·.toString))
      let finiteSourceExternalNames ← collectFiniteSourceExternalNames
      -- `t[K]`: a named constant that chooses a component of a tuple is a
      -- number when the kernel is read, as it is when Triton compiles.
      let mut constantIndices : List (Syntax × Syntax) := []
      for st in stmts do
        for node in st.raw.topDown do
          if let `(tritonExpr| $x:tritonExpr[$k:ident]) := (⟨node⟩ : TSyntax `tritonExpr) then
            let value ← try
                let value ← whnf (← elabTermEnsuringType k (mkConst ``Nat))
                pure (value.nat? <|> value.rawNatLit?)
              catch _ => pure none
            match value with
            | some n =>
                let literal : TSyntax `num := ⟨Syntax.mkNumLit (toString n)⟩
                constantIndices := (node, (← `(tritonExpr| $x:tritonExpr[$literal:num])).raw) :: constantIndices
            | none =>
                throwErrorAt node "the index `{k.getId}` has no value known when the kernel is read: \
                  the type of `{x.raw.reprint.getD ""}[{k.getId}]` would depend on it"
      let numbers ← localNumberKinds
        (runtimeArguments stmts ++ stmts.toList.flatMap fun st => Constants.assignedNames st.raw)
      let stmts : Array (TSyntax `tritonStmt) ← liftMacroM <| stmts.mapM fun st =>
        return ⟨← Constants.evaluate numbers st.raw⟩
      let expanded ← liftMacroM do
        let resolved ← (expandDescriptorForms (mkNullNode (stmts.map (·.raw)))).run' #[]
        let resolved ← (expandTupleVariables (← resolved.replaceM fun node =>
          pure ((constantIndices.find? (·.1 == node)).map (·.2)))).run' []
        let swizzled := (← expandSwizzleBindings resolved).getArgs
        let sourceStmts ← swizzled.toList.mapM fun st => do
          return (⟨← Inference.normalizeControlFlow (← rewriteFunctionalArith st)⟩ : TSyntax `tritonStmt)
        let mut explicitPorts : Option (Array (TSyntax `term) × Array (TSyntax `term)) := none
        let mut sourceBody : List (TSyntax `tritonStmt) := []
        for st in sourceStmts do
          match st with
          | `(tritonStmt| tl.ports inputs=[$ins:term,*], outputs=[$outs:term,*]) =>
              if explicitPorts.isSome then
                Macro.throwError "triton: only one top-level tl.ports declaration is allowed"
              explicitPorts := some (ins, outs)
          | _ => sourceBody := sourceBody ++ [st]
        -- Validate the original declaration names before equality aliases can
        -- rewrite syntax. Source helper metadata has its own lexical scope.
        let finiteStmts ← FiniteHelperSource.prepare sourceBody finiteSourceExternalNames
        let stmtList : List (TSyntax `tritonStmt) :=
          finiteStmts.map fun st => ⟨rewriteIdentAliases natEqAliases st.raw⟩
        -- `tl.source_integer` is consumed by the next pass; the variables it
        -- declares are runtime arguments, which the expansion must know.
        let runtimeIntegers : Env := constants ++ stmtList.flatMap fun st => declaredRuntimeIntegers st.raw
        let stmtList ← RandomProfile.prepare stmtList
        let declaredRegions := stmtList.foldl (fun acc st => acc ++ declaredRegionTypes st.raw) []
        let stmtList ← if declaredRegions.isEmpty then pure stmtList else
          stmtList.mapM fun st => do
            let raw ← markDeclaredRegionSubtraction declaredRegions st.raw
            return (⟨← annotateDeclaredRegionLoads declaredRegions raw⟩ : TSyntax `tritonStmt)
        let pinned := Inference.collectNatPinned stmtList
        let intPinned := Inference.collectIntPinned stmtList
        -- Pre-pass: collect `region <name> = <dtype>` directives so the
        -- macro can default `tl.load(R + offs)` / `tl.store(R + offs, _)`
        -- to the declared element dtype instead of `.real`. Local Lean
        -- parameters typed as `Region d` are available here through the term
        -- elaborator and act as implicit region declarations.
        let regionDTypes :=
          Inference.collectRegionDTypes stmtList ++ localRegionDTypes
        -- Pre-pass: propagate region dtypes to chained pointer bindings
        -- (`p = R + offs; ... ; tl.load(p)` recovers `R`'s dtype on the load).
        let ptrElems := Inference.collectPtrElems regionDTypes stmtList
        let fpRegions := Inference.collectRegionDTypes stmtList ++
          localRegionDTypes.filter (fun entry => entry.2 != DInfo.real)
        let fpSource : FPSourceContext := {
          regions := fpRegions
          callSignature := stmtList.any (fun st => st.raw.getKind == ``tritonCallSignature)
          legacyPointerCasts := fpRegions.isEmpty &&
            !(sourceBody.any (fun st => Inference.hasConcreteRegionStorage st.raw ||
              st.raw.getKind == ``tritonSourceFiniteAlias ||
              st.raw.getKind == ``tritonSourceFiniteHelper)) }
        -- Evidence starts at the source ports and follows execution order;
        -- later assignments must not establish provenance for earlier loads.
        let fpPtrElems : FPPtrProvenance := []
        let expandIn (env : Env) := do
          let (_, terms, _, _) ←
            expandStmts env pinned intPinned regionDTypes ptrElems fpSource fpPtrElems [] stmtList
          return terms
        let checked ← if ← Returns.needsCheck stmtList then
            let terms ← expandIn ((Returns.checkKey, .nat, .dims [], none) :: runtimeIntegers)
            pure (some (← normalizePrecisionScopes none (← `(ComputeKernel.mk [] [] [$terms,*])).raw))
          else pure none
        let computeStmtTerms ← expandIn runtimeIntegers
        -- Auto-scan body: collect every region appearing in `tl.load(...)` (inputs)
        -- and `tl.store(...)` (outputs). Order = body occurrence; no macro-time
        -- dedup (a mix of literals and Lean terms can't be statically deduped, and
        -- `Kernel.inputs/outputs` is metadata-only, so duplicates are harmless).
        let (insArr, outsArr) := match explicitPorts with
          | some ports => ports
          | none => let (ins, outs) := Metadata.blockRegions sourceBody
                    (ins.toArray, outs.toArray)
        let result ← `(ComputeKernel.mk [$insArr,*] [$outsArr,*] [$computeStmtTerms,*])
        return (← normalizePrecisionScopes none result.raw, checked)
      let (expanded, checked) := expanded
      if let some checked := checked then
        let e ← elabTerm checked none
        synthesizeSyntheticMVarsNoPostponing
        let e ← instantiateMVars e
        if e.hasSyntheticSorry then return e
      let e ← elabTerm expanded none
      -- Resolve generated placeholders before declaration processing traverses
      -- the expanded expression. Large kernels otherwise repeatedly expand
      -- shared metavariable assignments, causing excessive memory use.
      synthesizeSyntheticMVarsNoPostponing
      let kernel ← instantiateMVars e
      requirePointerTypes stmts kernel
      return kernel

/-- `tl.TRITON_MAX_TENSOR_NUMEL` of Triton 3.7.1 is the Python integer
1048576. The name is replaced by that literal before literal arithmetic is
evaluated, so a kernel that names the limit is the kernel that writes the
number. -/
partial def expandLanguageConstants (literal : Syntax) (stx : Syntax) : Syntax :=
  match stx with
  | .node info kind args =>
      let named := match (⟨stx⟩ : TSyntax `tritonExpr) with
        | `(tritonExpr| $i:ident) =>
            i.getId.eraseMacroScopes.toString == "tl.TRITON_MAX_TENSOR_NUMEL"
        | _ => Bool.false
      if named then literal else .node info kind (args.map (expandLanguageConstants literal))
  | other => other

/-- Python evaluates arithmetic on literals before Triton sees the body. -/
@[macro tritonBlock]
def foldPythonLiteralsInBlock : Macro := fun source => do
  let named := expandLanguageConstants (← `(tritonExpr| 1048576)).raw source
  let prepared ← foldPythonLiterals named
  if prepared == source then Macro.throwUnsupported
  return prepared

end VeriTile.Triton.DSL
