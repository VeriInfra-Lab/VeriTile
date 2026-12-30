import VeriTile.Triton.DSL.CallValue
/-
VeriTile.Triton.DSL.Expansion.Common

Shared macro expansion helpers for the Triton DSL.
-/

import Std.Data.HashMap
import VeriTile.Triton.Core
import VeriTile.Triton.Core.Integer
import VeriTile.Triton.Core.PythonInteger
import VeriTile.Triton.DSL.Metadata
import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.Typing
import VeriTile.Triton.DSL.Inference

open Lean

namespace VeriTile.Triton.DSL

def identAsStr (i : TSyntax `ident) : MacroM (TSyntax `term) :=
  pure (Syntax.mkStrLit i.getId.toString)

structure EOut where
  term : TSyntax `term
  dtype : DInfo
  shape : SInfo
  computeTerm : Option (TSyntax `term) := none
  computeDType? : Option DInfo := none
  deriving Inhabited

/-- Recover the structural floating expression retained by an elaborated operand. -/
def EOut.floatingTerm (e : EOut) : MacroM (TSyntax `term) := do
  match e.computeTerm with
  | none => pure e.term
  | some ce =>
      match ce with
      | `(ComputeExpr.alg $op) => pure op
      | `(ComputeExpr.compute (ComputeOp.alg $_ $op)) => pure op
      | `(ComputeExpr.compute (ComputeOp.load $_ $mem $mask $padding)) =>
          `(Op.load TileDType.real $mem $mask $padding)
      | `(ComputeExpr.compute (ComputeOp.full $shape (ComputeOp.alg $_ $value))) =>
          `(Op.full $shape $value)
      | `(ComputeExpr.fma $_ $_ $_ $_ $_ $_) | `(ComputeExpr.fmaTyped $_ $_ $_ $_ $_ $_) =>
          -- A fused operation is one compute node; it cannot be re-expressed as
          -- separately rounded algebra inside a larger expression.
          Macro.throwError "tl.fma, and `%` of fp16, bf16 or fp32 values: assign the result to a variable before using it in another expression or conversion"
      | _ => Macro.throwError "floating composition requires a structural floating expression"

/-- Preserve an operand's local arithmetic context before enclosing promotion.
Unannotated scalar literals acquire the enclosing operation's precision. -/
def EOut.scopedFloatingTerm (e : EOut) : MacroM (TSyntax `term) := do
  let op ← e.floatingTerm
  if e.computeDType?.isNone && e.computeTerm.isNone then
    match e.term with
    | `(Op.const $_) | `(Op.constFloat $_ $_) => return op
    | _ => pure ()
  let dtype ← e.dtype.floatProof
  let precision ← if e.computeDType? == some .real then
    `(IndexComputePrecision.fp64) else `(IndexComputePrecision.fp32)
  `(Op.withPrecision $dtype $precision $op)

/-- The term of an operand inside an operation of another type: one computed in
fp32 or fp64 keeps its own precision, and a value that is only read has none. -/
def EOut.ownPrecisionTerm (e : EOut) : MacroM (TSyntax `term) := do
  unless e.dtype == .real && (e.computeDType? == some .fp32 || e.computeDType? == some .real) do
    return e.term
  match e.term with
  | `(Op.ref $_ $_ $_) | `(Op.load $_ $_ $_) | `(Op.load $_ $_ $_ $_) | `(Op.const $_)
  | `(Op.constFloat $_ $_) | `(Op.withPrecision $_ $_ $_) => return e.term
  -- Widening a typed narrow value is exact and its operations are typed.
  | `(Op.castFloat FloatDType.bf16 FloatDType.real $_)
  | `(Op.castFloat FloatDType.fp16 FloatDType.real $_)
  | `(Op.castFloat FloatDType.fp32 FloatDType.real $_) => return e.term
  | _ => e.scopedFloatingTerm

/-- Remove only precision scopes equal to the enclosing explicit context.
The normalization also runs over the final emitted compute statement tree. -/
partial def normalizePrecisionScopes (precision : Option DInfo) (raw : Syntax) : MacroM Syntax := withRef raw do
  let term : TSyntax `term := ⟨raw⟩
  match term with
  | `(Op.withPrecision $dtype IndexComputePrecision.fp32 $op) =>
      let child : TSyntax `term := ⟨← normalizePrecisionScopes (some .fp32) op.raw⟩
      if precision == some .fp32 then return child.raw
      return (← `(Op.withPrecision $dtype IndexComputePrecision.fp32 $child)).raw
  | `(Op.withPrecision $dtype IndexComputePrecision.fp64 $op) =>
      let child : TSyntax `term := ⟨← normalizePrecisionScopes (some .real) op.raw⟩
      if precision == some .real then return child.raw
      return (← `(Op.withPrecision $dtype IndexComputePrecision.fp64 $child)).raw
  | `(ComputeOp.alg ComputeDType.fp32 $op) =>
      let child : TSyntax `term := ⟨← normalizePrecisionScopes (some .fp32) op.raw⟩
      return (← `(ComputeOp.alg ComputeDType.fp32 $child)).raw
  | `(ComputeOp.alg ComputeDType.fp64 $op) =>
      let child : TSyntax `term := ⟨← normalizePrecisionScopes (some .real) op.raw⟩
      return (← `(ComputeOp.alg ComputeDType.fp64 $child)).raw
  | _ =>
      match raw with
      | .node info kind args =>
          return .node info kind (← args.mapM (normalizePrecisionScopes precision))
      | other => return other

/-! ### How Triton materialises a Python float

A Python float literal is a double. Triton passes it to the builder as a C
`float`, so beside an fp32, bf16 or fp16 tensor the value is rounded to fp32
first and only then to the tensor's type. The functions below compute those
roundings exactly at expansion time. -/

/-- The nearest value with a `p`-bit significand to the positive rational
`n / d`, ties to even, with no exponent bound; returned as a fraction. -/
def roundPositiveRational (p n d : Nat) : Nat × Nat :=
  let e0 : Int := (n.log2 : Int) - (d.log2 : Int)
  let below (e : Int) : Bool :=
    if e ≥ 0 then 2 ^ e.toNat * d ≤ n else d ≤ n * 2 ^ (-e).toNat
  let e : Int := if below e0 then e0 else e0 - 1
  let shift : Int := e - ((p : Int) - 1)
  let (num, den) : Nat × Nat :=
    if shift ≥ 0 then (n, d * 2 ^ shift.toNat) else (n * 2 ^ (-shift).toNat, d)
  let m := num / den
  let r := num % den
  let m := if 2 * r > den || (2 * r == den && m % 2 == 1) then m + 1 else m
  if shift ≥ 0 then (m * 2 ^ shift.toNat, 1) else (m, 2 ^ (-shift).toNat)

def sameRational (a b : Nat × Nat) : Bool := a.1 * b.2 == b.1 * a.2

/-- Sign, numerator and denominator of a literal term built from a decimal or
integer literal, a type ascription, parentheses and negation. -/
partial def literalRational? (t : Syntax) : Option (Bool × Nat × Nat) :=
  match t with
  | `(-$x) => (literalRational? x).map fun (neg, n, d) => (!neg, n, d)
  | `(($x:term : $_)) => literalRational? x
  | `(($x:term)) => literalRational? x
  | `($x:scientific) =>
      let (mantissa, negativeExponent, exponent) := x.getScientific
      if exponent > 400 then none
      else if negativeExponent then some (Bool.false, mantissa, 10 ^ exponent)
      else some (Bool.false, mantissa * 10 ^ exponent, 1)
  | `($x:num) => some (Bool.false, x.getNat, 1)
  | _ => none

/-- An integer literal term, with a type ascription, parentheses or a sign. -/
partial def integerLiteralTerm (t : Syntax) : Bool :=
  match t with
  | `(-$x) | `(($x:term : $_)) | `(($x:term)) => integerLiteralTerm x
  | `($_:num) => Bool.true
  | _ => Bool.false

/-- The value Triton's fp32 constant has for the Python float `n / d`:
rounded to a double, then to fp32. `none` outside the normal fp32 range. -/
def pythonFloatAsFP32? (n d : Nat) : Option (Nat × Nat) :=
  if n == 0 then none
  else if n * 2 ^ 126 < d || n > d * ((2 ^ 24 - 1) * 2 ^ 104) then none
  else
    let v64 := roundPositiveRational 53 n d
    some (roundPositiveRational 24 v64.1 v64.2)

/-- Whether rounding `n / d` to fp32 directly differs from rounding it through
a double, as Python and Triton do. -/
def doubleThenFP32Differs (n d : Nat) : Bool :=
  match pythonFloatAsFP32? n d with
  | some v32 => !sameRational v32 (roundPositiveRational 24 n d)
  | none => Bool.false

/-- The decimal literal with `k` fraction digits for `m / 10^k`. -/
def decimalLiteral (m k : Nat) : TSyntax `scientific :=
  let digits := (toString m).toList
  let digits := List.replicate (k + 1 - digits.length) '0' ++ digits
  let whole := String.ofList (digits.take (digits.length - k))
  let fractionDigits := ((digits.drop (digits.length - k)).reverse.dropWhile (· == '0')).reverse
  let fraction := if fractionDigits.isEmpty then "0" else String.ofList fractionDigits
  ⟨Syntax.mkScientificLit (whole ++ "." ++ fraction)⟩

/-- The decimal literal equal to the dyadic fraction `n / d` (`d` a power of
two): `m / 2^k = (m * 5^k) / 10^k`. -/
def dyadicDecimalLiteral (n d : Nat) : TSyntax `scientific :=
  let k := d.log2
  decimalLiteral (n * 5 ^ k) k

/-- The decimal literal equal to `n / d`, when that fraction has a finite
decimal expansion. -/
def finiteDecimalLiteral? (n d : Nat) : Option (TSyntax `scientific) :=
  if d == 0 then none
  else
    let g := Nat.gcd n d
    let n := n / g
    let d := d / g
    let rec strip (fuel p x : Nat) (count : Nat) : Nat × Nat :=
      match fuel with
      | 0 => (x, count)
      | fuel + 1 => if x % p == 0 then strip fuel p (x / p) (count + 1) else (x, count)
    let (rest, twos) := strip 1100 2 d 0
    let (rest, fives) := strip 500 5 rest 0
    if rest != 1 then none
    else
      let k := max twos fives
      some (decimalLiteral (n * 10 ^ k / d) k)

/-- For a narrow floating type: the fp32 value that must stand in for the
Python float `n / d`, when rounding through fp32 changes the narrow result. -/
def narrowStandIn? (dtype : DInfo) (n d : Nat) : Option (TSyntax `scientific) := do
  let (precision, inRange) ←
    (match dtype with
      | .bf16 => some (8, Bool.true)
      | .fp16 => some (11, d ≤ n * 2 ^ 14 && n < d * 65504)
      -- fp8: `get_fp32` followed by `fp_trunc`; normal range only.
      | .f8e4 => some (4, d ≤ n * 2 ^ 6 && n ≤ d * 448)
      | .f8e5 => some (3, d ≤ n * 2 ^ 14 && n ≤ d * 57344)
      | _ => none : Option (Nat × Bool))
  let v32 ← pythonFloatAsFP32? n d
  if !inRange then none
  else if sameRational (roundPositiveRational precision n d)
      (roundPositiveRational precision v32.1 v32.2) then none
  else some (dyadicDecimalLiteral v32.1 v32.2)

/-- A literal value that Triton makes a constant of a narrow floating type (an
operand beside a narrow tensor, a `tl.full` fill): it rounds the Python number
to fp32 before the narrow type. When that changes the result the fp32 value
stands in for the literal, so that the single rounding of the model gives
Triton's constant. -/
def narrowLiteralValue (dtype : DInfo) (value : TSyntax `term) : MacroM (TSyntax `term) := do
  let some (negative, n, d) := literalRational? value | return value
  let some literal := narrowStandIn? dtype n d | return value
  if negative then `(-$literal:scientific) else `($literal:scientific)

/-- The same replacement on source syntax, for a literal passed as a value
(`tl.full([...], 0.1, dtype=tl.bfloat16)`). -/
partial def narrowLiteralSyntax (dtype : DInfo) (v : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  match v with
  | `(tritonExpr| ($inner:tritonExpr)) => narrowLiteralSyntax dtype inner
  | `(tritonExpr| -$x:scientific) => negative x
  | `(tritonExpr| -$x:num) => negative x
  | `(tritonExpr| $x:scientific) => positive x
  | `(tritonExpr| $x:num) => positive x
  | _ => return v
where
  standIn? (x : Syntax) : Option (TSyntax `scientific) :=
    (literalRational? x).bind fun (_, n, d) => narrowStandIn? dtype n d
  negative (x : Syntax) : MacroM (TSyntax `tritonExpr) := do
    let some literal := standIn? x | return v
    `(tritonExpr| -$literal:scientific)
  positive (x : Syntax) : MacroM (TSyntax `tritonExpr) := do
    let some literal := standIn? x | return v
    `(tritonExpr| $literal:scientific)

/-- The double-precision expression inside a Python float computed from a
`tl.static_range` index, when `t` is such a value. The value itself is that
double rounded to fp32, which is how Triton materialises a Python float. -/
def pythonDoubleMarker? (t : TSyntax `term) : Option (TSyntax `term) :=
  match t with
  | `(Op.castFloat FloatDType.fp32 FloatDType.real (Op.castFloat FloatDType.real FloatDType.fp32
        (Op.withPrecision FloatDType.real IndexComputePrecision.fp64 $d))) => some d
  | _ => none

/-- That value as an fp32 operand. -/
def pythonDoubleFP32 (d : TSyntax `term) : MacroM (TSyntax `term) :=
  `(Op.castFloat FloatDType.real FloatDType.fp32
    (Op.withPrecision FloatDType.real IndexComputePrecision.fp64 $d))

/-- A Python float computed in double precision from a `tl.static_range`
index. Like a literal it carries no tensor type of its own. -/
def pythonDoubleOut (d : TSyntax `term) : MacroM EOut := do
  return ⟨← `(Op.castFloat FloatDType.fp32 FloatDType.real (Op.castFloat FloatDType.real FloatDType.fp32
    (Op.withPrecision FloatDType.real IndexComputePrecision.fp64 $d))), .real, SInfo.scalar, none, none⟩

/-- A literal that Triton makes a tensor and then converts to a narrow floating
type (`tl.cast`, `other=`, `tl.store`, an atomic). A Python float is an fp32
tensor first; its value is replaced where that changes the result. A Python
integer is an integer tensor, which one rounding converts. -/
def narrowLiteralOperand (dst : DInfo) (e : EOut) : MacroM EOut := do
  unless dst == .bf16 || dst == .fp16 || dst == .f8e4 || dst == .f8e5 do return e
  match e.term with
  | `(Op.const $value) =>
      if integerLiteralTerm value then return e
      -- A value that is not written out cannot be rounded here: the term
      -- carries the fp32 rounding, and the conversion to `dst` follows it.
      if (literalRational? value).isNone then
        return { e with term := ← `(Op.castFloat FloatDType.fp32 FloatDType.real
          (Op.constFloat FloatDType.fp32 $value)) }
      let value ← narrowLiteralValue dst value
      return { e with term := ← `(Op.const $value) }
  | _ => return e

/-- The operand of a conversion to a number type. -/
def EOut.convertible (e : EOut) : MacroM EOut := do
  if e.dtype == .ptr || e.dtype == .blockPtr then
    Macro.throwError "a conversion of a pointer: Triton converts one only to int64, and in the DSL an address is not a number"
  return e

/-- An explicit cast has a destination compute context and preserves the
source expression's independent context. Narrow destinations use fp32 profile;
the destination FloatDType still determines their rounding format. -/
partial def explicitFloatCast (dst : DInfo) (e : EOut) (width32 : Bool := Bool.false) :
    MacroM EOut := do
  let e ← narrowLiteralOperand dst (← e.convertible)
  -- Triton rounds an integer to a narrow type once (on sm_90,
  -- `cvt.rn.bf16.s32`). An integer of at most 32 bits, signed or unsigned, is
  -- exact in fp64, so one rounding from fp64 is that value, for a type
  -- variable as well. sm_80 and sm_89 have no direct conversion to bf16 and go
  -- through fp32; that differs only for a value beyond 2^24 in magnitude.
  let typeParameter := match dst with | .floatVar _ => Bool.true | _ => Bool.false
  if (width32 && (e.dtype == .nat || e.dtype == .int) || e.dtype == .int32 || e.dtype == .int8) &&
      (dst == .bf16 || dst == .fp16 || typeParameter) then
    return ← explicitFloatCast dst (← explicitFloatCast .real e)
  -- To fp16 the same holds for every integer of at most 64 bits. Up to 2^53
  -- in magnitude it is exact in fp64. Above that its fp64 rounding is still
  -- at least 2^53, far beyond the largest fp16 value, so both the single
  -- rounding (`sitofp i64 to f16`) and the one from fp64 give the same
  -- infinity. bf16 reaches past 2^64 with 8 significant bits, where the two
  -- can differ, so an integer of unknown or 64-bit width is not accepted there.
  if [.nat, .int].contains e.dtype && dst == .fp16 then
    return ← explicitFloatCast dst (← explicitFloatCast .real e)
  if [.nat, .int, .int8, .int32].contains e.dtype then
    if dst == .f8e4 || dst == .f8e5 then
      Macro.throwError "Triton has no conversion from an integer to an 8-bit float; convert to tl.float32 first"
    unless dst == .fp32 || dst == .real do
      Macro.throwError "the DSL does not model the conversion of a 64-bit integer, or of an integer whose width it does not know, to tl.bfloat16 or a type parameter; convert to tl.float32 first"
    if let some compute := e.computeTerm then
      unless (match compute with | `(ComputeExpr.alg $_) => Bool.true | _ => Bool.false) do
        Macro.throwError "materialize a compute-only integer before converting it to float"
    let alg ← if e.dtype == .nat then `(Op.natToReal $e.term)
      else `(Op.intToReal $e.term)
    let compute ← if dst == .fp32 then
        `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp32 $alg))
      else `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp64 $alg))
    return ⟨alg, .real, e.shape, some compute, some dst⟩
  let srcProof ← e.dtype.floatProof
  let dstAlg := if dst == .fp32 then DInfo.real else dst
  let dstProof ← dstAlg.floatProof
  let alg ← `(Op.castFloat $srcProof $dstProof $e.term)
  let child ← e.scopedFloatingTerm
  let fp ← `(Op.castFloat $srcProof $dstProof $child)
  match dst with
  | .real => return ⟨alg, .real, e.shape,
      some (← `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp64 $fp))), some .real⟩
  | .fp32 => return ⟨alg, .real, e.shape,
      some (← `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp32 $fp))), some .fp32⟩
  | _ =>
      -- Narrow outputs are algorithm-channel values, so there is no outer
      -- fp32 context in which the child's arithmetic scope can be erased.
      let ct ← if fp.raw == alg.raw then pure none
        else pure (some (← `(ComputeExpr.alg $fp)))
      return ⟨alg, dst, e.shape, ct, none⟩

/-- Forget storage width when entering the mathematical integer arithmetic
channel. In particular, its results cannot later impersonate byte loads. -/
def EOut.forgetStorageWidth (e : EOut) : EOut :=
  if e.dtype == .int8 || e.dtype == .int32 then { e with dtype := .int } else e

/-- Preserve a copy of an already-int32 operand through its identity cast.
Other integer casts do not acquire a native width from the mathematical Int
carrier; their narrowing behavior requires a separate semantic operation. -/
def EOut.integerIdentityCast (e : EOut) (dt : TSyntax `tritonDType) : EOut :=
  match dt with
  | `(tritonDType| tl.int32) => if e.dtype == .int32 then e else e.forgetStorageWidth
  | _ => e.forgetStorageWidth

/-- A supplied runtime FP32 scalar remains a strong FP32 source operand even
when its call value is represented by an external Real carrier. The marker is
still checked in the resulting computation context; it is not a weak Python
constexpr float and does not itself insert a numerical cast. -/
def suppliedFP32Literal? (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  match e with
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.fp32 $value:term : ℝ))) =>
      return some ⟨← `(Op.const (VeriTile.Triton.DSL.CallValue.fp32 $value)),
        .real, SInfo.scalar, none, some .fp32⟩
  | _ => return none

/-! ### Python arithmetic on literals

`x * (0.1 + 0.2)` never shows Triton the two literals: Python evaluates
`0.1 + 0.2` in doubles and Triton receives one float. -/

mutual
/-- The Python value of an expression built from literals only: whether it is
a float, and its value as a fraction. Integer results are exact; a float
result is rounded to a double after each operation. -/
partial def pythonConstant? : TSyntax `tritonExpr → Option (Bool × Int × Nat)
  | `(tritonExpr| ($inner:tritonExpr)) => pythonConstant? inner
  | `(tritonExpr| $n:num) => some (Bool.false, n.getNat, 1)
  | `(tritonExpr| $x:scientific) => do
      let (_, n, d) ← literalRational? x
      toDouble n d
  -- `-True` is -1 and `~True` is -2: Python computes both on integers.
  | `(tritonExpr| -$inner:tritonExpr) =>
      match literalBoolean? inner with
      | some value => some (Bool.false, if value then -1 else 0, 1)
      | none => (pythonConstant? inner).map fun (isFloat, n, d) => (isFloat, -n, d)
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
      binary a b Bool.false fun n₁ d₁ n₂ d₂ => some (n₁ * d₂ + n₂ * d₁, d₁ * d₂)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) =>
      binary a b Bool.false fun n₁ d₁ n₂ d₂ => some (n₁ * d₂ - n₂ * d₁, d₁ * d₂)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
      binary a b Bool.false fun n₁ d₁ n₂ d₂ => some (n₁ * n₂, d₁ * d₂)
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) =>
      binary a b Bool.true fun n₁ d₁ n₂ d₂ =>
        if n₂ == 0 then none
        else some (if n₂ < 0 then -(n₁ * d₂) else n₁ * d₂, d₁ * n₂.natAbs)
  -- Python's `//` and `%` round toward minus infinity, on floats too: the
  -- remainder is exact up to one rounding, and a quotient below `2^51` is the
  -- integer itself.
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => do
      let (isFloat, q, d) ← binary a b Bool.false fun n₁ d₁ n₂ d₂ =>
        if n₂ == 0 then none else some (Int.fdiv (n₁ * d₂) (n₂ * d₁), 1)
      if isFloat && q.natAbs ≥ 2 ^ 51 * d then none else some (isFloat, q, d)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) =>
      binary a b Bool.false fun n₁ d₁ n₂ d₂ =>
        if n₂ == 0 then none else some (Int.fmod (n₁ * d₂) (n₂ * d₁), d₁ * d₂)
  -- `triton.cdiv(x, div)` is `(x + (div - 1)) // div`.
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr)) => do
      let (floatA, n₁, _) ← pythonConstant? a
      let (floatB, n₂, _) ← pythonConstant? b
      if floatA || floatB || n₂ == 0 then none
      else some (Bool.false, Int.fdiv (n₁ + (n₂ - 1)) n₂, 1)
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => extremum a b fun x y => x ≤ y
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => extremum a b fun x y => x ≥ y
  -- A negative shift count is a Python error.
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) => do
      let (m, n) ← integers a b
      if n < 0 || n > 4096 then none else some (Bool.false, m * 2 ^ n.toNat, 1)
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) => do
      let (m, n) ← integers a b
      if n < 0 || n > 4096 then none else some (Bool.false, Int.fdiv m (2 ^ n.toNat), 1)
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) => do
      let (m, n) ← integers a b
      some (Bool.false, pythonAnd m n, 1)
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) => do
      let (m, n) ← integers a b
      some (Bool.false, pythonOr m n, 1)
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) => do
      let (m, n) ← integers a b
      some (Bool.false, pythonXor m n, 1)
  | `(tritonExpr| ~$a:tritonExpr) =>
      match literalBoolean? a with
      | some value => some (Bool.false, if value then -2 else -1, 1)
      | none => do
          let (isFloat, n, _) ← pythonConstant? a
          if isFloat then none else some (Bool.false, -1 - n, 1)
  -- Only the chosen branch is evaluated.
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) => do
      if ← literalTruth? c then pythonConstant? a else pythonConstant? b
  | _ => none
where
  extremum (a b : TSyntax `tritonExpr) (first : Int → Int → Bool) : Option (Bool × Int × Nat) := do
    let (floatA, n₁, _) ← pythonConstant? a
    let (floatB, n₂, _) ← pythonConstant? b
    if floatA || floatB then none else some (Bool.false, if first n₁ n₂ then n₁ else n₂, 1)
  integers (a b : TSyntax `tritonExpr) : Option (Int × Int) := do
    let (floatA, n₁, _) ← pythonConstant? a
    let (floatB, n₂, _) ← pythonConstant? b
    if floatA || floatB then none else some (n₁, n₂)
  /-- Round a positive fraction to a double; `none` outside a range that
  keeps clear of overflow and subnormals. -/
  toDouble (n d : Nat) : Option (Bool × Int × Nat) :=
    if n == 0 then some (Bool.true, 0, 1)
    else if n * 2 ^ 1000 < d || n > d * 2 ^ 1000 then none
    else
      let v := roundPositiveRational 53 n d
      some (Bool.true, v.1, v.2)
  /-- In arithmetic `True` is 1 and `False` is 0. -/
  number (e : TSyntax `tritonExpr) : Option (Bool × Int × Nat) :=
    match truth e with
    | some value => some (Bool.false, if value then 1 else 0, 1)
    | none => pythonConstant? e
  truth : TSyntax `tritonExpr → Option Bool
    | `(tritonExpr| ($e:tritonExpr)) => truth e
    | `(tritonExpr| true) => some Bool.true
    | `(tritonExpr| false) => some Bool.false
    | `(tritonExpr| $name:ident) => match name.getId.eraseMacroScopes with
      | `True => some Bool.true
      | `False => some Bool.false
      | _ => none
    | _ => none
  binary (a b : TSyntax `tritonExpr) (trueDivision : Bool)
      (op : Int → Nat → Int → Nat → Option (Int × Nat)) : Option (Bool × Int × Nat) := do
    let (floatA, n₁, d₁) ← number a
    let (floatB, n₂, d₂) ← number b
    -- In a float operation Python first converts an integer operand to a
    -- double, which rounds it from 2^53 on.
    let asDouble (isFloat : Bool) (n : Int) (d : Nat) : Option (Int × Nat) :=
      if isFloat || n.natAbs < 2 ^ 53 then some (n, d)
      else do
        let (_, m, e) ← toDouble n.natAbs d
        some (if n < 0 then -m else m, e)
    let (n₁, d₁) ← if floatA || floatB || trueDivision then asDouble floatA n₁ d₁ else some (n₁, d₁)
    let (n₂, d₂) ← if floatA || floatB || trueDivision then asDouble floatB n₂ d₂ else some (n₂, d₂)
    let (n, d) ← op n₁ d₁ n₂ d₂
    if floatA || floatB || trueDivision then
      let (_, m, e) ← toDouble n.natAbs d
      some (Bool.true, if n < 0 then -m else m, e)
    else some (Bool.false, n, d)

/-- The value of a condition written with literals only, when it has one:
comparisons of Python numbers, `and`, `or`, `not`. Triton stops at an operand of
`and` that is known to be false and at one of `or` that is known to be true,
also after an operand it does not know (`visit_BoolOp`). -/
partial def literalCondition? : TSyntax `tritonExpr → Option Bool
  | `(tritonExpr| ($e:tritonExpr)) => literalCondition? e
  | `(tritonExpr| True) | `(tritonExpr| true) => some Bool.true
  | `(tritonExpr| False) | `(tritonExpr| false) => some Bool.false
  | `(tritonExpr| not $e:tritonExpr) => (literalTruth? e).map (! ·)
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      match literalTruth? a, literalTruth? b with
      | some Bool.false, _ | _, some Bool.false => some Bool.false
      | some Bool.true, some Bool.true => some Bool.true
      | _, _ => none
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      match literalTruth? a, literalTruth? b with
      | some Bool.true, _ | _, some Bool.true => some Bool.true
      | some Bool.false, some Bool.false => some Bool.false
      | _, _ => none
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) => compared a b fun x y => x = y
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => compared a b fun x y => x ≠ y
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) => compared a b fun x y => x < y
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) => compared a b fun x y => x ≤ y
  | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) => compared a b fun x y => x > y
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) => compared a b fun x y => x ≥ y
  | _ => none
where
  /-- Python compares an integer and a float exactly. -/
  compared (a b : TSyntax `tritonExpr) (holds : Int → Int → Bool) : Option Bool := do
    let (_, n₁, d₁) ← pythonConstant? a
    let (_, n₂, d₂) ← pythonConstant? b
    some (holds (n₁ * d₂) (n₂ * d₁))

/-- The value of an expression of literals whose Python type is `bool`. `and`
and `or` give the first operand that decides, and the last one otherwise. -/
partial def literalBoolean? : TSyntax `tritonExpr → Option Bool
  | `(tritonExpr| ($e:tritonExpr)) => literalBoolean? e
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      match literalBoolean? a with
      | some Bool.true => literalBoolean? b
      | first => first
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      match literalBoolean? a with
      | some Bool.false => literalBoolean? b
      | first => first
  | e => literalCondition? e

/-- The truth value of a literal Python condition or number. -/
partial def literalTruth? (e : TSyntax `tritonExpr) : Option Bool :=
  match pythonConstant? e with
  | some (_, n, _) => some (n != 0)
  | none => literalCondition? e
end

/-- The value of an integer expression built from literals only. -/
def literalInteger? (e : TSyntax `tritonExpr) : Option Int :=
  match pythonConstant? e with
  | some (Bool.false, value, _) => some value
  | _ => none

/-- The exact value of an expression built from literals, with no rounding. -/
partial def exactConstant? : TSyntax `tritonExpr → Option (Bool × Int × Nat)
  | `(tritonExpr| ($inner:tritonExpr)) => exactConstant? inner
  | `(tritonExpr| $n:num) => some (Bool.false, n.getNat, 1)
  | `(tritonExpr| $x:scientific) => do
      let (_, n, d) ← literalRational? x
      some (Bool.true, n, d)
  | `(tritonExpr| -$inner:tritonExpr) =>
      (exactConstant? inner).map fun (isFloat, n, d) => (isFloat, -n, d)
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => do
      let (f₁, n₁, d₁) ← exactConstant? a
      let (f₂, n₂, d₂) ← exactConstant? b
      some (f₁ || f₂, n₁ * d₂ + n₂ * d₁, d₁ * d₂)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => do
      let (f₁, n₁, d₁) ← exactConstant? a
      let (f₂, n₂, d₂) ← exactConstant? b
      some (f₁ || f₂, n₁ * d₂ - n₂ * d₁, d₁ * d₂)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
      let (f₁, n₁, d₁) ← exactConstant? a
      let (f₂, n₂, d₂) ← exactConstant? b
      some (f₁ || f₂, n₁ * n₂, d₁ * d₂)
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => do
      let (_, n₁, d₁) ← exactConstant? a
      let (_, n₂, d₂) ← exactConstant? b
      if n₂ == 0 then none
      else some (Bool.true, if n₂ < 0 then -(n₁ * d₂) else n₁ * d₂, d₁ * n₂.natAbs)
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => do
      let (x, y) := (← exactConstant? a, ← exactConstant? b)
      some (if x.2.1 * y.2.2 < y.2.1 * x.2.2 then y else x)
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => do
      let (x, y) := (← exactConstant? a, ← exactConstant? b)
      some (if y.2.1 * x.2.2 < x.2.1 * y.2.2 then y else x)
  | _ => none

/-- The single literal Triton receives for a compound expression of
literals: Python evaluates it first. An integer value gives an integer
literal (`1 + 2` is `3`, `7 // 2` is `3`), a float value a float literal.
`none` for a bare literal or anything else. -/
partial def foldedPythonNumber? (stx : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let rec compound : TSyntax `tritonExpr → Bool
    -- A literal with its sign is written as one number, and `-0` is 0.
    | `(tritonExpr| -$n:num) => n.getNat == 0
    | `(tritonExpr| -$_:scientific) => Bool.false
    | `(tritonExpr| -$_:tritonExpr) => Bool.true
    | `(tritonExpr| ($inner:tritonExpr)) => compound inner
    | `(tritonExpr| $_:tritonExpr + $_:tritonExpr) | `(tritonExpr| $_:tritonExpr - $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr * $_:tritonExpr) | `(tritonExpr| $_:tritonExpr / $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr // $_:tritonExpr) | `(tritonExpr| $_:tritonExpr % $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr << $_:tritonExpr) | `(tritonExpr| $_:tritonExpr >> $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr & $_:tritonExpr) | `(tritonExpr| $_:tritonExpr | $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr ^ $_:tritonExpr) | `(tritonExpr| ~$_:tritonExpr)
    | `(tritonExpr| tl.cdiv($_:tritonExpr, $_:tritonExpr)) | `(tritonExpr| triton.cdiv($_:tritonExpr, $_:tritonExpr))
    | `(tritonExpr| min($_:tritonExpr, $_:tritonExpr)) | `(tritonExpr| max($_:tritonExpr, $_:tritonExpr)) => Bool.true
    | _ => Bool.false
  unless compound stx do return none
  if let some (Bool.false, value, _) := pythonConstant? stx then
    let magnitude := Syntax.mkNumLit (toString value.natAbs)
    if value < 0 then return some (← `(tritonExpr| (-$magnitude:num)))
    else return some (← `(tritonExpr| $magnitude:num))
  let some (Bool.true, n, d) := pythonConstant? stx | return none
  -- Where Python's double is the double nearest the exact value of the
  -- expression, and that value has a finite decimal expansion, write the exact
  -- value: `0.1 * 0.3` reads `0.03`. Otherwise write the double: `0.1 + 0.2`
  -- is `0.30000000000000004`, not the double of `0.3`.
  let exactLiteral : Option (TSyntax `scientific) := do
    let (_, m, e) ← exactConstant? stx
    if (m < 0) != (n < 0) || m == 0 then none
    -- The double Python computed must be the double nearest the exact value,
    -- so that the written decimal is that double in every context.
    let (_, nearest, scale) ← pythonConstant?.toDouble m.natAbs e
    if !sameRational (nearest.natAbs, scale) (n.natAbs, d) then none
    finiteDecimalLiteral? m.natAbs e
  let literal := exactLiteral.getD (dyadicDecimalLiteral n.natAbs d)
  if n < 0 then return some (← `(tritonExpr| -$literal:scientific))
  else return some (← `(tritonExpr| $literal:scientific))

/-- Triton makes an fp8 fill value of `tl.full` an fp32 constant and truncates
that scalar to fp8. The NVIDIA backend compiles the truncation only when it
loses nothing: the fp32 value must be an fp8 value. -/
partial def rejectInexactFP8Fill (dtype : DInfo) (v : TSyntax `tritonExpr) : MacroM Unit := do
  -- significant bits, exponent of the smallest unit, largest value
  let some (bits, unit, largest) := (match dtype with
    | .f8e5 => some (3, 16, 57344)
    | .f8e4 => some (4, 9, 448)
    | _ => (none : Option (Nat × Nat × Nat))) | return
  let failure := "tl.full: Triton compiles an fp8 fill value only when fp8 represents it exactly; fill in fp32 and convert with .to(...)"
  let term : Option Syntax := match v with
    | `(tritonExpr| $x:scientific) => some x.raw
    | `(tritonExpr| $x:num) => some x.raw
    | `(tritonExpr| -$x:scientific) => some x.raw
    | `(tritonExpr| -$x:num) => some x.raw
    | _ => none
  match v with
  | `(tritonExpr| ($inner:tritonExpr)) => rejectInexactFP8Fill dtype inner
  | _ =>
    let some (_, n, d) := term.bind literalRational? | Macro.throwError failure
    if n == 0 then return
    let some (n32, d32) := pythonFloatAsFP32? n d | Macro.throwError failure
    let exact := sameRational (roundPositiveRational bits n32 d32) (n32, d32) &&
      n32 ≤ largest * d32 && (n32 * 2 ^ unit) % d32 == 0
    unless exact do Macro.throwError failure

/-- Reject a literal whose fp32 value depends on the intermediate double. -/
def checkLiteralThroughDouble (stx : Syntax) (x : TSyntax `scientific) : MacroM Unit := do
  let (mantissa, negativeExponent, exponent) := x.getScientific
  if exponent > 400 then return
  let (n, d) := if negativeExponent then (mantissa, 10 ^ exponent) else (mantissa * 10 ^ exponent, 1)
  if doubleThenFP32Differs n d then
    Macro.throwErrorAt stx "floating literal: Python reads it as a double and Triton rounds that double to fp32, which differs from rounding the decimal to fp32 directly; write the literal with at most 17 significant digits of the intended double"

def expandLeanAntiquoteAs? (dtype : DInfo) (e : TSyntax `tritonExpr) :
    MacroM (Option EOut) := do
  match e with
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural $value:term : Nat))) =>
      if dtype != .nat then return none
      return some ⟨← `(Op.constNat $value), .nat, SInfo.scalar, none, none⟩
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer $value:term : Int))) =>
      if dtype != .int then return none
      return some ⟨← `(Op.constInt $value), .int, SInfo.scalar, none, none⟩
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural32 $value:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural64 $value:term : Nat))) =>
      if dtype != .nat then return none
      return some ⟨← `(Op.constNat $value), .nat, SInfo.scalar, none, none⟩
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer32 $value:term : Int)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer64 $value:term : Int))) =>
      if dtype != .int then return none
      return some ⟨← `(Op.constInt $value), .int, SInfo.scalar, none, none⟩
  | _ => pure ()
  if dtype == .real then
    if let some out ← suppliedFP32Literal? e then return some out
  match e with
  | `(tritonExpr| $($t:term)) =>
      -- A Lean value at a narrow type: fp32 first, as Triton materialises a
      -- Python float, then the narrow type.
      let out ←
        match dtype with
        | .real => pure (← `(Op.const $t), .real)
        | .fp32 => pure (← `(Op.constFloat FloatDType.fp32 $t), .fp32)
        | .fp16 => pure (← `(Op.castFloat FloatDType.fp32 FloatDType.fp16
            (Op.constFloat FloatDType.fp32 $t)), .fp16)
        | .bf16 => pure (← `(Op.castFloat FloatDType.fp32 FloatDType.bf16
            (Op.constFloat FloatDType.fp32 $t)), .bf16)
        | .f8e4 => pure (← `(Op.castFloat FloatDType.fp32 FloatDType.f8e4
            (Op.constFloat FloatDType.fp32 $t)), .f8e4)
        | .f8e5 => pure (← `(Op.castFloat FloatDType.fp32 FloatDType.f8e5
            (Op.constFloat FloatDType.fp32 $t)), .f8e5)
        | .nat => pure (← `(Op.constNat $t), .nat)
        | .int => pure (← `(Op.constInt $t), .int)
        | .bool => pure (← `(Op.constBool $t), .bool)
        | _ =>
            Macro.throwError
              "$(...): Lean antiquotation can only be inferred as real/nat/int/bool/float in the current context"
      pure (some ⟨out.1, out.2, SInfo.scalar, none, none⟩)
  | _ => pure none

def expandLeanAntiquoteAs (dtype : DInfo) (e : TSyntax `tritonExpr) :
    MacroM EOut := do
  match ← expandLeanAntiquoteAs? dtype e with
  | some out => pure out
  | none => Macro.throwError "$(...): expected a Lean antiquotation"

/-- An operand of a construct that widens every floating type to fp32. -/
def widenedMathTerm (ctx : String) (e : EOut) : MacroM (TSyntax `term) := do
  match e.dtype with
  | .real => pure e.term
  | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
      let srcProof ← e.dtype.floatProof
      pure (← `(Op.castFloat $srcProof FloatDType.real $e.term))
  | _ =>
      ensureDType .real e.dtype ctx
      pure e.term

/-- The operand of a Triton math intrinsic. Triton accepts fp32 and fp64
operands only and rejects fp16, bf16 and the 8-bit floating types at
compilation; the source must widen such an operand with `.to(tl.float32)`. -/
def realMathTerm (ctx : String) (e : EOut) : MacroM (TSyntax `term) := do
  let narrow? : Option String := match e.dtype with
    | .fp16 => some "fp16" | .bf16 => some "bf16"
    | .f8e4 => some "fp8e4nv" | .f8e5 => some "fp8e5" | _ => none
  match narrow? with
  | some name =>
      Macro.throwError (ctx ++ ": Triton accepts fp32 or fp64 operands only, got " ++ name ++
        "; widen the operand with .to(tl.float32)")
  | none => widenedMathTerm ctx e

/-- Triton 3.7.1 cannot compile arithmetic, negation, comparison of two
values, or a sum whose operands have an 8-bit floating type: its NVIDIA
backend fails on them. It compiles conversions, `tl.abs` and operations whose
other operand first promotes the value to a wider type. -/
def rejectFloat8 (ctx : String) (d : DInfo) : MacroM Unit := do
  if d == .f8e4 || d == .f8e5 then
    Macro.throwError (ctx ++ ": Triton cannot compile this operation on fp8 operands; " ++
      "widen them with .to(tl.float16) or .to(tl.float32)")

/-- A Python number compared with a typed floating tensor. Triton makes the
number a tensor first, also beside an fp64 tensor; `tl.maximum` and
`tl.minimum` do the same. A float is an fp32 constant, whose value is then
widened. An integer is an integer tensor, which is never rounded to fp32
beside an fp64 tensor. `doubleNumbers?` has replaced a float that is no fp32 one.
The model's comparison carries no precision of its own and reads a constant in
fp32, so the constant carries its precision itself. A literal that fp32 holds
exactly is left as written. -/
def comparisonConstant (other e : EOut) (fp64Only : Bool := Bool.false) : MacroM EOut := do
  unless e.dtype == .real && e.computeDType?.isNone do return e
  let double := other.computeDType? == some .real
  let typed :=
    if fp64Only then double
    else other.dtype == .fp32 || (other.dtype == .real && other.computeDType?.isSome)
  unless typed do return e
  match e.term with
  | `(Op.const $v) =>
      -- A named integer is written as `Nat.cast` or `Int.cast` of itself.
      let integer := integerLiteralTerm v ||
        [``Nat.cast, ``Int.cast].contains v.raw[0].getId.eraseMacroScopes
      let exact := match literalRational? v with
        | some (_, n, d) => n == 0 || (pythonFloatAsFP32? n d).any (sameRational · (n, d))
        | none => Bool.false
      if exact then return e
      if double && integer then
        -- The result of a maximum is fp64 itself and gives the constant its precision.
        if fp64Only then return e
        return { e with term := ← `(Op.withPrecision FloatDType.real IndexComputePrecision.fp64 $e.term) }
      return { e with term := ← `(Op.castFloat FloatDType.fp32 FloatDType.real
        (Op.constFloat FloatDType.fp32 $v)) }
  | _ => return e

/-- A Python float from a `tl.static_range` index beside an fp64 tensor in
arithmetic, or as the other branch of `tl.where`, is an fp64 constant: the
double itself, with no fp32 step. In a comparison and in `tl.maximum` or
`tl.minimum` Triton makes the fp32 constant first, so this is not used there. -/
def pythonDoubleBeside64 (other : EOut) (e : EOut) : MacroM EOut := do
  if let some d := pythonDoubleMarker? e.term then
    if e.computeDType?.isNone && other.computeDType? == some .real then
      return ⟨d, .real, e.shape,
        some (← `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp64 $d))), some .real⟩
  return e

/-- A Lean value beside a bf16, fp16 or fp8 operand is a Python number in the
source: it is expanded as a real constant, like a written literal, so that
the same rules give it the operand's type. Antiquotes otherwise default to a
natural number. -/
def antiquoteBesideNarrow (other : EOut) (stx : TSyntax `tritonExpr) (e : EOut) : MacroM EOut := do
  unless e.dtype == .nat &&
      (other.dtype == .bf16 || other.dtype == .fp16 || other.dtype == .f8e4 || other.dtype == .f8e5) do
    return e
  match stx with
  | `(tritonExpr| $($_:term)) =>
      match ← expandLeanAntiquoteAs? .real stx with
      | some out => pure out
      | none => pure e
  | _ => pure e

/-- `tl.cast($(c), tl.bfloat16)`: the Lean value is a Python number. -/
def antiquoteCastOperand (dst : DInfo) (stx : TSyntax `tritonExpr) (e : EOut) : MacroM EOut :=
  antiquoteBesideNarrow ⟨e.term, dst, e.shape, none, none⟩ stx e

/-- Numerical widening for explicitly typed floating operands. -/
def coerceFloatOperand (dst : DInfo) (e : EOut) : MacroM EOut := do
  let e ← narrowLiteralOperand dst e
  if e.dtype == dst then return e
  let srcProof ← e.dtype.floatProof
  let dstProof ← dst.floatProof
  let alg ← `(Op.castFloat $srcProof $dstProof $e.term)
  let child ← e.scopedFloatingTerm
  let fp ← `(Op.castFloat $srcProof $dstProof $child)
  return { e with term := alg, dtype := dst, computeTerm := some (← `(ComputeExpr.alg $fp)) }

partial def coerceRealArithOperands (ctx : String) (a b : EOut) : MacroM (EOut × EOut) := do
  let a := a.forgetStorageWidth
  let b := b.forgetStorageWidth
  -- Triton converts an integer to the floating operand's type: beside fp64
  -- it is one conversion to fp64 (`sitofp`/`uitofp` to f64), not through fp32.
  -- The converted operand takes the floating operand's precision.
  let besideFP64 (other : EOut) (e : EOut) : EOut :=
    if other.computeDType? == some .real && e.computeDType?.isNone && e.computeTerm.isNone then
      { e with computeDType? := some .real } else e
  -- A register of fp32 itself takes an integer as one of `.real` does.
  let computed (e : EOut) : MacroM EOut :=
    return { ← coerceFloatOperand .real e with computeDType? := some .fp32 }
  match a.dtype, b.dtype with
  | .fp32, .nat | .fp32, .int => coerceRealArithOperands ctx (← computed a) b
  | .nat, .fp32 | .int, .fp32 => coerceRealArithOperands ctx a (← computed b)
  | .real, .nat =>
      pure (a, besideFP64 a { b with term := ← `(Op.natToReal $b.term), dtype := .real })
  | .nat, .real =>
      pure (besideFP64 b { a with term := ← `(Op.natToReal $a.term), dtype := .real }, b)
  | .real, .int =>
      pure (a, besideFP64 a { b with term := ← `(Op.intToReal $b.term), dtype := .real })
  | .int, .real =>
      pure (besideFP64 b { a with term := ← `(Op.intToReal $a.term), dtype := .real }, b)
  | .real, .fp32 | .real, .fp16 | .real, .bf16 | .real, .f8e4 | .real, .f8e5 | .real, .floatVar _ =>
      let promoted ← coerceFloatOperand .real b
      pure (a, { promoted with computeDType? := a.computeDType? })
  | .fp32, .real | .fp16, .real | .bf16, .real | .f8e4, .real | .f8e5, .real | .floatVar _, .real =>
      let promoted ← coerceFloatOperand .real a
      pure ({ promoted with computeDType? := b.computeDType? }, b)
  | .fp32, .fp16 | .fp32, .bf16 | .fp32, .f8e4 | .fp32, .f8e5 =>
      pure (a, ← coerceFloatOperand .fp32 b)
  | .fp16, .fp32 | .bf16, .fp32 | .f8e4, .fp32 | .f8e5, .fp32 =>
      pure (← coerceFloatOperand .fp32 a, b)
  | .fp16, .bf16 | .fp16, .f8e4 | .fp16, .f8e5 =>
      pure (a, ← coerceFloatOperand .fp16 b)
  | .bf16, .fp16 | .f8e4, .fp16 | .f8e5, .fp16 =>
      pure (← coerceFloatOperand .fp16 a, b)
  | .bf16, .f8e4 | .bf16, .f8e5 | .f8e4, .bf16 | .f8e5, .bf16 =>
      pure (← coerceFloatOperand .fp32 a, ← coerceFloatOperand .fp32 b)
  | .f8e4, .f8e5 | .f8e5, .f8e4 =>
      pure (← coerceFloatOperand .fp16 a, ← coerceFloatOperand .fp16 b)
  | _, _ =>
      pure (a, b)

/-- Whether an assigned expression is an int32 tensor scalar in Triton:
`tl.program_id`, `tl.num_programs`, or a variable already recorded as one. -/
partial def tensorScalarSource (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($inner:tritonExpr)) => tensorScalarSource env inner
  | `(tritonExpr| tl.program_id($_:tritonExpr))
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr))
  | `(tritonExpr| tl.num_programs($_:tritonExpr))
  | `(tritonExpr| tl.num_programs(axis=$_:tritonExpr)) => Bool.true
  | `(tritonExpr| $j:ident) => envIsTensorIndex env j.getId.toString
  | _ => Bool.false

/-- The element type a pointer expression points to, by the pointer bindings
in force in `env`. -/
def pointerElementIn? (env : Env) (p : TSyntax `tritonExpr) : Option ElementType :=
  Inference.pointerElementType? (Inference.pointersInForce env) p

/-- The signedness and width of the integers a pointer expression points to. -/
def pointerIntegerIn? (env : Env) (p : TSyntax `tritonExpr) : Option (Bool × Nat) :=
  (pointerElementIn? env p).bind (·.integer?)

/-- The width of the unsigned integers a pointer expression points to. -/
def unsignedPointerWidth? (env : Env) (p : TSyntax `tritonExpr) : Option Nat :=
  match pointerIntegerIn? env p with
  | some (Bool.false, width) => some width
  | _ => none

/-- The width of a call argument declared `tl.int32` or `tl.int64`. -/
def declaredCallWidth? : TSyntax `tritonExpr → Option Nat
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural32 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer32 $_:term : Int))) => some 32
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural64 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer64 $_:term : Int))) => some 64
  | _ => none

/-- The widths of the call arguments that an expression reads. -/
partial def declaredCallWidths (raw : Syntax) : List Nat :=
  (declaredCallWidth? ⟨raw⟩).toList ++ raw.getArgs.toList.flatMap declaredCallWidths

/-- The records placed in front of the newest binding of a variable. -/
def bindingRecords (env : Env) (name : String) : List String :=
  go env []
where
  go : Env → List String → List String
    | [], _ => []
    | entry :: rest, records =>
        if entry.1 == name then records
        else if entry.1.endsWith (": " ++ name) then go rest (entry.1 :: records)
        else go rest []

/-- The environment entry of a pointer argument. -/
def pointerArgumentKey (name : String) : String := "pointer argument of the kernel: " ++ name

/-- Whether a name is a Python integer where it is read: the index of
`tl.static_range`, also once the loop is unrolled, and a name that is not a
kernel variable. -/
def nameIsPythonInteger (env : Env) (name : String) : Bool :=
  !(env.any fun entry => entry.1 == name || entry.1 == pointerArgumentKey name) ||
    (let records := bindingRecords env name
     records.contains (pythonIntegerKey name) || records.contains (pythonIndexKey name))

/-- The environment entry of a name of the surrounding Lean context whose
type is `Nat` or `Int`: a constexpr integer of the kernel. -/
def integerConstantKey (name : String) : String := "integer constant of the kernel: " ++ name

/-- The same for a name of type `Bool`: a constexpr flag. -/
def boolConstantKey (name : String) : String := "Bool constant of the kernel: " ++ name

/-- Whether an expression reads a variable of the kernel. -/
private def readsVariable (env : Env) (raw : Syntax) : Bool :=
  (raw.find? fun node => node.isIdent && env.any (·.1 == node.getId.toString)).isSome

mutual
/-- A Python integer whose type is certain: a literal, a constexpr integer,
the index of `tl.static_range`, and arithmetic on these. A name of unknown
type and a Lean term are not one: they may be floats. -/
partial def certainPythonInteger (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  let literal (e : TSyntax `tritonExpr) : Bool := (pythonConstant? e).any (!·.1)
  match e with
  | `(tritonExpr| $i:ident) =>
      let name := i.getId.toString
      if env.any (·.1 == name) then nameIsPythonInteger env name
      else env.any (·.1 == integerConstantKey name)
  | `(tritonExpr| ($e:tritonExpr)) => certainPythonInteger env e
  | `(tritonExpr| -$inner:tritonExpr) | `(tritonExpr| ~$inner:tritonExpr) =>
      literal e || certainPythonInteger env inner || pythonBoolean env inner
  -- An integer computed from literals has integer operands, so the operands
  -- decide. Reading the whole expression too would repeat that at every level.
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) =>
      certainPythonInteger env a && certainPythonInteger env b
  -- Python computes on its Bools as integers; `&`, `|`, `^` of two are a Bool.
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr)
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) | `(tritonExpr| $a:tritonExpr | $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) | `(tritonExpr| $a:tritonExpr << $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
      (certainPythonInteger env a || pythonBoolean env a) &&
        (certainPythonInteger env b || pythonBoolean env b) && !pythonBoolean env e
  -- Under a condition known to Triton the value is the chosen branch.
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match literalTruth? c with
      | some first => certainPythonInteger env (if first then a else b)
      | none => staticConditionSyntax env c && certainPythonInteger env a && certainPythonInteger env b
  | `(tritonExpr| $(($t:term : Int))) | `(tritonExpr| $(($t:term : Nat))) => !mentionsCallValue t
  | _ => literal e

/-- A Python Bool that Triton knows when it compiles: a constexpr of type
`Bool`, `True` and `False`, a comparison of constants, and `not`, `and`, `or`,
`&`, `|`, `^` and a choice of these. It is no Bool tensor: `-b` and `~b` are Python integers,
0 or -1 and -1 or -2. -/
partial def pythonBoolean (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($e:tritonExpr)) => pythonBoolean env e
  | `(tritonExpr| not $e:tritonExpr) => pythonBoolean env e || staticConditionSyntax env e
  -- A constexpr of type `Bool` as the kernel is read.
  | `(tritonExpr| $(($t:term : Bool))) => !mentionsCallValue t
  | e@`(tritonExpr| $_:tritonExpr < $_:tritonExpr) | e@`(tritonExpr| $_:tritonExpr > $_:tritonExpr)
  | e@`(tritonExpr| $_:tritonExpr <= $_:tritonExpr) | e@`(tritonExpr| $_:tritonExpr >= $_:tritonExpr)
  | e@`(tritonExpr| $_:tritonExpr == $_:tritonExpr) | e@`(tritonExpr| $_:tritonExpr != $_:tritonExpr) =>
      staticConditionSyntax env e
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      pythonBoolean env a && pythonBoolean env b
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) | `(tritonExpr| $a:tritonExpr | $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) => pythonBoolean env a && pythonBoolean env b
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match literalTruth? c with
      | some first => pythonBoolean env (if first then a else b)
      | none => (pythonBoolean env c || staticConditionSyntax env c) && pythonBoolean env a && pythonBoolean env b
  | `(tritonExpr| true) | `(tritonExpr| false) => Bool.true
  | `(tritonExpr| $i:ident) =>
      let name := i.getId.toString
      let plain := i.getId.eraseMacroScopes.toString
      !env.any (·.1 == name) &&
        (plain == "True" || plain == "False" || env.any (·.1 == boolConstantKey name))
  | _ => Bool.false

/-- A Python integer, which Triton gives the type of the tensor beside it in
arithmetic: a literal, a name that is not a kernel variable, and arithmetic
on these. -/
partial def pythonIntegerSyntax (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| $_:num) => Bool.true
  -- A call argument declared `tl.int32` or `tl.int64` is a tensor.
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural32 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer32 $_:term : Int)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural64 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer64 $_:term : Int))) => Bool.false
  | `(tritonExpr| $($_:term)) => Bool.true
  | `(tritonExpr| $i:ident) =>
      let name := i.getId.toString
      !env.any fun entry => entry.1 == name || entry.1 == pointerArgumentKey name
  | `(tritonExpr| ($e:tritonExpr)) => pythonIntegerSyntax env e
  | `(tritonExpr| -$e:tritonExpr) => pythonIntegerSyntax env e || pythonBoolean env e
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr)
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr)) =>
      pythonIntegerSyntax env a && pythonIntegerSyntax env b
  -- A name of unknown type may be a Bool in these.
  | e => !readsVariable env e.raw && certainPythonInteger env e

/-- A condition Triton decides when it compiles: Python integers, constants
of the kernel and `True`/`False`, compared and joined by `not` and `and`. -/
partial def staticConditionSyntax (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($e:tritonExpr)) | `(tritonExpr| not $e:tritonExpr) => staticConditionSyntax env e
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      staticConditionSyntax env a && staticConditionSyntax env b
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) | `(tritonExpr| $a:tritonExpr > $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
      match b with
      | `(tritonExpr| $_:str) => known a
      | _ => known a && known b
  | `(tritonExpr| true) | `(tritonExpr| false) | `(tritonExpr| True) | `(tritonExpr| False) => Bool.true
  | e => known e
where
  /-- The index of a `tl.static_range` loop is known in each iteration. -/
  known (e : TSyntax `tritonExpr) : Bool :=
    pythonIntegerSyntax env e || certainPythonInteger env e || (pythonConstant? e).isSome || realNumber e
  realNumber : TSyntax `tritonExpr → Bool
    | `(tritonExpr| ($e:tritonExpr)) => realNumber e
    | `(tritonExpr| $(($t:term : ℝ))) => !mentionsCallValue t
    | _ => Bool.false
end

/-- An expression whose Triton type is int8: a variable recorded as int8 or a
conversion to int8. Beside a uint8 or uint16 value Triton converts it to that
unsigned type. An int8 load written inline is not recognised here. -/
partial def int8Syntax (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| $i:ident) =>
      match env.find? (·.1 == i.getId.toString) with
      | some entry => entry.2.1 == .int8
      | none => Bool.false
  | `(tritonExpr| ($e:tritonExpr)) => int8Syntax env e
  | `(tritonExpr| tl.cast($_:tritonExpr, tl.int8)) => Bool.true
  | `(tritonExpr| ($_:tritonExpr).to(tl.int8)) => Bool.true
  -- An inline load of int8 storage carries `dtype=tl.int8` by this point.
  | `(tritonExpr| tl.load($_:tritonExpr $[, $kwargs:tritonMemKwarg]*))
  | `(tritonExpr| tl.load($_:tritonExpr, $_:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      kwargs.any fun kw => match kw with
        | `(tritonMemKwarg| $name:ident = tl.int8) => name.getId.eraseMacroScopes.toString == "dtype"
        | _ => Bool.false
  | _ => Bool.false

/-- A condition that reads the launch: the program index, the grid, or memory.
Triton cannot decide such a condition at compile time. -/
partial def readsLaunch (stx : Syntax) : Bool :=
  (stx.isAtom && ["tl.program_id(", "tl.program_id(axis=", "tl.num_programs(",
    "tl.num_programs(axis=", "tl.load("].contains stx.getAtomVal.trimAscii.toString) ||
  stx.getArgs.any readsLaunch

/-- The value of a Python integer literal, with its sign. -/
partial def integerLiteral? : TSyntax `tritonExpr → Option Int
  | `(tritonExpr| ($e:tritonExpr)) => integerLiteral? e
  | `(tritonExpr| $n:num) => some n.getNat
  | `(tritonExpr| -$n:num) => some (-(n.getNat : Int))
  | _ => none

/-- The type Triton 3.7.1 gives a Python integer that it makes a tensor on
its own (`to_tensor_type`): the first of int32, uint32, int64 and uint64 that
holds it. Signedness and width. -/
def integerTensorType? (n : Int) : Option (Bool × Nat) :=
  if -(2 : Int) ^ 31 ≤ n && n < (2 : Int) ^ 31 then some (Bool.true, 32)
  else if 0 ≤ n && n < (2 : Int) ^ 32 then some (Bool.false, 32)
  else if -(2 : Int) ^ 63 ≤ n && n < (2 : Int) ^ 63 then some (Bool.true, 64)
  else if 0 ≤ n && n < (2 : Int) ^ 64 then some (Bool.false, 64)
  else none

/-- That type of a written integer. -/
def literalTensorType? (e : TSyntax `tritonExpr) : Option (Bool × Nat) :=
  (integerLiteral? e).bind integerTensorType?

/-- Triton 3.7.1 `integer_promote_impl` on two integer types. -/
def promoteIntegerTypes (a b : Bool × Nat) : Bool × Nat :=
  if a.1 == b.1 then (a.1, max a.2 b.2)
  else
    let (signed, unsigned) := if a.1 then (a, b) else (b, a)
    if signed.2 > unsigned.2 then signed else unsigned

/-- Triton 3.7.1 promotion of two signed integer operands: the wider type; a
Python integer takes the type of the tensor beside it. An operand without a
recorded width is int32, Triton's type of program indices, ranges and Python
integer arguments. `none` when neither width is known. -/
def joinSignedWidth (a b : Option Nat) (aPython bPython : Bool) : Option Nat :=
  match a, b with
  | some x, some y => some (max x y)
  | some x, none => if bPython then some x else some (max x 32)
  | none, some y => if aPython then some y else some (max y 32)
  | none, none => none

/-- Put a record in front of the newest binding of `name`, outside the
records it already has. -/
def insertRecord (record : String × DInfo × SInfo × Option DInfo) (name : String) (env : Env) : Env :=
  go [] env
where
  go (records : Env) : Env → Env
    | [] => records.reverse
    | entry :: rest =>
        if entry.1 == name then record :: (records.reverse ++ entry :: rest)
        else if entry.1.endsWith (": " ++ name) then go (entry :: records) rest
        else records.reverse ++ entry :: go [] rest

/-- The variables that the paths of an `if` leave as pointers to different
element types. -/
def pointersThatDiffer (base thenEnv elseEnv : Env) : List String :=
  let names := ((thenEnv.take (thenEnv.length - base.length) ++
    elseEnv.take (elseEnv.length - base.length)).map (·.1)).eraseDups
  names.filter fun name => (name.splitOn ": ").length == 1 &&
    match pointerType? thenEnv name, pointerType? elseEnv name with
    | some a, some b => a != b || a == .perProgram
    | _, _ => Bool.false

/-- A pointer type as Triton prints it. -/
def shownPointerType : PointerType → String
  | .known type => "pointer<" ++ type.shown ++ ">"
  | .perProgram => "a pointer whose type a compile-time condition decides"
  | .undeclared => "a pointer without a declared type"

/-- The Triton integer type recorded for the newest binding of a variable:
signedness and width. Triton 3.7.1 makes every assigned value a tensor, so
every integer variable has one. The index of `tl.static_range` is not a
variable in this sense: it is a Python integer. -/
def variableIntegerType? (env : Env) (name : String) : Option (Bool × Nat) :=
  let records := bindingRecords env name
  -- The index of an unrolled `tl.static_range` loop is a Python integer.
  if records.contains (pythonIntegerKey name) || records.contains (pythonIndexKey name) then none else
  match envIntegerLiteralValue? env name with
  | some value =>
      -- An assigned Python integer is a tensor of the first of int32,
      -- uint32, int64 and uint64 that holds it.
      if -(2 : Int) ^ 31 ≤ value && value < (2 : Int) ^ 31 then some (Bool.true, 32)
      else if 0 ≤ value && value < (2 : Int) ^ 32 then some (Bool.false, 32)
      else if -(2 : Int) ^ 63 ≤ value && value < (2 : Int) ^ 63 then some (Bool.true, 64)
      else some (Bool.false, 64)
  | none =>
  match [8, 16, 32, 64].find? fun width => records.contains (unsignedValueKey width name) with
  | some width => some (Bool.false, width)
  | none =>
  match [8, 16, 32, 64].find? fun width => records.contains (signedValueKey width name) with
  | some width => some (Bool.true, width)
  | none =>
  if records.contains (tensorIndexKey name) then
    some (Bool.true, if records.contains (wideIndexKey name) then 64 else 32)
  else match (env.find? fun entry => entry.1 == name).map (·.2.1) with
    | some DInfo.int8 => some (Bool.true, 8)
    | some DInfo.int32 => some (Bool.true, 32)
    | _ => none

/-- The record of a variable that the paths of an `if` on a compile-time
condition leave with different types. Triton compiles one path, so the
type depends on the constexprs. The statements that read the variable are
expanded on each path (`expandStmts`); elsewhere a read is rejected. -/
def undecidedTypeKey (name : String) : String := "variable whose type a compile-time condition decides: " ++ name

/-- Whether the newest binding of a variable has that record. -/
def undecidedVariable (env : Env) (name : String) : Bool :=
  (bindingRecords env name).contains (undecidedTypeKey name)

/-- The variables whose newest binding has that record. -/
def undecidedVariables (env : Env) : List String :=
  let key := undecidedTypeKey ""
  ((env.filter (·.1.startsWith key)).map fun entry => (entry.1.drop key.length).toString).eraseDups.filter
    (undecidedVariable env)

/-- The record with the condition that decides the type, as Syntax in place of a length. -/
def undecidedConditionKey (name : String) : String := "condition that decides the type of a variable: " ++ name

/-- What the binding of the variable on one of the two paths has before each of its keys. -/
def undecidedPathPrefix (holds : Bool) : String :=
  if holds then "where the condition holds: " else "where the condition does not hold: "

/-- The newest binding of a variable, with the records in front of it. -/
def newestBinding (env : Env) (name : String) : Env :=
  go env []
where
  go : Env → Env → Env
    | [], _ => []
    | entry :: rest, records =>
        if entry.1 == name then (entry :: records).reverse
        else if entry.1.endsWith (": " ++ name) then go rest (entry :: records)
        else go rest []

/-- A new binding of `name` with that record. It keeps the binding that `name` has where
`condition` holds, in `thenEnv`, and where it does not, in `elseEnv`: a statement that
reads the variable is expanded once with each of them (`resolvePath`). -/
def markUndecidedVariable (condition : Syntax) (thenEnv elseEnv : Env) (name : String) (env : Env) : Env :=
  let path (holds : Bool) (from' : Env) : Env :=
    (newestBinding from' name).map fun entry => (undecidedPathPrefix holds ++ entry.1, entry.2)
  (undecidedTypeKey name, .int, .dims [], none) :: (undecidedConditionKey name, .bool, .dims [⟨condition⟩], none) ::
    path Bool.true thenEnv ++ path Bool.false elseEnv ++ (name, .int, .dims [], none) :: env

/-- The condition that decides the type of a variable, and `none` where a name in it is
another variable by now. -/
def undecidedCondition? (env : Env) (name : String) : Option Syntax := do
  let place ← env.findIdx? (·.1 == undecidedConditionKey name)
  let .dims [condition] := env[place]!.2.2.1 | none
  let hidden := (condition.raw.find? fun node =>
    node.isIdent && (env.take place).any (·.1 == node.getId.toString)).isSome
  if hidden then none else some condition.raw

/-- `env` on the path where `condition` has the value `holds`: each variable that it
decides has the binding of that path. -/
partial def resolvePath (condition : Syntax) (holds : Bool) : Env → Env
  | [] => []
  | entry :: rest =>
      if !entry.1.startsWith (undecidedTypeKey "") then entry :: resolvePath condition holds rest
      else match rest with
        | test@(_, _, .dims [decided], _) :: rest =>
            let binding (path : Bool) (env : Env) : Env × Env :=
              let here := undecidedPathPrefix path
              let (own, rest) := env.span (·.1.startsWith here)
              (resolvePath condition holds (own.map fun e => ((e.1.drop here.length).toString, e.2)), rest)
            let (first, rest) := binding Bool.true rest
            let (second, rest) := binding Bool.false rest
            if decided.raw == condition then
              (if holds then first else second) ++ resolvePath condition holds (rest.drop 1)
            else
              let kept (path : Bool) (env : Env) : Env := env.map fun e => (undecidedPathPrefix path ++ e.1, e.2)
              entry :: test :: kept Bool.true first ++ kept Bool.false second ++ resolvePath condition holds rest
        | _ => entry :: resolvePath condition holds rest

/-- The conditions that decide the type of a variable, on every path. -/
def undecidedConditions (env : Env) (name : String) : List Syntax :=
  if !undecidedVariable env name then [] else
    ((newestBinding env name).filterMap fun entry =>
      if entry.1.endsWith (undecidedConditionKey name) then match entry.2.2.1 with
        | .dims [condition] => some condition.raw
        | _ => none
      else none).foldl (init := []) fun known c => if known.contains c then known else known ++ [c]

/-- `env` without what it adds to `base` for the variables that `condition` does not decide
(`own`), or without what it adds for those that it decides. -/
def decidedPart (condition : Syntax) (envs : List Env) (own : Bool) (base env : Env) : Env :=
  let new := env.take (env.length - base.length)
  new.filter (fun entry =>
    let name := (entry.1.splitOn ": ").getLastD ""
    (envs.any fun env => (undecidedConditions env name).contains condition) == own) ++ base

/-- What a path of a compile-time condition does not allow, where the paths of a runtime
`if` or of a loop join. The place of the error is the condition: the statement is then
expanded once for each value of it (`expandStmts`). -/
def failureOnPathPrefix : String := "__failure_on_a_path_of_a_compile_time_condition:"

/-- Run `check` for each value of `condition`. -/
def onEachPath {α : Type} (condition : Syntax) (check : Bool → MacroM α) : MacroM (α × α) := do
  let path (holds : Bool) : MacroM α := do
    try check holds
    catch
      | .error at' message =>
          if message.startsWith failureOnPathPrefix then throw (.error at' message)
          else throw (.error condition (failureOnPathPrefix ++ message))
      | other => throw other
  return (← path Bool.true, ← path Bool.false)

/-- Whether two paths of an `if` on a compile-time condition leave a variable
with different types: integers, floats, a Bool beside a number, other shapes. -/
def leavesUndecidedVariable (thenEnv elseEnv : Env) (name : String) : Bool :=
  if undecidedVariable thenEnv name || undecidedVariable elseEnv name then
    -- Another condition may decide the type in the same way on both paths.
    let same (a b : String × DInfo × SInfo × Option DInfo) : Bool :=
      let (.dims x, .dims y) := (a.2.2.1, b.2.2.1)
      a.1 == b.1 && a.2.1 == b.2.1 && a.2.2.2 == b.2.2.2 && x.map (·.raw) == y.map (·.raw)
    let (first, second) := (newestBinding thenEnv name, newestBinding elseEnv name)
    !(first.length == second.length && (first.zip second).all fun (a, b) => same a b)
  else
    let register (env : Env) : Option DInfo := (env.find? (·.1 == name)).map fun entry => storageCarrier entry.2.1
    match variableIntegerType? thenEnv name, variableIntegerType? elseEnv name with
    -- One type may be held as a natural number on one path and as an integer on the other.
    | some a, some b => a != b || register thenEnv != register elseEnv
    | _, _ => match thenEnv.find? (·.1 == name), elseEnv.find? (·.1 == name) with
      | some a, some b =>
          let compared (entry : String × DInfo × SInfo × Option DInfo) : Bool :=
            entry.2.1 == .bool || entryIsFloating entry
          let pointer (entry : String × DInfo × SInfo × Option DInfo) : Bool :=
            entry.2.1 == .ptr || entry.2.1 == .blockPtr
          -- A float that Python computes from a constexpr has no recorded precision.
          let beside := (a.2.1 == .real) != (b.2.1 == .real)
          !pointer a && !pointer b && (compared a || compared b || beside || !a.2.2.1.sameLengths b.2.2.1) &&
            (!bindingTypesAgree a b ||
              (envIsPythonInteger thenEnv name && envIsFloatingValue elseEnv name) ||
              (envIsPythonInteger elseEnv name && envIsFloatingValue thenEnv name))
      | _, _ => Bool.false

/-- The variable that an identifier reads: `v.to` and `v.dtype` are one
identifier and read `v`. -/
def readVariable (id : Syntax) : String := id.getId.eraseMacroScopes.getRoot.toString

/-- The first place in `raw` that reads one of `names`. -/
partial def readOf? (names : List String) (raw : Syntax) : Option Syntax :=
  if raw.isIdent then
    (if names.contains raw.getId.toString || names.contains (readVariable raw) then some raw else none)
  else raw.getArgs.findSome? (readOf? names)

/-- Whether a variable is a signed integer in one of the environments and an
unsigned one in another, or has two unsigned widths. Signed widths are
compared by the caller. The registers of a signed and an unsigned integer can
be the same, so the comparison of registers does not see this. -/
def integerSignsDiffer (envs : List Env) (name : String) : Bool :=
  let types := envs.filterMap fun env => match variableIntegerType? env name with
    | some (signed, width) => some (signed, if signed then 0 else width)
    -- An integer register without a recorded width is a signed one.
    | none => match (env.find? (·.1 == name)).map (·.2.1) with
      | some DInfo.int => some (Bool.true, 0)
      | _ => none
  types.eraseDups.length > 1

/-- A value Triton knows when it compiles the kernel and has not made a
tensor: a Python number, a constexpr parameter, and arithmetic, comparisons
and conditionals on these. A runtime argument of the call has a declared type
and is a kernel variable or a `CallValue`, so a name that is neither is a
constexpr. Assigning one to a variable makes it a tensor.

`and` stops at an operand that is known to be false and gives that operand, also
after a tensor, and `or` at one that is known to be true (`visit_BoolOp`). -/
partial def compileTimeConstant (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.fp32 $_:term : ℝ))) => Bool.false
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural32 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer32 $_:term : Int)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural64 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer64 $_:term : Int))) => Bool.false
  | `(tritonExpr| $($_:term)) => Bool.true
  | `(tritonExpr| $i:ident) => nameIsPythonInteger env i.getId.toString
  | `(tritonExpr| ($e:tritonExpr)) | `(tritonExpr| -$e:tritonExpr) | `(tritonExpr| ~$e:tritonExpr)
  | `(tritonExpr| not $e:tritonExpr) => compileTimeConstant env e
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match literalTruth? c with
      | some first => compileTimeConstant env (if first then a else b)
      | none => compileTimeConstant env c && compileTimeConstant env a && compileTimeConstant env b
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) | `(tritonExpr| $a:tritonExpr / $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) | `(tritonExpr| $a:tritonExpr > $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) | `(tritonExpr| $a:tritonExpr != $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) | `(tritonExpr| $a:tritonExpr | $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr)
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) =>
      compileTimeConstant env a && compileTimeConstant env b
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      (compileTimeConstant env a && compileTimeConstant env b) ||
        [a, b].any (literalTruth? · == some Bool.false)
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      (compileTimeConstant env a && compileTimeConstant env b) ||
        [a, b].any (literalTruth? · == some Bool.true)
  | `(tritonExpr| true) | `(tritonExpr| false) | `(tritonExpr| True) | `(tritonExpr| False) => Bool.true
  | e => (pythonConstant? e).isSome

/-- `tl.reshape(K, …)`, `K[None]` and the like on a compile-time constant do
not compile in Triton 3.7.1; `tl.expand_dims(K, 0)` does. -/
partial def rejectCompileTimeConstant (env : Env) (what : String) (e : TSyntax `tritonExpr) : MacroM Unit := do
  if compileTimeConstant env e then
    Macro.throwErrorAt e (what ++ ": a compile-time constant is not a tensor; Triton rejects this. " ++
      "Assign it to a variable first")
  if onSomePath e then
    Macro.throwErrorAt e (what ++ ": this is a compile-time constant for some values of the constexprs, and " ++
      "Triton rejects those kernels. Assign it to a variable first")
where
  onSomePath : TSyntax `tritonExpr → Bool
    | `(tritonExpr| ($e:tritonExpr)) | `(tritonExpr| -$e:tritonExpr) => onSomePath e
    | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
        staticConditionSyntax env c && [a, b].any fun e => compileTimeConstant env e || onSomePath e
    | _ => Bool.false

/-- A Triton integer type, a Bool, or a Python integer, which has no type
until it meets a tensor or is assigned. -/
inductive IntegerType where
  | tensor (signed : Bool) (width : Nat)
  | bool
  | python
  deriving BEq, Inhabited

/-- The integer type a `dtype` names. -/
def dtypeIntegerType? (dt : TSyntax `tritonDType) : Option IntegerType :=
  match signedDTypeWidth? dt, unsignedDTypeWidth? dt with
  | some width, _ => some (.tensor Bool.true width)
  | _, some width => some (.tensor Bool.false width)
  | _, _ => match dt with
    | `(tritonDType| tl.int1) => some .bool
    | _ => none

/-- Triton 3.7.1 `to_tensor`: a Python integer made a tensor on its own is
the first of int32, uint32, int64 and uint64 that holds it. One without a
written value is taken as int32. -/
def IntegerType.asTensor (e : TSyntax `tritonExpr) : IntegerType → IntegerType
  | .python => match literalTensorType? e with
      | some (signed, width) => .tensor signed width
      | none => .tensor Bool.true 32
  | other => other

/-- Triton 3.7.1 promotion of two tensor types (`integer_promote_impl`); a
Bool is below every integer type. -/
def promoteTensorTypes : IntegerType → IntegerType → Option IntegerType
  | .tensor s w, .tensor s' w' =>
      let r := promoteIntegerTypes (s, w) (s', w')
      some (.tensor r.1 r.2)
  | .bool, .bool => some .bool
  | .bool, .tensor s w | .tensor s w, .bool => some (.tensor s w)
  | _, _ => none

/-- Triton 3.7.1 `computation_type_impl` on integers: a Python integer takes
the type of the integer tensor beside it; beside a Bool tensor it is made a
tensor on its own; two Python integers stay one. -/
def binaryIntegerType (a b : Option IntegerType) (ea eb : TSyntax `tritonExpr) :
    Option IntegerType :=
  match a, b with
  | some .python, some .python => some .python
  | some .python, some (.tensor s w) => some (.tensor s w)
  | some (.tensor s w), some .python => some (.tensor s w)
  | some .python, some .bool => some (IntegerType.python.asTensor ea)
  | some .bool, some .python => some (IntegerType.python.asTensor eb)
  | some x, some y => promoteTensorTypes x y
  | _, _ => none

/-- The children of a syntax node with the grouping nodes of repetitions and
optional parts opened. -/
partial def flatChildren (stx : Syntax) : List Syntax :=
  stx.getArgs.toList.flatMap fun child =>
    -- A repetition `(", " x)*` is a null node of group nodes.
    if child.isOfKind nullKind || child.isOfKind groupKind then flatChildren child else [child]

/-- Operations that keep the element type of their first operand. -/
def keepsOperandType : List String :=
  ["tl.reshape(", "tl.view(", "tl.broadcast_to(", "tl.ravel(", "tl.trans(", "tl.permute(",
   "tl.flip(", "tl.expand_dims(", "tl.squeeze(", "tl.unsqueeze(", "tl.max_constancy(",
   "tl.max_contiguous(", "tl.multiple_of(", "tl.cat(", "tl.topk(", "tl.bitonic_merge(",
   "tl.gather(", "tl.sort(", "tl.cumprod(", "tl.xor_sum(", "tl.reduce_or(",
   "tl.interleave(", "tl.zeros_like(", "tl.__unsanitized(", "tl.__split_part(", "tl.split(", "tl.join("]

set_option maxHeartbeats 2000000 in
/-- The Triton 3.7.1 type of an integer expression: the one place that says
it. `none` for an expression that is not an integer or a Bool, and for a form
without a rule here; an integer expansion without a type is reported as a
defect of the library (`requireIntegerType`). A load has the element type of
its pointer where `env` is in force. `bareLoad` is the type of
a value read through a pointer whose element type nothing names; the caller
gives it only where the value is known to be an integer. -/
partial def integerTypeIn (env : Env) (bareLoad : Option IntegerType) :
    TSyntax `tritonExpr → Option IntegerType
  -- A call argument declared `tl.int32` or `tl.int64` is a tensor.
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural32 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer32 $_:term : Int))) =>
      some (.tensor Bool.true 32)
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural64 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer64 $_:term : Int))) =>
      some (.tensor Bool.true 64)
  -- A constexpr of type `Bool` as the kernel is read.
  | `(tritonExpr| $(($_:term : Bool))) => some .bool
  | `(tritonExpr| $_:num) | `(tritonExpr| $($_:term)) => some .python
  | `(tritonExpr| true) | `(tritonExpr| false) | `(tritonExpr| not $_:tritonExpr) => some .bool
  | `(tritonExpr| $i:ident) =>
      let name := i.getId.toString
      let plain := i.getId.eraseMacroScopes.toString
      if !env.any (·.1 == name) && (plain == "True" || plain == "False") then some .bool
      else if pythonBoolean env (⟨i.raw⟩ : TSyntax `tritonExpr) then some .bool
      else if nameIsPythonInteger env name then some .python
      else match env.find? (·.1 == name) with
        | none => if env.any (·.1 == pointerArgumentKey name) then none else some .python
        | some (_, DInfo.bool, _, _) => some .bool
        | some _ => (variableIntegerType? env name).map fun (signed, width) => .tensor signed width
  -- `a if c else b` (Triton 3.7.1 `visit_IfExp`): for a condition that is a
  -- tensor each branch becomes a tensor on its own and the two types must
  -- be one; for a constant condition the result is the branch taken.
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match integerTypeIn env bareLoad a,
          integerTypeIn env bareLoad b with
      | some x, some y =>
          if staticConditionSyntax env c then
            if x == y then some x else
            -- A Python integer that is assigned is an int32 variable.
            let int32 := IntegerType.tensor Bool.true 32
            if (x == int32 && y == .python) || (x == .python && y == int32) then some int32 else none
          else if x.asTensor a == y.asTensor b then some (x.asTensor a) else none
      | _, _ => none
  | `(tritonExpr| ($e:tritonExpr)) => integerTypeIn env bareLoad e
  | `(tritonExpr| -$a:tritonExpr) | `(tritonExpr| ~$a:tritonExpr) =>
      if pythonBoolean env a then some .python else integerTypeIn env bareLoad a
  | e@`(tritonExpr| $a:tritonExpr + $b:tritonExpr) | e@`(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | e@`(tritonExpr| $a:tritonExpr * $b:tritonExpr) | e@`(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | e@`(tritonExpr| $a:tritonExpr % $b:tritonExpr) | e@`(tritonExpr| $a:tritonExpr & $b:tritonExpr)
  | e@`(tritonExpr| $a:tritonExpr | $b:tritonExpr) | e@`(tritonExpr| $a:tritonExpr ^ $b:tritonExpr)
  | e@`(tritonExpr| $a:tritonExpr << $b:tritonExpr) | e@`(tritonExpr| $a:tritonExpr >> $b:tritonExpr)
  -- `tl.cdiv(x, div)` is `(x + (div - 1)) // div`.
  | e@`(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) =>
      -- Python computes on its Bools as integers, and `&`, `|`, `^` of two are one.
      let x := integerTypeIn env bareLoad a
      let y := integerTypeIn env bareLoad b
      let constantA := x == some .python || pythonBoolean env a
      let constantB := y == some .python || pythonBoolean env b
      if pythonBoolean env e then some .bool
      else if constantA && constantB then some .python
      else binaryIntegerType x y a b
  | `(tritonExpr| $_:tritonExpr < $_:tritonExpr) | `(tritonExpr| $_:tritonExpr > $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr <= $_:tritonExpr) | `(tritonExpr| $_:tritonExpr >= $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr == $_:tritonExpr) | `(tritonExpr| $_:tritonExpr != $_:tritonExpr) =>
      some .bool
  -- Two Python integers are made tensors on their own and promoted:
  -- `tl.where(c, 3000000000, 0)` is uint32.
  | `(tritonExpr| tl.where($_:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
      match integerTypeIn env bareLoad a,
          integerTypeIn env bareLoad b with
      | some .python, some .python =>
          promoteTensorTypes (IntegerType.python.asTensor a) (IntegerType.python.asTensor b)
      | x, y => binaryIntegerType x y a b
  -- These make both operands tensors first, so a Python integer has its own
  -- type: `tl.maximum(x, 1)` of an int8 `x` is int32.
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.umulhi($a:tritonExpr, $b:tritonExpr)) =>
      match integerTypeIn env bareLoad a,
          integerTypeIn env bareLoad b with
      | some x, some y => promoteTensorTypes (x.asTensor a) (y.asTensor b)
      | _, _ => none
  | `(tritonExpr| tl.cast($_:tritonExpr, $dt:tritonDType)) => dtypeIntegerType? dt
  | `(tritonExpr| tl.load($_:tritonExpr $[, $_:tritonMemKwarg]*).to($dt:tritonDType))
  | `(tritonExpr| tl.load($_:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*).to($dt:tritonDType)) =>
      dtypeIntegerType? dt
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))
  | `(tritonExpr| tl.load($p:tritonExpr, $_:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let named := kwargs.findSome? fun kw => match kw with
        -- A nonnegative view of signed storage: the storage is int32.
        | `(tritonMemKwarg| $name:ident = tl.natural_view) =>
            if name.getId.eraseMacroScopes.toString == "dtype" then some (IntegerType.tensor Bool.true 32)
            else none
        | `(tritonMemKwarg| $name:ident = $dt:tritonDType) =>
            if name.getId.eraseMacroScopes.toString == "dtype" then dtypeIntegerType? dt else none
        | _ => none
      let element := (pointerIntegerIn? env p).map fun (signed, width) => IntegerType.tensor signed width
      match element with
      | some (IntegerType.tensor Bool.false _) => element
      | _ => named <|> element <|> bareLoad
  -- An atomic update returns the value that was stored, of the element type.
  | `(tritonExpr| tl.atomic_max($p:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*))
  | `(tritonExpr| tl.atomic_min($p:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*))
  | `(tritonExpr| tl.atomic_and($p:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*))
  | `(tritonExpr| tl.atomic_or($p:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*))
  | `(tritonExpr| tl.atomic_xor($p:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*))
  | `(tritonExpr| tl.atomic_add($p:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*))
  | `(tritonExpr| tl.atomic_xchg($p:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*))
  | `(tritonExpr| tl.atomic_cas($p:tritonExpr, $_:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*)) =>
      ((pointerIntegerIn? env p).map fun (signed, width) => IntegerType.tensor signed width) <|> bareLoad
  -- Conversions the library inserts carry the type they convert to.
  | `(tritonExpr| tl.implicit_store_cast($_:tritonExpr, $dt:tritonDType))
  | `(tritonExpr| tl.__python_integer($_:tritonExpr, $dt:tritonDType))
  | `(tritonExpr| tl.bitcast($_:tritonExpr, $dt:tritonDType)) => dtypeIntegerType? dt
  -- The integer operations of the random-number functions name their type.
  | `(tritonExpr| tl.__unsigned_shift64_profiled($_:tritonExpr, $_:num)) => some (.tensor Bool.false 64)
  | `(tritonExpr| tl.__signed_and64_profiled($_:term, $_:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.__signed_shift64_profiled($_:tritonExpr, $_:num)) => some (.tensor Bool.true 64)
  -- A Philox word has the type of the counters.
  | `(tritonExpr| tl.__philox_field_profiled($_:term, $_:term, $_:num, $_:tritonExpr, $c:tritonExpr,
      $_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) =>
      (integerTypeIn env bareLoad c).map (·.asTensor c)
  | `(tritonExpr| tl.asm_word32_operand($a:tritonExpr)) =>
      integerTypeIn env bareLoad a
  -- Python's `min` and `max` of two Python integers are Python integers; with
  -- a tensor they are `tl.minimum` and `tl.maximum`.
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) =>
      match integerTypeIn env bareLoad a,
          integerTypeIn env bareLoad b with
      | some .python, some .python => some .python
      | some x, some y => promoteTensorTypes (x.asTensor a) (y.asTensor b)
      | _, _ => none
  -- A constant operand of `and` or `or` is the value when it decides, and
  -- otherwise the other operand is.
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      match literalTruth? a, literalTruth? b with
      | some Bool.true, _ => integerTypeIn env bareLoad b
      | some Bool.false, _ => integerTypeIn env bareLoad a
      | none, some constant =>
          if staticConditionSyntax env a then some .bool
          else integerTypeIn env bareLoad (if constant == Bool.true then a else b)
      | none, none => some .bool
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      match literalTruth? a, literalTruth? b with
      | some Bool.false, _ => integerTypeIn env bareLoad b
      | some Bool.true, _ => integerTypeIn env bareLoad a
      | none, some constant =>
          if staticConditionSyntax env a then some .bool
          else integerTypeIn env bareLoad (if constant == Bool.false then a else b)
      | none, none => some .bool
  | `(tritonExpr| libdevice.llrint($_:tritonExpr)) => some (.tensor Bool.true 64)
  -- `tl.arange`, the program index and the grid size are int32.
  | `(tritonExpr| tl.arange($_:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.program_id($_:tritonExpr)) | `(tritonExpr| tl.program_id(axis=$_:tritonExpr))
  | `(tritonExpr| tl.num_programs($_:tritonExpr)) | `(tritonExpr| tl.num_programs(axis=$_:tritonExpr)) =>
      some (.tensor Bool.true 32)
  -- Both make a tensor of a Python integer.
  | `(tritonExpr| tl.to_tensor($a:tritonExpr)) | `(tritonExpr| tl.abs($a:tritonExpr)) =>
      (integerTypeIn env bareLoad a).map (·.asTensor a)
  -- A sum or running sum widens a type narrower than 32 bits to 32 bits of
  -- the same signedness (`_pick_sum_dtype`); a Bool is summed as uint32.
  | `(tritonExpr| tl.sum($a:tritonExpr $[, $kwargs:tritonReduceKwarg]*))
  | `(tritonExpr| tl.cumsum($a:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) =>
      let named := kwargs.findSome? fun kw => match kw with
        | `(tritonReduceKwarg| $name:ident=$dt:tritonDType) =>
            if name.getId == `dtype then some (dtypeIntegerType? dt) else none
        | `(tritonReduceKwarg| $name:ident = $_:tritonExpr) =>
            if name.getId == `dtype then some none else none
        | _ => none
      match named with
      | some type => type
      | none => match integerTypeIn env bareLoad a with
        | some (.tensor signed width) => some (.tensor signed (max width 32))
        | some .bool => some (.tensor Bool.false 32)
        | _ => none
  -- A maximum or minimum converts a type narrower than 32 bits to int32.
  | `(tritonExpr| tl.max($a:tritonExpr $[, $_:tritonReduceKwarg]*))
  | `(tritonExpr| tl.min($a:tritonExpr $[, $_:tritonReduceKwarg]*)) =>
      match integerTypeIn env bareLoad a with
      | some (.tensor signed width) =>
          if width < 32 then some (.tensor Bool.true 32) else some (.tensor signed width)
      | some .bool => some (.tensor Bool.true 32)
      | _ => none
  -- An index is int32 whatever was searched; so is a histogram.
  | `(tritonExpr| tl.argmax($_:tritonExpr $[, $_:tritonReduceKwarg]*))
  | `(tritonExpr| tl.argmin($_:tritonExpr $[, $_:tritonReduceKwarg]*))
  | `(tritonExpr| tl.histogram($_:tritonExpr, $_:num $[, mask = $_]?)) => some (.tensor Bool.true 32)
  | `(tritonExpr| tl.__descriptor_read($_:tritonExpr, $a:tritonExpr $[, $_:tritonExpr]?)) =>
      integerTypeIn env bareLoad a
  | stx =>
      let raw := stx.raw
      -- A spelling two rules of the grammar read: either reading has the type.
      if raw.isOfKind choiceKind then
        raw.getArgs.findSome? fun reading => integerTypeIn env bareLoad ⟨reading⟩
      else if raw.isOfKind ``tritonDottedIdentMethodBitcast then dtypeIntegerType? ⟨raw[2]⟩
      else if raw.isOfKind ``tritonMethodCast || raw.isOfKind ``tritonIdentMethodCast ||
          raw.isOfKind ``tritonIdentMethodCastSpaced then
        dtypeIntegerType? ⟨raw[4]⟩
      else if raw.isOfKind ``tritonMethodBitcast || raw.isOfKind ``tritonIdentMethodBitcast ||
          raw.isOfKind ``tritonIdentMethodBitcastSpaced then
        dtypeIntegerType? ⟨raw[4]⟩
      -- `x.to(dtype)` on a name lexes as the dotted identifier `x.to`.
      else if raw.isOfKind ``tritonDottedIdentMethodCast &&
          raw[0].getId.eraseMacroScopes.toString.endsWith ".to" then
        dtypeIntegerType? ⟨raw[2]⟩
      else
        let head := if raw.getNumArgs > 0 && raw[0].isAtom then raw[0].getAtomVal.trimAscii.toString else ""
        -- Some operations are spelled with the parenthesis as its own token.
        let head :=
          if head != "" && !head.endsWith "(" && raw.getNumArgs > 1 && raw[1].isAtom &&
              raw[1].getAtomVal.trimAscii.toString == "(" then head ++ "("
          else head
        -- A constructor has the type its `dtype` names, in any position.
        if head == "tl.zeros(" || head == "tl.full(" || head == "tl.ones(" || head == "tl.cast(" then
          raw.getArgs.findSome? fun child => dtypeIntegerType? ⟨child⟩
        -- An integer `tl.dot` is int32 unless `out_dtype` names another type.
        else if head == "tl.dot(" then
          match integerTypeIn env bareLoad ⟨raw[1]⟩ with
          | some (.tensor _ _) =>
              let named := (flatChildren raw).findSome? fun child =>
                match (⟨child⟩ : TSyntax `tritonReduceKwarg) with
                | `(tritonReduceKwarg| $_:ident=$dt:tritonDType) => dtypeIntegerType? dt
                | _ => none
              named <|> some (.tensor Bool.true 32)
          | _ => none
        -- A call of a function that is not part of the kernel, on Python
        -- integers, is evaluated before the kernel is compiled.
        else if raw.getNumArgs > 1 && raw[0].isIdent && !env.any (·.1 == raw[0].getId.toString) &&
            raw[1].isAtom && raw[1].getAtomVal.trimAscii.toString == "(" then
          let arguments := ((flatChildren raw).drop 2).filter fun child =>
            !child.isAtom && !child.isMissing
          if arguments.all fun argument =>
              integerTypeIn env bareLoad ⟨argument⟩ == some .python then
            some .python
          else none
        else if keepsOperandType.contains head then
          match raw.getArgs.find? (fun child => !child.isAtom && !child.isMissing) with
          | some operand =>
              (integerTypeIn env bareLoad ⟨operand⟩).map (·.asTensor ⟨operand⟩)
          | none => none
        -- Indexing keeps the element type.
        else if raw.getNumArgs > 1 && raw[1].isAtom && raw[1].getAtomVal.trimAscii.toString == "[" then
          integerTypeIn env bareLoad ⟨raw[0]⟩
        else none

/-- The width of an expression's signed Triton integer type, or `none` when
its type is not a signed integer. -/
def signedWidthIn (env : Env) (e : TSyntax `tritonExpr) : Option Nat :=
  match integerTypeIn env none e with
  | some (.tensor Bool.true width) => some width
  | _ => none

/-- Triton 3.7.1 integer promotion (`integer_promote_impl`), for the unsigned
widths of two operands. Two unsigned operands give the wider type. A Python
integer takes the type of the tensor beside it. A signed operand converts to
the unsigned type unless it is wider; its width is `aSigned`/`bSigned` when
recorded and int32 otherwise. -/
def joinUnsignedWidth (a b : Option Nat) (aPython bPython : Bool)
    (aSigned bSigned : Option Nat := none) : Option Nat :=
  match a, b with
  | some x, some y => some (max x y)
  | some x, none => if bPython || bSigned.getD 32 ≤ x then some x else none
  | none, some y => if aPython || aSigned.getD 32 ≤ y then some y else none
  | none, none => none

/-- An operand known to be a Bool tensor: a comparison, a Bool variable, or
`~`, `&`, `|` of such operands. -/
partial def boolSyntax (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| $i:ident) =>
      match env.find? (fun entry => entry.1 == i.getId.toString) with
      | some (_, .bool, _, _) => Bool.true
      | _ => Bool.false
  | `(tritonExpr| ($e:tritonExpr)) => boolSyntax env e
  | `(tritonExpr| $_:tritonExpr < $_:tritonExpr) | `(tritonExpr| $_:tritonExpr > $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr <= $_:tritonExpr) | `(tritonExpr| $_:tritonExpr >= $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr == $_:tritonExpr) | `(tritonExpr| $_:tritonExpr != $_:tritonExpr) =>
      Bool.true
  | `(tritonExpr| ~$a:tritonExpr) => boolSyntax env a
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) =>
      boolSyntax env a && boolSyntax env b
  | _ => Bool.false

/-- The width of an expression's unsigned Triton integer type, or `none` when
its type is not an unsigned integer. -/
def unsignedWidthIn (env : Env) (e : TSyntax `tritonExpr) : Option Nat :=
  match integerTypeIn env none e with
  | some (.tensor Bool.false width) => some width
  | _ => none

/-- `unsignedWidthIn` where no region declaration is consulted: loads are
recognised by their `dtype=` annotation alone. -/
def unsignedWidth? (env : Env) (e : TSyntax `tritonExpr) : Option Nat :=
  unsignedWidthIn env e

/-- Whether an expression, made a tensor, has an integer type of at most 32
bits. -/
def integerWidth32 (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  match (integerTypeIn env none e).map (IntegerType.asTensor e) with
  | some (.tensor _ width) => width ≤ 32
  | _ => (unsignedWidth? env e).any (· ≤ 32)

/-- The unsigned record after an assignment: the assigned variable has the
unsigned width of the assigned expression. -/
def followUnsigned (env newEnv : Env) (stmt : TSyntax `tritonStmt) : Env :=
  let target : Option (String × Option Nat) :=
    match stmt with
    | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) =>
        some (i.getId.toString, unsignedWidthIn env e)
    | `(tritonStmt| $i:ident += $e:tritonExpr) | `(tritonStmt| $i:ident -= $e:tritonExpr)
    | `(tritonStmt| $i:ident *= $e:tritonExpr) =>
        some (i.getId.toString,
          joinUnsignedWidth (envUnsignedWidth? env i.getId.toString)
            (unsignedWidthIn env e) Bool.false (pythonIntegerSyntax env e))
    | _ => none
  match target, newEnv with
  | some (name, value), entry :: _ =>
      if entry.1 != name || entry.2.1 != .nat then newEnv
      else match value, envUnsignedWidth? newEnv name with
        | some width, none => markUnsigned width newEnv
        | _, _ => newEnv
  | _, _ => newEnv

/-- The unsigned width of a binary integer operation, by Triton 3.7.1's
promotion (`integer_promote_impl`): with one operand signed and one unsigned,
the unsigned type wins unless the signed operand is wider. So `uint64 * int64`
is uint64 and `uint32 + int64` is int64. -/
def arithUnsignedWidth? (env : Env) (stx : TSyntax `tritonExpr) : Option Nat :=
  let unsigned := unsignedWidth? env stx
  let operands : Option (TSyntax `tritonExpr × TSyntax `tritonExpr) := match stx with
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => some (a, b)
    | _ => none
  match unsigned, operands with
  | some w, some (a, b) =>
      let wider (e : TSyntax `tritonExpr) : Bool :=
        (unsignedWidth? env e).isNone &&
          ((signedWidthIn env e).any (· > w))
      if wider a || wider b then none else some w
  | _, _ => unsigned

/-- The signed-width record after an assignment. The storage tag of the new
binding gives the width when it has one; otherwise the syntax does. -/
def followSigned (env newEnv : Env) (stmt : TSyntax `tritonStmt) : Env :=
  let target : Option (String × Option Nat) :=
    match stmt with
    | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) =>
        some (i.getId.toString, signedWidthIn env e)
    | `(tritonStmt| $i:ident += $e:tritonExpr) | `(tritonStmt| $i:ident -= $e:tritonExpr)
    | `(tritonStmt| $i:ident *= $e:tritonExpr) =>
        some (i.getId.toString,
          joinSignedWidth (envSignedWidth? env i.getId.toString)
            (signedWidthIn env e) Bool.false (pythonIntegerSyntax env e))
    | _ => none
  match target, newEnv with
  | some (name, value), entry :: _ =>
      if entry.1 != name then newEnv
      else
        let width := match entry.2.1 with
          | .int32 => some 32
          | .int8 => some 8
          | .int => value
          -- A natural-number carrier holds an int32 value when the syntax
          -- says so and no unsigned type is recorded for it.
          | .nat => if (envUnsignedWidth? newEnv name).isSome then none else value
          | _ => none
        match width with
        | some width => markSigned width newEnv
        | none => newEnv
  | _, _ => newEnv

/-- The `IntType` term of a Triton integer type. -/
def intTypeTerm (signed : Bool) (width : Nat) : MacroM (TSyntax `term) :=
  match signed, width with
  | Bool.true, 8 => `(IntType.i8) | Bool.true, 16 => `(IntType.i16)
  | Bool.true, 32 => `(IntType.i32) | Bool.true, 64 => `(IntType.i64)
  | Bool.false, 8 => `(IntType.u8) | Bool.false, 16 => `(IntType.u16)
  | Bool.false, 32 => `(IntType.u32) | Bool.false, 64 => `(IntType.u64)
  | _, _ => Macro.throwError ("internal error: no Triton integer type of width " ++ toString width)

/-- The exact result of a Triton integer `+`, `-` or `*` taken as a value of
its type (`IntType.fit`): Triton 3.7.1's debug configuration stops the program
when a result below 64 bits leaves its type, and a 64-bit result wraps. -/
def fitInteger (signed : Bool) (width : Nat) (ctx : String) (e : EOut) : MacroM EOut := do
  let carrier := storageCarrier e.dtype
  unless carrier == .nat || carrier == .int do return e
  -- An operation that was rewritten to converted operands and expanded again
  -- already carries the check of its Triton type.
  match e.term with
  | `(Op.natFit $_ $_) | `(Op.intFit $_ $_) => return e
  | _ => pure ()
  if e.computeTerm.isSome then
    Macro.throwError (ctx ++ ": materialize a compute-only integer value before arithmetic on it")
  let ty ← intTypeTerm signed width
  if carrier == .nat then
    return { e with dtype := .nat, term := ← `(Op.natFit $ty $e.term) }
  return { e with dtype := .int, term := ← `(Op.intFit $ty $e.term) }

/-- `fitInteger` for an integer `+`, `-` or `*` whose type is not unsigned. A
Python integer computation is not a Triton operation and is not checked. -/
def signedFit (env : Env) (ctx : String) (stx : TSyntax `tritonExpr) (e : EOut) : MacroM EOut := do
  let carrier := storageCarrier e.dtype
  unless carrier == .nat || carrier == .int do return e
  if pythonIntegerSyntax env stx then return e
  -- Every other width comes from a recorded source: a conversion, int8,
  -- int16 or int64 storage, an int64 parameter or `range` index. Without one
  -- the value is int32, Triton's integer type for program indices, ranges
  -- and Python integer arguments.
  let width := (signedWidthIn env stx).getD 32
  fitInteger Bool.true width ctx e

/-- An update of an unsigned variable (`u += v`, `u = u + v`) written as the
plain assignment of the unsigned expression, so the wrap at its width applies. -/
def unsignedAssignment (env : Env) (stmt : TSyntax `tritonStmt) : MacroM (TSyntax `tritonStmt) := do
  let natural (i : Ident) : Bool :=
    match env.find? (fun entry => entry.1 == i.getId.toString) with
    | some entry => entry.2.1 == .nat
    | none => Bool.false
  let unsigned (i : Ident) (e : TSyntax `tritonExpr) : Bool :=
    natural i && (joinUnsignedWidth (envUnsignedWidth? env i.getId.toString)
      (unsignedWidthIn env e) Bool.false (pythonIntegerSyntax env e)).isSome
  match stmt with
  | `(tritonStmt| $i:ident += $e:tritonExpr) =>
      if unsigned i e then `(tritonStmt| $i:ident = ($i:ident + ($e))) else pure stmt
  | `(tritonStmt| $i:ident -= $e:tritonExpr) =>
      -- Every natural difference goes through the `-` expression, which
      -- states when it exists.
      if natural i == Bool.true then `(tritonStmt| $i:ident = ($i:ident - ($e))) else pure stmt
  | `(tritonStmt| $i:ident *= $e:tritonExpr) =>
      if unsigned i e then `(tritonStmt| $i:ident = ($i:ident * ($e))) else pure stmt
  | `(tritonStmt| $i:ident = $j:ident + $e:tritonExpr) =>
      if unsigned j e then `(tritonStmt| $i:ident = ($j:ident + $e)) else pure stmt
  | `(tritonStmt| $i:ident := $j:ident + $e:tritonExpr) =>
      if unsigned j e then `(tritonStmt| $i:ident := ($j:ident + $e)) else pure stmt
  | _ => pure stmt

/-- An update of a variable (`v += e`, `v = v + e`) written as the plain
assignment of the expression, so the rules of the expression apply: an
integer literal beside an integer is an integer and beside a bf16 value is
bf16, a Python float or a float tensor beside an integer makes the result
fp32, and `/=` on integers is Triton's true division in fp32. This covers
every variable but pointers and the default floating carrier, whose updates
already follow those rules. -/
def signedAssignment (env : Env) (stmt : TSyntax `tritonStmt) : MacroM (TSyntax `tritonStmt) := do
  let signed (i : Ident) : Bool :=
    match env.find? (fun entry => entry.1 == i.getId.toString) with
    | some entry =>
        [DInfo.int, .int8, .int32, .nat, .bf16, .fp16, .f8e4, .f8e5, .bool].contains entry.2.1
    | none => Bool.false
  match stmt with
  | `(tritonStmt| $i:ident += $e:tritonExpr) =>
      if signed i == Bool.true then `(tritonStmt| $i:ident = ($i:ident + ($e))) else pure stmt
  | `(tritonStmt| $i:ident -= $e:tritonExpr) =>
      if signed i == Bool.true then `(tritonStmt| $i:ident = ($i:ident - ($e))) else pure stmt
  | `(tritonStmt| $i:ident *= $e:tritonExpr) =>
      if signed i == Bool.true then `(tritonStmt| $i:ident = ($i:ident * ($e))) else pure stmt
  | `(tritonStmt| $i:ident /= $e:tritonExpr) =>
      if signed i == Bool.true then `(tritonStmt| $i:ident = ($i:ident / ($e))) else pure stmt
  | `(tritonStmt| $i:ident = $j:ident + $e:tritonExpr) =>
      if (signed j && i.getId == j.getId) == Bool.true then `(tritonStmt| $i:ident = ($j:ident + $e)) else pure stmt
  | `(tritonStmt| $i:ident = $j:ident - $e:tritonExpr) =>
      if (signed j && i.getId == j.getId) == Bool.true then `(tritonStmt| $i:ident = ($j:ident - $e)) else pure stmt
  | `(tritonStmt| $i:ident = $j:ident * $e:tritonExpr) =>
      if (signed j && i.getId == j.getId) == Bool.true then `(tritonStmt| $i:ident = ($j:ident * $e)) else pure stmt
  | `(tritonStmt| $i:ident = $j:ident / $e:tritonExpr) =>
      if (signed j && i.getId == j.getId) == Bool.true then `(tritonStmt| $i:ident = ($j:ident / $e)) else pure stmt
  | _ => pure stmt

/-- A numeric literal behind `Op.constNat`, through parentheses and type
ascriptions. -/
partial def constNatLiteral? (t : TSyntax `term) : Option Nat :=
  let rec go (raw : Syntax) (fuel : Nat) : Option Nat :=
    match fuel with
    | 0 => none
    | fuel + 1 =>
        match raw.isNatLit? with
        | some n => some n
        | none =>
            if raw.getKind == ``Lean.Parser.Term.paren ||
                raw.getKind == ``Lean.Parser.Term.typeAscription then go raw[1] fuel
            else none
  match t with
  | `(Op.constNat $n:term) => go n.raw 8
  | _ => none

/-- A difference on the natural carrier. The carrier holds Triton's int32 and
int64 values that are known nonnegative; their difference is negative in
Triton when the subtrahend is larger, which the carrier cannot hold, so the
difference exists only when the minuend is at least the subtrahend. Two
literals in that order need no condition. -/
def requireNaturalDifference (e : EOut) : MacroM EOut := do
  unless e.dtype == .nat && e.computeTerm.isNone do return e
  match e.term with
  | `(Op.sub $_ $bc $x $y) =>
      match constNatLiteral? x, constNatLiteral? y with
      | some a, some b => if b ≤ a then return e
      | _, _ => pure ()
      return { e with term := ← `(Op.natRequire (Op.ge ComparableDType.nat $bc $x $y) $e.term) }
  | _ => return e

/-- A difference of two int32 values held as natural numbers, where a value
is computed (an offset, a mask operand, a stored value): Triton's result is
an int32 that may be negative, so the difference is taken on the signed
carrier. Two literals in that order stay natural. -/
def signedNaturalDifference (env : Env) (ctx : String) (stx : TSyntax `tritonExpr)
    (e : EOut) : MacroM EOut := do
  unless e.dtype == .nat && e.computeTerm.isNone do return e
  match e.term with
  | `(Op.sub $_ $bc $x $y) =>
      match constNatLiteral? x, constNatLiteral? y with
      | some a, some b => if b ≤ a then return e
      | _, _ => pure ()
      let signed ← `(Op.sub NumericDType.int $bc (Op.castNatToInt $x) (Op.castNatToInt $y))
      signedFit env ctx stx { e with dtype := .int, term := signed }
  | _ => return e

/-- A sum or product of int32 values held as natural numbers, where a value
is computed: Triton's result is an int32, which wraps to a negative number
past 2^31 - 1, so it is taken on the signed carrier. A Python integer
computation is exact and stays natural. -/
def signedNaturalArith (env : Env) (ctx : String) (stx : TSyntax `tritonExpr)
    (e : EOut) : MacroM EOut := do
  unless e.dtype == .nat && e.computeTerm.isNone && !pythonIntegerSyntax env stx do
    return ← signedFit env ctx stx e
  let signed (op : TSyntax `term) (bc x y : TSyntax `term) : MacroM EOut := do
    match constNatLiteral? x, constNatLiteral? y with
    | some _, some _ => signedFit env ctx stx e
    | _, _ =>
        let term ← `($op NumericDType.int $bc (Op.castNatToInt $x) (Op.castNatToInt $y))
        signedFit env ctx stx { e with dtype := .int, term := term }
  match e.term with
  | `(Op.add $_ $bc $x $y) => signed (← `(Op.add)) bc x y
  | `(Op.mul $_ $bc $x $y) => signed (← `(Op.mul)) bc x y
  | _ => signedFit env ctx stx e

/-- A term computed by Python before Triton compiles the kernel: constants and
integer arithmetic on them, with no register, load, program index, range,
tensor made by `tl.full` or runtime argument of the call (`CallValue`). -/
partial def staticIntegerTerm (t : Syntax) : Bool :=
  let allowed : List Name :=
    [`Op.constNat, `Op.constInt, `Op.add, `Op.sub, `Op.mul, `Op.div, `Op.mod, `Op.floorDiv,
     `Op.tritonDiv, `Op.tritonMod, `Op.truncDiv, `Op.truncMod, `Op.castNatToInt, `Op.castIntToNat,
     `Op.natRequire, `Op.intRequire, `Op.ge, `Op.ne]
  let rec go (raw : Syntax) : Bool :=
    if raw.isIdent then
      let name := raw.getId.eraseMacroScopes
      !(name.getPrefix == `Op) || allowed.contains name
    else raw.getArgs.all go
  !mentionsCallValue t && go t

/-- The divisor of an integer `//` or `%`. Triton's division instruction has
no defined result for a zero divisor, so the divisor exists only when it is
nonzero. A nonzero literal needs no condition, and neither does a division
whose operands Python computes before compilation, where a zero divisor is a
Python error and no kernel exists. -/
def requireNonzeroDivisor (ctx : String) (dividend divisor : EOut) : MacroM EOut := do
  unless divisor.dtype == .nat || divisor.forgetStorageWidth.dtype == .int do return divisor
  if divisor.computeTerm.isSome then return divisor
  let rec nonzeroLiteral (raw : Syntax) (fuel : Nat) : Bool :=
    match fuel with
    | 0 => Bool.false
    | fuel + 1 =>
        match raw.isNatLit? with
        | some n => n != 0
        | none =>
            if raw.getKind == ``Lean.Parser.Term.paren ||
                raw.getKind == ``Lean.Parser.Term.typeAscription then nonzeroLiteral raw[1] fuel
            else match (⟨raw⟩ : TSyntax `term) with
              | `(Int.ofNat $n) => nonzeroLiteral n.raw fuel
              | `(-$n) => nonzeroLiteral n.raw fuel
              | _ => Bool.false
  let literal : Bool := match divisor.term with
    | `(Op.constInt $n:term) | `(Op.constNat $n:term) => nonzeroLiteral n.raw 8
    | _ => Bool.false
  if literal then return divisor
  if staticIntegerTerm dividend.term.raw && staticIntegerTerm divisor.term.raw then return divisor
  let (bc, _) ← broadcastTerm divisor.shape SInfo.scalar ctx
  if divisor.dtype == .nat then
    return { divisor with term := ← `(Op.natRequire
      (Op.ne ComparableDType.nat $bc $divisor.term (Op.constNat 0)) $divisor.term) }
  return { divisor with term := ← `(Op.intRequire
    (Op.ne ComparableDType.int $bc $divisor.term (Op.constInt 0)) $divisor.term) }

/-- Replace each use of the index of an unrolled `tl.static_range` loop by its
value. Triton types a Python integer by the tensor beside it, and the
rules for a literal are the ones the expression expanders apply. -/
partial def substitutePythonIntegers (env : Env) (raw : Syntax) : MacroM Syntax := withRef raw do
  if let `(tritonExpr| $i:ident) := (⟨raw⟩ : TSyntax `tritonExpr) then
    match envPythonInteger? env i.getId.toString with
    | some value =>
        let magnitude := Syntax.mkNumLit (toString value.natAbs)
        if value < 0 then return (← `(tritonExpr| (-$magnitude:num))).raw
        else return (← `(tritonExpr| $magnitude:num)).raw
    | none => return raw
  match raw with
  | .node info kind args => return .node info kind (← args.mapM (substitutePythonIntegers env))
  | other => return other

/-- Replace every compound expression of literals
by the one literal Triton receives, wherever it stands in the body. -/
partial def foldPythonLiterals (raw : Syntax) : MacroM Syntax := withRef raw do
  if raw.getKind == choiceKind then
    return raw.setArgs (← raw.getArgs.mapM foldPythonLiterals)
  if raw.getNumArgs > 0 then
    if let some literal ← foldedPythonNumber? ⟨raw⟩ then return literal.raw
  return raw.setArgs (← raw.getArgs.mapM foldPythonLiterals)

/-- A float literal, with or without a sign. -/
partial def floatLiteralSyntax : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($e:tritonExpr)) => floatLiteralSyntax e
  | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) => Bool.true
  | _ => Bool.false

/-- Whether `e` is a written float that is an fp64 tensor when Triton 3.7.1 makes a
tensor of it alone (`to_tensor_type`): one that is not 0 and lies outside the normal
range of fp32. -/
def isFloat64Number (e : TSyntax `tritonExpr) : Bool :=
  (pythonConstant? e).any fun (isFloat, n, d) => isFloat && n != 0 && (pythonFloatAsFP32? n.natAbs d).isNone

/-- That tensor. -/
def float64Tensor? (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  unless isFloat64Number e do return none
  return some (← `(tritonExpr| tl.full([], $e, tl.float64)))

/-- A float literal assigned to a variable, as the fp32 value Triton gives
the variable: the decimal rounded to a double and then to fp32. A literal
that fp32 represents exactly is returned unchanged. A nonzero value outside
the normal fp32 range is an fp64 tensor in Triton 3.7.1 (`float64Tensor?`). -/
partial def fp32AssignedLiteral (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  if let some tensor ← float64Tensor? e then return tensor
  let rounded (x : TSyntax `scientific) : MacroM (TSyntax `scientific) := do
    let (mantissa, negativeExponent, exponent) := x.getScientific
    if mantissa == 0 || exponent > 400 then return x
    let (n, d) := if negativeExponent then (mantissa, 10 ^ exponent) else (mantissa * 10 ^ exponent, 1)
    match pythonFloatAsFP32? n d with
    | some v => pure (if sameRational v (n, d) then x else (finiteDecimalLiteral? v.1 v.2).getD x)
    | none => return x
  match e with
  | `(tritonExpr| ($inner:tritonExpr)) => fp32AssignedLiteral inner
  | `(tritonExpr| $x:scientific) =>
      let y ← rounded x
      `(tritonExpr| $y:scientific)
  | `(tritonExpr| -$x:scientific) =>
      let y ← rounded x
      `(tritonExpr| -$y:scientific)
  | _ => pure e

/-- The value of a Python integer literal, with its sign. -/
partial def pythonIntegerLiteralValue? : TSyntax `tritonExpr → Option Int
  | `(tritonExpr| ($e:tritonExpr)) => pythonIntegerLiteralValue? e
  | `(tritonExpr| $n:num) => some n.getNat
  | `(tritonExpr| -$n:num) => some (-(n.getNat : Int))
  | _ => none

/-- The value of a Python integer written in the kernel, for the range check
beside a typed tensor: an expression of literals, a literal in `$(…)`, and `+`,
`-`, `*` on these. -/
partial def writtenIntegerValue? : TSyntax `tritonExpr → Option Int
  | `(tritonExpr| ($e:tritonExpr)) => writtenIntegerValue? e
  | `(tritonExpr| $n:num) | `(tritonExpr| $($n:num))
  | `(tritonExpr| $(($n:num : Nat))) | `(tritonExpr| $(($n:num : Int))) => some n.getNat
  | `(tritonExpr| $((-$n:num : Int))) | `(tritonExpr| $(-$n:num)) => some (-(n.getNat : Int))
  | `(tritonExpr| -$e:tritonExpr) => (writtenIntegerValue? e).map (-·)
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
      (· + ·) <$> writtenIntegerValue? a <*> writtenIntegerValue? b
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) =>
      (· - ·) <$> writtenIntegerValue? a <*> writtenIntegerValue? b
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
      (· * ·) <$> writtenIntegerValue? a <*> writtenIntegerValue? b
  | e => literalInteger? e

/-- The two operands of an operation in which Triton 3.7.1 gives a Python
integer the type of the integer tensor beside it
(`binary_op_type_checking_impl`): arithmetic, a bitwise operation, a shift and
`tl.where`. A comparison, `tl.maximum` and `tl.minimum` are not among them:
Triton makes their Python integer a tensor first (`to_tensor`), so any
integer is accepted there. -/
def typedIntegerOperands? (stx : TSyntax `tritonExpr) :
    Option (TSyntax `tritonExpr × TSyntax `tritonExpr) := match stx with
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) | `(tritonExpr| $a:tritonExpr & $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr)
  -- `/` of two integers checks the integer before both become floats.
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr)
  | `(tritonExpr| tl.where($_:tritonExpr, $a:tritonExpr, $b:tritonExpr))
  -- `tl.cdiv(x, div)` is `(x + (div - 1)) // div` in Triton's library.
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) => some (a, b)
  | _ => none

/-- A value read through a pointer whose element type nothing names is read
as int32 where it is used as an integer. -/
def bareLoadType : IntegerType := .tensor Bool.true 32

/-- The Triton integer type of a tensor operand: signedness and width. With
`integer`, the operand is known to be an integer. -/
def tensorIntegerType? (env : Env) (tensor : TSyntax `tritonExpr) (integer : Bool := Bool.false) :
    Option (Bool × Nat) :=
  match integerTypeIn env (if integer then some bareLoadType else none) tensor with
  | some (.tensor signed width) => some (signed, width)
  | _ => none

/-- The Triton type of an expression known to be an integer or a Bool. No
region declaration is consulted: loads are recognised by their `dtype=`
annotation. -/
def integerType? (env : Env) (e : TSyntax `tritonExpr) : Option IntegerType :=
  integerTypeIn env (some bareLoadType) e

/-- The same for a name of type `ℝ`: a constexpr float. -/
def realConstantKey (name : String) : String := "real constant of the kernel: " ++ name

/-- The Lean number of a Python integer made of constexpr names, literals and
integer arithmetic; `none` for another expression and for one without a name.
The flag says that the number is a natural one. -/
partial def namedPythonInteger? (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `term × Bool)) := do
  let rec go (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `term × Bool × Bool)) := do
    let integer : TSyntax `term × Bool → MacroM (TSyntax `term)
      | (term, Bool.true) => `((($term : Nat) : Int))
      | (term, Bool.false) => pure term
    let binary (a b : TSyntax `tritonExpr) (natural : Bool)
        (build : TSyntax `term → TSyntax `term → MacroM (TSyntax `term)) := do
      let some (x, nx, hx) ← go a | return none
      let some (y, ny, hy) ← go b | return none
      if natural && nx && ny then return some (← build x y, Bool.true, hx || hy)
      return some (← build (← integer (x, nx)) (← integer (y, ny)), Bool.false, hx || hy)
    match e with
    | `(tritonExpr| $n:num) => return some (⟨n.raw⟩, Bool.true, Bool.false)
    | `(tritonExpr| $i:ident) =>
        let name := i.getId.toString
        if env.any (·.1 == name) || !env.any (·.1 == integerConstantKey name) then return none
        return some (⟨i.raw⟩, Bool.true, Bool.true)
    | `(tritonExpr| $(($t:ident : Int))) => return some (t, Bool.false, Bool.true)
    | `(tritonExpr| $(($t:term : Nat))) =>
        if mentionsCallValue t then return none
        return some (← `(($t : Nat)), Bool.true, Bool.true)
    | `(tritonExpr| ($e:tritonExpr)) => go e
    | `(tritonExpr| -$e:tritonExpr) =>
        let some (x, natural, named) ← go e | return none
        let value ← integer (x, natural)
        return some (← `((-($value : Int))), Bool.false, named)
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => binary a b Bool.true fun x y => `($x + $y)
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => binary a b Bool.true fun x y => `($x * $y)
    | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => binary a b Bool.false fun x y => `($x - $y)
    -- A signed quotient or remainder is a number of `Constants.evaluate`.
    | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) =>
        let some out ← binary a b Bool.true fun x y => `($x / $y) | return none
        return if out.2.1 then some out else none
    | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) =>
        let some out ← binary a b Bool.true fun x y => `($x % $y) | return none
        return if out.2.1 then some out else none
    | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => binary a b Bool.true fun x y => `(min $x $y)
    | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => binary a b Bool.true fun x y => `(max $x $y)
    -- `(a + b - 1) // b`; one with a negative part is a number already.
    | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr))
    | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr)) =>
        binary a b Bool.true fun x y => `(($x + $y - 1) / $y)
    -- An integer that `Constants.evaluate` made of the expression.
    -- A runtime argument (`CallValue.integer n`) is a tensor and no such number.
    | `(tritonExpr| $(($t:term : Int))) =>
        if mentionsCallValue t then return none
        return some (← `(($t : Int)), Bool.false, Bool.true)
    | _ => return none
  let some (term, natural, named) ← go e | return none
  return if named then some (term, natural) else none

/-- The same number as a Python number of a floating type. -/
def namedPythonNumber? (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let some (term, natural) ← namedPythonInteger? env e | return none
  if term.raw.isIdent then return some (← `(tritonExpr| $($term)))
  return some (← if natural then `(tritonExpr| $(Nat.cast ($term : Nat))) else `(tritonExpr| $(Int.cast ($term : Int))))

/-- The Lean number of a constexpr float: a name of type `ℝ` or what
`Constants.evaluate` made of an expression. -/
partial def namedPythonFloat? : TSyntax `tritonExpr → Option (TSyntax `term)
  | `(tritonExpr| ($e:tritonExpr)) => namedPythonFloat? e
  | `(tritonExpr| $(($t:term : ℝ))) => if mentionsCallValue t then none else some t
  | _ => none

/-- Whether a computed Python float contains a written number outside the normal fp32
range. Triton then makes an fp32 or an fp64 tensor of it, depending on its value. -/
def floatOfEitherType (e : TSyntax `tritonExpr) : Bool :=
  (namedPythonFloat? e).any fun term => (term.raw.find? fun node =>
    (literalRational? node).any fun (_, n, d) => n != 0 && (pythonFloatAsFP32? n d).isNone).isSome

/-- The same number with the type of a real number. -/
def namedRealNumber? (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let some number ← namedPythonNumber? env e | return none
  match number with
  | `(tritonExpr| $($term:term)) => return some (← `(tritonExpr| $(($term : ℝ))))
  | _ => return none

/-- A variable the expression reads whose value the compiler does not know. -/
partial def runtimeName? (env : Env) (raw : Syntax) : Option String :=
  if raw.isIdent then
    let name := raw.getId.toString
    if nameIsPythonInteger env name then none else some raw.getId.eraseMacroScopes.toString
  else match (⟨raw⟩ : TSyntax `tritonExpr) with
    | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural32 $n:term : Nat)))
    | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer32 $n:term : Int)))
    | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural64 $n:term : Nat)))
    | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer64 $n:term : Int)))
    | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.fp32 $n:term : ℝ))) =>
        some (n.raw.reprint.getD "the argument").trimAscii.toString
    | `(tritonExpr| $($_:term)) => none
    | _ => raw.getArgs.toList.findSome? (runtimeName? env)

/-- Python's `True` and `False`. -/
partial def boolLiteralSyntax (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($e:tritonExpr)) => boolLiteralSyntax env e
  | `(tritonExpr| true) | `(tritonExpr| false) => Bool.true
  | `(tritonExpr| $i:ident) =>
      let name := i.getId.eraseMacroScopes.toString
      (name == "True" || name == "False") && !env.any (·.1 == name)
  | _ => Bool.false

/-- The Triton type of an operand that is certainly an integer or a Bool
tensor or a Python integer, for the checks below: they reject a type, so an
operand of unknown type is left to the lowering. Python's `True` and `False`
have the answer `none`, since Triton treats them apart. -/
def operandInteger? (env : Env) (e : TSyntax `tritonExpr) : Option IntegerType :=
  if boolLiteralSyntax env e then none else
  match integerTypeIn env none e with
  | some .python => if certainPythonInteger env e then some .python else none
  | other => other

/-- A Python float written in the kernel. -/
def floatConstantSyntax (e : TSyntax `tritonExpr) : Bool :=
  (pythonConstant? e).any (·.1)

/-- A number Python computes before Triton sees it, and `True` and `False`. -/
def writtenConstant (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  boolLiteralSyntax env e || (pythonConstant? e).isSome || certainPythonInteger env e

/-- A number that is no tensor: a written or computed constant, or a constexpr
name. -/
partial def isPythonNumber (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  writtenConstant env e || (namedPythonFloat? e).isSome ||
    match e with
    | `(tritonExpr| ($inner:tritonExpr)) | `(tritonExpr| -$inner:tritonExpr) => isPythonNumber env inner
    | `(tritonExpr| $i:ident) =>
        let name := i.getId.toString
        !env.any (·.1 == name) && env.any (·.1 == realConstantKey name)
    | _ => Bool.false

/-- `a / b` of Python numbers with a written zero `b`. -/
def dividesByZero (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => isPythonNumber env a && (pythonConstant? b).any (·.2.1 == 0)
  | _ => Bool.false

/-- The error where the values of a choice on constexprs have different types in Triton.
The statement is then expanded once for each value. -/
def choicePerPath : String := "conditional expression: Triton gives this another type for other values of the \
  constexprs, and the DSL needs one type here; assign it to a variable first"

/-- Triton 3.7.1 rejects `/`, `//` and `%` of a signed and an unsigned
operand. A Bool tensor is unsigned there, and a Python integer beside it has its
own type (`literalTensorType?`); beside an integer tensor a Python integer takes
that tensor's type. -/
def dividesSignedByUnsigned (env : Env) (a b : TSyntax `tritonExpr) : Bool :=
  match operandInteger? env a, operandInteger? env b with
  | some (.tensor signed _), some (.tensor signed' _) => signed != signed'
  | some .bool, some (.tensor signed _) | some (.tensor signed _), some .bool => signed
  | some .bool, some .python => ((literalTensorType? b).map (·.1)).getD Bool.true
  | some .python, some .bool => ((literalTensorType? a).map (·.1)).getD Bool.true
  | _, _ => Bool.false

/-- What Triton 3.7.1 makes of a Python number that an operation or a statement
takes. -/
inductive NumberUse where
  /-- `+`, `-` and `*`: the number has the type of the tensor beside it
  (`binary_op_type_checking_impl`). -/
  | arithmetic
  /-- `tl.where`: the same, and Python computes nothing. -/
  | selection
  /-- `/`: the same, after a bf16 or fp16 tensor has become fp32 (`truediv`). -/
  | quotient
  /-- `//` and `%` of integers: the number has the type of the tensor, and two Python
  numbers are rounded toward minus infinity. -/
  | integerQuotient
  /-- `tl.maximum`, `tl.minimum`, `tl.clamp` and `tl.fma`: the number is a tensor of its
  own first (`to_tensor`), fp32 for a float, and the operands are promoted. -/
  | extremum
  /-- A comparison: the same, with a Bool for a result. -/
  | comparison
  /-- A conversion of that tensor to a type that the statement names: `tl.cast`, a
  stored value, the operand of an atomic, and `other=` of a load. -/
  | conversion
  /-- An assignment to a variable, which has the type of that tensor. -/
  | assignment
  /-- The value of `tl.full`: the number has the type that is written. -/
  | fill (dtype : TSyntax `tritonDType)

/-- The floating type at a place in Triton's order: bf16, fp16, fp32, fp64. -/
def floatDTypeOfRank : Nat → MacroM (TSyntax `tritonDType)
  | 0 => `(tritonDType| tl.bfloat16)
  | 1 => `(tritonDType| tl.float16)
  | 2 => `(tritonDType| tl.float32)
  | _ => `(tritonDType| tl.float64)

/-- Whether bf16 and fp16 both hold a written number; `false` where this simple
test cannot tell. -/
def heldByNarrowFloats (e : TSyntax `tritonExpr) : Bool :=
  (pythonConstant? e).any fun (_, n, d) =>
    (n.natAbs ≤ 256 * d && n % d == 0) || (n.natAbs ≤ 2 * d && n * 128 % d == 0)

/-- The error for `/`, `//` and `%` of operands of different signedness. -/
def mixedSignDivision {α : Type} (ctx : String) : MacroM α :=
  Macro.throwError (ctx ++ ": Triton rejects `/`, `//` and `%` between a signed and an unsigned integer. Convert one of them explicitly")

/-- Reject `a // b` and `a % b` of a signed and an unsigned operand where both
are read as integers of one carrier, which does not show their types. -/
def rejectMixedSignDivision (env : Env) (stx : TSyntax `tritonExpr) : MacroM Unit := do
  match stx with
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) =>
      if dividesSignedByUnsigned env a b then mixedSignDivision "integer expression"
  | _ => pure ()

/-- The functions of a floating operand whose first argument Triton 3.7.1
does not convert: an integer or a Bool tensor, and a Python integer, which is
an int32 tensor there, are compile errors. -/
def floatFunctionHeads : List String :=
  ["tl.exp(", "tl.exp2(", "tl.log(", "tl.log2(", "tl.sigmoid(", "tl.sqrt(", "tl.sqrt_rn(", "tl.rsqrt(", "tl.sin(", "tl.cos(",
   "tl.erf(", "tl.floor(", "tl.ceil("]

/-- The function whose call `stx` is, as its token is written (`tl.exp(`), or
`""`. -/
def calledFunction (stx : TSyntax `tritonExpr) : String :=
  match stx.raw.getArgs[0]? with
  | some head => if head.isAtom then head.getAtomVal.trimAscii.toString else ""
  | none => ""

/-- Whether `stx` calls a function that makes a tensor of each operand first
(`to_tensor`) and gives a floating tensor. -/
def takesTensors (stx : TSyntax `tritonExpr) : Bool :=
  let name := calledFunction stx
  floatFunctionHeads.contains name || name.startsWith "libdevice." ||
    ["tl.abs(", "tl.maximum(", "tl.minimum("].contains name

/-- Reject an integer argument of a floating function. -/
def rejectIntegerFunctionArgument (env : Env) (stx : TSyntax `tritonExpr) : MacroM Unit := do
  let name := calledFunction stx
  unless floatFunctionHeads.contains name || name.startsWith "libdevice." do return
  let some argument := stx.raw.getArgs[1]? | return
  if (operandInteger? env ⟨argument⟩).isSome || boolLiteralSyntax env ⟨argument⟩ then
    Macro.throwErrorAt argument ((name.dropEnd 1).toString ++
      ": Triton takes a floating operand here and rejects an integer. Write a float, or convert with tl.cast(x, tl.float32)")

/-- What a statement assigns to a variable. -/
inductive AssignedValue where
  /-- `x = e`. -/
  | value (e : TSyntax `tritonExpr)
  /-- `x += e` and the other augmented forms: `x = x op e`. -/
  | augmented (e : TSyntax `tritonExpr)
  /-- The value of `tl.max(e, …)` or `tl.min(e, …)`. -/
  | extremum (e : TSyntax `tritonExpr)
  /-- The index of a `range` loop with these bounds. -/
  | index (bounds : List (TSyntax `tritonExpr))
  /-- A value whose type is fixed. -/
  | typed (type : IntegerType)

/-- The assignment a statement node makes itself, whatever its spelling:
`x = e`, `a, b = e, f`, `x += e`, `v, i = tl.max(e, return_indices=True)`,
`a, b = tl.split(e)`, `a, b = tl.broadcast(e, f)` and the index of a loop. -/
def assignmentOf (stx : Syntax) : List (String × AssignedValue) :=
  let parts := flatChildren stx
  let atom (part : Syntax) : String := if part.isAtom then part.getAtomVal.trimAscii.toString else ""
  let expressions (parts : List Syntax) : List (TSyntax `tritonExpr) :=
    (parts.filter fun part => !part.isAtom && !part.isIdent && !part.isMissing).map (⟨·⟩)
  match parts with
  | head :: index :: rest =>
      if (atom head == "for" || atom head == "tl.for") && index.isIdent then
        -- The index of `tl.static_range` is a Python integer, not a variable.
        if rest.any fun part => (atom part).startsWith "tl.static_range" then []
        else
          let bounds := rest.takeWhile fun part => atom part != "{" && atom part != ":"
          [(index.getId.toString, .index (expressions bounds))]
      else
        let targets := parts.takeWhile fun part => part.isIdent || atom part == "," || atom part == "_"
        let names := (targets.filter (·.isIdent)).map (·.getId.toString)
        match parts.drop targets.length with
        | operator :: value =>
            let operator := atom operator
            if names.isEmpty then []
            else if operator == "=" || operator == ":=" then
              let first := match value with
                | part :: next :: _ =>
                    if atom part != "" && !(atom part).endsWith "(" && atom next == "(" then atom part ++ "("
                    else atom part
                | part :: _ => atom part
                | [] => ""
              if first.startsWith "tl.max(" || first.startsWith "tl.min(" then
                match expressions value, names with
                | operand :: _, [extremum] => [(extremum, .extremum operand)]
                | operand :: _, [extremum, position] =>
                    [(extremum, .extremum operand), (position, .typed (.tensor Bool.true 32))]
                | _, _ => []
              -- The four words of `tl.philox` have the type of the counters.
              else if first.startsWith "tl.philox(" then
                match expressions value with
                | _ :: counter :: _ => names.map fun name => (name, .value counter)
                | _ => []
              -- The forms the library writes end with the seed and the four
              -- counters.
              else if first.startsWith "tl.__philox_profiled(" ||
                  first.startsWith "tl.__philox_rounds_profiled(" then
                match (expressions value).reverse with
                | _ :: _ :: _ :: counter :: _ => names.map fun name => (name, .value counter)
                | _ => []
              -- A statement spelling of an operation that keeps the type of
              -- its first operand.
              else if first.startsWith "tl.split(" || keepsOperandType.contains first then
                match expressions value with
                | operand :: _ => names.map fun name => (name, .value operand)
                | [] => []
              else if value.all fun part =>
                  (!part.isAtom && !part.isIdent) || ["", ",", "(", ")", "tl.broadcast("].contains (atom part) &&
                    part.isAtom then
                let values := expressions value
                if values.length == names.length then names.zip (values.map .value) else []
              else []
            else if operator.endsWith "=" && operator.length > 1 && names.length == 1 &&
                !["==", "!=", "<=", ">="].contains operator then
              match expressions value with
              | [operand] => [(names.head!, .augmented operand)]
              | _ => []
            else []
        | [] => []
  | _ => []

/-- Every assignment in a statement, those of nested blocks included, in
source order. A keyword argument `name = value` is not an assignment. -/
partial def assignmentsIn (stx : Syntax) : List (String × AssignedValue) :=
  let here := if (stx.getKind.toString.splitOn "Kwarg").length > 1 then [] else assignmentOf stx
  here ++ stx.getArgs.toList.flatMap assignmentsIn

/-- The type of a name read as an expression. -/
def nameIntegerType? (env : Env) (name : String) : Option IntegerType :=
  if nameIsPythonInteger env name then some .python
  else match env.find? (·.1 == name) with
    | none => some .python
    | some (_, DInfo.bool, _, _) => some .bool
    | some _ => (variableIntegerType? env name).map fun (signed, width) => .tensor signed width

/-- Record the Triton integer type of every integer variable a statement
assigns and that has no record yet: also one assigned in a nested block and
alive after it. The statement's assignments are followed in order, each
typed in the environment the earlier ones leave. An assigned Python integer
becomes a tensor of the first of int32, uint32, int64 and uint64 that holds
it; one without a written value is int32. -/
def recordAssignedIntegerTypes (env nextEnv : Env) (st : TSyntax `tritonStmt) : Env :=
  let step (state : Env × List (String × Bool × Nat)) (assignment : String × AssignedValue) :
      Env × List (String × Bool × Nat) :=
    let (scratch, table) := state
    let (name, assigned) := assignment
    let type? : Option IntegerType := match assigned with
      -- The literal an unrolled `tl.static_range` loop assigns to its index
      -- stays a Python integer.
      | .value e =>
          if isPythonIndexLiteral e.raw then some .python
          else (integerType? scratch e).map (·.asTensor e)
      | .augmented e =>
          (binaryIntegerType (nameIntegerType? scratch name) (integerType? scratch e) e e).map (·.asTensor e)
      | .extremum e => match integerType? scratch e with
          | some (.tensor signed width) =>
              if width < 32 then some (.tensor Bool.true 32) else some (.tensor signed width)
          | some .bool => some (.tensor Bool.true 32)
          | _ => none
      | .index bounds =>
          if bounds.any fun bound => integerType? scratch bound == some (.tensor Bool.true 64) then
            some (.tensor Bool.true 64)
          else some (.tensor Bool.true 32)
      | .typed type => some type
    match type? with
    | some (.tensor signed width) =>
        let key := if signed then signedValueKey width name else unsignedValueKey width name
        ((key, if signed then DInfo.int else DInfo.nat, .dims [], none) ::
            (name, if signed then DInfo.int else DInfo.nat, .dims [], none) :: scratch,
          (name, signed, width) :: table.filter (·.1 != name))
    | some .bool => ((name, DInfo.bool, .dims [], none) :: scratch, table.filter (·.1 != name))
    | some .python =>
        ((pythonIntegerKey name, DInfo.nat, .dims [], none) :: (name, DInfo.nat, .dims [], none) :: scratch,
          table.filter (·.1 != name))
    | _ => ((name, DInfo.real, .dims [], none) :: scratch, table.filter (·.1 != name))
  let (_, table) := (assignmentsIn st.raw).foldl step (env, [])
  table.foldl (init := nextEnv) fun acc (name, signed, width) =>
    let carrier : Bool := match (acc.find? fun entry => entry.1 == name).map (·.2.1) with
      | some DInfo.int | some DInfo.int8 | some DInfo.int32 | some DInfo.nat => Bool.true
      | _ => Bool.false
    -- A variable of two types has the records of each with its two bindings.
    if !carrier || undecidedVariable acc name || nameIsPythonInteger acc name ||
        (variableIntegerType? acc name).isSome then acc
    else if signed then insertRecord (signedValueKey width name, .int, .dims [], none) name acc
    else insertRecord (unsignedValueKey width name, .nat, .dims [], none) name acc

/-- Triton 3.7.1 rejects the program when the type of the tensor cannot hold
the Python integer beside it: `b + 300` on uint8, `u + -1` on any unsigned
type, `i + 2147483648` on int32. A literal is checked here. -/
def rejectPythonIntegerOutOfRange (env : Env) (stx : TSyntax `tritonExpr)
    (integer : Bool := Bool.false) : MacroM Unit := do
  let some (a, b) := typedIntegerOperands? stx | return
  let check (tensor literal : TSyntax `tritonExpr) : MacroM Unit := do
    let some value := writtenIntegerValue? literal | return
    let some (signed, width) := tensorIntegerType? env tensor integer | return
    let name := (if signed then "int" else "uint") ++ toString width
    let (low, high) : Int × Int :=
      if signed then (-(2 ^ (width - 1) : Int), 2 ^ (width - 1) - 1) else (0, 2 ^ width - 1)
    if value < 0 && low == 0 then
      Macro.throwErrorAt literal ("a negative Python integer beside a " ++ name ++ " tensor: Triton rejects this. Convert one of them explicitly")
    unless low ≤ value && value ≤ high do
      Macro.throwErrorAt literal ("Python integer " ++ toString value ++ " is out of range for " ++ name ++ ": Triton rejects this. Convert one of them explicitly")
  check a b
  check b a
  -- `tl.cdiv(x, div)` is `(x + (div - 1)) // div`: `div - 1` is beside `x`.
  if let `(tritonExpr| tl.cdiv($x:tritonExpr, $div:tritonExpr)) := stx then
    check x (← `(tritonExpr| ($div - 1)))

/-- The `dtype` spelling of an integer type. -/
def integerDTypeSyntax (signed : Bool) (width : Nat) : MacroM (TSyntax `tritonDType) :=
  match signed, width with
  | Bool.true, 8 => `(tritonDType| tl.int8)
  | Bool.true, 16 => `(tritonDType| tl.int16)
  | Bool.true, 32 => `(tritonDType| tl.int32)
  | Bool.true, _ => `(tritonDType| tl.int64)
  | Bool.false, 8 => `(tritonDType| tl.uint8)
  | Bool.false, 16 => `(tritonDType| tl.uint16)
  | Bool.false, 32 => `(tritonDType| tl.uint32)
  | Bool.false, _ => `(tritonDType| tl.uint64)

/-- A Python integer written in the kernel, as the tensor that Triton 3.7.1
makes of it on its own (`to_tensor`): `3` is an int32 tensor and `3000000000` a
uint32 one. The functions that call `to_tensor` on an operand before they look
at another one take it in this form: `tl.abs`, `tl.maximum`, `tl.minimum`,
`tl.umulhi`. `none` for every other expression. -/
def numberTensor? (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let some (signed, width) := literalTensorType? e | return none
  let dtype ← integerDTypeSyntax signed width
  return some (← `(tritonExpr| tl.cast($e, $dtype:tritonDType)))

/-- A value of a signed Triton type that the library holds as a natural
number: the program index, the grid size, an argument of the call, `tl.arange`, the index of a `range`
loop, and arithmetic and choices on these that stay nonnegative. -/
partial def naturalCarrierSyntax (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| $i:ident) =>
      match env.find? (·.1 == i.getId.toString) with
      | some (_, DInfo.nat, _, _) => Bool.true
      | _ => Bool.false
  | `(tritonExpr| ($e:tritonExpr)) => naturalCarrierSyntax env e
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural32 $_:term : Nat)))
  | `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural64 $_:term : Nat)))
  | `(tritonExpr| tl.arange($_:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.program_id($_:tritonExpr)) | `(tritonExpr| tl.program_id(axis=$_:tritonExpr))
  | `(tritonExpr| tl.num_programs($_:tritonExpr)) | `(tritonExpr| tl.num_programs(axis=$_:tritonExpr)) =>
      Bool.true
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr * $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) | `(tritonExpr| $a:tritonExpr % $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) | `(tritonExpr| $a:tritonExpr | $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) | `(tritonExpr| $a:tritonExpr << $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr)
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr)) | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.where($_:tritonExpr, $a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) =>
      let nonnegative (e : TSyntax `tritonExpr) : Bool :=
        (writtenIntegerValue? e).any (0 ≤ ·) ||
          (match e with | `(tritonExpr| $i:ident) => !env.any (·.1 == i.getId.toString) | _ => Bool.false)
      let first := naturalCarrierSyntax env a
      let second := naturalCarrierSyntax env b
      (first && second) || (first && nonnegative b) || (nonnegative a && second)
  | _ => Bool.false

/-- Whether `args[i]` is a Lean term, written `$( … )`. -/
def isLeanTerm (args : Array Syntax) (i : Nat) : Bool :=
  i > 0 && args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == "$("

/-- The operands of a node: its children, those inside keyword arguments and
repeated parts included. -/
partial def operandNodes (stx : Syntax) : List Syntax :=
  stx.getArgs.toList.flatMap fun child =>
    if child.isOfKind nullKind || (child.getKind.toString.splitOn "Kwarg").length > 1 then operandNodes child
    else if child.isAtom || child.isIdent || child.isMissing then []
    else [child]

/-- Triton 3.7.1 makes a Python integer a tensor wherever it meets one, is
assigned or is stored, and rejects one outside 64 bits there
("Nonrepresentable integer"). Python arithmetic on Python integers has no
such limit. -/
partial def rejectNonrepresentableInteger (env : Env) (pointer : String → Bool) (stx : Syntax) :
    MacroM Unit := do
  for operand in operandNodes stx do
    let expression : TSyntax `tritonExpr := ⟨operand⟩
    -- A pointer is not a kernel variable, and is not a Python integer.
    let namesPointer := (operand.find? fun node => node.isIdent && pointer node.getId.toString).isSome
    if !namesPointer && integerType? env expression == some .python then
      if let some value := writtenIntegerValue? expression then
        unless -(2 : Int) ^ 63 ≤ value && value < (2 : Int) ^ 64 do
          Macro.throwErrorAt operand ("Python integer " ++ toString value ++
            " is outside 64 bits and cannot be a Triton value: Triton rejects this")
    -- Inside an operand that is not a Python integer, its own operands meet
    -- a tensor in turn.
    else rejectNonrepresentableInteger env pointer operand

/-- The condition of an `if` or of a conditional expression that is a Python float:
Triton takes only a Bool, an integer, `None` or a tensor there (`visit_If`). `none`
where that depends on the constexpr names in it. `and` and `or` give the operand at
which Triton stops, else the tensors among them, else the last one
(`visit_BoolOp`). -/
partial def floatCondition? (env : Env) (c : TSyntax `tritonExpr) : Option Bool :=
  let both (a b : Option Bool) : Option Bool := if a == b then a else none
  let isFloat (e : TSyntax `tritonExpr) : Bool := floatCondition? env e == some Bool.true
  let constant (e : TSyntax `tritonExpr) : Bool := writtenConstant env e || pythonBoolean env e || isFloat e
  let rec operands (isAnd : Bool) (e : TSyntax `tritonExpr) : List (TSyntax `tritonExpr) :=
    match e with
    | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
        if isAnd then operands isAnd a ++ [b] else [e]
    | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
        if isAnd then [e] else operands isAnd a ++ [b]
    | _ => [e]
  let joined (isAnd : Bool) : Option Bool := Id.run do
    let mut tensor := Bool.false
    let mut stops : List (Option Bool) := []
    let mut last : Option Bool := some Bool.false
    for operand in operands isAnd c do
      unless compileTimeConstant env operand || staticConditionSyntax env operand do
        tensor := Bool.true
        continue
      last := floatCondition? env operand
      match literalTruth? operand with
      | some value => if value != isAnd then return stops.foldl both last
      | none => stops := last :: stops
    return stops.foldl both (if tensor then some Bool.false else last)
  match c with
  | `(tritonExpr| ($e:tritonExpr)) => floatCondition? env e
  | `(tritonExpr| not $_:tritonExpr) => some Bool.false
  | `(tritonExpr| $_:tritonExpr and $_:tritonExpr) => joined Bool.true
  | `(tritonExpr| $_:tritonExpr or $_:tritonExpr) => joined Bool.false
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match literalTruth? c with
      | some first => floatCondition? env (if first then a else b)
      | none => if staticConditionSyntax env c || pythonBoolean env c then
            both (floatCondition? env a) (floatCondition? env b)
          else some Bool.false
  -- A quotient of constants is a float, and so is arithmetic with a float.
  | `(tritonExpr| -$e:tritonExpr) => floatCondition? env e
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => some (constant a && constant b)
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
      some (constant a && constant b && (isFloat a || isFloat b))
  | e => some (floatConstantSyntax e || (namedPythonFloat? e).isSome)

/-- Reject a condition that is a Python float, in the statement `st` and outside
the suites in it, which are statements of their own. -/
partial def rejectFloatConditions (env : Env) (st : Syntax) : MacroM Unit := do
  let check (c : TSyntax `tritonExpr) : MacroM Unit := do
    match floatCondition? env c with
    | some Bool.false => pure ()
    | some Bool.true =>
        Macro.throwErrorAt c "a Python float is not a condition in Triton: `if` takes an integer, a Bool or a tensor"
    | none =>
        Macro.throwErrorAt c "this condition is a Python float for some values of the constexpr names in it, and \
          Triton rejects it then; the DSL needs a condition that never is one. Write a comparison"
  if st.getNumArgs ≥ 2 && st[0].isAtom && ["if", "tl.if"].contains st[0].getAtomVal.trimAscii.toString then
    check ⟨st[1]⟩
  if let `(tritonExpr| ($_:tritonExpr if $c:tritonExpr else $_:tritonExpr)) := (⟨st⟩ : TSyntax `tritonExpr) then
    check c
  let args := st.getArgs
  for i in [0:args.size] do
    unless i > 0 && args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == "{" do
      rejectFloatConditions env args[i]!

/-- Whether Triton knows the condition when it compiles, for some values of the
constexpr names in it, and then visits one path only. -/
partial def mayBeKnown (env : Env) (cond : TSyntax `tritonExpr) : Bool :=
  staticConditionSyntax env cond || match cond with
    | `(tritonExpr| ($e:tritonExpr)) | `(tritonExpr| not $e:tritonExpr) => mayBeKnown env e
    | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
        mayBeKnown env a || mayBeKnown env b
    | _ => Bool.false

/-- Whether a condition is the Python constant with this truth value, not a
tensor, for some values of the constexpr names in it. Triton 3.7.1 leaves out
the constant operands of `and` and `or` that do not decide (`visit_BoolOp`). -/
partial def mayBeConstantCondition (env : Env) (value : Bool) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($e:tritonExpr)) => mayBeConstantCondition env value e
  | `(tritonExpr| not $e:tritonExpr) => mayBeConstantCondition env (!value) e
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => joined a b (decides := !value)
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => joined a b (decides := value)
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match literalTruth? c with
      | some first => mayBeConstantCondition env value (if first then a else b)
      -- Under a tensor the choice is a tensor.
      | none => mayBeKnown env c && (mayBeConstantCondition env value a || mayBeConstantCondition env value b)
  | e => match literalTruth? e with
      | some known => known == value
      | none => compileTimeConstant env e || staticConditionSyntax env e
where
  joined (a b : TSyntax `tritonExpr) (decides : Bool) : Bool :=
    let (first, second) := (mayBeConstantCondition env value a, mayBeConstantCondition env value b)
    if decides then first || second else first && second

/-- Python divides two integers when Triton compiles the kernel, and has no
quotient or remainder by zero and no shift by a negative count. Of a conditional
expression under a condition that Triton knows then, it visits one branch, and of
`and` and `or` the operands up to the first one that decides. With `everyBranch`
both branches are read where the condition depends on a constexpr name. -/
partial def rejectZeroDivision (env : Env) (stx : Syntax) (everyBranch : Bool := Bool.false) : MacroM Unit := do
  let check (a b : TSyntax `tritonExpr) : MacroM Unit := do
    if ((pythonConstant? a).isSome || certainPythonInteger env a) && (pythonConstant? b).any (·.2.1 == 0) then
      Macro.throwErrorAt stx "division by zero: Python raises ZeroDivisionError when Triton compiles this"
  -- The statements of a suite are read one by one.
  let visit (stx : Syntax) : MacroM Unit := do
    let args := stx.getArgs
    for i in [0:args.size] do
      unless i > 0 && args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == "{" do
        rejectZeroDivision env args[i]! everyBranch
  let joined (a b : TSyntax `tritonExpr) (isAnd : Bool) : MacroM Unit := do
    rejectZeroDivision env a.raw everyBranch
    match literalTruth? a with
    | some first => if first == isAnd then rejectZeroDivision env b.raw everyBranch
    | none =>
        if mayBeKnown env a then
          try rejectZeroDivision env b.raw everyBranch
          catch _ => Macro.throwErrorAt b "Triton reads this operand, which divides by zero or shifts by a \
            negative count, for some values of the constexpr names before it only; the DSL reads every operand"
        else rejectZeroDivision env b.raw everyBranch
  match (⟨stx⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      rejectZeroDivision env c.raw everyBranch
      match literalTruth? c with
      | some first => rejectZeroDivision env (if first then a.raw else b.raw) everyBranch
      | none => if everyBranch || !staticConditionSyntax env c then
          rejectZeroDivision env a.raw everyBranch
          rejectZeroDivision env b.raw everyBranch
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => joined a b Bool.true
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => joined a b Bool.false
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) | `(tritonExpr| $a:tritonExpr % $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr)
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) =>
      check a b
      visit stx
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
      if certainPythonInteger env a && (literalInteger? b).any (· < 0) then
        Macro.throwErrorAt stx "negative shift count: Python raises ValueError when Triton compiles this"
      visit stx
  | _ => visit stx

/-- An `and` or `or` with a known value leaves no operand in the kernel, so a
division by zero that Triton reads for some values of the constexpr names only
could not take the value away. It is rejected. -/
partial def rejectDroppedDivision (env : Env) (stx : Syntax) : MacroM Unit := do
  let e : TSyntax `tritonExpr := ⟨stx⟩
  let joined := match e with
    | `(tritonExpr| $_:tritonExpr and $_:tritonExpr) | `(tritonExpr| $_:tritonExpr or $_:tritonExpr) => Bool.true
    | _ => Bool.false
  if joined && (literalTruth? e).isSome then
    try rejectZeroDivision env stx (everyBranch := Bool.true)
    catch _ => Macro.throwErrorAt stx "Triton reads this condition, which divides by zero or shifts by a \
      negative count, for some values of the constexpr names only; the DSL knows its value and keeps no operand of it"
  else
    let args := stx.getArgs
    for i in [0:args.size] do
      unless i > 0 && args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == "{" do
        rejectDroppedDivision env args[i]!

/-- A Python integer whose value is not written in the kernel: a constexpr
parameter or another Lean value, and arithmetic on these such as `S * D`. It
cannot be checked like a literal. -/
def namedPythonInteger (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  pythonIntegerSyntax env e && (writtenIntegerValue? e).isNone

/-- Marks a variable that a later `tl.source_integer` declares: it holds a
runtime argument of the declared type, not an integer constant of the
kernel. The entry is put in the environment before the first statement. -/
def runtimeIntegerKey (name : String) : String := "runtime integer of the call: " ++ name

/-- The integer types a call or a header declares: signedness and width. -/
def declaredIntegerType? : TSyntax `tritonDType → Option (Bool × Nat)
  | `(tritonDType| tl.int32) => some (Bool.true, 32)
  | `(tritonDType| tl.int64) => some (Bool.true, 64)
  | `(tritonDType| tl.uint32) => some (Bool.false, 32)
  | `(tritonDType| tl.uint64) => some (Bool.false, 64)
  | _ => none

/-- The declared type of a runtime integer, beside `runtimeIntegerKey`. -/
def runtimeIntegerTypeKey (signed : Bool) (width : Nat) (name : String) : String :=
  "runtime " ++ (if signed then "int" else "uint") ++ toString width ++ " of the call: " ++ name

/-- What the environment holds before the first statement for the variables
`tl.source_integer` declares anywhere in a statement. -/
partial def declaredRuntimeIntegers (raw : Syntax) : Env :=
  match raw with
  | `(tritonStmt| tl.source_integer $i:ident = $dtype:tritonDType) =>
      let name := i.getId.toString
      (runtimeIntegerKey name, DInfo.int, SInfo.scalar, none) ::
        match declaredIntegerType? dtype with
        | some (signed, width) =>
            [(runtimeIntegerTypeKey signed width name, if signed then DInfo.int else DInfo.nat, SInfo.scalar, none)]
        | none => []
  | _ => raw.getArgs.toList.flatMap declaredRuntimeIntegers

/-- The declared type of the runtime integer that `st` binds. The binding is
the first one of the name, the value given to the call. -/
def boundRuntimeInteger? (env : Env) (st : TSyntax `tritonStmt) : Option (String × Bool × Nat) :=
  match st with
  | `(tritonStmt| $i:ident = $($_:term)) =>
      let name := i.getId.toString
      if env.any (·.1 == name) then none else
      [(Bool.true, 32), (Bool.true, 64), (Bool.false, 32), (Bool.false, 64)].findSome? fun (signed, width) =>
        if env.any (·.1 == runtimeIntegerTypeKey signed width name) then some (name, signed, width) else none
  | _ => none

/-- Equality of two pieces of syntax up to macro scopes. -/
partial def sameSyntax : Syntax → Syntax → Bool
  | .atom _ a, .atom _ b => a == b
  | .ident _ _ a _, .ident _ _ b _ => a.eraseMacroScopes == b.eraseMacroScopes
  | .node _ k xs, .node _ l ys =>
      k == l && xs.size == ys.size && (xs.zip ys).all fun (x, y) => sameSyntax x y
  | .missing, .missing => Bool.true
  | _, _ => Bool.false

/-- Replace `target` by `replacement` in `stx`, leaving an occurrence that is
already the argument of an integer fit. -/
partial def replaceUnfitted (target replacement : Syntax) (stx : Syntax) : Syntax :=
  if sameSyntax stx target then replacement else
  match stx with
  | .node info kind args =>
      let fitted := args.size == 2 && args[1]!.getArgs.size == 2 &&
        (args[0]!.isIdent && [`Op.natFit, `Op.intFit].contains args[0]!.getId.eraseMacroScopes) &&
        sameSyntax args[1]!.getArgs[1]! target
      if fitted then stx else .node info kind (args.map (replaceUnfitted target replacement))
  | other => other

/-- The fill value of `tl.full` with an integer type, as Triton 3.7.1 builds
the constant: an integer literal outside the type's range keeps its low bits
(`tl.full((), 300, tl.uint8)` is 44, `tl.full((), 200, tl.int8)` is -56). A
negative literal with an unsigned type is rejected, as Triton rejects it. A
zero is the null value of every type, also when it is written as a float. -/
def wrapIntegerFill (dt : TSyntax `tritonDType) (v : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  if (dtypeIntegerType? dt matches some (.tensor _ _)) && (pythonConstant? v matches some (Bool.true, 0, _)) then
    return ← `(tritonExpr| 0)
  let some value := pythonIntegerLiteralValue? v | return v
  let signedWidth : Option Nat := match dt with
    | `(tritonDType| tl.int8) => some 8
    | `(tritonDType| tl.int16) => some 16
    | `(tritonDType| tl.int32) => some 32
    | `(tritonDType| tl.int64) => some 64
    | _ => none
  let wrapped : Option Int ← match unsignedDTypeWidth? dt, signedWidth with
    | some width, _ =>
        if value < 0 then
          Macro.throwErrorAt v ("tl.full: a negative fill value with an unsigned type: Triton rejects this")
        -- An unsigned fill value passes through a uint64.
        if value ≥ (2 ^ 64 : Int) then
          Macro.throwErrorAt v ("tl.full: a fill value of 2^64 or more: Triton rejects this")
        pure (some (value % (2 ^ width : Int)))
    | none, some width =>
        -- Triton passes a signed fill value through an int64, so a value
        -- outside the int64 range is rejected whatever the width.
        if value ≥ (2 ^ 63 : Int) || value < -(2 ^ 63 : Int) then
          Macro.throwErrorAt v ("tl.full: a fill value outside the int64 range: Triton rejects this for a signed type")
        let low := value % (2 ^ width : Int)
        pure (some (if low ≥ (2 ^ (width - 1) : Int) then low - (2 ^ width : Int) else low))
    | none, none => pure none
  match wrapped with
  | some result =>
      if result == value then return v
      let magnitude := Syntax.mkNumLit (toString result.natAbs)
      if result < 0 then `(tritonExpr| -$magnitude:num) else `(tritonExpr| $magnitude:num)
  | none => return v

/-- Triton truncates an integer `other` to the element type of the pointer:
beside uint8 storage, 300 is 44 and -1 is 255. -/
def wrapUnsignedOther (env : Env) (stmt : TSyntax `tritonStmt) : MacroM (TSyntax `tritonStmt) := do
  let wrap (p : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg) :
      MacroM (Option (TSyntaxArray `tritonMemKwarg)) := do
    let some width := unsignedPointerWidth? env p | return none
    let mut result : TSyntaxArray `tritonMemKwarg := #[]
    let mut changed := Bool.false
    for kw in kwargs do
      let next : TSyntax `tritonMemKwarg ← match kw with
        | `(tritonMemKwarg| $name:ident = $value:tritonExpr) =>
            if name.getId.eraseMacroScopes.toString != "other" then pure kw
            else match pythonIntegerLiteralValue? value with
              | some literal =>
                  -- Triton makes the integer a tensor first.
                  unless -(2 : Int) ^ 63 ≤ literal && literal < (2 : Int) ^ 64 do
                    Macro.throwErrorAt value ("Python integer " ++ toString literal ++
                      " is outside 64 bits and cannot be a Triton value: Triton rejects this")
                  let low := (literal % (2 ^ width : Int)).natAbs
                  if (low : Int) == literal then pure kw
                  else do
                    changed := Bool.true
                    let wrapped := Syntax.mkNumLit (toString low)
                    `(tritonMemKwarg| $name:ident = $wrapped:num)
              | none => pure kw
        | _ => pure kw
      result := result.push next
    return if changed then some result else none
  let raw ← stmt.raw.replaceM fun node => do
    match (⟨node⟩ : TSyntax `tritonExpr) with
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
        let some kwargs ← wrap p kwargs | return none
        return some (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
        let some kwargs ← wrap p kwargs | return none
        return some (← `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))).raw
    | _ => return none
  return ⟨raw⟩

/-- An unsigned result reduced modulo 2^width, as Triton's instruction of
that width leaves it. Shifts are not checked for overflow, so they keep this
reduction at every width. -/
def wrapUnsignedModulo (width : Nat) (ctx : String) (e : EOut) : MacroM EOut := do
  unless e.dtype == .nat do return e
  if e.computeTerm.isSome then
    Macro.throwError (ctx ++ ": materialize a compute-only uint" ++ toString width ++ " value before arithmetic on it")
  let (bc, _) ← broadcastTerm e.shape SInfo.scalar ctx
  let modulus := Syntax.mkNumLit (toString (2 ^ width))
  return { e with term := ← `(Op.mod IntegralDType.nat $bc $e.term (Op.constNat $modulus)) }

/-- An unsigned `+`, `-` or `*` result. Below 64 bits Triton's debug
configuration checks it, so the value must fit; uint64 wraps modulo 2^64. -/
def wrapUnsigned (width : Nat) (ctx : String) (e : EOut) : MacroM EOut := do
  unless e.dtype == .nat do return e
  if e.computeTerm.isSome then
    Macro.throwError (ctx ++ ": materialize a compute-only uint" ++ toString width ++ " value before arithmetic on it")
  if width < 64 then return ← fitInteger Bool.false width ctx e
  let (bc, _) ← broadcastTerm e.shape SInfo.scalar ctx
  let modulus := Syntax.mkNumLit (toString (2 ^ width))
  return { e with term := ← `(Op.mod IntegralDType.nat $bc $e.term (Op.constNat $modulus)) }

/-- `u - v` on unsigned values: `(u + 2^width - v) mod 2^width`. The
natural-number difference floors at zero, so the minuend is lifted first. -/
def wrapUnsignedSub (width : Nat) (ctx : String) (minuend : SInfo) (e : EOut) : MacroM EOut := do
  unless e.dtype == .nat do return e
  -- Below 64 bits the difference is a checked uint result: its exact value
  -- is taken on the integers and reduced modulo 2^width by `exec`, and the
  -- integer modes check or wrap it.
  if width < 64 then
    match e.term with
    | `(Op.sub $_ $bc $x $y) =>
        let ty ← intTypeTerm Bool.false width
        return { e with term := ← `(Op.castIntToNat (Op.intFit $ty
          (Op.sub NumericDType.int $bc (Op.castNatToInt $x) (Op.castNatToInt $y)))) }
    | _ => Macro.throwError (ctx ++ ": uint" ++ toString width ++ " subtraction has an unexpected form")
  let modulus := Syntax.mkNumLit (toString (2 ^ width))
  match e.term with
  | `(Op.sub $h $bc $x $y) =>
      let (bcx, _) ← broadcastTerm minuend SInfo.scalar ctx
      wrapUnsigned width ctx { e with
        term := ← `(Op.sub $h $bc (Op.add $h $bcx $x (Op.constNat $modulus)) $y) }
  | _ => Macro.throwError (ctx ++ ": uint" ++ toString width ++ " subtraction has an unexpected form")

/-- A nonnegative integer literal. A negative one beside an unsigned value is
not exempt. -/
private def integerLiteralSyntax : TSyntax `tritonExpr → Bool
  | `(tritonExpr| $_:num) => Bool.true
  | _ => Bool.false

/-- A signed integer operand beside an unsigned one of at least `minWidth`
bits: whether the signed operand is the first, the unsigned width, and the
signed operand's recorded type. A nonnegative literal is not signed here. -/
def signedBesideUnsigned? (env : Env) (a b : TSyntax `tritonExpr) (a' b' : EOut)
    (minWidth : Nat := 32) : Option (Bool × Nat × DInfo) :=
  let signed (stx : TSyntax `tritonExpr) (e : EOut) : Bool :=
    (e.dtype == .int || e.dtype == .int8 || e.dtype == .int32) && !integerLiteralSyntax stx
  let wide (stx : TSyntax `tritonExpr) : Option Nat :=
    (unsignedWidth? env stx).filter (· ≥ minWidth)
  (if signed b b' then (wide a).map fun width => (Bool.false, width, b'.dtype) else none) <|>
    (if signed a a' then (wide b).map fun width => (Bool.true, width, a'.dtype) else none)

/-- The unsigned type Triton 3.7.1 converts a signed operand to, or `none`
when the signed type is kept. Triton follows C's usual arithmetic
conversions: the unsigned type wins when it is at least as wide. Beside
uint64 every signed type becomes uint64. Beside uint32 an int8, int16 or
int32 becomes uint32, but an int64 keeps its type and the uint32 is widened,
so the signed operand's width must be recorded; arithmetic on the integer
carrier does not record one. Beside uint8 or uint16 an int8 becomes that
unsigned type (int8 + uint8 is uint8, so -1 + 0 is 255), and an int32 keeps
its type. An integer of unrecorded width beside uint8 or uint16 is kept
signed: right for int32 and int64, while an int16 beside uint16 would become
uint16 in Triton, and so would an int8 load written inline. -/
def unsignedTargetOfSigned (ctx : String) (width : Nat) (signedDType : DInfo) :
    MacroM (TSyntax `tritonDType) := do
  if width == 64 then `(tritonDType| tl.uint64)
  else if signedDType == .int32 || signedDType == .int8 then `(tritonDType| tl.uint32)
  else Macro.throwError (ctx ++ ": a signed integer beside a uint32 value is converted to uint32 in Triton when it is at most 32 bits wide, and the uint32 is widened when it is int64; the signed width is not recorded here. Convert one of them explicitly")

/-- Triton 3.7.1 (`integer_promote_impl`) converts a signed integer beside an
unsigned one to the unsigned type unless the signed type is wider, so a
negative value wraps: `int8 < uint8` compares in uint8, and `int32 + uint32`
is a uint32 sum. A wider signed type keeps the signed operation, with the
unsigned value widened, which the integer carrier does already. The operands
with that conversion written out, when it applies. -/
def convertSignedBesideUnsigned (env : Env) (ctx : String)
    (a b : TSyntax `tritonExpr) (a' b' : EOut) (minWidth : Nat := 32) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  let some (signedFirst, width, signedDType) := signedBesideUnsigned? env a b a' b' (minWidth := 8)
    | return none
  let signedStx := if signedFirst then a else b
  let recorded := signedWidthIn env signedStx <|>
    (if signedDType == .int8 then some 8 else if signedDType == .int32 then some 32 else none)
  let target ← match recorded with
    | some signedWidth =>
        if signedWidth > width then return none
        match width with
        | 8 => `(tritonDType| tl.uint8)
        | 16 => `(tritonDType| tl.uint16)
        | 32 => `(tritonDType| tl.uint32)
        | _ => `(tritonDType| tl.uint64)
    | none =>
        -- An unrecorded signed type is int32 or int64, wider than uint8 and
        -- uint16, so the operation stays signed beside them.
        if width < 32 then return none
        if width == 64 then `(tritonDType| tl.uint64)
        else unsignedTargetOfSigned ctx width signedDType
  if signedFirst then return some (← `(tritonExpr| tl.cast($a, $target:tritonDType)), b)
  else return some (a, ← `(tritonExpr| tl.cast($b, $target:tritonDType)))

/-- Triton 3.7.1 rejects `/`, `//` and `%` between a signed and an unsigned
integer of any width. -/
def rejectSignedUnsignedDivision (env : Env) (ctx : String)
    (a b : TSyntax `tritonExpr) (a' b' : EOut) : MacroM Unit := do
  if (signedBesideUnsigned? env a b a' b' (minWidth := 8)).isSome ||
      (a'.dtype != .bool && b'.dtype != .bool && dividesSignedByUnsigned env a b) then
    mixedSignDivision ctx
  -- A Bool is unsigned there: beside a signed integer, or a Python integer
  -- (which is int32), the division is rejected.
  let signed (out : EOut) (stx : TSyntax `tritonExpr) : Bool :=
    out.dtype == .int || out.dtype == .int8 || out.dtype == .int32 ||
      (literalInteger? stx).isSome || (operandInteger? env stx matches some (.tensor Bool.true _) | some .python)
  if (a'.dtype == .bool && signed b' b) || (b'.dtype == .bool && signed a' a) then
    Macro.throwError (ctx ++ ": Triton rejects `/`, `//` and `%` between a Bool, which is unsigned, and a signed integer. Convert one of them explicitly")

def coerceNatIntOperands (_ctx : String) (a b : EOut) : MacroM (EOut × EOut) := do
  let a := a.forgetStorageWidth
  let b := b.forgetStorageWidth
  match a.dtype, b.dtype with
  | .nat, .int =>
      pure ({ a with term := ← `(Op.castNatToInt $a.term), dtype := .int }, b)
  | .int, .nat =>
      pure (a, { b with term := ← `(Op.castNatToInt $b.term), dtype := .int })
  | _, _ =>
      pure (a, b)

inductive CInfo where
  | uint32
  | int32
  | fp32
  deriving BEq

structure StaticPtrOut where
  region : TSyntax `term
  regionDType? : Option DInfo := none
  offset : TSyntax `term
  shape : SInfo
  baseOnly : Bool

abbrev ExprExpander := Env → TSyntax `tritonExpr → MacroM EOut

/-- An expansion that has been made: the environment, the source, the macro scope
and the result. -/
structure Expanded where
  env : Env
  stx : Syntax
  scope : MacroScope
  result : Except Macro.Exception EOut

initialize expandedExprs : IO.Ref (Std.HashMap (USize × USize × Nat) Expanded) ← IO.mkRef {}

/-- The key of an entry: the addresses of the two arguments, and which expansion it is. -/
private unsafe def expandedKey (mode : Nat) (env : Env) (stx : Syntax) : USize × USize × Nat :=
  (ptrAddrUnsafe env, ptrAddrUnsafe stx, mode)

@[noinline] private unsafe def lookupExpanded (mode : Nat) (env : Env) (stx : Syntax) (scope : MacroScope) :
    Option (Except Macro.Exception EOut) :=
  unsafeBaseIO do
    let some found := (← expandedExprs.get)[expandedKey mode env stx]? | return none
    return if found.scope == scope then some found.result else none

/-- Returns the result it stores. -/
@[noinline] private unsafe def storeExpanded (mode : Nat) (entry : Expanded) : Except Macro.Exception EOut :=
  unsafeBaseIO do
    expandedExprs.modify fun table =>
      (if table.size < 4096 then table else {}).insert (expandedKey mode entry.env entry.stx) entry
    return entry.result

private unsafe def expandOnceImpl (mode : Nat) (expand : ExprExpander) : ExprExpander := fun env stx => do
  -- The place of an error is that of the source, or of the caller without one.
  if stx.raw.getPos?.isNone then return ← expand env stx
  let scope ← getCurrMacroScope
  let result ← match lookupExpanded mode env stx.raw scope with
    | some result => pure result
    | none => do
        let result : Except Macro.Exception EOut ←
          try pure (Except.ok (← expand env stx)) catch error => pure (.error error)
        pure (storeExpanded mode { env, stx := stx.raw, scope, result })
  match result with
  | .ok out => return out
  | .error error => throw error

/-- `expand env stx`, computed once for one environment and one piece of source.
A rule asks for the type of an operand, or writes the operand anew inside a
conversion, and the operand is expanded again there. Without this table the work
doubles at every level of a long expression. The table changes no result:
an expansion depends on its arguments and the macro scope alone, and an entry
keeps the objects whose addresses are its key. -/
@[implemented_by expandOnceImpl]
def expandOnce (_mode : Nat) (expand : ExprExpander) : ExprExpander := expand

/-- An operand that has been expanded: its syntax, which the rules on types and
constants read, and its expansion. An operation expands each operand once and
hands it on in this form. Expanding it again would double the time at every
level of a long sum. -/
structure Operand where
  stx : TSyntax `tritonExpr
  out : EOut

def expandOperand (expandExpr : ExprExpander) (env : Env) (stx : TSyntax `tritonExpr) :
    MacroM Operand := return { stx, out := ← expandExpr env stx }

/-- The operand after a rule has written it as `stx`: expanded there if the rule
changed it, and otherwise as it is. -/
def Operand.rewrite (operand : Operand) (expandExpr : ExprExpander) (env : Env)
    (stx : TSyntax `tritonExpr) : MacroM Operand :=
  if stx.raw == operand.stx.raw then return operand else expandOperand expandExpr env stx

/-- The offset of an access to a region. A signed offset is checked where the
access is made: below zero it is before the first element of the tensor and
the access has no value. A lane the mask turns off is not an access. -/
def accessOffsetTerm (offset : TSyntax `term) (mask? : Option (TSyntax `term) := none) :
    MacroM (TSyntax `term) := do
  match offset with
  | `(Op.castIntToNat $inner) =>
      match mask? with
      | none => `(Op.accessOffset $inner)
      | some mask => `(Op.maskedAccessOffset $mask $inner)
  | _ => pure offset

abbrev StaticPtrExpander := Env → TSyntax `tritonExpr → MacroM (Option StaticPtrOut)

abbrev StmtExpansion := TSyntax `term × TSyntax `term × Env × Bool

def dottedToBaseName? (i : TSyntax `ident) : Option String :=
  let name := i.getId.eraseMacroScopes.toString
  if name.endsWith ".to" then
    some (name.dropEnd 3).toString
  else
    none

def dottedToBaseIdent? (i : TSyntax `ident) : Option (TSyntax `tritonExpr) :=
  match dottedToBaseName? i with
  | some base =>
    some ⟨mkIdentFrom i (Name.mkSimple base)⟩
  | none => none

/-- The final four children are dtype, comma, bitcast=True, close.
Using this suffix handles both the dotted identifier and expression forms. -/
def methodBitcast? (stx : TSyntax `tritonExpr) :
    Option (TSyntax `tritonExpr × TSyntax `tritonDType) :=
  let k := stx.raw.getKind
  if k == ``tritonMethodBitcast || k == ``tritonIdentMethodBitcast ||
      k == ``tritonIdentMethodBitcastSpaced || k == ``tritonDottedIdentMethodBitcast then
    let args := stx.raw.getArgs
    if h : 4 ≤ args.size then
      let dt : TSyntax `tritonDType := ⟨args[args.size - 4]⟩
      if k == ``tritonDottedIdentMethodBitcast then
        (dottedToBaseIdent? ⟨args[0]⟩).map (fun e => (e, dt))
      else some (⟨args[0]⟩, dt)
    else none
  else none

/-- A cast with Triton's `fp_downcast_rounding` option:
`x.to(dt, fp_downcast_rounding=m)` or `tl.cast(x, dt, fp_downcast_rounding=m)`. -/
def roundingModeCast? (stx : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonDType × TSyntax `str)) := do
  match stx with
  | `(tritonExpr| tl.cast($e:tritonExpr, $dt:tritonDType, fp_downcast_rounding=$m:str)) =>
      return some (e, dt, m)
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType, fp_downcast_rounding=$m:str)) =>
      return some (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))), dt, m)
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType, fp_downcast_rounding=$m:str)) =>
      return some (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*))), dt, m)
  | _ =>
  let args := stx.raw.getArgs
  let k := stx.raw.getKind
  if k == ``tritonMethodCastRounding then
    -- operand "." "to" "(" dtype "," keyword "=" mode ")"
    if h : args.size = 10 then return some (⟨args[0]⟩, ⟨args[4]⟩, ⟨args[8]⟩)
    else return none
  else if k == ``tritonDottedIdentMethodCastRounding then
    -- `name.to` "(" dtype "," keyword "=" mode ")"
    if h : args.size = 8 then
      match dottedToBaseName? ⟨args[0]⟩ with
      | some name =>
          let source := mkIdent (Name.mkSimple name)
          return some (← `(tritonExpr| $source:ident), ⟨args[2]⟩, ⟨args[6]⟩)
      | none => return none
    else return none
  else return none

/-- Bit width of a floating operand. A `.real` value takes its precision from
the operand's record or its compute node; an unannotated `.real` value is fp32,
as in `EOut.scopedFloatingTerm`, except a bare literal, whose width is unknown. -/
def floatSourceWidth? (e : EOut) : MacroM (Option Nat) := do
  match e.dtype, e.computeDType? with
  | .fp16, _ | .bf16, _ => return some 16
  | .f8e4, _ | .f8e5, _ => return some 8
  | .fp32, _ => return some 32
  | .real, some .fp32 => return some 32
  | .real, some .real => return some 64
  | .real, none =>
      let some ce := e.computeTerm
        | match e.term with
          | `(Op.const $_) | `(Op.constFloat $_ $_) => return none
          | _ => return some 32
      match ce with
      | `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp32 $_))
      | `(ComputeExpr.compute (ComputeOp.load ComputeDType.fp32 $_ $_))
      | `(ComputeExpr.compute (ComputeOp.load ComputeDType.fp32 $_ $_ $_)) => return some 32
      | `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp64 $_))
      | `(ComputeExpr.compute (ComputeOp.load ComputeDType.fp64 $_ $_))
      | `(ComputeExpr.compute (ComputeOp.load ComputeDType.fp64 $_ $_ $_)) => return some 64
      | _ => return none
  | _, _ => return none

/-- Bit width of a floating cast destination (`.real` is `tl.float64`). -/
def floatTargetWidth? : DInfo → Option Nat
  | .real => some 64
  | .fp32 => some 32
  | .fp16 | .bf16 => some 16
  | .f8e4 | .f8e5 => some 8
  | _ => none

/-- `K.to(tl.float32)` of a constexpr: Triton 3.7.1 has a Python number there,
which has no members. `(2 * K).to(tl.float32)` is rejected where the names of
the source are resolved, since the passes write such a cast themselves. -/
def rejectConstantMember (env : Env) (stx : TSyntax `tritonExpr) : MacroM Unit := do
  let kind := stx.raw.getKind
  let reject (shown : String) : MacroM Unit :=
    Macro.throwErrorAt stx s!"`{shown}` is a constexpr number, which has no members in Triton; write tl.cast({shown}, dtype)"
  unless [``tritonIdentMethodCast, ``tritonIdentMethodCastSpaced, ``tritonDottedIdentMethodCast,
      ``tritonIdentMethodBitcast, ``tritonIdentMethodBitcastSpaced,
      ``tritonDottedIdentMethodBitcast].contains kind do return
  let receiver := stx.raw.getArgs[0]!
  let name := if kind == ``tritonDottedIdentMethodCast || kind == ``tritonDottedIdentMethodBitcast then
      (dottedToBaseName? ⟨receiver⟩).getD "" else receiver.getId.toString
  if !env.any (·.1 == name) &&
      env.any (fun entry => entry.1 == integerConstantKey name || entry.1 == realConstantKey name) then
    reject name

/-- `tl.join`, `tl.interleave` and `tl.cat` take two tensors of one element
type: Triton 3.7.1 neither promotes them nor makes a Python number a tensor. -/
def requireOneElementType (env : Env) (ctx : String) (a b : TSyntax `tritonExpr) (a' b' : EOut) :
    MacroM Unit := do
  for e in [a, b] do rejectCompileTimeConstant env ctx e
  let reject : MacroM Unit := Macro.throwError (ctx ++
    ": the two tensors have different element types; Triton rejects this. Convert one of them explicitly")
  match operandInteger? env a, operandInteger? env b with
  | some (.tensor _ w), some (.tensor _ w') => if w != w' then reject
  | _, _ =>
      if let (some w, some w') := (← floatSourceWidth? a', ← floatSourceWidth? b') then
        if w != w' then reject

def methodCast? (stx : TSyntax `tritonExpr) :
    Option (TSyntax `tritonExpr × TSyntax `tritonDType) :=
  let k := stx.raw.getKind
  if k == ``tritonMethodCast || k == ``tritonIdentMethodCast ||
      k == ``tritonIdentMethodCastSpaced then
    let args := stx.raw.getArgs
    if h : args.size = 5 then
      some (⟨args[0]⟩, ⟨args[3]⟩)
    else if h : args.size = 6 then
      some (⟨args[0]⟩, ⟨args[4]⟩)
    else
      none
  else if k == ``tritonDottedIdentMethodCast then
    let args := stx.raw.getArgs
    if h : args.size = 4 then
      let i : TSyntax `ident := ⟨args[0]⟩
      match dottedToBaseIdent? i with
      | some e => some (e, ⟨args[2]⟩)
      | none => none
    else
      none
  else
    none

def isRealDType : DInfo → Bool
  | .real => Bool.true
  | _ => Bool.false

/-- A Python integer outside a signed element type of `width` bits keeps its
low bits when Triton converts it: `3000000000` becomes `-1294967296` for
int32. Other expressions, and literals inside the range, are returned as
written. -/
def wrapIntegerLiteral (width : Nat) (v : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  let literal? : Option Int := match v with
    | `(tritonExpr| $n:num) => some (Int.ofNat n.getNat)
    | `(tritonExpr| -$e:tritonExpr) =>
        match e with
        | `(tritonExpr| $n:num) => some (-(Int.ofNat n.getNat))
        | _ => none
    | _ => none
  let some value := literal? | return v
  let half : Int := 2 ^ (width - 1)
  if -half ≤ value && value < half then return v
  let wrapped := (value + half) % (2 * half) - half
  let digits : TSyntax `num := ⟨Syntax.mkNumLit (toString wrapped.natAbs)⟩
  let positive ← `(tritonExpr| $digits:num)
  if wrapped < 0 then `(tritonExpr| -$positive:tritonExpr) else pure positive

/-- Triton 3.7.1 requires every dimension of a tensor it builds to be a power
of 2 (0 and 1 included). A dimension whose names cancel is a number too; one
that depends on a name is a condition on the launch. -/
def checkPowerOfTwoDim (ctx : String) (d : TSyntax `tritonExpr) : MacroM Unit := do
  let value? ← try pure (lengthValue? (← natDimTerm ctx d)) catch _ => pure none
  let some size := value? | return
  if size &&& (size - 1) != 0 then
    Macro.throwErrorAt d
      (ctx ++ ": the dimension " ++ toString size ++ " is not a power of 2; Triton rejects this")

def natListTerm (ctx : String) (dims : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `term × List (TSyntax `term)) := do
  let mut dimTerms : Array (TSyntax `term) := #[]
  for d in dims do
    dimTerms := dimTerms.push (← natDimTerm ctx d)
  let rec go : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List Nat))
    | d :: rest => do
        let tail ← go rest
        `($d :: $tail)
  pure (← go dimTerms.toList, dimTerms.toList)

/-- Like `natListTerm` but produces a `List Int` whose entries are the
non-negative deltas coerced from `Nat` (`↑d`). Used for `tl.advance` deltas:
`BlockPtr.advance` takes signed `Int` deltas, but the common case is
non-negative, and `↑Nat`-coerced deltas keep the `advance_2d_offsets` normal
form (`offset + delta`) that downstream proofs expect. -/
def intCoeListTerm (ctx : String) (dims : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `term) := do
  let mut dimTerms : Array (TSyntax `term) := #[]
  for d in dims do
    dimTerms := dimTerms.push (← natDimTerm ctx d)
  let rec go : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List Int))
    | d :: rest => do
        let tail ← go rest
        `((((($d : Nat) : Int))) :: $tail)
  go dimTerms.toList

def paddingOptionTerm (s : String) : MacroM (TSyntax `term) := do
  match s with
  | "" => `(PaddingOption.unspecified)
  | "zero" => `(PaddingOption.zero)
  | "nan" => `(PaddingOption.nan)
  | other => Macro.throwError ("padding_option: unsupported value `" ++ other ++ "`; Triton accepts \"zero\" and \"nan\"")

def uint32BitsTerm (bits : Nat) : MacroM (TSyntax `term) := do
  let bitsNat : TSyntax `term := ⟨Syntax.mkNumLit (toString bits)⟩
  `(({ bits := BitVec.ofNat 32 $bitsNat } : UInt32Bits))

def int32BitsTerm (bits : Nat) : MacroM (TSyntax `term) := do
  let bitsNat : TSyntax `term := ⟨Syntax.mkNumLit (toString bits)⟩
  `(({ bits := BitVec.ofNat 32 $bitsNat } : Int32Bits))

def float32BitsTerm (bits : Nat) : MacroM (TSyntax `term) := do
  let bitsNat : TSyntax `term := ⟨Syntax.mkNumLit (toString bits)⟩
  `(({ bits := BitVec.ofNat 32 $bitsNat } : Float32Bits))

def CInfo.term : CInfo → MacroM (TSyntax `term)
  | .uint32 => `(ComputeDType.uint32)
  | .int32 => `(ComputeDType.int32)
  | .fp32 => `(ComputeDType.fp32)

def CInfo.algDType : CInfo → DInfo
  | .uint32 => .nat
  | .int32 => .int
  | .fp32 => .real

def CInfo.placeholderAlgTerm (dtype : CInfo) (shape : SInfo) :
    MacroM (TSyntax `term) := do
  let sh ← shape.term
  match dtype with
  | .uint32 => `(Op.ref TileDType.nat $sh "__compute_bitcast_unprojected__")
  | .int32 => `(Op.ref TileDType.int $sh "__compute_bitcast_unprojected__")
  | .fp32 => `(Op.ref TileDType.real $sh "__compute_bitcast_unprojected__")

def expandComputeDType : TSyntax `tritonDType → MacroM CInfo
  | `(tritonDType| tl.uint32) => pure .uint32
  | `(tritonDType| tl.int32) => pure .int32
  | `(tritonDType| tl.float32) => pure .fp32
  | _ =>
      Macro.throwError
        "tl.bitcast: only 32-bit payload dtypes are modeled (`tl.uint32`, `tl.int32`, `tl.float32`)"

def inferComputeSourceDType (ctx : String) (dtype : DInfo) : MacroM CInfo := do
  match dtype with
  | .nat => pure .uint32
  | .int | .int32 => pure .int32
  | .real => pure .fp32
  | .fp32 => pure .fp32
  | _ =>
      Macro.throwError
        (ctx ++ ": source dtype must erase from a modeled 32-bit payload (`tl.uint32`, `tl.int32`, `tl.float32`)")

def fp32ComputeExpr (term : TSyntax `term) : MacroM (TSyntax `term) :=
  `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp32 $term))

/-- In compute annotations, `.real` denotes an explicit `tl.float64` target;
`none` continues to mean that no compute precision has been specified. -/
def fp64ComputeExpr (term : TSyntax `term) : MacroM (TSyntax `term) :=
  `(ComputeExpr.compute (ComputeOp.alg ComputeDType.fp64 $term))

/-- The value of a function that makes tensors of its operands. Python floats
alone give an fp32 tensor there, no Python number. -/
def EOut.asTensor (e : EOut) : MacroM EOut := do
  unless e.dtype == .real && e.computeDType?.isNone do return e
  if let some compute := e.computeTerm then
    unless compute matches `(ComputeExpr.alg $_) do return e
  return { e with computeTerm := some (← fp32ComputeExpr (← e.floatingTerm)), computeDType? := some .fp32 }

def fp32ComputeLoadExpr (mem mask padding : TSyntax `term) : MacroM (TSyntax `term) :=
  `(ComputeExpr.compute (ComputeOp.load ComputeDType.fp32 $mem $mask $padding))

def computeAnnotated? (dtype : DInfo) (term : TSyntax `term) :
    MacroM (Option (TSyntax `term) × Option DInfo) := do
  match dtype with
  | .fp32 => pure (some (← fp32ComputeExpr term), some .fp32)
  | _ => pure (none, none)

def computeLiteralPayloadTerm (dtype : CInfo) (bits : Nat) :
    MacroM (TSyntax `term) := do
  match dtype with
  | .uint32 => uint32BitsTerm bits
  | .int32 => int32BitsTerm bits
  | .fp32 => float32BitsTerm bits

/-- Compile-time predicate from the helper's source dtype, evaluated at
the actual call site. A bare mathematical Real or symbolic floating tag does
not establish fp32/fp64 provenance and is rejected. -/
def finiteHelperIsFP64 (e : EOut) : MacroM Bool := do
  match e.dtype, e.computeDType? with
  | .real, some .real => return Bool.true
  | .real, some .fp32 => return Bool.false
  | .fp32, _ | .fp16, _ | .bf16, _ | .f8e4, _ | .f8e5, _ => return Bool.false
  | _, _ => Macro.throwError "finite helper dtype.is_fp64 requires a known concrete floating source dtype"

/-- Build a direct classifier assignment while retaining the complete typed
input. Reject missing precision evidence instead of inferring fp64 from Real. -/
def explicitFiniteClassifier (precision : FinitePrecision) (e : EOut) : MacroM EOut := do
  let expected := match precision with
    | .fp32 => DInfo.fp32
    | .fp64 => DInfo.real
  unless e.dtype == .real && e.computeDType? == some expected do
    Macro.throwError "finite classification requires its explicit fp32/fp64 operand precision"
  let some input := e.computeTerm
    | Macro.throwError "finite classification requires a retained compute operand"
  let precisionTerm ← match precision with
    | .fp32 => `(FinitePrecision.fp32)
    | .fp64 => `(FinitePrecision.fp64)
  let shape ← e.shape.term
  -- As with llrint, this term never survives a successful algorithm projection.
  -- Only the compute assignment is emitted as the executable surface.
  let unprojected ← `(Op.ref TileDType.bool $shape "__compute_isfinite_unprojected__")
  pure ⟨unprojected, .bool, e.shape,
    some (← `(ComputeExpr.isFinite $precisionTerm $input)), none⟩

/-- Triton 3.7.1 rejects integer-only operators on a floating operand:
`//` (`semantic.floordiv` raises "unexpected type"), the bitwise operators and
shifts (`bitwise_op_type_checking_impl`) and `~` (`semantic.invert`). A real
value without a floating compute precision is not treated as floating, since
it may be a lowered constexpr integer. -/
def rejectFloatingOperand (ctx : String) (e : EOut) : MacroM Unit := do
  let explicit := [DInfo.fp32, .fp16, .bf16, .f8e4, .f8e5].contains e.dtype
  let computed := e.dtype == .real && e.computeDType?.isSome
  if explicit || computed then
    Macro.throwError (ctx ++ ": Triton rejects this operator on a floating operand")

def ensureAlgorithmOnly (ctx : String) (e : EOut) : MacroM Unit := do
  if e.computeTerm.isSome then
    Macro.throwError
      (ctx ++ ": assign this operand to a variable first; the DSL does not read it inside another expression")

/-- Emit the algorithm-side `Op.const` term for a finite fp32 bit pattern.

`Float32Bits.decodeRat` is the single authoritative decoder; the elaborator
reduces it on the concrete `BitVec 32` literal. The `Option.get` proof
obligation `(by decide)` fails on an `exp = 255` pattern, which
`computeLiteralAlgTerm` routes to the infinity and NaN operations instead. -/
def fp32ConstFromBitsTerm (bits : Nat) : MacroM (TSyntax `term) := do
  let bitsNat : TSyntax `term := ⟨Syntax.mkNumLit (toString bits)⟩
  `(Op.const
      ((((Float32Bits.decodeRat
            { bits := BitVec.ofNat 32 $bitsNat }).get (by decide)) : ℝ)))

def computeLiteralAlgTerm (dtype : CInfo) (bits : Nat) :
    MacroM (TSyntax `term) := do
  match dtype with
  | .uint32 =>
      let payload ← uint32BitsTerm bits
      `(Op.constNat ($payload).toNat)
  | .int32 =>
      let payload ← int32BitsTerm bits
      `(Op.constInt ($payload).toInt)
  | .fp32 =>
      -- Exponent field 255: an infinity when the fraction is zero, else NaN.
      if (bits / 2 ^ 23) % 256 == 255 then
        if bits % 2 ^ 23 != 0 then `(Op.nan)
        else if bits / 2 ^ 31 == 0 then `(Op.posInf) else `(Op.negInf)
      else
        fp32ConstFromBitsTerm bits

end VeriTile.Triton.DSL
