/-
VeriTile.Triton.DSL.Expansion.Compute

Compute, reduction, and shape-view expansion helpers.
-/

import VeriTile.Triton.DSL.Expansion.Common
import VeriTile.Triton.DSL.Expansion.PythonIndex
import VeriTile.Triton.Core.SignedCast

namespace VeriTile.Triton.TileShape

/-- Source coordinate of lane `j` in pair `i` of a reversed vector. -/
def flipPairIndex (n : Nat) (idx : TileIndex [n / 2, 2]) : TileIndex [n] :=
  flipIndex [n] ⟨0, by simp⟩ (⟨2 * idx.1.val + idx.2.1.val, by
    have hi := idx.1.isLt
    have hj := idx.2.1.isLt
    omega⟩, ())

end VeriTile.Triton.TileShape

open Lean

namespace VeriTile.Triton.DSL

def ensureComputeArithComposable (ctx : String) (e : EOut) : MacroM Unit := do
  if let `(Op.posInf) := e.term then return
  match e.computeTerm, e.computeDType? with
  | some _, some .fp32 | some _, some .real => pure ()
  | some ce, _ =>
      match ce with
      | `(ComputeExpr.alg $_) => pure ()
      | _ => Macro.throwError (ctx ++ ": assign this operand to a variable first; the DSL does not read it inside another expression")
  | none, _ => pure ()

private partial def replaceFloatingOperands (a aa b bb raw : Syntax) : Syntax :=
  if raw == a then aa else if raw == b then bb else
  match raw with
  | .node info kind args => .node info kind (args.map (replaceFloatingOperands a aa b bb))
  | other => other

def floatingComputeArith? (ctx : String) (algTerm : TSyntax `term) (a b : EOut) :
    MacroM (Option (TSyntax `term) × Option DInfo) := do
  let precision := if a.computeDType? == some .real || b.computeDType? == some .real
    then some DInfo.real else a.computeDType?.orElse (fun _ => b.computeDType?)
  if precision.isNone && a.computeTerm.isNone && b.computeTerm.isNone then
    return (none, none)
  let operand (e : EOut) : MacroM (TSyntax `term) := do
    match e.dtype with
    | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => e.scopedFloatingTerm
    | _ => pure e.term
  let aa ← operand a
  let bb ← operand b
  let raw := replaceFloatingOperands a.term.raw aa.raw b.term.raw bb.raw algTerm.raw
  let fp : TSyntax `term := ⟨raw⟩
  match precision with
  | some .fp32 => return (some (← fp32ComputeExpr fp), some .fp32)
  | some .real => return (some (← fp64ComputeExpr fp), some .real)
  | none => return (some (← `(ComputeExpr.alg $fp)), none)
  | _ => Macro.throwError (ctx ++ ": unsupported floating compute precision")

/-- The result of an operation that only moves, selects or accumulates the
elements of one floating operand. It keeps the operand's precision: Triton
computes it, and everything later computed from it, in the operand's type. -/
def keepFloatingPrecision (ctx : String) (term : TSyntax `term) (e : EOut)
    (dtype : DInfo) (shape : SInfo) : MacroM EOut := do
  if dtype == .real then
    let (computeTerm?, computeDType?) ← floatingComputeArith? ctx term e e
    pure ⟨term, dtype, shape, computeTerm?, computeDType?⟩
  else
    pure ⟨term, dtype, shape, none, none⟩

/-- The value of `e` at `shape`, to which it broadcasts or whose lengths are its
own written differently. -/
def valueAtShape (ctx : String) (e : EOut) (shape : SInfo) : MacroM EOut := do
  if e.shape.eq shape then return e
  keepFloatingPrecision ctx (← coerceShape e.term e.shape shape ctx) e e.dtype shape

def ensureComputeCmpComposable (ctx : String) (e : EOut) : MacroM Unit := do
  if let `(Op.posInf) := e.term then return
  match e.computeTerm, e.computeDType? with
  | some _, some .fp32 | some _, some .real => pure ()
  | some ce, _ =>
      match ce with
      | `(ComputeExpr.alg $_) => pure ()
      | _ => Macro.throwError (ctx ++ ": assign this operand to a variable first; the DSL does not read it inside another expression")
  | none, _ => pure ()

-- Recognize source literals rather than inspecting an expanded subtraction:
-- runtime negation and explicit casts must retain their own execution steps.
private partial def floatingLiteralValue? (e : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `term)) := do
  match e with
  | `(tritonExpr| $n:num) => return some (← `(($n : ℝ)))
  | `(tritonExpr| $n:scientific) =>
      checkLiteralThroughDouble e n
      return some (← `(($n : ℝ)))
  | `(tritonExpr| ($inner:tritonExpr)) => floatingLiteralValue? inner
  | `(tritonExpr| -$inner:tritonExpr) =>
      match ← floatingLiteralValue? inner with
      | some value => return some (← `(-$value))
      | none => return none
  | _ => return none

private def foldTypedFloatingLiteral (other : EOut) (source : TSyntax `tritonExpr)
    (e : EOut) : MacroM EOut := do
  let typed := other.computeDType?.isSome || match other.dtype with
    | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 => Bool.true
    | _ => Bool.false
  unless typed do return e
  match ← floatingLiteralValue? source with
  | some value => return ⟨← `(Op.const $value), .real, SInfo.scalar, none, none⟩
  | none => return e

/-- A constexpr floating scalar does not promote a half/bfloat16 tensor: Triton
materialises the Python scalar at the tensor operand's dtype. This holds for
every operator that type-checks two value operands together (arithmetic,
comparison, `tl.maximum`/`tl.minimum`, and the branches of `tl.where`), and
for the infinity literal as much as for a finite one.
Only literal syntax is retargeted: a loaded scalar or an explicit cast remains
an independently typed operand. Division promotes half operands to fp32. -/
def scalarLiteralAt (dtype : DInfo) (e : EOut) : MacroM EOut := do
  if e.computeDType?.isSome then return e
  unless dtype == .fp32 || dtype == .fp16 || dtype == .bf16 ||
      dtype == .f8e4 || dtype == .f8e5 do return e
  match e.term with
  | `(Op.const $value) =>
      let proof ← dtype.floatProof
      -- A value that is not written out: fp32 first, then the tensor's type,
      -- as Triton materialises a Python float.
      if dtype != .fp32 && (literalRational? value).isNone then
        return { e with
          term := ← `(Op.castFloat FloatDType.fp32 $proof (Op.constFloat FloatDType.fp32 $value)),
          dtype := dtype }
      let value ← narrowLiteralValue dtype value
      return { e with term := ← `(Op.constFloat $proof $value), dtype := dtype }
  | `(Op.negInf) | `(Op.posInf) | `(Op.nan) => coerceFloatOperand dtype e
  | _ =>
      -- A Python float from a `tl.static_range` index is already the fp32
      -- constant; a narrow tensor's type follows that fp32 step.
      if let some d := pythonDoubleMarker? e.term then
        let fp32 ← pythonDoubleFP32 d
        if dtype == .fp32 then return { e with term := fp32, dtype := dtype }
        let proof ← dtype.floatProof
        return { e with term := ← `(Op.castFloat FloatDType.fp32 $proof $fp32), dtype := dtype }
      return e

/-- Integer source literals inherit an integer operand's carrier. Scientific
literals and explicitly converted values keep their own floating dispatch. -/
partial def literalInIntegerContext (other : DInfo) (literalSyntax : TSyntax `tritonExpr)
    (fallback : EOut) : MacroM EOut := do
  let signed := other == .int || other == .int8 || other == .int32
  unless fallback.dtype == .real && (signed || other == .nat) do return fallback
  match literalSyntax with
  | `(tritonExpr| ($inner:tritonExpr)) => literalInIntegerContext other inner fallback
  | `(tritonExpr| $n:num) =>
    if signed then
      unless n.getNat < 2^63 do Macro.throwErrorAt literalSyntax "integer arithmetic literal exceeds signed-64 range"
      return ⟨← `(Op.constInt $n),.int,SInfo.scalar,none,none⟩
    return ⟨← `(Op.constNat $n),.nat,SInfo.scalar,none,none⟩
  | `(tritonExpr| -$n:num) =>
    -- Beside a value on the natural carrier (an int32 or int64 known to be
    -- nonnegative) a negative Python integer is a signed integer, and the
    -- operation is signed integer arithmetic, as in Triton.
    unless n.getNat ≤ 2^63 do Macro.throwErrorAt literalSyntax "integer arithmetic literal exceeds signed-64 range"
    return ⟨← `(Op.constInt (-($n : Int))),.int,SInfo.scalar,none,none⟩
  | _ => return fallback

/-- A written Python float, through parentheses and a sign. -/
partial def pythonFloatLiteral : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($inner:tritonExpr)) => pythonFloatLiteral inner
  | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) => Bool.true
  | _ => Bool.false

/-- An integer value beside a Python float or an fp32 value in a comparison,
`tl.maximum`, `tl.minimum` or `tl.where`: Triton converts the integer to fp32
and the operation is an fp32 one. -/
def integerBesideFP32 (env : Env) (integerStx : TSyntax `tritonExpr) (integer : EOut)
    (otherStx : TSyntax `tritonExpr) (other : EOut) : MacroM Bool := do
  unless (integer.dtype == .nat || integer.dtype == .int || integer.dtype == .int32 ||
      integer.dtype == .int8) &&
    (other.dtype == .fp32 || other.dtype == .real &&
      (pythonFloatLiteral otherStx || (namedPythonFloat? otherStx).isSome ||
        other.computeDType? == some .fp32 || (env.oneTypeOf? otherStx) matches some (.tensor .fp32))) do return Bool.false
  -- A Lean value written `$(c)` takes its type from the other operand.
  match integerStx with
  | `(tritonExpr| $(($_:term : Int))) => return Bool.true
  | _ => return (← expandLeanAntiquoteAs? .real integerStx).isNone

/-- A negative Python integer literal, through parentheses. -/
partial def negativeIntegerLiteral : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($inner:tritonExpr)) => negativeIntegerLiteral inner
  | `(tritonExpr| -$_:num) => Bool.true
  | _ => Bool.false

/-- Beside a nonnegative integer value, a negative Python integer is a signed
integer, so a comparison or `tl.maximum`/`tl.minimum` with it is signed. -/
def negativeLiteralBesideNatural (other : EOut) (stx : TSyntax `tritonExpr) (e : EOut) :
    MacroM EOut := do
  if other.dtype == .nat && negativeIntegerLiteral stx then literalInIntegerContext .nat stx e
  else pure e

/-- The magnitude of a negative integer literal, through parentheses. -/
partial def negativeIntegerMagnitude? : TSyntax `tritonExpr → Option Nat
  | `(tritonExpr| ($inner:tritonExpr)) => negativeIntegerMagnitude? inner
  | `(tritonExpr| -$n:num) => some n.getNat
  | _ => none

/-- In a comparison, `tl.maximum` or `tl.minimum` beside a uint32 or uint64
value, Triton converts a negative Python integer to that type: `-n` is
`2^width - n`. Beside uint8 or uint16 both sides become int32 and the
integer keeps its value. -/
def negativeLiteralBesideUnsigned (env : Env) (otherStx : TSyntax `tritonExpr) (other : EOut)
    (stx : TSyntax `tritonExpr) (e : EOut) : MacroM EOut := do
  unless other.dtype == .nat do return e
  let some width := (unsignedWidth? env otherStx).filter (· ≥ 32) | return e
  match negativeIntegerMagnitude? stx with
  | some n =>
      unless n ≤ 2^31 do
        Macro.throwErrorAt stx ("integer literal beside a uint" ++ toString width ++ " value is outside the 32-bit range")
      let wrapped := Syntax.mkNumLit (toString (2 ^ width - n))
      return ⟨← `(Op.constNat $wrapped), .nat, SInfo.scalar, none, none⟩
  | none => return e

/-- One operand of Python arithmetic over the index of a kept `tl.static_range`
loop: its double-precision term, whether it is a float, and whether it depends
on the index. -/
partial def pythonOperand? (env : Env) : TSyntax `tritonExpr → EOut → Option (TSyntax `term × Bool × Bool)
  | `(tritonExpr| ($inner:tritonExpr)), e => pythonOperand? env inner e
  | stx, e =>
    if e.computeDType?.isSome then none else
    match pythonDoubleMarker? e.term with
    | some d => some (d, Bool.true, Bool.true)
    | none =>
      match stx with
      | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) =>
          match e.term with
          | `(Op.const $_) => some (e.term, Bool.true, Bool.false)
          | _ => none
      | `(tritonExpr| $_:num) | `(tritonExpr| -$_:num) =>
          match e.term with
          | `(Op.const $_) => some (e.term, Bool.false, Bool.false)
          | _ => none
      | _ =>
          let index := pythonExpression env stx
          let named := namedPythonInteger env stx && (namedConstant? stx).isSome
          if !index && !named then none
          else if e.dtype == .nat then some (Syntax.mkApp (mkCIdent ``Op.natToReal) #[e.term], Bool.false, index)
          else if e.dtype == .int then some (Syntax.mkApp (mkCIdent ``Op.intToReal) #[e.term], Bool.false, index)
          else none
where
  /-- A constexpr name of the kernel. -/
  namedConstant? : TSyntax `tritonExpr → Option Unit
    | `(tritonExpr| $i:ident) => if env.integerConstants.contains i.getId.toString then some () else none
    | `(tritonExpr| $(($_:ident : Int))) => some ()
    | _ => none

def pythonIndexArith (env : Env) (op : TSyntax `term) (a : TSyntax `tritonExpr) (a' : EOut)
    (b : TSyntax `tritonExpr) (b' : EOut) : MacroM (Option EOut) := do
  let some (da, floatA, indexA) := pythonOperand? env a a' | return none
  let some (db, floatB, indexB) := pythonOperand? env b b' | return none
  let division := match op with | `(Op.div) => Bool.true | _ => Bool.false
  unless (indexA || indexB) && (floatA || floatB || division) do return none
  return some (← pythonDoubleOut (← `($op NumericDType.real Broadcast.nil $da $db)))

/-- Whether `stx` is a runtime integer value in Triton rather than a Python
number: a variable the kernel binds (an assigned integer literal is an int32
tensor), an integer argument of a call, a load, a program id, a conversion,
arithmetic with such a value, or any expression whose type is an integer type
of Triton, such as `tl.minimum(i, 3)` and `tl.where(c, 2, 3)`.
A literal, a name the kernel does not bind (a constexpr), the index of a
`tl.static_range` loop, and arithmetic on these are Python numbers.
Parentheses do not change the classification. Any other form is not taken to
be a tensor. -/
partial def integerTensorSyntax (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($inner:tritonExpr)) => integerTensorSyntax env inner
  | `(tritonExpr| $i:ident) =>
      let name := i.getId.toString
      env.any (fun entry => entry.1 == name) && !envIsPythonIndex env name &&
        (envPythonInteger? env name).isNone
  | `(tritonExpr| -$e:tritonExpr) => integerTensorSyntax env e
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => integerTensorSyntax env a || integerTensorSyntax env b
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => integerTensorSyntax env a || integerTensorSyntax env b
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => integerTensorSyntax env a || integerTensorSyntax env b
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => integerTensorSyntax env a || integerTensorSyntax env b
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => integerTensorSyntax env a || integerTensorSyntax env b
  | stx =>
      -- Every spelling of a load, a program id and a conversion.
      let raw := stx.raw
      (integerType? env stx matches some (.tensor _ _)) || (declaredCallWidth? stx).isSome || (raw.getNumArgs ≥ 1 && raw[0].isAtom &&
        ["tl.load(", "tl.program_id(", "tl.program_id(axis=", "tl.num_programs(",
          "tl.num_programs(axis=", "tl.cast("].contains raw[0].getAtomVal.trimAscii.toString) ||
      raw.getArgs.any (fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "to")

/-- Whether `stx` names a variable assigned an integer literal in the int32
range, possibly in parentheses. -/
partial def int32LiteralVariable (env : Env) : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($inner:tritonExpr)) => int32LiteralVariable env inner
  | `(tritonExpr| $i:ident) =>
      match envIntegerLiteralValue? env i.getId.toString with
      | some v => -2^31 ≤ v && v < 2^31
      | none => Bool.false
  | _ => Bool.false

/-- A bf16 or fp16 tensor beside an integer tensor, as Triton 3.7.1 types
it. With bf16 both operands are converted to fp32. With fp16 the integer is
converted to fp16, except in a true division or remainder, where both are
converted to fp32. An integer tensor is a value with a shape or a
zero-dimensional runtime integer (`integerTensorSyntax`): `h * a` after
`a = 3`, `h * (a)`, `h * tl.load(I)` and `h * tl.program_id(0)` are fp32
products of a bf16 `h`. A literal, a named constant or a `tl.static_range`
index is a Python number and follows the literal rules: `h * 3`,
`h * (1 + 2)` and `h * C` stay bf16. The rule is symmetric in the operands.
Returns the rewritten operands, or `none` when the rule does not apply. -/
def narrowBesideIntegerTensor (env : Env) (a b : TSyntax `tritonExpr) (a' b' : EOut)
    (division : Bool) : MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
  let integerTensor (stx : TSyntax `tritonExpr) (e : EOut) : Bool :=
    [DInfo.int, .int8, .int32, .nat].contains e.dtype &&
      ((match e.shape with | .dims [] => Bool.false | _ => Bool.true) ||
        integerTensorSyntax env stx)
  let narrow (e : EOut) : Bool := e.dtype == .bf16 || e.dtype == .fp16
  let toFP32 (f : EOut) : Bool := f.dtype == .bf16 || division
  -- A variable assigned an integer literal in the int32 range is an int32
  -- tensor in Triton (`sitofp i32 to f16` beside fp16), although the DSL
  -- keeps it in the integer channel without a width; the conversion names
  -- the width. Integer arithmetic has no known width and is not converted.
  let toFP16 (stx : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
    if int32LiteralVariable env stx then `(tritonExpr| (tl.cast($stx:tritonExpr, tl.int32)).to(tl.float16))
    else `(tritonExpr| ($stx:tritonExpr).to(tl.float16))
  if narrow a' && integerTensor b b' then
    if toFP32 a' then
      return some (← `(tritonExpr| ($a:tritonExpr).to(tl.float32)), ← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
    return some (a, ← toFP16 b)
  if narrow b' && integerTensor a a' then
    if toFP32 b' then
      return some (← `(tritonExpr| ($a:tritonExpr).to(tl.float32)), ← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
    return some (← toFP16 a, b)
  return none

/-- The result `out` of `+`, `-` or `*` (`op`), written `stx`, as a value of its
Triton type: checked or wrapped at the width of an integer. `minuend` is the
shape of the first operand. -/
def arithResult (env : Env) (op : TSyntax `term) (stx : TSyntax `tritonExpr) (minuend : SInfo)
    (out : EOut) : MacroM EOut := do
  let difference := match op with | `(Op.sub) => Bool.true | _ => Bool.false
  if let some width := arithUnsignedWidth? env stx then
    let ctx := "uint" ++ toString width ++ " arithmetic"
    return ← if difference then wrapUnsignedSub width ctx minuend out else wrapUnsigned width ctx out
  if difference then
    -- A difference on the natural carrier lies in the type when it
    -- exists; a signed one is checked.
    if storageCarrier out.dtype == .int then return ← signedFit env "integer -" stx out
    return ← signedNaturalDifference env "integer -" stx out
  signedNaturalArith env (match op with | `(Op.mul) => "integer *" | _ => "integer +") stx out

/-- `+`, `-`, `*` or `/` of two expanded operands. -/
partial def expandArith (expandExpr : ExprExpander) (env : Env) (ctx : String) (op : TSyntax `term)
    (x y : Operand) : MacroM EOut := do
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  let again (a2 b2 : TSyntax `tritonExpr) : MacroM EOut := do
    expandArith expandExpr env ctx op (← x.rewrite expandExpr env a2) (← y.rewrite expandExpr env b2)
  let trueDivision := match op with | `(Op.div) => Bool.true | _ => Bool.false
  if let some (a2, b2) ← narrowBesideIntegerTensor env a b a' b' trueDivision then
    return ← again a2 b2
  -- Triton 3.7.1 arithmetic on Bool (i1) tensors. Two Bool operands are
  -- added and subtracted in one bit, which is exclusive or. A Bool beside
  -- another type is converted to it: 1 for true, 0 for false.
  if a'.dtype == .bool || b'.dtype == .bool then
    let oneBit := match op with | `(Op.add) | `(Op.sub) => Bool.true | _ => Bool.false
    if a'.dtype == .bool && b'.dtype == .bool && oneBit then
      if compileTimeConstant env a && compileTimeConstant env b then
        Macro.throwErrorAt a (ctx ++ ": the DSL does not add two Bools that are Python constants, whose sum is the integer 0, 1 or 2; write the integer")
      return ← expandExpr env (← `(tritonExpr| (($a) & (not ($b))) | ((not ($a)) & ($b))))
    -- Beside a value of an unsigned type the Bool becomes that type.
    let unsignedType (width : Nat) : MacroM (TSyntax `tritonDType) :=
      if width == 8 then `(tritonDType| tl.uint8) else if width == 16 then `(tritonDType| tl.uint16)
      else if width == 32 then `(tritonDType| tl.uint32) else `(tritonDType| tl.uint64)
    if a'.dtype == .bool then
      if let some width := unsignedWidth? env b then
        let target ← unsignedType width
        let whole ← match op with
          | `(Op.add) => `(tritonExpr| ($a).to($target:tritonDType) + $b)
          | `(Op.sub) => `(tritonExpr| ($a).to($target:tritonDType) - $b)
          | `(Op.mul) => `(tritonExpr| ($a).to($target:tritonDType) * $b)
          | _ => Macro.throwError (ctx ++ ": a Bool value beside an unsigned value in a division is not modeled; convert the Bool explicitly")
        return ← arithResult env op whole a'.shape (← again (← `(tritonExpr| ($a).to($target:tritonDType))) b)
    if b'.dtype == .bool then
      if let some width := unsignedWidth? env a then
        let target ← unsignedType width
        let whole ← match op with
          | `(Op.add) => `(tritonExpr| $a + ($b).to($target:tritonDType))
          | `(Op.sub) => `(tritonExpr| $a - ($b).to($target:tritonDType))
          | `(Op.mul) => `(tritonExpr| $a * ($b).to($target:tritonDType))
          | _ => Macro.throwError (ctx ++ ": a Bool value beside an unsigned value in a division is not modeled; convert the Bool explicitly")
        return ← arithResult env op whole a'.shape (← again a (← `(tritonExpr| ($b).to($target:tritonDType))))
    -- Beside a Python float the Bool becomes fp32 and the arithmetic is fp32.
    let rec pythonFloat : TSyntax `tritonExpr → Bool
      | `(tritonExpr| ($inner:tritonExpr)) => pythonFloat inner
      | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) => Bool.true
      | _ => Bool.false
    -- True division converts both operands to fp32.
    let division := match op with | `(Op.div) => Bool.true | _ => Bool.false
    let convert (value other : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
      if division || pythonFloat other then `(tritonExpr| ($value).to(tl.int32).to(tl.float32))
      else `(tritonExpr| ($value).to(tl.int32))
    let a2 ← if a'.dtype == .bool then convert a b else pure a
    let b2 ← if b'.dtype == .bool then convert b a else pure b
    return ← again a2 b2
  let a' ← antiquoteBesideNarrow b' a a'
  let b' ← antiquoteBesideNarrow a' b b'
  -- The index of a `tl.static_range` loop, and Python arithmetic on it, is a Python integer,
  -- which Triton converts to the type of a narrow float beside it.
  let narrow (e : EOut) : Bool := e.dtype == .fp16 || e.dtype == .bf16
  let index (stx : TSyntax `tritonExpr) (e : EOut) : Bool :=
    (e.dtype == .nat || e.dtype == .int) && certainPythonInteger env stx
  let atType (stx : TSyntax `tritonExpr) (beside : EOut) : MacroM (TSyntax `tritonExpr) :=
    if beside.dtype == .fp16 then `(tritonExpr| tl.cast($stx, tl.float16)) else `(tritonExpr| tl.cast($stx, tl.bfloat16))
  if narrow a' && index b b' then return ← again a (← atType b a')
  if narrow b' && index a a' then return ← again (← atType a b') b
  let a' ← pythonDoubleBeside64 b' a'
  let b' ← pythonDoubleBeside64 a' b'
  -- A `tl.static_range` index is a Python integer. Its arithmetic with a
  -- Python float, and its true division, are Python double arithmetic.
  if let some out ← pythonIndexArith env op a a' b b' then return out
  -- An integer tensor beside a Python float: Triton converts the tensor to
  -- fp32 and the result is fp32. A scalar natural may be a Python constant,
  -- whose product with a float is a Python float, and keeps the exact reading.
  let rec floatLiteral : TSyntax `tritonExpr → Bool
    | `(tritonExpr| ($inner:tritonExpr)) => floatLiteral inner
    | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) => Bool.true
    | _ => Bool.false
  -- A scalar register of a signed integer type is a loaded or computed
  -- tensor as well; loop indices and launch constants are naturals.
  let signedRegister (e : EOut) : Bool :=
    (e.dtype == .int || e.dtype == .int8 || e.dtype == .int32) &&
      (match e.term with | `(Op.ref $_ $_ $_) => Bool.true | _ => Bool.false)
  let integerTensor (e : EOut) : Bool :=
    ((e.dtype == .nat || e.dtype == .int || e.dtype == .int8 || e.dtype == .int32) &&
      !e.shape.eq SInfo.scalar) || signedRegister e
  -- A scalar natural register is either a Python integer (a loop index over
  -- compile-time bounds) or an unsigned tensor (`tl.program_id`). Beside a
  -- Python float the first is double arithmetic and the second fp32 tensor
  -- arithmetic. The two agree when the literal is a dyadic rational, so only
  -- that case is accepted.
  let rec dyadicLiteral : TSyntax `tritonExpr → Option Bool
    | `(tritonExpr| ($inner:tritonExpr)) => dyadicLiteral inner
    | `(tritonExpr| -$x:scientific) | `(tritonExpr| $x:scientific) =>
        let (mantissa, negativeExponent, exponent) := x.getScientific
        if !negativeExponent then some Bool.true
        else
          let denominator := 10 ^ exponent / Nat.gcd mantissa (10 ^ exponent)
          some (denominator.log2 < 64 && 2 ^ denominator.log2 == denominator)
    | _ => none
  let naturalRegister (e : EOut) : Bool :=
    e.dtype == .nat && e.shape.eq SInfo.scalar &&
      (match e.term with | `(Op.ref $_ $_ $_) => Bool.true | _ => Bool.false)
  -- The index of a `range` loop is an int32 tensor in Triton: beside a Python
  -- float it is converted to fp32 and the product is an fp32 product.
  -- A value of an unsigned type is a tensor too: only tensors have one.
  let tensorIndex (stx : TSyntax `tritonExpr) : Bool :=
    (unsignedWidth? env stx).isSome ||
    match stx with
    | `(tritonExpr| $i:ident) => envIsTensorIndex env i.getId.toString
    | _ => Bool.false
  if tensorIndex a && (dyadicLiteral b).isSome then
    return ← again (← `(tritonExpr| ($a:tritonExpr).to(tl.float32))) b
  if tensorIndex b && (dyadicLiteral a).isSome then
    return ← again a (← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
  if (naturalRegister a' && dyadicLiteral b == some Bool.false) ||
      (naturalRegister b' && dyadicLiteral a == some Bool.false) then
    Macro.throwError (ctx ++ ": an unsigned scalar beside a non-dyadic Python float is double arithmetic in Triton when the scalar is a Python integer and fp32 arithmetic when it is a tensor; convert it explicitly with .to(tl.float32) or .to(tl.float64)")
  if integerTensor a' && floatLiteral b then
    return ← again (← `(tritonExpr| ($a:tritonExpr).to(tl.float32))) b
  if integerTensor b' && floatLiteral a then
    return ← again a (← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
  let a' ← foldTypedFloatingLiteral b' a a'
  let b' ← foldTypedFloatingLiteral a' b b'
  let a' ←
    if a'.dtype == .nat && b'.dtype == .real then
      match ← expandLeanAntiquoteAs? .real a with
      | some out => pure out
      | none => pure a'
    else
      pure a'
  let b' ←
    if a'.dtype == .real && b'.dtype == .nat then
      match ← expandLeanAntiquoteAs? .real b with
      | some out => pure out
      | none => pure b'
    else
      pure b'
  -- Antiquotes initially use the natural fallback. Resolve a floating
  -- antiquote before letting an integer literal inherit that fallback.
  let b' ← literalInIntegerContext a'.dtype b b'
  let a' ← literalInIntegerContext b'.dtype a a'
  let isDivision := match op with | `(Op.div) => Bool.true | _ => Bool.false
  let (a', b') ← if isDivision then pure (a', b') else do
    let aa ← scalarLiteralAt b'.dtype a'
    let bb ← scalarLiteralAt a'.dtype b'
    pure (aa, bb)
  if isDivision then rejectSignedUnsignedDivision env ctx a b a' b'
  else if let some (a2, b2) ← convertSignedBesideUnsigned env ctx a b a' b' (minWidth := 8) then
    return ← again a2 b2
  let (a', b') ← coerceNatIntOperands ctx a' b'
  let (a', b') ←
    -- Select division's common type from the original operands. Generic
    -- promotion first would round bf16 through fp16 for mixed half inputs.
    -- Real/fp32 operands already dominate through the ordinary promotion path.
    if isDivision &&
        (a'.dtype == .fp16 || a'.dtype == .bf16 ||
          b'.dtype == .fp16 || b'.dtype == .bf16) &&
        a'.dtype != .real && b'.dtype != .real &&
        a'.dtype != .fp32 && b'.dtype != .fp32 then
      let aa ← coerceFloatOperand .real a'
      let bb ← coerceFloatOperand .real b'
      pure ({ aa with computeDType? := some .fp32 },
        { bb with computeDType? := some .fp32 })
    else coerceRealArithOperands ctx a' b'
  ensureComputeArithComposable ctx a'
  ensureComputeArithComposable ctx b'
  ensureSameDType a'.dtype b'.dtype ctx
  rejectFloat8 ctx a'.dtype
  let np ← a'.dtype.numericProof
  let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
  let algTerm ← `($op $np $bc $a'.term $b'.term)
  let (computeTerm?, computeDType?) ← floatingComputeArith? ctx algTerm a' b'
  pure ⟨algTerm, a'.dtype, outShape, computeTerm?, computeDType?⟩

/-- The selected fp32/fp64 FMA is a distinct compute expression. Every operand
keeps its own expression and load/conversion precision. Unannotated floating
scalars receive the selected source precision. Mixed explicit precisions and
nested FMA composition are rejected until their conversion path is modeled. -/
partial def expandFma (expandExpr : ExprExpander) (env : Env)
    (a b c : TSyntax `tritonExpr) : MacroM EOut := do
  -- Python numbers only: a float is an fp32 tensor and an integer an int32 one, which
  -- becomes fp32 beside it. Triton rejects three integers.
  let isFloat (e : TSyntax `tritonExpr) : Bool := floatConstantSyntax e || (namedPythonFloat? e).isSome
  let operands := [a, b, c].map fun e => (staticValues? env e).getD [e]
  if operands.any (·.all isFloat) &&
      operands.all (·.all fun e => (isFloat e || writtenConstant env e) && !isFloat64Number e) then
    let single (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := `(tritonExpr| tl.cast($e, tl.float32))
    return ← expandFma expandExpr env (← single a) (← single b) (← single c)
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  let c' ← expandExpr env c
  -- Triton 3.7.1 `tl.fma` passes each operand through `to_tensor` before
  -- promotion, so a Python literal is not weakly typed here as it is in
  -- `x * 2.0`: a float literal is an fp32 tensor and an integer literal an
  -- int32 tensor. Beside a bf16 or fp16 operand a float literal makes the
  -- whole FMA fp32; an integer literal makes it fp16 beside fp16 and fp32
  -- beside bf16 (bf16 with an integer computes in fp32).
  let floatLit (stx : TSyntax `tritonExpr) : Bool := floatLiteralSyntax stx
  let intLit (stx : TSyntax `tritonExpr) : Bool := (pythonIntegerLiteralValue? stx).isSome
  let pairs := [(a, a'), (b, b'), (c, c')]
  let tensors := pairs.filter (fun (s, _) => !(floatLit s || intLit s))
  if pairs.any (fun (s, _) => floatLit s || intLit s) &&
      tensors.any (fun (_, e) => e.dtype == .bf16 || e.dtype == .fp16) then
    let hasBF16 := tensors.any (fun (_, e) => e.dtype == .bf16)
    let hasFP16 := tensors.any (fun (_, e) => e.dtype == .fp16)
    let toFP32 ← if pairs.any (fun (s, _) => floatLit s) then pure Bool.true
      else if hasBF16 && hasFP16 then
        Macro.throwError "tl.fma: an integer literal beside both bf16 and fp16 operands: Triton's result type then depends on the operand order; this is not modelled"
      else pure hasBF16
    let target ← if toFP32 then `(tritonDType| tl.float32) else `(tritonDType| tl.float16)
    let convert (stx : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
      if floatLit stx || intLit stx then `(tritonExpr| tl.cast($stx:tritonExpr, $target:tritonDType))
      else pure stx
    return ← expandFma expandExpr env (← convert a) (← convert b) (← convert c)
  -- Three operands of one narrow type: Triton emits one fused operation at
  -- that type (`fma.rn.bf16`), which is the storage-typed FMA node.
  if (a'.dtype == .bf16 || a'.dtype == .fp16) && b'.dtype == a'.dtype && c'.dtype == a'.dtype then
    for value in [a', b', c'] do
      if let some ct := value.computeTerm then
        match ct with
        | `(ComputeExpr.fmaTyped $_ $_ $_ $_ $_ $_) =>
            Macro.throwError "tl.fma: materialize a nested FMA before using it as an operand"
        | _ => pure ()
    let operand (e : EOut) : MacroM (TSyntax `term) :=
      match e.computeTerm with
      | some ct => pure ct
      | none => `(ComputeExpr.alg $e.term)
    let dtype ← a'.dtype.floatProof
    let np ← a'.dtype.numericProof
    let (bcAB, abShape) ← broadcastTerm a'.shape b'.shape "tl.fma multiplicands"
    let (bcC, outShape) ← broadcastTerm abShape c'.shape "tl.fma addend"
    let alg ← `(Op.add $np $bcC (Op.mul $np $bcAB $a'.term $b'.term) $c'.term)
    let av ← operand a'
    let bv ← operand b'
    let cv ← operand c'
    let compute ← `(ComputeExpr.fmaTyped $dtype $bcAB $bcC $av $bv $cv)
    return ⟨alg, a'.dtype, outShape, some compute, none⟩
  -- Operands of different types: Triton converts them to a common type
  -- first. Any fp32 operand makes it fp32; bf16 beside fp16 makes it fp16.
  let narrow (d : DInfo) : Bool := d == .bf16 || d == .fp16
  let fp32Operand (e : EOut) : Bool := e.dtype == .real && e.computeDType? == some .fp32
  let operands := [a', b', c']
  if operands.any (fun e => narrow e.dtype) && operands.all (fun e => narrow e.dtype || fp32Operand e) then
    let target ← if operands.any fp32Operand then `(tritonDType| tl.float32) else `(tritonDType| tl.float16)
    let targetInfo : DInfo := if operands.any fp32Operand then .fp32 else .fp16
    let convert (stx : TSyntax `tritonExpr) (e : EOut) : MacroM (TSyntax `tritonExpr) :=
      if fp32Operand e || e.dtype == targetInfo then pure stx
      else `(tritonExpr| tl.cast($stx:tritonExpr, $target:tritonDType))
    return ← expandFma expandExpr env (← convert a a') (← convert b b') (← convert c c')
  -- An integer or Bool tensor beside an fp32 operand is converted to fp32.
  let integral (d : DInfo) : Bool :=
    d == .nat || d == .int || d == .int32 || d == .int8 || d == .bool
  if operands.any fp32Operand && operands.any (fun e => integral e.dtype) then
    let convert (stx : TSyntax `tritonExpr) (e : EOut) : MacroM (TSyntax `tritonExpr) := do
      if integral e.dtype && (← expandLeanAntiquoteAs? .real stx).isNone then
        `(tritonExpr| ($stx:tritonExpr).to(tl.float32))
      else pure stx
    let (a2, b2, c2) := (← convert a a', ← convert b b', ← convert c c')
    unless a2 == a && b2 == b && c2 == c do
      return ← expandFma expandExpr env a2 b2 c2
  let values := [a', b', c']
  for value in values do
    ensureDType .real value.dtype "tl.fma operand"
    if let some ct := value.computeTerm then
      match ct with
      | `(ComputeExpr.fma $_ $_ $_ $_ $_ $_) =>
          Macro.throwError "tl.fma: materialize a nested FMA before using it as an operand"
      | _ => pure ()
  let precisions := values.filterMap (·.computeDType?)
  let some selected := precisions.head? |
    Macro.throwError "tl.fma: an operand must establish explicit fp32/fp64 precision"
  unless selected == .fp32 || selected == .real do
    Macro.throwError "tl.fma: only explicit fp32/fp64 precision is supported"
  unless precisions.all (· == selected) do
    Macro.throwError "tl.fma: explicitly convert mixed-precision operands before fused arithmetic"
  let precision ← if selected == .fp32 then `(IndexComputePrecision.fp32)
    else `(IndexComputePrecision.fp64)
  let operand (e : EOut) : MacroM (TSyntax `term) := do
    if let some ct := e.computeTerm then
      if e.computeDType?.isSome then return ct
      match ct with
      | `(ComputeExpr.alg $op) =>
          if selected == .fp32 then fp32ComputeExpr op else fp64ComputeExpr op
      | _ => Macro.throwError "tl.fma: unsupported compute operand; materialize it first"
    else if selected == .fp32 then fp32ComputeExpr e.term else fp64ComputeExpr e.term
  let av ← operand a'
  let bv ← operand b'
  let cv ← operand c'
  let (bcAB, abShape) ← broadcastTerm a'.shape b'.shape "tl.fma multiplicands"
  let (bcC, outShape) ← broadcastTerm abShape c'.shape "tl.fma addend"
  let alg ← `(Op.add NumericDType.real $bcC
    (Op.mul NumericDType.real $bcAB $a'.term $b'.term) $c'.term)
  let compute ← `(ComputeExpr.fma $precision $bcAB $bcC $av $bv $cv)
  return ⟨alg, .real, outShape, some compute, some selected⟩

/-- `tl.extra.cuda.libdevice.pow(base, exponent)`: element-wise real power,
lowering to `Op.pow` (`Real.rpow` semantics). Operands are coerced onto the
ℝ channel like the other real math calls (`$(...)` antiquotes reinterpreted
as ℝ, `Nat` lifted via `Op.natToReal`, floats widened via `Op.castFloat`);
shapes broadcast like binary arithmetic, which covers the common
scalar-base × tensor-exponent form (e.g. RoPE's `pow(theta, freqs)`). -/
partial def expandPow (expandExpr : ExprExpander) (env : Env) (ctx : String)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  let a' ←
    if a'.dtype == .nat && b'.dtype == .real then
      match ← expandLeanAntiquoteAs? .real a with
      | some out => pure out
      | none => pure a'
    else
      pure a'
  let b' ←
    if a'.dtype == .real && b'.dtype == .nat then
      match ← expandLeanAntiquoteAs? .real b with
      | some out => pure out
      | none => pure b'
    else
      pure b'
  let (a', b') ← coerceRealArithOperands ctx a' b'
  ensureComputeArithComposable ctx a'
  ensureComputeArithComposable ctx b'
  let aTerm ← realMathTerm (ctx ++ " base") a'
  let bTerm ← realMathTerm (ctx ++ " exponent") b'
  let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
  let algTerm ← `(Op.pow $bc $aTerm $bTerm)
  let (computeTerm?, computeDType?) ← floatingComputeArith? ctx algTerm a' b'
  pure ⟨algTerm, .real, outShape, computeTerm?, computeDType?⟩

/-- Recover an integer literal before generic arithmetic promotion erases its
source dispatch. Native libdevice integer power accepts signed int32 exponents. -/
private partial def powiLiteral? : TSyntax `tritonExpr → Option Int
  | `(tritonExpr| $n:num) => some (Int.ofNat n.getNat)
  | `(tritonExpr| ($e:tritonExpr)) => powiLiteral? e
  | `(tritonExpr| -$e:tritonExpr) => (powiLiteral? e).map Int.neg
  | _ => none

/-- Preserve the separate CUDA integer-power overload, including literal two
and dynamic values read from native int32 storage. Unknown integer widths fail
visibly. Exponent range validation is part of every evaluator. -/
partial def expandLibdevicePow (expandExpr : ExprExpander) (env : Env)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  let ctx := "libdevice.pow"
  -- Triton converts neither operand: a Python float is fp32 and has no
  -- overload beside fp64.
  let double (e : TSyntax `tritonExpr) : MacroM Bool :=
    return (← floatSourceWidth? (← expandExpr env e)) == some 64
  if (floatConstantSyntax a && (← double b)) || (floatConstantSyntax b && (← double a)) then
    Macro.throwError (ctx ++ ": a Python float is fp32 and Triton has no overload of it with an fp64 operand; convert it with tl.cast(x, tl.float64)")
  match powiLiteral? b with
  | some exponent =>
      unless -(2147483648 : Int) ≤ exponent && exponent < 2147483648 do
        Macro.throwError (ctx ++ ": integer exponent must fit the native int32 overload")
      let a' ← expandExpr env a
      unless a'.dtype == .real || a'.dtype == .fp32 do
        Macro.throwError (ctx ++ ": integer-power overload requires an fp32 or fp64 base; cast the source operand explicitly")
      ensureComputeArithComposable ctx a'
      let aTerm ← realMathTerm (ctx ++ " base") a'
      let magnitude := Syntax.mkNumLit (toString exponent.natAbs)
      let n ← if exponent < 0 then `(-($magnitude : Int))
        else `(($magnitude : Int))
      let nTerm ← `(Op.constInt $n)
      let (bc, outShape) ← broadcastTerm a'.shape SInfo.scalar ctx
      let algTerm ← `(Op.libdevicePowi $bc $aTerm $nTerm)
      let (computeTerm?, computeDType?) ← floatingComputeArith? ctx algTerm a' a'
      pure ⟨algTerm, .real, outShape, computeTerm?, computeDType?⟩
  | none =>
      let b' ← expandExpr env b
      if b'.dtype == .int32 then
        let a' ← expandExpr env a
        unless a'.dtype == .real || a'.dtype == .fp32 do
          Macro.throwError (ctx ++ ": integer-power overload requires an fp32 or fp64 base; cast the source operand explicitly")
        ensureComputeArithComposable ctx a'
        ensureAlgorithmOnly ctx b'
        let aTerm ← realMathTerm (ctx ++ " base") a'
        let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
        let algTerm ← `(Op.libdevicePowi $bc $aTerm $b'.term)
        let (computeTerm?, computeDType?) ← floatingComputeArith? ctx algTerm a' a'
        return ⟨algTerm, .real, outShape, computeTerm?, computeDType?⟩
      if b'.dtype == .int || b'.dtype == .int8 || b'.dtype == .nat then
        Macro.throwError (ctx ++ ": the DSL does not model an integer exponent that is known only when the kernel runs; write `.to(tl.float32)` on it")
      let a' ← expandExpr env a
      let nativeFloat (e : EOut) : Option DInfo :=
        e.computeDType?.orElse (fun _ => match e.dtype with
          | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 => some e.dtype
          | _ => none)
      let baseType := nativeFloat a'
      let exponentType := nativeFloat b'
      let unsupported (d : DInfo) := d != .fp32 && d != .real
      if baseType.any unsupported || exponentType.any unsupported ||
          (baseType.isSome && exponentType.isSome && baseType != exponentType) then
        Macro.throwError (ctx ++ ": native floating-power overload requires matching fp32 or fp64 operands; cast the source operands explicitly")
      expandPow expandExpr env ctx a b

/-- Triton 3.7.1 lowers signed `//` and `%` to LLVM `sdiv` and `srem`, which
are undefined for the least value divided by -1 at every width and are not
sanitized. Inside the type that is the one quotient outside it, so the
integer modes check the quotient's range (`FitKind.undefined`); `exec` keeps
the exact result. A remainder is checked through its quotient, which `exec`
compares with itself. A divisor that cannot be -1 (a natural value or a
literal other than -1) needs no check. Python integers keep Python
arithmetic. -/
def definedSignedDivision (env : Env) (ctx : String) (a b : TSyntax `tritonExpr)
    (divisorNatural : Bool) (outShape : SInfo) (quotient result : TSyntax `term)
    (isQuotient : Bool) : MacroM (TSyntax `term) := do
  let otherLiteral := (pythonIntegerLiteralValue? b).any (· ≠ -1)
  if divisorNatural || otherLiteral then return result
  let whole ← `(tritonExpr| $a // $b)
  if pythonIntegerSyntax env whole then return result
  let width := (signedWidthIn env whole).getD 32
  let ty ← intTypeTerm Bool.true width
  if isQuotient then return ← `(Op.intFit ⟨$ty, FitKind.undefined⟩ $result)
  let (same, _) ← broadcastTerm outShape outShape ctx
  `(Op.intRequire (Op.ge ComparableDType.int $same
      (Op.intFit ⟨$ty, FitKind.undefined⟩ $quotient) $quotient) $result)

/-- A source conversion may disappear when both operands already have
the target representation. Keep the tensor check in that case too. -/
private def integralDivisor (env : Env) (ctx : String) (a b : TSyntax `tritonExpr)
    (left right : EOut) : MacroM EOut :=
  if integerTensorSyntax env a || integerTensorSyntax env b then
    requireNonzeroTensorDivisor ctx right
  else requireNonzeroDivisor ctx left right

def expandIntegralArith (env : Env) (ctx : String) (op : TSyntax `term)
    (x y : Operand) : MacroM EOut := do
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  -- A floating `%` is Triton's `frem`; Main lowers the forms it models before
  -- reaching here, so only `//` is rejected as a floating operator.
  unless ctx == "runtime integer remainder" do
    rejectFloatingOperand ctx a'
    rejectFloatingOperand ctx b'
  let b' ← literalInIntegerContext a'.dtype b b'
  let a' ← literalInIntegerContext b'.dtype a a'
  rejectSignedUnsignedDivision env ctx a b a' b'
  let divisorNatural := b'.dtype == .nat
  let (a', b') ← coerceNatIntOperands ctx a' b'
  ensureAlgorithmOnly ctx a'
  ensureAlgorithmOnly ctx b'
  ensureSameDType a'.dtype b'.dtype ctx
  let ip ← a'.dtype.integralProof
  let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
  let dividend := a'.term
  let divisor := b'.term
  let b' ← integralDivisor env ctx a b a' b'
  let result ← `($op $ip $bc $a'.term $b'.term)
  if storageCarrier a'.dtype == .int then
    let isQuotient := match op with | `(Op.tritonDiv) => Bool.true | _ => Bool.false
    let quotient ← `(Op.tritonDiv $ip $bc $dividend $divisor)
    return ⟨← definedSignedDivision env ctx a b divisorNatural outShape quotient result isQuotient,
      a'.dtype,
      outShape, none, none⟩
  pure ⟨result, a'.dtype, outShape, none, none⟩

partial def expandCdiv (expandExpr : ExprExpander) (env : Env)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  if dividesSignedByUnsigned env (← `(tritonExpr| $a + ($b - 1))) b then
    Macro.throwError "tl.cdiv: the library body `(x + (div - 1)) // div` divides a signed by an unsigned integer here, or by a Bool; Triton rejects this. Convert one of them explicitly"
  ensureAlgorithmOnly "tl.cdiv" a'
  ensureAlgorithmOnly "tl.cdiv" b'
  -- With an unsigned tensor the library body `(x + (div - 1)) // div` is
  -- computed in that unsigned type, as the operators are.
  if (unsignedWidthIn env a).isSome || (unsignedWidthIn env b).isSome then
    match pythonIntegerLiteralValue? b with
    | some v =>
        if v ≥ 1 then
          let less : TSyntax `num := ⟨Syntax.mkNumLit (toString (v - 1))⟩
          return ← expandExpr env (← `(tritonExpr| (($a) + $less:num) // $b))
    | none => return ← expandExpr env (← `(tritonExpr| (($a) + (($b) - 1)) // ($b)))
  let b' ← literalInIntegerContext a'.dtype b b'
  let a' ← literalInIntegerContext b'.dtype a a'
  -- A value read from int8 or int32 storage is a signed integer here.
  let a' := a'.forgetStorageWidth
  let b' := b'.forgetStorageWidth
  -- Two Python integers are divided by Python. With an int32 value held as a
  -- natural number the library body is int32 arithmetic, whose sum wraps
  -- past 2^31 - 1, so it is taken on the signed carrier like `+` itself.
  let pythonOnly := pythonIntegerSyntax env a && pythonIntegerSyntax env b
  if a'.dtype == .int || b'.dtype == .int ||
      (a'.dtype == .nat && b'.dtype == .nat && !pythonOnly) then
    let divisorNatural := b'.dtype == .nat
    let a' ← if a'.dtype == .nat then
      pure { a' with term := ← `(Op.castNatToInt $a'.term), dtype := .int }
      else pure a'
    let b' ← if b'.dtype == .nat then
      pure { b' with term := ← `(Op.castNatToInt $b'.term), dtype := .int }
      else pure b'
    ensureDType .int a'.dtype "tl.cdiv signed lhs"
    ensureDType .int b'.dtype "tl.cdiv signed rhs"
    let (subBc, subShape) ← broadcastTerm b'.shape SInfo.scalar "tl.cdiv"
    ensureShape b'.shape subShape "tl.cdiv"
    let (addBc, outShape) ← broadcastTerm a'.shape b'.shape "tl.cdiv"
    let (divBc, divShape) ← broadcastTerm outShape b'.shape "tl.cdiv"
    ensureShape outShape divShape "tl.cdiv"
    -- Triton's standard-library body is (x + (div - 1)) // div.
    -- Both operations are checked for overflow, as plain jit operators.
    let width ← `(tritonExpr| $a + $b)
    -- A constant divisor is a constexpr argument: `div - 1` is Python's.
    let adjusted : EOut := ⟨← `(Op.sub NumericDType.int $subBc $b'.term (Op.constInt 1)), .int, b'.shape, none, none⟩
    -- It meets the dividend's type, which must hold it: Triton rejects the
    -- least value of that type as a divisor. A natural divisor is never it.
    let adjusted ← if pythonIntegerSyntax env b then
        match (if namedPythonInteger env b && !divisorNatural then tensorIntegerType? env a else none) with
        | some (signed, width) => do
            let ty ← intTypeTerm signed width
            pure { adjusted with term := ← `(Op.intFit ⟨$ty, FitKind.undefined⟩ $adjusted.term) }
        | none => pure adjusted
      else signedFit env "tl.cdiv" width adjusted
    let numerator ← signedFit env "tl.cdiv" width
      ⟨← `(Op.add NumericDType.int $addBc $a'.term $adjusted.term), .int, outShape, none, none⟩
    let numerator := numerator.term
    let divisor ← integralDivisor env "tl.cdiv" a b a' b'
    let quotient ← `(Op.tritonDiv IntegralDType.int $divBc $numerator $divisor.term)
    return ⟨← definedSignedDivision env "tl.cdiv" width b divisorNatural outShape quotient
        quotient Bool.true, .int, outShape, none, none⟩
  ensureDType .nat a'.dtype "tl.cdiv lhs"
  ensureDType .nat b'.dtype "tl.cdiv rhs"
  let (addBc, outShape) ← broadcastTerm a'.shape b'.shape "tl.cdiv"
  let (subBc, subShape) ← broadcastTerm outShape SInfo.scalar "tl.cdiv"
  ensureShape outShape subShape "tl.cdiv"
  let (divBc, divShape) ← broadcastTerm outShape b'.shape "tl.cdiv"
  ensureShape outShape divShape "tl.cdiv"
  -- Triton's standard-library body is `(x + (div - 1)) // div`, and the
  -- checked sum is `x + (div - 1)`. For a nonzero natural divisor that is
  -- `x + div - 1`, so the record is on it, not on `x + div`, which can leave
  -- int32 when Triton's sum does not. `div - 1` never leaves int32.
  let numerator ← signedFit env "tl.cdiv" (← `(tritonExpr| $a + $b))
    ⟨← `(Op.sub NumericDType.nat $subBc (Op.add NumericDType.nat $addBc $a'.term $b'.term)
      (Op.constNat 1)), .nat, outShape, none, none⟩
  let divisor ← integralDivisor env "tl.cdiv" a b a' b'
  pure ⟨← `(Op.div NumericDType.nat $divBc $numerator.term $divisor.term), .nat, outShape, none, none⟩

/-- An operand without the parentheses written around it. -/
private partial def withoutParens : TSyntax `tritonExpr → TSyntax `tritonExpr
  | `(tritonExpr| ($e:tritonExpr)) => withoutParens e
  | e => e

partial def expandBoolBin (expandExpr : ExprExpander) (env : Env) (ctx : String) (op : TSyntax `term)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  ensureAlgorithmOnly ctx a'
  ensureAlgorithmOnly ctx b'
  -- A name that nothing in the kernel gives a value.
  for (e, out) in [(a, a'), (b, b')] do
    let name? := match withoutParens e with
      | `(tritonExpr| $name:ident) | `(tritonExpr| $($name:ident)) => some name.getId.eraseMacroScopes.toString
      | _ => none
    if let some name := name? then
      unless out.dtype == .bool || env.any (·.1 == name) do
        Macro.throwErrorAt e s!"{ctx}: `{ErrorText.authorWord name}` is not a variable of the kernel, and a constexpr here must be a Bool"
  ensureDType .bool a'.dtype ctx
  ensureDType .bool b'.dtype ctx
  let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
  pure ⟨← `($op $bc $a'.term $b'.term), .bool, outShape, none, none⟩

/-- `a and b` (`isAnd`) and `a or b`, as `visit_BoolOp` of Triton 3.7.1 reads
them: a compile-time operand decides the result or has no effect on it, and
is the value of the expression when it decides; two tensors must be Bool. -/
partial def expandPythonBool (expandExpr : ExprExpander) (env : Env) (isAnd : Bool)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  let decide (constant : Bool) (value other : TSyntax `tritonExpr) : MacroM EOut := do
    -- The deciding operand is the value; the other one is still read.
    if constant == isAnd then expandExpr env other
    else
      discard <| expandExpr env other
      expandExpr env value
  match literalTruth? a, literalTruth? b with
  | some constant, _ => decide constant a b
  | _, some constant =>
      -- `a` comes first, so a compile-time `a` may already have decided.
      if constant != isAnd && staticConditionSyntax env a then
        if isAnd then expandBoolBin expandExpr env "`and`" (← `(Op.boolAnd)) a b
        else expandBoolBin expandExpr env "`or`" (← `(Op.boolOr)) a b
      else decide constant b a
  | _, _ =>
      if isAnd then expandBoolBin expandExpr env "`and`" (← `(Op.boolAnd)) a b
      else expandBoolBin expandExpr env "`or`" (← `(Op.boolOr)) a b

private def signedStorageWidth? : DInfo → Option Nat
  | .int8 => some 8
  | .int32 => some 32
  | _ => none

/-- Only a source literal known to fit the other operand's retained width is
promoted here. An arbitrary mathematical Int does not acquire a machine width. -/
private def signedBitLiteral (width : Nat) (dtype : DInfo)
    (exprSyntax : TSyntax `tritonExpr) (fallback : EOut) : MacroM EOut := do
  match withoutParens exprSyntax with
  | `(tritonExpr| $n:num) =>
      if n.getNat < 2 ^ (width - 1) then
        pure ⟨← `(Op.constInt $n), dtype, SInfo.scalar, none, none⟩
      else Macro.throwError "signed bitwise literal exceeds retained source width"
  | `(tritonExpr| -$n:num) =>
      if n.getNat ≤ 2 ^ (width - 1) then
        pure ⟨← `(Op.constInt (-($n : Int))), dtype, SInfo.scalar, none, none⟩
      else Macro.throwError "signed bitwise literal exceeds retained source width"
  | _ => pure fallback

private def signedBitOperands (env : Env) (a b : TSyntax `tritonExpr) (aa bb : EOut) :
    MacroM (EOut × EOut) := do
  -- A constexpr integer takes the type of the tensor beside it, which
  -- `fitNamedInteger` checks.
  let named (e : TSyntax `tritonExpr) (dtype : DInfo) (out : EOut) : MacroM EOut := do
    unless namedPythonInteger env e || pythonExpression env e do return out
    match out.dtype with
    | .nat => return { out with term := ← `(Op.castNatToInt $out.term), dtype }
    | .int => return { out with dtype }
    | _ => return out
  let bb ← match signedStorageWidth? aa.dtype with
    | some w => named b aa.dtype (← signedBitLiteral w aa.dtype b bb)
    | none => pure bb
  let aa ← match signedStorageWidth? bb.dtype with
    | some w => named a bb.dtype (← signedBitLiteral w bb.dtype a aa)
    | none => pure aa
  pure (aa, bb)

/-- `&`, `|` and `^` with an int64 operand, or a signed value whose storage
width is not kept in its type. Triton widens both operands to the wider type
and works on the two's-complement bits: the operands are read modulo
`2^width`, combined, and the result read back as signed. A value with no
recorded type is int32, as for the shifts. `none` when neither operand is
such a value. -/
private def signedWideBitwise? (env : Env) (ctx : String) (natOp : TSyntax `term)
    (a b : TSyntax `tritonExpr) (a' b' : EOut) : MacroM (Option EOut) := do
  unless a'.dtype == .int || b'.dtype == .int do return none
  let width := max ((signedWidthIn env a).getD 32)
    ((signedWidthIn env b).getD 32)
  let operand (raw : TSyntax `tritonExpr) (e : EOut) : MacroM (Option EOut) := do
    if e.dtype == .int || e.dtype == .int32 || e.dtype == .int8 then return some e
    let raw := withoutParens raw
    let literal := match raw with
      | `(tritonExpr| $_:num) | `(tritonExpr| -$_:num) => Bool.true
      | _ => Bool.false
    if literal then return some (← signedBitLiteral width .int raw e)
    if e.dtype == .nat then
      return some { e with term := ← `(Op.castNatToInt $e.term), dtype := .int }
    return none
  let some x ← operand a a' | return none
  let some y ← operand b b' | return none
  let widthLit : TSyntax `num := ⟨Syntax.mkNumLit (toString width)⟩
  let (bc, outShape) ← broadcastTerm x.shape y.shape ctx
  return some ⟨← `(Op.unsignedToInt $widthLit ($natOp $bc
    (Op.intToUnsigned $widthLit $x.term) (Op.intToUnsigned $widthLit $y.term))),
    .int, outShape, none, none⟩

/-- Whether a shift count is a literal inside `[0, width)`. -/
def literalShiftCount (width : Nat) (count : EOut) : Bool :=
  let rec literal? (raw : Syntax) (fuel : Nat) : Option Nat :=
    match fuel with
    | 0 => none
    | fuel + 1 =>
        match raw.isNatLit? with
        | some n => some n
        | none =>
            if raw.getKind == ``Lean.Parser.Term.paren ||
                raw.getKind == ``Lean.Parser.Term.typeAscription then literal? raw[1] fuel
            else none
  match count.term with
  | `(Op.constNat $n:term) => (literal? n.raw 8).any (fun value => decide (value < width))
  | _ => Bool.false

/-- An integer as its signed value, for either integer carrier. -/
def integerValue? (e : EOut) : MacroM (Option (TSyntax `term)) := do
  match e.dtype with
  | .nat => return some (← `(Op.castNatToInt $e.term))
  | .int | .int8 | .int32 => return some e.term
  | _ => return none

/-- Triton's shift at the integer type `signed`/`width` of the shifted value, for
a count that is not a literal inside `[0, width)`: a lane whose count is outside
is poison. `none` for a count that is a literal inside. The result has the type
of `value`. -/
def shiftByCount? (ctx : String) (signed : Bool) (width : Nat) (left : Bool)
    (value count : EOut) : MacroM (Option EOut) := do
  if literalShiftCount width count then return none
  let some x ← integerValue? value | return none
  let some n ← integerValue? count | return none
  let type ← intTypeTerm signed width
  let direction := mkIdent (if left then ``Bool.true else ``Bool.false)
  let (bc, shape) ← broadcastTerm value.shape count.shape ctx
  let shifted ← `(Op.shiftIn $type $direction $bc $x $n)
  if value.dtype == .nat then
    return some ⟨← `(Op.castIntToNat $shifted), .nat, shape, none, none⟩
  return some ⟨shifted, value.dtype, shape, none, none⟩

partial def expandNatBitwise (expandExpr : ExprExpander) (env : Env) (ctx : String) (op : TSyntax `term)
    (x y : Operand) (unsignedWidth : Option Nat := none) :
    MacroM EOut := do
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  rejectFloatingOperand ctx a'
  rejectFloatingOperand ctx b'
  if a'.dtype == .bool && b'.dtype == .bool then
    if op matches `(Op.shiftRight) | `(Op.shiftLeft) then
      Macro.throwError (ctx ++ ": the DSL does not model the shift of a Bool by a Bool; convert the value to tl.int32 first")
  -- A signed operand beside an unsigned one. Triton converts it, but
  -- shifts a signed left operand right arithmetically: `s >> u` is the
  -- signed shift, then the conversion.
  if let some (signedFirst, _, _) := signedBesideUnsigned? env a b a' b' (minWidth := 8) then
    if let some (a2, b2) ← convertSignedBesideUnsigned env ctx a b a' b' then
      let right := match op with | `(Op.shiftRight) => Bool.true | _ => Bool.false
      if signedFirst && right then
        let target? : Option Nat := match a2 with
          | `(tritonExpr| tl.cast($_:tritonExpr, $t:tritonDType)) => unsignedDTypeWidth? t
          | _ => none
        let some width := target? |
          Macro.throwError (ctx ++ ": unexpected signed-to-unsigned conversion")
        -- Triton widens the signed value to the width of the result first.
        let shifted ← match ← shiftByCount? ctx Bool.true width Bool.false a' b' with
          | some shifted => pure shifted
          | none =>
              ensureDType .nat b'.dtype (ctx ++ ": the shift count is not an integer")
              let (bc, shape) ← broadcastTerm a'.shape b'.shape ctx
              pure ⟨← `(Op.intShiftRight $bc $a'.term $b'.term), .int, shape, none, none⟩
        let bits := Syntax.mkNumLit (toString width)
        return ⟨← `(Op.intToUnsigned $bits $shifted.term), .nat, shifted.shape, none, none⟩
      return ← expandNatBitwise expandExpr env ctx op (← x.rewrite expandExpr env a2)
        (← y.rewrite expandExpr env b2) unsignedWidth
  ensureAlgorithmOnly ctx a'
  ensureAlgorithmOnly ctx b'
  match op with
  | `(Op.bitXor) | `(Op.bitOr) | `(Op.bitAnd) =>
      if let some out ← signedWideBitwise? env ctx op a b a' b' then return out
  | _ => pure ()
  if let some width := signedStorageWidth? a'.dtype then
    let widthLit : TSyntax `num := ⟨Syntax.mkNumLit (toString width)⟩
    -- A literal shift count is a natural number, not a floating value.
    let shift := match op with | `(Op.shiftRight) | `(Op.shiftLeft) => Bool.true | _ => Bool.false
    let b' ← if shift then literalInIntegerContext .nat b b' else pure b'
    -- Triton widens the shifted value to the count's type first, so a
    -- wider count gives a wider result than the one written here.
    if shift then
      if let some countWidth := signedWidthIn env b then
        if countWidth > width && !pythonIntegerSyntax env b then
          Macro.throwError
            (ctx ++ ": the shift count is a wider integer than the shifted value; Triton widens the value to the count's type first. Convert one of them explicitly")
    if shift then
      let left := match op with | `(Op.shiftLeft) => Bool.true | _ => Bool.false
      if let some out ← shiftByCount? ctx Bool.true width left a' b' then return out
    match op with
    | `(Op.shiftRight) =>
        ensureDType .nat b'.dtype (ctx ++ ": the shift count")
        let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
        return ⟨← `(Op.intShiftRight $bc $a'.term $b'.term), a'.dtype, outShape, none, none⟩
    | `(Op.shiftLeft) =>
        ensureDType .nat b'.dtype (ctx ++ ": the shift count")
        let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
        let rhsShape ← b'.shape.term
        let pow ← `(Op.castNatToInt (Op.shiftLeft (IntegerExpr.sameShape $rhsShape)
          (Op.full $rhsShape (Op.constNat 1)) $b'.term))
        return ⟨← `(Op.intToSigned $widthLit (Op.mul NumericDType.int $bc $a'.term $pow)),
          a'.dtype, outShape, none, none⟩
    | `(Op.bitXor) | `(Op.bitOr) | `(Op.bitAnd) =>
        let (a', b') ← signedBitOperands env a b a' b'
        let some bw := signedStorageWidth? b'.dtype |
          Macro.throwError s!"{ctx}: {a'.dtype.shown} does not combine with {b'.dtype.shown}"
        let width := max width bw
        let widthLit : TSyntax `num := ⟨Syntax.mkNumLit (toString width)⟩
        let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
        return ⟨← `(Op.unsignedToInt $widthLit ($op $bc
          (Op.intToUnsigned $widthLit $a'.term) (Op.intToUnsigned $widthLit $b'.term))),
          (if width == 32 then .int32 else .int8), outShape, none, none⟩
    | _ => Macro.throwError (ctx ++ ": unsupported signed bitwise operation")
  -- Bare Python integer literals inherit the natural bitwise channel; they
  -- are not floating values. Fixed-width signed operands were handled above.
  let a' ← literalInIntegerContext .nat a a'
  let b' ← literalInIntegerContext .nat b b'
  ensureDType .nat a'.dtype ctx
  ensureDType .nat b'.dtype ctx
  if let some width := unsignedWidth then
    let left? : Option Bool := match op with
      | `(Op.shiftLeft) => some Bool.true
      | `(Op.shiftRight) => some Bool.false
      | _ => none
    if let some left := left? then
      if let some out ← shiftByCount? ctx Bool.false width left a' b' then return out
  let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
  pure ⟨← `($op $bc $a'.term $b'.term), .nat, outShape, none, none⟩

partial def expandBoolOrNatBitwise (expandExpr : ExprExpander) (env : Env) (ctx : String)
    (boolOp natOp : TSyntax `term) (x y : Operand) : MacroM EOut := do
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  rejectFloatingOperand ctx a'
  rejectFloatingOperand ctx b'
  if let some (a2, b2) ← convertSignedBesideUnsigned env ctx a b a' b' (minWidth := 8) then
    return ← expandBoolOrNatBitwise expandExpr env ctx boolOp natOp (← x.rewrite expandExpr env a2)
      (← y.rewrite expandExpr env b2)
  ensureAlgorithmOnly ctx a'
  ensureAlgorithmOnly ctx b'
  if let some out ← signedWideBitwise? env ctx natOp a b a' b' then return out
  let (a', b') ← signedBitOperands env a b a' b'
  if let some aw := signedStorageWidth? a'.dtype then
    let some bw := signedStorageWidth? b'.dtype |
      Macro.throwError s!"{ctx}: {a'.dtype.shown} does not combine with {b'.dtype.shown}"
    let width := max aw bw
    let widthLit : TSyntax `num := ⟨Syntax.mkNumLit (toString width)⟩
    let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
    return ⟨← `(Op.unsignedToInt $widthLit ($natOp $bc
      (Op.intToUnsigned $widthLit $a'.term) (Op.intToUnsigned $widthLit $b'.term))),
      (if width == 32 then .int32 else .int8), outShape, none, none⟩
  let (a',b') ← if a'.dtype == .nat || b'.dtype == .nat then do
      pure (← literalInIntegerContext .nat a a',← literalInIntegerContext .nat b b')
    else pure (a',b')
  ensureSameDType a'.dtype b'.dtype ctx
  let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
  match a'.dtype with
  | .bool => pure ⟨← `($boolOp $bc $a'.term $b'.term), .bool, outShape, none, none⟩
  | .nat => pure ⟨← `($natOp $bc $a'.term $b'.term), .nat, outShape, none, none⟩
  | _ =>
      Macro.throwError
        (ctx ++ ": only Bool logical ops and Nat bitwise ops are modeled; signed integer bitwise ops require fixed-width integer semantics")

partial def expandBoolMaskMul? (expandExpr : ExprExpander) (env : Env)
    (x y : Operand) : MacroM (Option EOut) := do
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  let rec floatLiteral : TSyntax `tritonExpr → Bool
    | `(tritonExpr| ($inner:tritonExpr)) => floatLiteral inner
    | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific) => Bool.true
    | _ => Bool.false
  let mk (cond val : EOut) (valSyntax : TSyntax `tritonExpr) : MacroM EOut := do
    -- A Python float beside a Bool tensor is an fp32 constant in Triton, and
    -- the product is fp32.
    let val : EOut := if val.computeDType?.isNone && val.dtype == .real && floatLiteral valSyntax
      then { val with computeDType? := some .fp32 } else val
    ensureDType .bool cond.dtype "bool mask multiplication condition"
    ensureComputeArithComposable "bool mask multiplication" val
    ensureDType .real val.dtype "bool mask multiplication value"
    let (_, outShape) ← broadcastTerm cond.shape val.shape "bool mask multiplication"
    let condTerm ← coerceShape cond.term cond.shape outShape "bool mask multiplication condition"
    let valTerm ← coerceShape val.term val.shape outShape "bool mask multiplication value"
    let zeroTerm ← coerceShape (← `(Op.const 0)) SInfo.scalar outShape
      "bool mask multiplication zero"
    let algTerm ← `(Op.where $condTerm $valTerm $zeroTerm)
    let computeTerm? ←
      match val.computeDType? with
      | some .fp32 => pure (some (← fp32ComputeExpr algTerm))
      | some .real => pure (some (← fp64ComputeExpr algTerm))
      | some _ =>
          Macro.throwError "bool mask multiplication: only fp32 compute annotations are supported"
      | none => pure none
    pure ⟨algTerm, .real, outShape, computeTerm?, val.computeDType?⟩
  -- A Bool tensor times a Python integer is an int32 tensor in Triton.
  let rec intLiteral : TSyntax `tritonExpr → MacroM (Option (TSyntax `term))
    | `(tritonExpr| ($inner:tritonExpr)) => intLiteral inner
    | `(tritonExpr| $n:num) => do return some (← `(Op.constInt $n))
    | `(tritonExpr| -$n:num) => do return some (← `(Op.constInt (-($n : Int))))
    | _ => pure none
  let mkInt (cond : EOut) (value : TSyntax `term) : MacroM EOut := do
    let valTerm ← coerceShape value SInfo.scalar cond.shape "bool mask multiplication value"
    let zeroTerm ← coerceShape (← `(Op.constInt 0)) SInfo.scalar cond.shape
      "bool mask multiplication zero"
    pure ⟨← `(Op.where $cond.term $valTerm $zeroTerm), .int, cond.shape, none, none⟩
  if a'.dtype == .bool && b'.computeDType?.isNone then
    if let some value ← intLiteral b then return some (← mkInt a' value)
  if b'.dtype == .bool && a'.computeDType?.isNone then
    if let some value ← intLiteral a then return some (← mkInt b' value)
  -- Triton 3.7.1 converts the Bool tensor to the other operand's type and
  -- multiplies: a false mask times an infinity or a NaN is NaN, and times a
  -- negative number is -0. Two Bool tensors multiply in one bit, which is
  -- conjunction.
  match a'.dtype, b'.dtype with
  | .bool, .bool =>
      pure (some (← expandBoolOrNatBitwise expandExpr env "`&`" (← `(Op.boolAnd)) (← `(Op.bitAnd)) x y))
  | .bool, _ | _, .bool =>
      pure (some (← expandArith expandExpr env "arithmetic" (← `(Op.mul)) x y))
  | _, _ => pure none

def expandBoolNot (ctx : String) (a' : EOut) : MacroM EOut := do
  rejectFloatingOperand ctx a'
  ensureAlgorithmOnly ctx a'
  ensureDType .bool a'.dtype ctx
  pure ⟨← `(Op.boolNot $a'.term), .bool, a'.shape, none, none⟩

/-- A Python integer literal compared with a signed integer keeps that
integer interpretation, whatever the width of the other side: Triton compares in
the first of int32 and int64 that holds both. A literal above int64 is uint64
there, and the comparison unsigned. Floating literals remain floating. -/
private partial def comparisonIntegerLiteral (dtype : DInfo)
    (literalSyntax : TSyntax `tritonExpr) (fallback : EOut) : MacroM EOut := do
  unless [DInfo.int, .int32, .int8].contains dtype && fallback.dtype == .real do return fallback
  let outside {α : Type} : MacroM α := Macro.throwErrorAt literalSyntax
    "comparison: a literal that does not fit int64 beside a signed integer is not modeled"
  match literalSyntax with
  | `(tritonExpr| ($inner:tritonExpr)) => comparisonIntegerLiteral dtype inner fallback
  | `(tritonExpr| $n:num) =>
      unless n.getNat < 2 ^ 63 do outside
      return ⟨← `(Op.constInt $n),dtype,SInfo.scalar,none,none⟩
  | `(tritonExpr| -$n:num) =>
      unless n.getNat ≤ 2 ^ 63 do outside
      return ⟨← `(Op.constInt (-($n : Int))),dtype,SInfo.scalar,none,none⟩
  | _ => return fallback

/-- A Bool operand converted to int32, which is `(a).to(tl.int32)`. -/
def Operand.boolToInt32 (operand : Operand) : MacroM Operand := do
  let a := operand.stx
  let e := operand.out
  return { stx := ← `(tritonExpr| ($a).to(tl.int32))
           out := ⟨← `(Op.boolToInt $e.term), .int32, e.shape, none, none⟩ }

/-- A comparison of two expanded operands. -/
partial def compareOperands (expandExpr : ExprExpander) (env : Env) (ctx : String) (op : TSyntax `term)
    (x y : Operand) : MacroM EOut := do
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  let again (a2 b2 : TSyntax `tritonExpr) : MacroM EOut := do
    compareOperands expandExpr env ctx op (← x.rewrite expandExpr env a2) (← y.rewrite expandExpr env b2)
  if let some (a2, b2) ← narrowBesideIntegerTensor env a b a' b' Bool.false then
    return ← again a2 b2
  -- A comparison with a Bool operand compares the values 0 and 1.
  if a'.dtype == .bool || b'.dtype == .bool then
    return ← compareOperands expandExpr env ctx op (← if a'.dtype == .bool then x.boolToInt32 else pure x)
      (← if b'.dtype == .bool then y.boolToInt32 else pure y)
  -- An fp32 value that is stored as one is compared with a computed value or an integer
  -- through its exact real value.
  let asComputed (other e : EOut) : MacroM EOut := do
    unless e.dtype == .fp32 && [DInfo.real, .nat, .int, .int8, .int32].contains other.dtype do return e
    return { ← coerceFloatOperand .real e with computeDType? := some .fp32 }
  let a' ← asComputed b' a'
  let b' ← asComputed a' b'
  let a' ← antiquoteBesideNarrow b' a a'
  let b' ← antiquoteBesideNarrow a' b b'
  -- A bf16 or fp16 tensor beside a Python number or an fp32 tensor is compared
  -- in fp32: Triton makes the number an fp32 constant and widens the tensor.
  let narrow (e : EOut) : Bool := e.dtype == .bf16 || e.dtype == .fp16
  let rec floatLiteral : TSyntax `tritonExpr → Bool
    | `(tritonExpr| ($inner:tritonExpr)) => floatLiteral inner
    | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:scientific)
    | `(tritonExpr| $_:num) | `(tritonExpr| -$_:num) => Bool.true
    | _ => Bool.false
  -- An untyped real constant here is a literal or a Lean value.
  let fp32Side (stx : TSyntax `tritonExpr) (e : EOut) : Bool :=
    e.dtype == .fp32 || e.dtype == .real && (floatLiteral stx || e.computeDType? == some .fp32 ||
      (e.computeDType?.isNone && ((pythonDoubleMarker? e.term).isSome ||
        (match e.term with | `(Op.const $_) => Bool.true | _ => Bool.false))))
  if ← integerBesideFP32 env a a' b b' then
    return ← again (← `(tritonExpr| ($a:tritonExpr).to(tl.float32))) b
  if ← integerBesideFP32 env b b' a a' then
    return ← again a (← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
  if narrow a' && fp32Side b b' then
    return ← again (← `(tritonExpr| tl.cast($a, tl.float32))) b
  if narrow b' && fp32Side a a' then
    return ← again a (← `(tritonExpr| tl.cast($b, tl.float32)))
  let b' ← negativeLiteralBesideUnsigned env a a' b b'
  let a' ← negativeLiteralBesideUnsigned env b b' a a'
  let b' ← negativeLiteralBesideNatural a' b b'
  let a' ← negativeLiteralBesideNatural b' a a'
  let b' ← comparisonIntegerLiteral a'.dtype b b'
  let a' ← comparisonIntegerLiteral b'.dtype a a'
  let b' ←
    if a'.dtype == .nat && b'.dtype == .real then
      match withoutParens b with
      | `(tritonExpr| $n:num) =>
          pure ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
      | _ => pure b'
    else
      pure b'
  let a' ←
    if a'.dtype == .real && b'.dtype == .nat then
      match withoutParens a with
      | `(tritonExpr| $n:num) =>
          pure ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
      | _ => pure a'
    else
      pure a'
  let b' ←
    if a'.dtype == .real && b'.dtype == .nat then
      match ← expandLeanAntiquoteAs? .real b with
      | some out => pure out
      | none => pure b'
    else
      pure b'
  let a' ←
    if a'.dtype == .nat && b'.dtype == .real then
      match ← expandLeanAntiquoteAs? .real a with
      | some out => pure out
      | none => pure a'
    else
      pure a'
  let a' ← comparisonConstant b' a'
  let b' ← comparisonConstant a' b'
  let a' ← asComputed b' a'
  let b' ← asComputed a' b'
  if let some (a2, b2) ← convertSignedBesideUnsigned env ctx a b a' b' (minWidth := 8) then
    return ← again a2 b2
  let (a', b') ← coerceNatIntOperands ctx a' b'
  ensureComputeCmpComposable ctx a'
  ensureComputeCmpComposable ctx b'
  ensureSameDType a'.dtype b'.dtype ctx
  rejectFloat8 ctx a'.dtype
  let cp ← a'.dtype.comparableProof
  let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
  -- The result is Bool and carries no precision, so an operand computed in
  -- fp32 or fp64 keeps its own: Triton compares the rounded values.
  let aTerm ← a'.ownPrecisionTerm
  let bTerm ← b'.ownPrecisionTerm
  pure ⟨← `($op $cp $bc $aTerm $bTerm), .bool, outShape, none, none⟩

/-- `a op b` for a comparison `op`. -/
partial def expandCmp (expandExpr : ExprExpander) (env : Env) (ctx : String) (op : TSyntax `term)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  if let some out ← pythonComparison? env op a b then return out
  compareOperands expandExpr env ctx op (← expandOperand expandExpr env a) (← expandOperand expandExpr env b)

/-- The greater or the smaller of two expanded operands. -/
partial def extremum (expandExpr : ExprExpander) (env : Env) (ctx : String) (cmp : TSyntax `term)
    (x y : Operand) : MacroM EOut := do
  let (a, a') := (x.stx, x.out)
  let (b, b') := (y.stx, y.out)
  let again (a2 b2 : TSyntax `tritonExpr) : MacroM EOut := do
    extremum expandExpr env ctx cmp (← x.rewrite expandExpr env a2) (← y.rewrite expandExpr env b2)
  if let some (a2, b2) ← narrowBesideIntegerTensor env a b a' b' Bool.false then
    return ← again a2 b2
  -- On two Bool values the maximum is disjunction and the minimum is
  -- conjunction: Triton compares them as one-bit unsigned integers.
  if a'.dtype == .bool && b'.dtype == .bool then
    let maximum := match cmp with | `(Op.gt) => Bool.true | _ => Bool.false
    if maximum then return ← expandBoolOrNatBitwise expandExpr env "`|`" (← `(Op.boolOr)) (← `(Op.bitOr)) x y
    return ← expandBoolOrNatBitwise expandExpr env "`&`" (← `(Op.boolAnd)) (← `(Op.bitAnd)) x y
  -- A Python integer beside a signed integer tensor is an integer of that
  -- type, and the extremum is an integer one (`minsi`, `maxsi`).
  let signed (d : DInfo) : Bool := d == .int || d == .int8 || d == .int32
  let b' ← if signed a'.dtype then literalInIntegerContext a'.dtype b b' else pure b'
  let a' ← if signed b'.dtype then literalInIntegerContext b'.dtype a a' else pure a'
  if pythonFloatLiteral b && (← integerBesideFP32 env a a' b b') then
    return ← again (← `(tritonExpr| ($a:tritonExpr).to(tl.float32))) b
  if pythonFloatLiteral a && (← integerBesideFP32 env b b' a a') then
    return ← again a (← `(tritonExpr| ($b:tritonExpr).to(tl.float32)))
  let a' ← antiquoteBesideNarrow b' a a'
  let b' ← antiquoteBesideNarrow a' b b'
  let a' ← comparisonConstant b' a' (fp64Only := Bool.true)
  let b' ← comparisonConstant a' b' (fp64Only := Bool.true)
  let b' ← negativeLiteralBesideUnsigned env a a' b b'
  let a' ← negativeLiteralBesideUnsigned env b b' a a'
  let b' ← negativeLiteralBesideNatural a' b b'
  let a' ← negativeLiteralBesideNatural b' a a'
  let a' ←
    if b'.dtype == .nat && a'.dtype == .real then
      match a with
      | `(tritonExpr| $n:num) => pure ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
      | _ => pure a'
    else
      pure a'
  let b' ←
    if a'.dtype == .nat && b'.dtype == .real then
      match withoutParens b with
      | `(tritonExpr| $n:num) => pure ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
      | _ => pure b'
    else
      pure b'
  let a' ←
    if a'.dtype == .nat && b'.dtype == .real then
      match ← expandLeanAntiquoteAs? .real a with
      | some out => pure out
      | none => pure a'
    else
      pure a'
  let b' ←
    if a'.dtype == .real && b'.dtype == .nat then
      match ← expandLeanAntiquoteAs? .real b with
      | some out => pure out
      | none => pure b'
    else
      pure b'
  -- Triton's `tl.maximum` and `tl.minimum` differ from its operators in two
  -- ways. A Python float becomes an fp32 tensor before promotion, so beside a
  -- bf16, fp16 or fp8 operand the result is fp32 (`x + 1.0` keeps the
  -- tensor's type). And bf16 operands are promoted to fp32, so the result of
  -- bf16 beside any narrow operand, or beside an integer literal, is fp32.
  let tensors := ctx == "tl.maximum" || ctx == "tl.minimum"
  let narrow (d : DInfo) : Bool := d == .fp16 || d == .bf16 || d == .f8e4 || d == .f8e5
  let rec integerLiteral : TSyntax `tritonExpr → Bool
    | `(tritonExpr| ($inner:tritonExpr)) => integerLiteral inner
    | `(tritonExpr| $_:num) | `(tritonExpr| -$_:num) => Bool.true
    | _ => Bool.false
  let number (e : EOut) : Bool := e.computeDType?.isNone && e.dtype == .real &&
    ((pythonDoubleMarker? e.term).isSome ||
      (match e.term with | `(Op.const $_) | `(Op.negInf) | `(Op.posInf) | `(Op.nan) => Bool.true | _ => Bool.false))
  let widened (other : EOut) (literalSyntax : TSyntax `tritonExpr) (literal : EOut) :
      MacroM (Option (EOut × EOut)) := do
    unless tensors && narrow other.dtype && number literal do return none
    if integerLiteral literalSyntax then
      if other.dtype == .f8e4 || other.dtype == .f8e5 then
        Macro.throwError (ctx ++ ": Triton rejects an fp8 operand beside an integer literal")
      -- Beside fp16 the integer becomes fp16. A bf16 operand is an fp32 value
      -- by then, so the integer becomes fp32 and is not rounded to bf16.
      unless other.dtype == .bf16 do return none
    return some (← coerceFloatOperand .fp32 other, ← scalarLiteralAt .fp32 literal)
  let (aa, bb) ← match ← widened a' b b' with
    | some (x, y) => pure (x, y)
    | none => match ← widened b' a a' with
      | some (y, x) => pure (x, y)
      | none => pure (← scalarLiteralAt b'.dtype a', ← scalarLiteralAt a'.dtype b')
  if let some (a2, b2) ← convertSignedBesideUnsigned env ctx a b aa bb (minWidth := 8) then
    return ← again a2 b2
  let (a', b') ← coerceNatIntOperands ctx aa bb
  -- A bf16 operand is promoted to fp32 before the operands are unified, so
  -- bf16 beside bf16, fp16 or fp8 gives fp32.
  let (a', b') ← if tensors && (a'.dtype == .bf16 || b'.dtype == .bf16) &&
        narrow a'.dtype && narrow b'.dtype then
      pure (← coerceFloatOperand .fp32 a', ← coerceFloatOperand .fp32 b')
    else pure (a', b')
  let (a', b') ← coerceRealArithOperands ctx a' b'
  ensureComputeArithComposable ctx a'
  ensureComputeArithComposable ctx b'
  ensureSameDType a'.dtype b'.dtype ctx
  rejectFloat8 ctx a'.dtype
  let cp ← a'.dtype.comparableProof
  let (bc, outShape) ← broadcastTerm a'.shape b'.shape ctx
  let aTerm ← coerceShape a'.term a'.shape outShape (ctx ++ " lhs")
  let bTerm ← coerceShape b'.term b'.shape outShape (ctx ++ " rhs")
  let algTerm ←
    if ctx == "tl.maximum" then
      match a'.dtype with
      | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => do
          let dtype ← a'.dtype.floatProof
          `(Op.maximumFloat $dtype $bc $a'.term $b'.term)
      | _ => `(Op.where ($cmp $cp $bc $a'.term $b'.term) $aTerm $bTerm)
    else if ctx == "tl.minimum" then
      match a'.dtype with
      | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => do
          let dtype ← a'.dtype.floatProof
          `(Op.minimumFloat $dtype $bc $a'.term $b'.term)
      | _ => `(Op.where ($cmp $cp $bc $a'.term $b'.term) $aTerm $bTerm)
    else `(Op.where ($cmp $cp $bc $a'.term $b'.term) $aTerm $bTerm)
  let (computeTerm?, computeDType?) ← floatingComputeArith? ctx algTerm a' b'
  pure ⟨algTerm, a'.dtype, outShape, computeTerm?, computeDType?⟩

/-- `tl.maximum`, `tl.minimum`, `max` or `min` of `a` and `b`. -/
partial def expandMinMax (expandExpr : ExprExpander) (env : Env) (ctx : String) (cmp : TSyntax `term)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  -- Python's `min` and `max` give one of the two, a Bool or a number.
  let python := ctx == "min" || ctx == "max"
  let mixed := pythonBoolean env a != pythonBoolean env b
  -- Of two written values Python gives the first, unless the second is the greater or the
  -- smaller one.
  let written? (e : TSyntax `tritonExpr) : Option (Int × Nat) :=
    if boolLiteralSyntax env e then (literalTruth? e).map fun value => (if value then 1 else 0, 1)
    else (pythonConstant? e).map (·.2)
  if python then
    if let (some (n₁, d₁), some (n₂, d₂)) := (written? a, written? b) then
      let second := if ctx == "max" then n₂ * d₁ > n₁ * d₂ else n₂ * d₁ < n₁ * d₂
      return ← expandExpr env (if second then b else a)
  if python && ((boolLiteralSyntax env a && writtenConstant env b) || (writtenConstant env a && boolLiteralSyntax env b) ||
      (mixed && (pythonBoolean env a || writtenConstant env a) && (pythonBoolean env b || writtenConstant env b))) then
    Macro.throwError s!"{ctx}: Python computes this value of a Bool and a number before the kernel exists; write the value"
  extremum expandExpr env ctx cmp (← expandOperand expandExpr env a) (← expandOperand expandExpr env b)

partial def expandScanOp : TSyntax `tritonScanOp → MacroM (TSyntax `term)
  | `(tritonScanOp| $name:ident) =>
      match name.getId.toString with
      | "sum" => `(ScanOp.sum)
      | "prod" => `(ScanOp.prod)
      | "max" => `(ScanOp.max)
      | "min" => `(ScanOp.min)
      | other =>
          Macro.throwError
            ("tl.associative_scan: unsupported op `" ++ other ++
             "`. Supported ops: sum, prod, max, min.")
  | other => ErrorText.unsupported other.raw "operation"

/-- `True` or `False`, in Python's spelling or as a pasted source carries it
(`true`, `false`). -/
def pythonBoolean? : TSyntax `tritonExpr → Option Bool
  | `(tritonExpr| True) | `(tritonExpr| true) => some Bool.true
  | `(tritonExpr| False) | `(tritonExpr| false) => some Bool.false
  | _ => none

/-- Triton 3.7.1 wraps a reduction or scan axis with `_wrap_axis`: an axis
`a` with `-rank <= a < rank` is accepted and a negative one is `a + rank`.
This rewrites `axis=-n` and a positional `-n` to the wrapped axis. -/
def wrapNegativeAxes (ctx : String) (rank : Nat)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM (TSyntaxArray `tritonReduceKwarg) := do
  let mut out : TSyntaxArray `tritonReduceKwarg := #[]
  for kw in kwargs do
    out := out.push (← wrapOne kw)
  return out
where
  wrapOne (kw : TSyntax `tritonReduceKwarg) : MacroM (TSyntax `tritonReduceKwarg) := do
    let wrap (n : TSyntax `num) : MacroM (TSyntax `num) := do
      if n.getNat > rank then
        Macro.throwError (ctx ++ ": axis `-" ++ toString n.getNat ++ "` out of bounds for rank "
          ++ toString rank ++ ": Triton rejects this")
      pure (Syntax.mkNumLit (toString ((rank - n.getNat) % rank)))
    if kw.raw.getKind == ``tritonComputedAxis then
      Macro.throwErrorAt kw (ctx ++ ": the axis must be an integer constant" ++
        (if ctx == "tl.max" || ctx == "tl.min" then s!"; the element-wise operation on two tensors is {ctx}imum(a, b)" else ""))
    match kw with
    | `(tritonReduceKwarg| axis = - $n:num) => do
        let m ← wrap n
        `(tritonReduceKwarg| axis = $m:num)
    | `(tritonReduceKwarg| - $n:num) => do
        let m ← wrap n
        `(tritonReduceKwarg| $m:num)
    -- A pasted Python source reaches the DSL with `True` spelled `true`, so
    -- `reverse=True` arrives as the generic `reverse = true`. It is given its
    -- one spelling here, before any function reads its keywords.
    | `(tritonReduceKwarg| $name:ident = $value:tritonExpr) =>
        match name.getId.toString, pythonBoolean? value with
        | "reverse", some Bool.true => `(tritonReduceKwarg| reverse=True)
        | "reverse", some Bool.false => `(tritonReduceKwarg| reverse=False)
        | "return_indices", some Bool.true => `(tritonReduceKwarg| return_indices=True)
        | "return_indices", some Bool.false => `(tritonReduceKwarg| return_indices=False)
        | "keep_dims", some Bool.true => `(tritonReduceKwarg| keep_dims=True)
        | "keep_dims", some Bool.false => `(tritonReduceKwarg| keep_dims=False)
        | _, _ => pure kw
    | _ => pure kw

partial def expandScan (expandExpr : ExprExpander) (env : Env) (ctx : String) (op : TSyntax `term)
    (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM EOut := do
  -- `tl.cumsum(input, axis=0, reverse=False, dtype=None)` in Triton 3.7.1
  -- widens bf16 to fp32 and then converts the input to `dtype`. For an fp32,
  -- fp64 or integer `dtype` that is the conversion of the input to `dtype`;
  -- a narrow floating `dtype` accumulates in that type, which is not modeled.
  -- `tl.cumprod` has no `dtype` parameter.
  if ctx == "tl.cumsum" then
    let isDType (kw : TSyntax `tritonReduceKwarg) : Bool := match kw with
      | `(tritonReduceKwarg| $name:ident=$_:tritonDType) => name.getId == `dtype
      | `(tritonReduceKwarg| $name:ident = $_:tritonExpr) => name.getId == `dtype
      | _ => Bool.false
    let dtypeKws := kwargs.filter isDType
    if dtypeKws.size > 1 then Macro.throwError (ctx ++ ": duplicate `dtype=` kwarg")
    if let some kw := dtypeKws.toList.head? then
      let rest := kwargs.filter (!isDType ·)
      match kw with
      | `(tritonReduceKwarg| $_:ident=$dt:tritonDType) =>
          let d ← expandDType dt
          if d == .bf16 || d == .fp16 || d == .f8e4 || d == .f8e5 then
            Macro.throwError (ctx ++ ": Triton 3.7.1 accumulates in the narrow `dtype`, " ++
              "which is not modeled; use dtype=tl.float32")
          return ← expandScan expandExpr env ctx op (← `(tritonExpr| ($e:tritonExpr).to($dt:tritonDType))) rest
      | `(tritonReduceKwarg| $_:ident = None) =>
          return ← expandScan expandExpr env ctx op e rest
      | _ => Macro.throwError (ctx ++ ": `dtype=` must name a Triton dtype")
  let e' ← expandExpr env e
  -- Triton 3.7.1 `tl.cumsum` and `tl.cumprod` widen a bf16 operand to fp32
  -- and accumulate in fp32. They keep an fp16 operand and accumulate in
  -- fp16 (`arith.addf`/`arith.mulf` on f16), and `tl.associative_scan`
  -- widens neither. 8-bit floating scans do not compile. Only the scan at
  -- fp32 or wider is modeled, so a narrow scan Triton keeps narrow is
  -- rejected rather than computed in fp32.
  -- A Bool tile: `tl.cumsum` counts in uint32 (`_sum_combine__u32_u32`);
  -- `tl.cumprod` stays Bool (`_prod_combine__u1_u1`), the running product of
  -- the 0/1 values.
  if e'.dtype == .bool && ctx == "tl.cumsum" then
    return ← expandScan expandExpr env ctx op (← `(tritonExpr| ($e:tritonExpr).to(tl.uint32))) kwargs
  if e'.dtype == .bool && ctx == "tl.cumprod" then
    return ← expandExpr env
      (← `(tritonExpr| tl.cumprod(($e:tritonExpr).to(tl.uint8) $[, $kwargs:tritonReduceKwarg]*) != 0))
  if e'.dtype == .bf16 && (ctx == "tl.cumsum" || ctx == "tl.cumprod") then
    return ← expandScan expandExpr env ctx op (← `(tritonExpr| ($e:tritonExpr).to(tl.float32))) kwargs
  if e'.dtype == .f8e4 || e'.dtype == .f8e5 then
    Macro.throwError (ctx ++ ": Triton 3.7.1 does not compile a scan of an 8-bit floating operand")
  if e'.dtype == .bf16 || e'.dtype == .fp16 then
    Macro.throwError (ctx ++ ": Triton 3.7.1 accumulates this operand in its own " ++
      "narrow type, which is not modeled; convert it with .to(tl.float32) to scan in fp32")
  let integer := match e'.dtype with
    | .nat | .int | .int32 | .int8 => Bool.true
    | _ => Bool.false
  let eTerm ← if integer then pure e'.term else widenedMathTerm ctx e'
  let dims := match e'.shape with | .dims ds => ds
  if dims.isEmpty then
    Macro.throwError (ctx ++ ": rank-≥ 1 input required")
  let mut seenAxis : Bool := Bool.false
  let mut axisIdx : Nat := 0
  let mut dirTerm : TSyntax `term ← `(ScanDirection.forward)
  for kw in (← wrapNegativeAxes ctx dims.length kwargs) do
    match kw with
    | `(tritonReduceKwarg| reverse=True) =>
        dirTerm ← `(ScanDirection.reverse)
    | `(tritonReduceKwarg| reverse=False) =>
        dirTerm ← `(ScanDirection.forward)
    | `(tritonReduceKwarg| $n:num) =>
        if seenAxis then
          Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError
            (ctx ++ ": axis `" ++ toString n.getNat ++ "` out of bounds for rank "
             ++ toString dims.length)
        axisIdx := n.getNat
    | `(tritonReduceKwarg| axis = $n:num) =>
        if seenAxis then
          Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError
            (ctx ++ ": axis `" ++ toString n.getNat ++ "` out of bounds for rank "
             ++ toString dims.length)
        axisIdx := n.getNat
    | `(tritonReduceKwarg| keep_dims=False)
    | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) =>
        Macro.throwError (ctx ++ ": `keep_dims` is not meaningful for prefix scans")
    | `(tritonReduceKwarg| keep_dims=True)
    | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) =>
        Macro.throwError (ctx ++ ": `keep_dims` is not meaningful for prefix scans")
    | `(tritonReduceKwarg| $name:ident = $_) =>
        Macro.throwError (ctx ++ ": unsupported kwarg `" ++ name.getId.toString ++
           "`. Only `axis = N` and `reverse=True/False` are supported.")
    | other =>
        ErrorText.unsupported other.raw "argument"
  let axisAt ← axisTerm axisIdx dims.length
  if integer then
    -- Triton 3.7.1 accumulates an integer `tl.cumsum` in the element type
    -- widened to 32 bits and an integer `tl.cumprod` in the element type
    -- itself. Model integers are unbounded; the result records that type.
    let isSum := ctx == "tl.cumsum"
    let signed ← if e'.dtype == .nat then `(Op.castNatToInt $e'.term) else pure e'.term
    let scan (input : TSyntax `term) : MacroM (TSyntax `term) :=
      `(Op.scanInt $op $axisAt $dirTerm $input)
    let raw ← scan signed
    let unsigned? := unsignedWidth? env e
    let signedWidth := (signedWidthIn env e).getD 32
    let width := match unsigned? with
      | some w => if isSum then max 32 w else w
      | none => if isSum then max 32 signedWidth else signedWidth
    let ty ← intTypeTerm unsigned?.isNone width
    let shapeTerm ← e'.shape.term
    let (bc, _) ← broadcastTerm e'.shape SInfo.scalar ctx
    let (bcLeft, _) ← broadcastTerm SInfo.scalar e'.shape ctx
    let (andBc, _) ← broadcastTerm e'.shape e'.shape ctx
    let zero ← `(Op.full $shapeTerm (Op.constInt 0))
    let one ← `(Op.full $shapeTerm (Op.constInt 1))
    -- Triton combines the lanes of a scan in an order it does not specify,
    -- so its debug configuration may check a combination of any run of
    -- lanes. A run of a sum lies between the sum of the negative lanes and
    -- the sum of the positive lanes; a run of a product is at most the
    -- product of the magnitudes of the nonzero lanes. These are recorded as
    -- checked results whose values are discarded (`x ≥ x`): a machine model
    -- that checks requires them in the type, and one that wraps adds no
    -- condition. Lanes of one sign need only the results of a sum.
    let extremes : List (TSyntax `term) ←
      if isSum then
        if unsigned?.isSome || e'.dtype == .nat then pure []
        else pure [
          ← `(Op.where (Op.gt ComparableDType.int $bc $signed (Op.constInt 0)) $signed $zero),
          ← `(Op.where (Op.lt ComparableDType.int $bc $signed (Op.constInt 0)) $signed $zero)]
      else pure [← `(Op.where (Op.eq ComparableDType.int $bc $signed (Op.constInt 0)) $one
          (Op.where (Op.lt ComparableDType.int $bc $signed (Op.constInt 0))
            (Op.sub NumericDType.int $bcLeft (Op.constInt 0) $signed) $signed))]
    let mut guarded := raw
    for extreme in extremes do
      let scanned ← scan extreme
      let bound ← `(Op.intFit $ty $scanned)
      guarded ← `(Op.intRequire (Op.ge ComparableDType.int $andBc $bound $bound) $guarded)
    let out : EOut ←
      if e'.dtype == .nat then
        pure ⟨← `(Op.castIntToNat $guarded), .nat, e'.shape, none, none⟩
      else
        let d : DInfo := if e'.dtype == .int then .int else if isSum then .int32 else e'.dtype
        pure ⟨guarded, d, e'.shape, none, none⟩
    return ← fitInteger unsigned?.isNone width ctx out
  keepFloatingPrecision ctx (← `(Op.scan $op $axisAt $dirTerm $eTerm)) e' .real e'.shape

partial def parseAxisOnlyKwargs (ctx : String) (dims : List (TSyntax `term))
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM Nat := do
  if dims.isEmpty then
    Macro.throwError (ctx ++ ": rank-≥ 1 input required")
  let mut seenAxis : Bool := Bool.false
  let mut axisIdx : Nat := 0
  for kw in (← wrapNegativeAxes ctx dims.length kwargs) do
    match kw with
    | `(tritonReduceKwarg| $n:num) =>
        if seenAxis then
          Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError
            (ctx ++ ": axis `" ++ toString n.getNat ++ "` out of bounds for rank "
             ++ toString dims.length)
        axisIdx := n.getNat
    | `(tritonReduceKwarg| axis = $n:num) =>
        if seenAxis then
          Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError
            (ctx ++ ": axis `" ++ toString n.getNat ++ "` out of bounds for rank "
             ++ toString dims.length)
        axisIdx := n.getNat
    | `(tritonReduceKwarg| keep_dims=False)
    | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) =>
        Macro.throwError (ctx ++ ": `keep_dims` is not supported")
    | `(tritonReduceKwarg| keep_dims=True)
    | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) =>
        Macro.throwError (ctx ++ ": `keep_dims` is not supported")
    | `(tritonReduceKwarg| $name:ident = $_) =>
        Macro.throwError (ctx ++ ": unsupported kwarg `" ++ name.getId.toString ++
           "`. Only `axis = N` is supported.")
    | other =>
        ErrorText.unsupported other.raw "argument"
  -- Triton 3.7.1 declares `argmax(input, axis, ...)` and
  -- `argmin(input, axis, ...)` with no default axis.
  unless seenAxis do
    Macro.throwError (ctx ++ ": Triton needs an axis, an integer constant")
  pure axisIdx

/-- `tl.sort(x, dim=None, descending=False)` in Triton 3.7.1
(`standard.sort_impl`): the keyword is `dim`, it defaults to the last
dimension, and `static_assert(dim == rank - 1)` rejects every other value,
including an unwrapped `-1`. `descending=True` is handled by `expandSort`. -/
partial def parseSortKwargs (dims : List (TSyntax `term))
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM Nat := do
  if dims.isEmpty then
    Macro.throwError "tl.sort: rank-≥ 1 input required"
  let mut dim? : Option Int := none
  for kw in kwargs do
    let mut given : Option Int := none
    match kw with
    | `(tritonReduceKwarg| $n:num) => given := some n.getNat
    | `(tritonReduceKwarg| - $n:num) => given := some (-(n.getNat : Int))
    | `(tritonReduceKwarg| axis = $_:num) | `(tritonReduceKwarg| axis = - $_:num)
    | `(tritonReduceKwarg| axis=None) =>
        Macro.throwError "tl.sort: Triton has no `axis` keyword here; write `dim = N`"
    | `(tritonReduceKwarg| $name:ident = $val:tritonExpr) =>
        let nm := name.getId.toString
        if nm == "dim" then
          match pythonIntegerLiteralValue? val with
          | some v => given := some v
          | none => Macro.throwError "tl.sort: `dim=` must be a numeric literal"
        else if nm == "descending" then
          match pythonBoolean? val with
          | some _ => pure ()
          | none => Macro.throwError "tl.sort: `descending=` must be True or False"
        else
          Macro.throwError ("tl.sort: unsupported kwarg `" ++ nm ++ "`. Only `dim = N` is supported.")
    | other => ErrorText.unsupported other.raw "argument"
    if let some v := given then
      if dim?.isSome then Macro.throwError "tl.sort: duplicate dim argument"
      dim? := some v
  let last := dims.length - 1
  if let some v := dim? then
    unless v == (last : Int) do
      Macro.throwError ("tl.sort: dim " ++ toString v ++ " is not the last dimension " ++
        toString last ++ ": Triton sorts only along the last dimension")
  pure last

partial def expandArgReduce (expandExpr : ExprExpander) (env : Env) (ctx : String) (op : TSyntax `term)
    (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM EOut := do
  let original ← expandExpr env e
  rejectFloat8 ctx original.dtype
  -- Triton 3.7.1: `axis` has no default in `tl.argmax` and `tl.argmin`.
  let hasAxis := kwargs.any fun kw => match kw with
    | `(tritonReduceKwarg| $_:num) | `(tritonReduceKwarg| axis = $_:num) => Bool.true
    | `(tritonReduceKwarg| - $_:num) | `(tritonReduceKwarg| axis = - $_:num) => Bool.true
    | _ => Bool.false
  unless hasAxis do
    Macro.throwError (ctx ++ ": Triton needs an axis, an integer constant")
  if ctx != "tl.argmax" then
    -- The least integer is where the negated values are largest, the first of
    -- equal ones in both readings.
    if [DInfo.nat, .int, .int32, .int8, .bool].contains original.dtype then
      let dims := match original.shape with | .dims ds => ds
      let axisIdx ← parseAxisOnlyKwargs ctx dims kwargs
      let axisAt ← axisTerm axisIdx dims.length
      let signed ← match original.dtype with
        | .nat => `(Op.castNatToInt $original.term)
        | .bool => `(Op.boolToInt $original.term)
        | _ => pure original.term
      return ⟨← `(Op.argMaxInt $axisAt
          (Op.sub NumericDType.int Broadcast.scalarL (Op.constInt 0) $signed)),
        .nat, .dims (← eraseNth dims axisIdx), none, none⟩
    let eTerm ← widenedMathTerm ctx original
    -- The index result carries no precision, so an operand computed in fp32
    -- or fp64 keeps its own: Triton searches the rounded values.
    let eTerm ← if original.dtype == .real &&
        (original.computeDType? == some .fp32 || original.computeDType? == some .real) then
      match original.term with
      | `(Op.ref $_ $_ $_) | `(Op.load $_ $_ $_) | `(Op.load $_ $_ $_ $_)
      | `(Op.withPrecision $_ $_ $_) => pure eTerm
      | _ => original.scopedFloatingTerm
      else pure eTerm
    let dims := match original.shape with | .dims ds => ds
    let axisIdx ← parseAxisOnlyKwargs ctx dims kwargs
    let outDims ← eraseNth dims axisIdx
    let axisAt ← axisTerm axisIdx dims.length
    return ⟨← `($op $axisAt $eTerm), .nat, .dims outDims, none, none⟩
  let mut axisKwargs : TSyntaxArray `tritonReduceKwarg := #[]
  for kw in kwargs do
    match kw with
    | `(tritonReduceKwarg| $name:ident = $value:tritonExpr) =>
        if name.getId.toString == "tie_break_left" then
          match pythonBoolean? value with
          | some Bool.true => pure ()
          | _ => Macro.throwError "tl.argmax: only literal True leftmost tie breaking is supported"
        else axisKwargs := axisKwargs.push kw
    | _ => axisKwargs := axisKwargs.push kw
  let e' ← if original.dtype == .bf16 then do
      let term ← widenedMathTerm ctx original
      pure (⟨term, .real, original.shape, some (← fp32ComputeExpr term), some .fp32⟩ : EOut)
    else pure original
  let dims := match e'.shape with | .dims ds => ds
  let axisIdx ← parseAxisOnlyKwargs ctx dims axisKwargs
  let outDims ← eraseNth dims axisIdx
  let axisAt ← axisTerm axisIdx dims.length
  let term ← match e'.dtype with
    | .nat => do
        `(Op.argMaxInt $axisAt (Op.castNatToInt $e'.term))
    | .bool => do
        `(Op.argMaxInt $axisAt (Op.boolToInt $e'.term))
    | .int | .int8 | .int32 => do
        `(Op.argMaxInt $axisAt $e'.term)
    | .real => match e'.computeDType? with
      | some .fp32 => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp32))
      | some .real => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp64))
      | _ => `(Op.argMax $axisAt $e'.term)
    | .fp32 | .fp16 | .f8e4 | .f8e5 => do
        let dtype ← e'.dtype.floatProof
        `(Op.argMaxTyped $dtype $axisAt $e'.term)
    | _ => Macro.throwError "tl.argmax: unsupported or unspecialized storage dtype"
  pure ⟨term, .nat, .dims outDims, none, none⟩

/-- Reverse a dimension. Descending sort also needs this operation, even on
a one-element vector where Triton's own `tl.flip` fails to compile. -/
private def reverseAxis (e' : EOut) (axisIdx : Nat) : MacroM EOut := do
  let dims := match e'.shape with | .dims ds => ds
  let shape ← e'.shape.term
  let axisAt ← axisTerm axisIdx dims.length
  let term ← `(Op.remap $shape (fun idx => TileShape.flipIndex $shape $axisAt idx) $e'.term)
  keepFloatingPrecision "tl.flip" term e' e'.dtype e'.shape

partial def expandSort (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM EOut := do
  let e' ← expandExpr env e
  rejectFloat8 "tl.sort" e'.dtype
  -- `descending=True` orders the last dimension from largest to smallest.
  -- Equal values are interchangeable, so this is the ascending sort read
  -- backwards along that dimension.
  let isDescending (kw : TSyntax `tritonReduceKwarg) : Bool :=
    match kw with
    | `(tritonReduceKwarg| $name:ident = $value:tritonExpr) =>
        name.getId.toString == "descending" && pythonBoolean? value == some Bool.true
    | _ => Bool.false
  if kwargs.any isDescending then
    let dims := match e'.shape with | .dims ds => ds
    if dims.isEmpty then
      Macro.throwError "tl.sort: rank-≥ 1 input required"
    let rest : TSyntaxArray `tritonReduceKwarg := kwargs.filter (fun kw => !isDescending kw)
    let sorted ← expandExpr env (← `(tritonExpr| tl.sort($e:tritonExpr $[, $rest:tritonReduceKwarg]*)))
    return ← reverseAxis sorted (dims.length - 1)
  -- Sorting moves elements, so a bf16 or fp16 result keeps its type. The
  -- values are compared after an exact widening and narrowed back unchanged.
  if [DInfo.bf16, .fp16, .f8e4, .f8e5].contains e'.dtype then
    let wide ← expandSort expandExpr env (← `(tritonExpr| ($e:tritonExpr).to(tl.float32))) kwargs
    return ← explicitFloatCast e'.dtype wide
  -- A Bool tile is sorted as its 0/1 values.
  if e'.dtype == .bool then
    return ← expandExpr env
      (← `(tritonExpr| tl.sort(($e:tritonExpr).to(tl.uint8) $[, $kwargs:tritonReduceKwarg]*) != 0))
  -- An integer sort moves exact integers and keeps the element type.
  if [DInfo.nat, .int, .int32, .int8].contains e'.dtype then
    let dims := match e'.shape with | .dims ds => ds
    let axisIdx ← parseSortKwargs dims kwargs
    let axisAt ← axisTerm axisIdx dims.length
    if e'.dtype == .nat then
      return { e' with term := ← `(Op.castIntToNat
        (Op.sortInt $axisAt (Op.castNatToInt $e'.term))) }
    return { e' with term := ← `(Op.sortInt $axisAt $e'.term) }
  let eTerm ← widenedMathTerm "tl.sort" e'
  let dims := match e'.shape with | .dims ds => ds
  let axisIdx ← parseSortKwargs dims kwargs
  let axisAt ← axisTerm axisIdx dims.length
  keepFloatingPrecision "tl.sort" (← `(Op.sort $axisAt $eTerm)) e' .real e'.shape

/-- Lower floating reductions without changing their numerical operation.
A floating sum retains its input dtype unless an explicit `dtype` is supplied.
The source frontend flattens a whole tile before one reduction when `axis` is
omitted; nested axis reductions would change the opaque FP operation. Rank-one
inputs and explicit-axis reductions need no flattening. -/
partial def expandReduce (expandExpr : ExprExpander) (env : Env) (ctx : String) (op : TSyntax `term)
    (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM EOut := do
  let original ← expandExpr env e
  -- Minimum currently has a real-channel node (including fp32/fp64 compute
  -- annotations). Reject other channels until their typed reduction is
  -- represented, rather than silently inserting a floating conversion.
  if ctx == "tl.min" && original.dtype != .real then
    Macro.throwError s!"tl.min: the DSL reduces fp32 and fp64 values, got {original.dtype.shown}"
  let dims := match original.shape with | .dims ds => ds
  if dims.isEmpty then
    Macro.throwError (ctx ++ ": reduction expects a tile, got scalar")
  let isSum := ctx == "tl.sum"
  let mut seenAxis : Bool := Bool.false
  let mut seenKeepDims : Bool := Bool.false
  let mut seenDType : Bool := Bool.false
  let mut keepDims : Bool := Bool.false
  let mut axis? : Option Nat := none
  let mut dtype? : Option DInfo := none
  for kw in (← wrapNegativeAxes ctx dims.length kwargs) do
    match kw with
    | `(tritonReduceKwarg| axis=None) =>
        if seenAxis then Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
        seenAxis := Bool.true
    | `(tritonReduceKwarg| $n:num)
    | `(tritonReduceKwarg| axis = $n:num) =>
        if seenAxis then Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError
            (ctx ++ ": axis `" ++ toString n.getNat ++ "` out of bounds for rank "
             ++ toString dims.length)
        axis? := some n.getNat
    | `(tritonReduceKwarg| keep_dims=False)
    | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) =>
        if seenKeepDims then Macro.throwError (ctx ++ ": duplicate `keep_dims=` kwarg")
        seenKeepDims := Bool.true
    | `(tritonReduceKwarg| keep_dims=True)
    | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) =>
        if seenKeepDims then Macro.throwError (ctx ++ ": duplicate `keep_dims=` kwarg")
        seenKeepDims := Bool.true
        keepDims := Bool.true
    | `(tritonReduceKwarg| return_indices=True) =>
        Macro.throwError (ctx ++ ": `return_indices=True` is only supported through tuple binding")
    | `(tritonReduceKwarg| return_indices=False) => pure ()
    | `(tritonReduceKwarg| $name:ident=$dt:tritonDType) =>
        unless isSum && name.getId == `dtype do
          Macro.throwError (ctx ++ ": unsupported dtype kwarg `" ++ name.getId.toString ++ "`")
        if seenDType then Macro.throwError (ctx ++ ": duplicate `dtype=` kwarg")
        seenDType := Bool.true
        dtype? := some (← expandDType dt)
    | `(tritonReduceKwarg| $name:ident = $value:tritonExpr) =>
        let nm := name.getId.toString
        if nm == "dtype" && isSum then
          if seenDType then Macro.throwError (ctx ++ ": duplicate `dtype=` kwarg")
          seenDType := Bool.true
          match value with
          | `(tritonExpr| None) => pure ()
          | _ => dtype? := some (← expandDTypeExpr value)
        else if nm == "axis" then
          if seenAxis then Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
          seenAxis := Bool.true
          match value with
          | `(tritonExpr| None) => pure ()
          | _ => Macro.throwError (ctx ++ ": `axis=` must be a numeric literal or None")
        else
          Macro.throwError (ctx ++ ": unknown or unsupported kwarg `" ++ nm ++ "`")
    | other => ErrorText.unsupported other.raw "argument"
  if isSum && original.dtype == .bool && dtype?.isSome then
    Macro.throwError "tl.sum: bool inputs support only the default uint32 reduction dtype"
  let e' ← match dtype? with
    | none => pure original
    | some dtype => do
        -- A `.real` carrier with an fp32/fp64 annotation already has that
        -- computation dtype. Do not insert a fictitious same-dtype cast.
        if original.dtype == .real && original.computeDType? == some dtype then
          pure original
        else
          let casted ← coerceFloatOperand dtype original
          if dtype == .real then
            pure { casted with
              computeTerm := some (← fp64ComputeExpr casted.term)
              computeDType? := some .real }
          else pure { casted with computeTerm := none, computeDType? := none }
  let boolSum := isSum && e'.dtype == .bool
  let eTerm ← if boolSum then pure e'.term else if isSum then
      -- Check that this is a floating reduction without erasing its channel.
      rejectFloat8 ctx e'.dtype
      let _ ← e'.dtype.floatProof
      pure e'.term
    else widenedMathTerm ctx e'
  let resultDType := if boolSum then DInfo.nat else if isSum then e'.dtype else DInfo.real
  let reducer ← if boolSum then `(Op.reduceSumBool) else if isSum && e'.dtype != .real then do
      let dtype ← e'.dtype.floatProof
      `(Op.reduceSumTyped $dtype)
    else pure op
  let finish (term : TSyntax `term) (outDims : List (TSyntax `term)) : MacroM EOut := do
    if resultDType == .real then
      let (computeTerm?, computeDType?) ← floatingComputeArith? ctx term e' e'
      pure ⟨term, resultDType, SInfo.dims outDims, computeTerm?, computeDType?⟩
    else
      pure ⟨term, resultDType, SInfo.dims outDims, none, none⟩
  let kdLit : TSyntax `term ← if keepDims then `(Bool.true) else `(Bool.false)
  match axis? with
  | some axisIdx =>
      let outDims ← if keepDims then setNthOne dims axisIdx else eraseNth dims axisIdx
      let axisAt ← axisTerm axisIdx dims.length
      finish (← `($reducer $axisAt $kdLit $eTerm)) outDims
  | none =>
      let axisAt ← axisTerm 0 1
      if dims.length == 1 then
        let outDims ← if keepDims then setNthOne dims 0 else pure []
        finish (← `($reducer $axisAt $kdLit $eTerm)) outDims
      else
        let mut product := dims.head!
        for dim in dims.tail do
          product ← `($product * $dim)
        let flatShape ← (SInfo.dims [product]).term
        let term ← `($reducer $axisAt Bool.false (Op.reshape $flatShape $eTerm))
        if keepDims then
          let oneLit : TSyntax `term ← `((1 : Nat))
          let outDims := List.replicate dims.length oneLit
          let outShape ← (SInfo.dims outDims).term
          finish (← `(Op.reshape $outShape $term)) outDims
        else finish term []

/-- Lower `tl.max(...)` reductions. Natural and signed integer tiles retain
their exact discrete carrier; floating tiles retain their computation precision.
In particular, a signed metadata maximum is never clipped to natural zero. -/
partial def expandReduceMax (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM EOut := do
  let e' ← expandExpr env e
  -- Triton widens a Bool tensor to int32 before the reduction.
  if e'.dtype == .bool then
    return ← expandReduceMax expandExpr env (← `(tritonExpr| ($e).to(tl.int32))) kwargs
  let mut eTerm := e'.term
  let mut outDType : DInfo := .real
  let mut isNat : Bool := Bool.false
  let mut isInt : Bool := Bool.false
  let mut promotedToFP32 := Bool.false
  match e'.dtype with
  | .nat =>
      outDType := .nat
      isNat := Bool.true
  | .int =>
      outDType := .int
      isInt := Bool.true
  | .int32 | .int8 =>
      -- Triton 3.7.1: the maximum of int8 or int32 values is int32.
      outDType := .int32
      isInt := Bool.true
  | .real =>
      pure ()
  | .fp32 =>
      eTerm ← widenedMathTerm "tl.max" e'
  | .fp16 | .bf16 | .f8e4 | .f8e5 =>
      -- Triton 3.7.1 standard.max promotes sub-32-bit floating inputs
      -- before a value-only reduction. Preserve the conversion and its fp32
      -- profile, so subsequent arithmetic also sees the promoted result.
      eTerm ← widenedMathTerm "tl.max" e'
      promotedToFP32 := Bool.true
  | .floatVar _ =>
      Macro.throwError "tl.max: specialize the floating storage dtype before reduction"
  | _ =>
      ensureDType .real e'.dtype "tl.max"
  let dims := match e'.shape with | .dims ds => ds
  if dims.isEmpty then
    Macro.throwError "tl.max: reduction expects a tile, got scalar"
  let mut seenAxis : Bool := Bool.false
  let mut seenKeepDims : Bool := Bool.false
  let mut keepDims : Bool := Bool.false
  let mut axis? : Option Nat := none
  for kw in (← wrapNegativeAxes "tl.max" dims.length kwargs) do
    match kw with
    | `(tritonReduceKwarg| $n:num) =>
        if seenAxis then
          Macro.throwError "tl.max: duplicate `axis=` kwarg"
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError
            ("tl.max: axis `" ++ toString n.getNat ++ "` out of bounds for rank "
             ++ toString dims.length)
        axis? := some n.getNat
    | `(tritonReduceKwarg| axis = $n:num) =>
        if seenAxis then
          Macro.throwError "tl.max: duplicate `axis=` kwarg"
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError
            ("tl.max: axis `" ++ toString n.getNat ++ "` out of bounds for rank "
             ++ toString dims.length)
        axis? := some n.getNat
    | `(tritonReduceKwarg| keep_dims=False)
    | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) =>
        if seenKeepDims then
          Macro.throwError "tl.max: duplicate `keep_dims=` kwarg"
        seenKeepDims := Bool.true
    | `(tritonReduceKwarg| keep_dims=True)
    | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) =>
        if seenKeepDims then
          Macro.throwError "tl.max: duplicate `keep_dims=` kwarg"
        seenKeepDims := Bool.true
        keepDims := Bool.true
    | `(tritonReduceKwarg| return_indices=True) =>
        Macro.throwError "tl.max: `return_indices=True` is only supported through tuple binding"
    | `(tritonReduceKwarg| return_indices=False) =>
        pure ()
    | `(tritonReduceKwarg| $name:ident = $_) =>
        let nm := name.getId.toString
        if nm == "axis" || nm == "keep_dims" then
          Macro.throwError
            ("tl.max: `" ++ nm ++ "=` value is not a recognized literal")
        else
          Macro.throwError
            ("tl.max: unknown kwarg `" ++ nm ++
             "`. Only `axis = N` and `keep_dims = True|False` are supported.")
    | other => ErrorText.unsupported other.raw "argument"
  let kdLit : TSyntax `term ← if keepDims then `(Bool.true) else `(Bool.false)
  match axis? with
  | some axisIdx =>
      let outDims ←
        if keepDims then setNthOne dims axisIdx else eraseNth dims axisIdx
      let axisAt ← axisTerm axisIdx dims.length
      let term ←
        if isNat then
          `(Op.reduceMaxNat $axisAt $kdLit $eTerm)
        else if isInt then
          `(Op.reduceMaxInt $axisAt $kdLit $eTerm)
        else
          `(Op.reduceMax $axisAt $kdLit $eTerm)
      let (ct, cp) ←
        if isNat || isInt then pure (none, none)
        else if promotedToFP32 then
          pure (some (← fp32ComputeExpr term), some DInfo.fp32)
        else floatingComputeArith? "tl.max" term e' e'
      pure ⟨term, outDType, SInfo.dims outDims, ct, cp⟩
  | none =>
      let mut term := eTerm
      for j in [:dims.length] do
        let axisIdx := if keepDims then j else (dims.length - 1 - j)
        let axisAt ← axisTerm axisIdx (if keepDims then dims.length else axisIdx + 1)
        term ←
          if isNat then
            `(Op.reduceMaxNat $axisAt $kdLit $term)
          else if isInt then
            `(Op.reduceMaxInt $axisAt $kdLit $term)
          else
            `(Op.reduceMax $axisAt $kdLit $term)
      let outDims : List (TSyntax `term) ←
        if keepDims then
          let oneLit : TSyntax `term ← `((1 : Nat))
          pure (List.replicate dims.length oneLit)
        else
          pure []
      let (ct, cp) ←
        if isNat || isInt then pure (none, none)
        else if promotedToFP32 then
          pure (some (← fp32ComputeExpr term), some DInfo.fp32)
        else floatingComputeArith? "tl.max" term e' e'
      pure ⟨term, outDType, SInfo.dims outDims, ct, cp⟩

/-- `tl.min` of an integer tile, or `none` for any other operand.

The integer channels have a maximum reduction and no minimum, and model
integers are unbounded, so the minimum is the negated maximum of the negated
values. The result type follows `tl.max`: Triton 3.7.1 gives int32 for int8
and int32 values and keeps int64 and unsigned values. -/
partial def expandReduceMinInteger? (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM (Option EOut) := do
  let e' ← expandExpr env e
  -- Triton widens a Bool tensor to int32 before the reduction.
  if e'.dtype == .bool then
    return ← expandReduceMinInteger? expandExpr env (← `(tritonExpr| ($e).to(tl.int32))) kwargs
  let integer := match e'.dtype with
    | .nat | .int | .int32 | .int8 => Bool.true
    | _ => Bool.false
  unless integer do return none
  let dims := match e'.shape with | .dims ds => ds
  if dims.isEmpty then
    Macro.throwError "tl.min: reduction expects a tile, got scalar"
  let signed ← if e'.dtype == .nat then `(Op.castNatToInt $e'.term) else pure e'.term
  let negated ← `(Op.sub NumericDType.int Broadcast.scalarL (Op.constInt 0) $signed)
  let operand : EOut := ⟨negated, .int, e'.shape, none, none⟩
  let reduced ← expandReduceMax (fun _ _ => pure operand) env e kwargs
  let reducedDims := match reduced.shape with | .dims ds => ds
  let broadcast ← if reducedDims.isEmpty then `(Broadcast.nil) else `(Broadcast.scalarL)
  let minimum ← `(Op.sub NumericDType.int $broadcast (Op.constInt 0) $reduced.term)
  match e'.dtype with
  | .nat => return some ⟨← `(Op.castIntToNat $minimum), .nat, reduced.shape, none, none⟩
  | .int => return some ⟨minimum, .int, reduced.shape, none, none⟩
  | _ => return some ⟨minimum, .int32, reduced.shape, none, none⟩

/-- `tl.sum` of an integer tensor with `dtype`, `keep_dims` or `axis=None`,
written with the conversion and the added axes Triton 3.7.1 makes of them:
`tl.sum(x.to(dtype), axis)` and `tl.expand_dims(…, axis)`. `none` when no such
keyword is present. -/
partial def integerSumForm? (env : Env) (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM (Option (TSyntax `tritonExpr)) := do
  let some (.tensor _ _) := operandInteger? env e | return none
  let mut kept : Array (TSyntax `tritonReduceKwarg) := #[]
  let mut keepDims := Bool.false
  let mut changed := Bool.false
  let mut source := e
  for kw in kwargs do
    match kw with
    | `(tritonReduceKwarg| axis = None) => changed := Bool.true
    | `(tritonReduceKwarg| keep_dims=False) | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) => changed := Bool.true
    | `(tritonReduceKwarg| keep_dims=True) | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) => changed := Bool.true; keepDims := Bool.true
    | `(tritonReduceKwarg| $name:ident=$dt:tritonDType) =>
        if name.getId.eraseMacroScopes != `dtype then return none
        -- A sum in a type below 32 bits would be widened again.
        match dtypeIntegerType? dt with
        | some (.tensor _ width) => if width < 32 then return none
        | some _ => return none
        | none => pure ()
        changed := Bool.true
        source ← `(tritonExpr| ($e:tritonExpr).to($dt:tritonDType))
    | _ => kept := kept.push kw
  unless changed do return none
  let sum ← `(tritonExpr| tl.sum($source:tritonExpr $[, $kept:tritonReduceKwarg]*))
  unless keepDims do return some sum
  match kept.toList with
  | [] => return none
  | [only] => match only with
      | `(tritonReduceKwarg| axis = $n:num) | `(tritonReduceKwarg| $n:num) =>
          return some (← `(tritonExpr| tl.expand_dims($sum:tritonExpr, $n:num)))
      | _ => return none
  | _ => return none

/-- `tl.sum` of an integer tile, or `none` for any other operand.

Triton 3.7.1 gives int32 for int8 and int32 values and keeps int64. Model
integers are unbounded, so a sum that leaves the storage width is outside the
model. The caller rejects `tl.uint32` values, whose sum wraps modulo 2^32. -/
partial def expandReduceSumInteger? (expandExpr : ExprExpander) (env : Env)
    (stx e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM (Option EOut) := do
  let e' ← expandExpr env e
  let integer := match e'.dtype with
    | .nat | .int | .int32 | .int8 => Bool.true
    | _ => Bool.false
  unless integer do return none
  let dims := match e'.shape with | .dims ds => ds
  if dims.isEmpty then
    Macro.throwError "tl.sum: reduction expects a tile, got scalar"
  let mut axis? : Option Nat := none
  for kw in (← wrapNegativeAxes "tl.sum" dims.length kwargs) do
    match kw with
    | `(tritonReduceKwarg| $n:num) | `(tritonReduceKwarg| axis = $n:num) =>
        if axis?.isSome then Macro.throwError "tl.sum: duplicate `axis=` kwarg"
        if n.getNat ≥ dims.length then
          Macro.throwError ("tl.sum: axis `" ++ toString n.getNat ++ "` out of bounds for rank "
            ++ toString dims.length)
        axis? := some n.getNat
    | _ => Macro.throwError "tl.sum: an integer sum supports only `axis = N`"
  let signed ← if e'.dtype == .nat then `(Op.castNatToInt $e'.term) else pure e'.term
  let reduce (input : TSyntax `term) : MacroM (TSyntax `term × List (TSyntax `term)) :=
    match axis? with
    | some axisIdx => do
        let axisAt ← axisTerm axisIdx dims.length
        pure (← `(Op.reduceSumInt $axisAt Bool.false $input), ← eraseNth dims axisIdx)
    | none => do
        let mut term := input
        for j in [:dims.length] do
          let axisAt ← axisTerm (dims.length - 1 - j) (dims.length - j)
          term ← `(Op.reduceSumInt $axisAt Bool.false $term)
        pure (term, [])
  let (sum, outDims) ← reduce signed
  let out : EOut := match e'.dtype with
    | .nat => ⟨sum, .nat, .dims outDims, none, none⟩
    | .int => ⟨sum, .int, .dims outDims, none, none⟩
    | _ => ⟨sum, .int32, .dims outDims, none, none⟩
  let out ← if e'.dtype == .nat then pure { out with term := ← `(Op.castIntToNat $sum) } else pure out
  -- Triton adds the lanes pairwise in a reduction tree, and its debug
  -- configuration checks every addition. Every partial sum lies between the
  -- sum of the negative lanes and the sum of the positive lanes, and some
  -- order of addition reaches each of them; the order is not specified. So
  -- a checked sum has a value only when both lie in the result type, which
  -- implies the total does. Values of one sign need only the total. Without
  -- the check every order gives the total modulo the width. A sum below 32
  -- bits is int32 or uint32.
  if let some width := unsignedWidth? env stx then
    return some (← fitInteger Bool.false (max 32 width) "tl.sum" out)
  let width := max 32 ((signedWidthIn env stx).getD 32)
  if e'.dtype == .nat || width ≥ 64 then
    return some (← fitInteger Bool.true width "tl.sum" out)
  let ty ← intTypeTerm Bool.true width
  let shapeTerm ← e'.shape.term
  let (bc, _) ← broadcastTerm e'.shape SInfo.scalar "tl.sum"
  let zero ← `(Op.full $shapeTerm (Op.constInt 0))
  let (positive, _) ← reduce (← `(Op.where (Op.gt ComparableDType.int $bc $signed (Op.constInt 0)) $signed $zero))
  let (negative, _) ← reduce (← `(Op.where (Op.lt ComparableDType.int $bc $signed (Op.constInt 0)) $signed $zero))
  let (andBc, _) ← broadcastTerm out.shape out.shape "tl.sum"
  -- The extreme partial sums are recorded as checked results whose values
  -- are discarded (`x ≥ x`): a machine model that checks additions requires
  -- them in the type, and one that wraps adds no condition. The total is
  -- itself a checked result of the type.
  let positive ← `(Op.intFit $ty $positive)
  let negative ← `(Op.intFit $ty $negative)
  let bounded ← `(Op.boolAnd $andBc
    (Op.ge ComparableDType.int $andBc $positive $positive)
    (Op.ge ComparableDType.int $andBc $negative $negative))
  return some { out with term := ← `(Op.intRequire $bounded (Op.intFit $ty $out.term)) }

/-- The right operand of `tl.dot(a, b)`, its batch and inner lengths written as
those of `a`. Triton 3.7.1 (`semantic.dot`) takes two operands of rank 2, or
two of rank 3 with one batch length, and the last length of `a` is the
second-last of `b`. -/
def dotRight (a b : EOut) : MacroM EOut := do
  let .dims aDims := a.shape
  let .dims bDims := b.shape
  if aDims.length < 2 then
    Macro.throwError "tl.dot: LHS must have rank ≥ 2"
  if bDims.length < 2 then
    Macro.throwError "tl.dot: RHS must have rank ≥ 2"
  if aDims.length != bDims.length then
    Macro.throwError
      ("tl.dot: rank mismatch — LHS rank " ++ toString aDims.length ++
       ", RHS rank " ++ toString bDims.length)
  if aDims.length > 3 then
    Macro.throwError
      ("tl.dot: operands of rank " ++ toString aDims.length ++
       ": Triton rejects this (both inputs must be 2D or 3D)")
  let wanted := SInfo.dims (aDims.dropLast.dropLast ++ [aDims.getLast!, bDims.getLast!])
  unless b.shape.sameLengths wanted do
    Macro.throwError ("tl.dot: the shapes " ++ a.shape.shown ++ " and " ++ b.shape.shown ++
      " do not fit: the last length of the left operand must be the second-last of the right one, " ++
      "and their batch lengths must agree")
  valueAtShape "tl.dot" b wanted

/-- Lower a `tl.dot(a, b)` to `Op.dot a b` (or `Op.dotInt` on the `.int`
channel).

Algorithm-typed operands retain the real-channel dot. Explicit floating
operands/results use `Op.dotTyped`, so the original input channels and the
selected output type survive nested arithmetic and stores. Integer operands
use `Op.dotInt`. Mixed integer/floating operands are rejected. -/
partial def expandDot (expandExpr : ExprExpander) (env : Env)
    (a b : TSyntax `tritonExpr) (options : Option (TSyntax `term) := none)
    (resultHint : Option DInfo := none) : MacroM EOut := do
  let aRaw ← expandExpr env a
  let bRaw ← expandExpr env b
  -- Triton 3.7.1 on CUDA takes int8 and floating operands only.
  for (e, out) in [(a, aRaw), (b, bRaw)] do
    let wrong := out.dtype == .int32 || match operandInteger? env e with
      | some (.tensor signed width) => !(signed && width == 8)
      | some .bool => Bool.true
      | _ => Bool.false
    if wrong then
      Macro.throwErrorAt e "tl.dot: an operand that is neither int8 nor floating: Triton rejects this"
  let a0 := aRaw.forgetStorageWidth
  let b0 ← dotRight a0 bRaw.forgetStorageWidth
  -- Its two floating operands have one type.
  -- A value on the default carrier with no declared precision is not a
  -- known type and is not compared.
  let floatKind (e : EOut) : Option DInfo :=
    if e.dtype == .real then (if e.computeDType? == some .fp32 then some .fp32 else none)
    else some e.dtype
  let differ := match floatKind a0, floatKind b0 with
    | some left, some right => left != right
    | _, _ => Bool.false
  if a0.dtype != .int && b0.dtype != .int && differ then
    Macro.throwError
      "tl.dot: operands of two floating types: Triton rejects this. Convert one of them explicitly"
  if (a0.dtype == .int) != (b0.dtype == .int) then
    Macro.throwError
      ("tl.dot: mixed operand dtypes — both operands must be int "
        ++ "(integer tl.dot, `Op.dotInt`) or both float (`Op.dot`); "
        ++ "cast the odd side first (nat values: `tl.cast(x, tl.int32)`)")
  let outDType : DInfo := if a0.dtype == .int then .int else .real
  -- Typed dot consumes its operands directly, without artificial widening casts.
  let a' := a0
  let b' := b0
  let aDims := match a'.shape with | .dims ds => ds
  let bDims := match b'.shape with | .dims ds => ds
  let aBatch := aDims.dropLast.dropLast
  -- aDims = batch ++ [aM, aK], bDims = batch ++ [aK, bN]
  let aM := aDims[aDims.length - 2]!
  let aK := aDims[aDims.length - 1]!
  let bN := bDims[bDims.length - 1]!
  -- Triton 3.7.1 on NVIDIA asserts K ≥ 16, or K ≥ 32 for 8-bit operands
  -- (`min_dot_size` in `backends/nvidia/compiler.py`). M and N may be 1.
  let eightBit := aRaw.dtype == .int8 || aRaw.dtype == .f8e4 || aRaw.dtype == .f8e5
  let minK := if eightBit then 32 else 16
  if let some k := lengthValue? aK then
    if k < minK then
      Macro.throwError ("tl.dot: K = " ++ toString k ++ " is below " ++ toString minK ++
        ", the smallest inner dimension Triton accepts for these operands")
  -- Pin the implicit `batch` / `M` / `K` / `N` arguments via named
  -- positions; the unification `batch ++ [M, K] = ...` is not
  -- invertible automatically through `List.append`.
  let rec batchTerm : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : TileShape))
    | d :: rest => do
        let tail ← batchTerm rest
        `($d :: $tail)
  let batchT ← batchTerm aBatch
  let optionsT ← match options with
    | some term => pure term
    | none => `(({} : DotOptions))
  if outDType == .int then
    let opTerm ← `(Op.dotInt (options := $optionsT) (batch := $batchT)
      (M := $aM) (K := $aK) (N := $bN) $a'.term $b'.term)
    return ⟨opTerm, .int, .dims (aBatch ++ [aM, bN]), none, none⟩
  let typed := a'.dtype != .real || b'.dtype != .real ||
    (resultHint.isSome && resultHint != some .fp32 && resultHint != some .real)
  if !typed then
    let opTerm ← `(Op.dot (options := $optionsT) (batch := $batchT)
      (M := $aM) (K := $aK) (N := $bN) $a'.term $b'.term)
    -- The legacy value channel can carry explicitly fp32 operands. Preserve
    -- their compute precision through the dot and subsequent arithmetic.
    let (computeTerm?, computeDType?) ← floatingComputeArith? "tl.dot" opTerm a' b'
    return ⟨opTerm, .real, .dims (aBatch ++ [aM, bN]), computeTerm?, computeDType?⟩
  -- Triton's fp32 and bf16 operands produce fp32; fp16/fp8 operands use the
  -- selected result type, defaulting to fp32. Result dtype is part of the dot.
  if resultHint == some .bf16 then
    Macro.throwError "tl.dot: bfloat16 output requires a float32/float16 dot followed by a cast"
  let out := if a'.dtype == .fp32 || a'.dtype == .bf16 || a'.computeDType? == some .fp32 then DInfo.fp32
    else resultHint.getD .fp32
  if out != .fp32 && out != .fp16 then
    Macro.throwError "tl.dot: typed floating results require float16 or float32"
  let leftProof ← a'.dtype.floatProof
  let rightProof ← b'.dtype.floatProof
  let outProof ← out.floatProof
  let opTerm ← `(Op.dotTyped $leftProof $rightProof $outProof
    (options := $optionsT) (batch := $batchT) (M := $aM) (K := $aK) (N := $bN)
    $a'.term $b'.term)
  return ⟨opTerm, out, .dims (aBatch ++ [aM, bN]), none, none⟩

/-- Preserve the explicit dot accumulator as part of the opaque operation.
Triton 3.7.1 defaults out_dtype to fp32 even when an accumulator is supplied;
fp16 accumulation requires an explicit matching out_dtype. -/
partial def expandDotAcc (expandExpr : ExprExpander) (env : Env)
    (a b acc : TSyntax `tritonExpr) (options : Option (TSyntax `term) := none)
    (resultHint : Option DInfo := none) : MacroM EOut := do
  let acc' ← expandExpr env acc
  let hint := resultHint.getD .fp32
  let dot ← expandDot expandExpr env a b options (some hint)
  ensureShape dot.shape acc'.shape "tl.dot accumulator"
  let acc' ← valueAtShape "tl.dot accumulator" acc' dot.shape
  if dot.dtype == .int then
    ensureDType .int acc'.dtype "tl.dot accumulator"
    let (bc, outShape) ← broadcastTerm dot.shape acc'.shape "tl.dot accumulator"
    -- The accumulator is added inside `tt.dot`, not by a checked `+`: the
    -- sum keeps its low 32 bits in every Triton configuration.
    return ⟨← `(Op.intFit ⟨IntType.i32, FitKind.wraps⟩
        (Op.add NumericDType.int $bc $dot.term $acc'.term)),
      .int, outShape, none, none⟩
  unless acc'.dtype == .real || acc'.dtype == .fp32 || acc'.dtype == .fp16 do
    Macro.throwError "tl.dot accumulator must have float16 or float32 precision"
  let declared := if acc'.dtype == .real then DInfo.fp32 else acc'.dtype
  if hint != declared then
    Macro.throwError "tl.dot: out_dtype must match accumulator precision"
  let actual := if dot.dtype == .real then DInfo.fp32 else dot.dtype
  ensureDType actual declared "tl.dot accumulator"
  let a' ← expandExpr env a
  let b' ← dotRight a' (← expandExpr env b)
  let .dims aDims := a'.shape
  let .dims bDims := b'.shape
  let rec batchTerm : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : TileShape))
    | d :: rest => do
        let tail ← batchTerm rest
        `($d :: $tail)
  let batchT ← batchTerm (aDims.dropLast.dropLast)
  let aM := aDims[aDims.length - 2]!
  let aK := aDims[aDims.length - 1]!
  let bN := bDims[bDims.length - 1]!
  let left ← a'.dtype.floatProof
  let right ← b'.dtype.floatProof
  let out ← acc'.dtype.floatProof
  let optionsT ← match options with
    | some term => pure term
    | none => `(({} : DotOptions))
  let term ← `(Op.dotAcc $left $right $out (batch := $batchT)
    (M := $aM) (K := $aK) (N := $bN) $a'.term $b'.term $acc'.term $optionsT)
  let (ct, cp) ← if acc'.dtype == .real then
    floatingComputeArith? "tl.dot accumulator" term acc' acc'
    else pure (none, none)
  return ⟨term, acc'.dtype, dot.shape, ct, cp⟩

/-- Dot options are compile-time choices, retained even in nested expressions.
Unknown or repeated options are rejected instead of silently losing precision. -/
def expandDotOptions (kwargs : Array (TSyntax `tritonReduceKwarg)) :
    MacroM (TSyntax `term × Option DInfo) := do
  let mut resultHint : Option DInfo := none
  let mut result ← `(({} : DotOptions))
  let mut seen : List String := []
  for kw in kwargs do
    let (name, updated) ← match kw with
      | `(tritonReduceKwarg| out_dtype=$dt:tritonDType) => do
          let info ← expandDType dt
          resultHint := some info
          let dtype ← info.term
          pure ("out_dtype", ← `({ $result with outDType := some $dtype }))
      | `(tritonReduceKwarg| input_precision=$mode:str) => do
          unless ["tf32", "tf32x3", "ieee", "bf16x3", "bf16x6"].contains mode.getString do
            Macro.throwError
              ("tl.dot: input_precision `" ++ mode.getString ++
                "` is not one of tf32, tf32x3, ieee, bf16x3, bf16x6; Triton rejects this")
          pure ("input_precision", ← `({ $result with inputPrecision := some $mode }))
      | `(tritonReduceKwarg| $key:ident=$value:tritonExpr) => do
          let name := key.getId.toString
          let term ← match value with
            | `(tritonExpr| True) | `(tritonExpr| true) => `(Bool.true)
            | `(tritonExpr| False) | `(tritonExpr| false) => `(Bool.false)
            | `(tritonExpr| $($t:term)) => pure t
            | `(tritonExpr| $n:num) => pure ⟨n.raw⟩
            | `(tritonExpr| $i:ident) => pure ⟨i.raw⟩
            | _ => Macro.throwError "tl.dot options require compile-time values"
          match name with
          | "allow_tf32" => pure (name, ← `({ $result with allowTF32 := some $term }))
          | "input_precision" => pure (name, ← `({ $result with inputPrecision := some $term }))
          | "max_num_imprecise_acc" =>
              pure (name, ← `({ $result with maxNumImpreciseAcc := some $term }))
          | _ => Macro.throwError ("tl.dot: unsupported option `" ++ name ++ "`")
      | _ => Macro.throwError "tl.dot: unsupported option"
    if seen.contains name then Macro.throwError ("tl.dot: repeated option `" ++ name ++ "`")
    seen := name :: seen
    result := updated
  if seen.contains "allow_tf32" && seen.contains "input_precision" then
    Macro.throwError "tl.dot: specify only one of allow_tf32 and input_precision"
  return (result, resultHint)

/-- Triton 3.7.1 validates every block shape (`_utils.validate_block_shape`):
each dimension `d` satisfies `d & (d - 1) == 0` (so `0` passes), and the
element count is at most `TRITON_MAX_TENSOR_NUMEL = 2^20`. Literal
dimensions are known here; `$(...)` dimensions are not checked. -/
def rejectInvalidBlockShape (ctx : String) (dims : Array (TSyntax `tritonExpr)) : MacroM Unit := do
  let mut numel : Nat := 1
  let mut known := Bool.true
  for d in dims do
    match pythonIntegerLiteralValue? d with
    | some value =>
        if value < 0 || (value.toNat &&& (value.toNat - 1)) != 0 then
          Macro.throwErrorAt d (ctx ++ ": the dimension " ++ toString value ++
            " is not a power of 2: Triton rejects this")
        numel := numel * value.toNat
    | none => known := Bool.false
  if known && !dims.isEmpty && numel > 2 ^ 20 then
    Macro.throwError (ctx ++ ": " ++ toString numel ++
      " elements exceed Triton's maximum of 1048576: Triton rejects this")

partial def expandShapeDims (ctx : String) (dims : Array (TSyntax `tritonExpr)) :
    MacroM (TSyntax `term × SInfo) := do
  rejectInvalidBlockShape ctx dims
  let mut dimTerms : Array (TSyntax `term) := #[]
  for d in dims do
    checkPowerOfTwoDim ctx d
    dimTerms := dimTerms.push (← natDimTerm ctx d)
  let rec shapeTerm : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : TileShape))
    | d :: rest => do
        let tail ← shapeTerm rest
        `($d :: $tail)
  let shape ← shapeTerm dimTerms.toList
  checkTensorNumel ctx (.dims dimTerms.toList)
  pure (shape, .dims dimTerms.toList)

/-- Lower `tl.full([dims*], value)` to `Op.full`. The DSL value is
restricted to a real / nat scalar (its dtype propagates to the resulting
tile). The shape list may be any rank including empty (which degenerates
to the scalar value itself, matching `Op.full shape (Op.const v) = v`
for `shape = []`). -/
partial def expandFull (expandExpr : ExprExpander) (env : Env)
    (dims : Array (TSyntax `tritonExpr)) (v : TSyntax `tritonExpr)
    (dtypeHint : Option DInfo := none) :
    MacroM EOut := do
  let targetDType := dtypeHint.getD .real
  -- A named integer fills a signed tensor in that type, as a written one does.
  let v ←
    if [some DInfo.int, some .int8, some .int32].contains dtypeHint then
      match ← namedPythonInteger? env v with
      | some (term, Bool.true) => `(tritonExpr| $($term))
      | some (term, Bool.false) => `(tritonExpr| $(($term : Int)))
      | none => pure v
    else pure v
  let v'' ←
    match dtypeHint with
    | some .nat =>
        match v with
        | `(tritonExpr| $n:num) =>
            pure ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
        | _ =>
            match ← expandLeanAntiquoteAs? targetDType v with
            | some out => pure out
            | none => expandExpr env v
    | some .int =>
        match v with
        | `(tritonExpr| $n:num) =>
            let t : TSyntax `term := ⟨Syntax.mkNumLit (toString n.getNat)⟩
            pure ⟨← `(Op.constInt ($t : Int)), .int, SInfo.scalar, none, none⟩
        -- A negative Python integer fills a signed tensor with itself.
        | `(tritonExpr| -$n:num) =>
            let t : TSyntax `term := ⟨Syntax.mkNumLit (toString n.getNat)⟩
            pure ⟨← `(Op.constInt (-($t : Int))), .int, SInfo.scalar, none, none⟩
        | _ =>
            match ← expandLeanAntiquoteAs? targetDType v with
            | some out => pure out
            | none => expandExpr env v
    | some .int8 | some .int32 =>
        match v with
        | `(tritonExpr| -$n:num) =>
            let t : TSyntax `term := ⟨Syntax.mkNumLit (toString n.getNat)⟩
            pure ⟨← `(Op.constInt (-($t : Int))), .int, SInfo.scalar, none, none⟩
        | _ =>
            match ← expandLeanAntiquoteAs? targetDType v with
            | some out => pure out
            | none => expandExpr env v
    | _ => do
        let number? ← if dtypeHint == some .bool then pure none else namedPythonNumber? env v
        let v := number?.getD v
        match ← expandLeanAntiquoteAs? targetDType v with
        | some out => pure out
        | none => expandExpr env v
  if dtypeHint.isNone && (pythonDoubleMarker? v''.term).isSome then
    Macro.throwError "tl.full: a Python float computed from a tl.static_range index needs an explicit floating dtype"
  let v' ←
    if let some hint := dtypeHint then
      if v''.dtype == .real && hint != .real then
        let srcProof ← DInfo.floatProof .real
        let dstProof ← hint.floatProof
        pure ⟨← `(Op.castFloat $srcProof $dstProof $v''.term), hint, v''.shape, none, none⟩
      else pure v''
    else pure v''
  -- Value must be a scalar; tile-shaped values aren't broadcast here.
  match v'.shape with
  | .dims [] => pure ()
  | _ => Macro.throwError "tl.full: value must be a scalar (rank-0)"
  -- Each dim is a tritonExpr; its surface form may be `$(t)` (a Lean
  -- `Nat` antiquote) or a numeral. We extract a plain `term` per dim
  -- without going through `expandExpr` (which would promote the dim to
  -- an `Op`). The user is responsible for keeping dims consistent with
  -- the surrounding code; the macro just stitches them into the
  -- `TileShape` literal that types the result.
  -- Wrap every dim in `(_ : Nat)` so its `termKey` matches what
  -- `tl.arange(0, end)` emits (which also wraps); without this,
  -- `tl.full([\$(M)], …)` would not broadcast against `[M]`-shaped
  -- tiles produced by arange.
  let (shape, shapeInfo) ← expandShapeDims "tensor shape" dims
  pure ⟨← `(Op.full $shape $v'.term), v'.dtype, shapeInfo, none, none⟩

/-- The scalar of `tl.full(…, v, tl.int1)`: a Python number is true unless it is
zero, and a tensor is compared with zero. -/
partial def boolFillValue (expandExpr : ExprExpander) (env : Env) (v : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  let written (truth : Bool) : MacroM (TSyntax `tritonExpr) :=
    if truth then `(tritonExpr| true) else `(tritonExpr| false)
  match v with
  | `(tritonExpr| $n:num) | `(tritonExpr| -$n:num) => written (n.getNat != 0)
  | `(tritonExpr| $n:scientific) | `(tritonExpr| -$n:scientific) => written (n.getScientific.1 != 0)
  | _ =>
      if let some (term, _) ← namedPythonInteger? env v then
        return ← `(tritonExpr| $(decide ($term ≠ 0)))
      if (← expandExpr env v).dtype == .bool then return v
      `(tritonExpr| ($v) != 0)

/-- The fill value of `tl.full`. Triton 3.7.1 converts a tensor to the element
type with `tl.cast`; a value that has the type already, and a number, stay as
they are written. A Bool is 0 or 1, also one that the compiler knows. -/
def convertedFill (expandExpr : ExprExpander) (env : Env) (v : TSyntax `tritonExpr)
    (dt : TSyntax `tritonDType) : MacroM (TSyntax `tritonExpr) := do
  let converted : MacroM (TSyntax `tritonExpr) := `(tritonExpr| tl.cast($v:tritonExpr, $dt:tritonDType))
  if boolLiteralSyntax env v || operandInteger? env v == some .bool || (withoutParens v matches `(tritonExpr| not $_)) then
    if (← expandDType dt) == .bool then return v else return ← converted
  if isPythonNumber env v || compileTimeConstant env v then return v
  if let some type := operandInteger? env v then
    if dtypeIntegerType? dt == some type then return v else return ← converted
  let value ← expandExpr env v
  let type? : Option DInfo := match value.dtype with
    | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 => some value.dtype
    | .real => match value.computeDType? with
      | some .fp32 => some .fp32
      | some .real => some .real
      | _ => none
    | _ => none
  match type? with
  | some type => if type == (← expandDType dt) then return v else converted
  | none => return v

partial def expandComputeFull (expandExpr : ExprExpander) (env : Env)
    (dims : Array (TSyntax `tritonExpr)) (v : TSyntax `tritonExpr)
    (dt : TSyntax `tritonDType) : MacroM EOut := do
  let v ← convertedFill expandExpr env v dt
  if (← expandDType dt) == .bool then
    return ← expandFull expandExpr env dims (← boolFillValue expandExpr env v) (dtypeHint := some .bool)
  let double := (← expandDType dt) == .real
  if (← expandDType dt) != .fp32 && !double then
    let unsigned? ← match dt with
      | `(tritonDType| tl.uint8) => pure (some (← `(IntType.u8)))
      | `(tritonDType| tl.uint16) => pure (some (← `(IntType.u16)))
      | `(tritonDType| tl.uint32) => pure (some (← `(IntType.u32)))
      | `(tritonDType| tl.uint64) => pure (some (← `(IntType.u64)))
      | _ => pure none
    let narrow? : Option Nat := match dt with
      | `(tritonDType| tl.int8) => some 8
      | `(tritonDType| tl.int16) => some 16
      | `(tritonDType| tl.int32) => some 32
      | _ => none
    -- Each branch of a choice is converted as a fill value of its own.
    if let some (a, c, b) := Constants.choiceParts? v then
      if let some (.tensor signed width) := dtypeIntegerType? dt then
        let (low, high) := integerTypeRange signed width
        let negative (e : TSyntax `tritonExpr) : Bool := (indexNeedsFit.choices e).any fun e => (literalInteger? e).any (· < 0)
        let outside (e : TSyntax `tritonExpr) : Bool := (indexNeedsFit.choices e).any fun e =>
          (literalInteger? e).all fun value => value < low || high < value
        if !signed && certainPythonInteger env v && staticConditionSyntax env c && negative v &&
            (indexNeedsFit.choices v).any (fun e => (literalInteger? e).any (high < ·)) then
          Macro.throwErrorAt v "tl.full: one value of this choice is negative, which Triton rejects for an unsigned \
            type, and another is above the type. Write the choice as an `if`"
        if certainPythonInteger env v && staticConditionSyntax env c && outside v && (signed || !negative v) then
          return ← expandExpr env (← `(tritonExpr|
            (tl.full([$dims,*], $a, $dt:tritonDType) if $c else tl.full([$dims,*], $b, $dt:tritonDType))))
    if let some (term, natural) ← namedPythonInteger? env v then
      -- A constexpr integer that may be negative fills an unsigned tensor only
      -- where the type holds it; Triton rejects another one.
      if let (some type, Bool.false) := (unsigned?, natural) then
        let value ← `(Op.castIntToNat (Op.intFit ⟨$type, FitKind.undefined⟩ (Op.constInt $term)))
        let (shape, shapeInfo) ← expandShapeDims "tensor shape" dims
        return ⟨← `(Op.full $shape $value), .nat, shapeInfo, none, none⟩
      -- Another one leaves the bits that the type has, as a written one does.
      if unsigned?.isSome then
        return ← expandFull expandExpr env dims (← `(tritonExpr| tl.cast($v:tritonExpr, $dt:tritonDType)))
          (dtypeHint := some (← expandDType dt))
      -- A signed fill value passes through an int64.
      if let some width := narrow? then
        let widthLit := Syntax.mkNumLit (toString width)
        let value ← if natural then `((($term : Nat) : Int)) else `(($term : Int))
        let (shape, shapeInfo) ← expandShapeDims "tensor shape" dims
        return ⟨← `(Op.full $shape (Op.intToSigned $widthLit
          (Op.intFit ⟨IntType.i64, FitKind.undefined⟩ (Op.constInt $value)))), .int, shapeInfo, none, none⟩
    let filled ← expandFull expandExpr env dims v (dtypeHint := some (← expandDType dt))
    -- fp64 shares the real register with fp32: the record tells them apart.
    return if filled.dtype == .real then { filled with computeDType? := some .real } else filled
  -- A Python float is a double: each one of a choice fills an fp64 tensor as such. A Python
  -- integer is converted to the type of the tensor, and so is each one of a choice.
  if let some (a, c, b) := Constants.choiceParts? v then
    if staticConditionSyntax env c || compileTimeConstant env c then
      if certainPythonInteger env v || (double && (indexNeedsFit.choices v).any floatConstantSyntax) then
        return ← expandExpr env (← `(tritonExpr|
          (tl.full([$dims,*], $a, $dt:tritonDType) if $c else tl.full([$dims,*], $b, $dt:tritonDType))))
  let v := (← namedPythonNumber? env v).getD v
  let value ←
    match ← expandLeanAntiquoteAs? .real v with
    | some out => pure out
    | none => expandExpr env v
  match value.shape with
  | .dims [] => pure ()
  | _ => Macro.throwError "tl.full: value must be a scalar (rank-0)"
  let (shape, shapeInfo) ← expandShapeDims "tensor shape" dims
  if double then
    -- A Python float from a `tl.static_range` index is the double itself.
    let fill ← match pythonDoubleMarker? value.term with
      | some d => pure d
      | none => value.floatingTerm
    return ⟨← `(Op.full $shape $value.term), .real, shapeInfo,
      some (← `(ComputeExpr.compute (ComputeOp.full $shape (ComputeOp.alg ComputeDType.fp64 $fill)))),
      some .real⟩
  let cdtype ← expandComputeDType dt
  let cdt ← cdtype.term
  let algDType := cdtype.algDType
  let algFull ← `(Op.full $shape $value.term)
  let computeFull ←
    `(ComputeExpr.compute
        (ComputeOp.full $shape
          (ComputeOp.alg $cdt $value.term)))
  pure ⟨algFull, algDType, shapeInfo, some computeFull, some .fp32⟩

partial def expandComputeZeros (expandExpr : ExprExpander) (env : Env)
    (dims : Array (TSyntax `tritonExpr)) (dt : TSyntax `tritonDType) :
    MacroM EOut := do
  let zero ← `(tritonExpr| 0)
  expandComputeFull expandExpr env dims zero dt

/-- Lower `tl.trans(e)` to `Op.transpose`. Rank-≥ 2 required; the
trailing two dims are swapped, any leading dims pass through as the
`batch` prefix. The input shape's `SInfo.dims` already lists
outermost-first, so picking off the last two and rebuilding
`batch ++ [N, M]` is straightforward. -/
partial def expandTranspose (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) : MacroM EOut := do
  let e' ← expandExpr env e
  let dims := match e'.shape with | .dims ds => ds
  if dims.length < 2 then
    Macro.throwError
      ("tl.trans: rank-≥ 2 input required, got rank " ++ toString dims.length ++
       ". (Triton `.T` / `tl.trans` swaps the trailing two axes; on a rank-1 tile use `tl.expand_dims` first.)")
  let batch := dims.dropLast.dropLast
  let M := dims[dims.length - 2]!
  let N := dims[dims.length - 1]!
  -- Build a `TileShape` term for `batch` so the elaborator pins the
  -- implicit `batch` argument (the unification `batch ++ [M, N] = ...`
  -- is not invertible automatically through `List.append`).
  let rec batchTerm : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : TileShape))
    | d :: rest => do
        let tail ← batchTerm rest
        `($d :: $tail)
  let batchT ← batchTerm batch
  keepFloatingPrecision "tl.trans" (← `(Op.transpose (batch := $batchT) (M := $M) (N := $N) $e'.term))
    e' e'.dtype (.dims (batch ++ [N, M]))

partial def shapeTermOfDims (dims : List (TSyntax `term)) : MacroM (TSyntax `term) := do
  (SInfo.dims dims).term

partial def literalProduct? (dims : List (TSyntax `term)) : Option Nat :=
  dims.foldl
    (fun acc d => do
      let p ← acc
      let n ← lengthValue? d
      some (p * n))
    (some 1)

partial def coordProjTerm (idx : TSyntax `term) (pos : Nat) :
    MacroM (TSyntax `term) := do
  let mut cursor := idx
  for _ in [:pos] do
    cursor ← `(($cursor).2)
  `(($cursor).1)

partial def indexTupleTerm : List (TSyntax `term) → MacroM (TSyntax `term)
  | [] => `(PUnit.unit)
  | c :: rest => do
      let tail ← indexTupleTerm rest
      `(($c, $tail))

partial def validatePermutation (rank : Nat) (axes : List Nat) (ctx : String) :
    MacroM Unit := do
  unless axes.length == rank do
    Macro.throwError
      (ctx ++ ": permutation length " ++ toString axes.length ++
       " does not match rank " ++ toString rank)
  for ax in axes do
    if ax ≥ rank then
      Macro.throwError
        (ctx ++ ": axis `" ++ toString ax ++ "` out of bounds for rank " ++
         toString rank)
  for i in [:rank] do
    unless axes.count i == 1 do
      Macro.throwError
        (ctx ++ ": axes must be a permutation of 0.." ++ toString (rank - 1))

partial def expandPermute (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) (axesStx : List (TSyntax `num)) :
    MacroM EOut := do
  let e' ← expandExpr env e
  let dims := match e'.shape with | .dims ds => ds
  let axes := axesStx.map (fun n => n.getNat)
  validatePermutation dims.length axes "tl.permute"
  let outDims := axes.map (fun ax => dims[ax]!)
  let outShape ← shapeTermOfDims outDims
  let idx : TSyntax `term ← `(idx)
  let mut inputCoords : List (TSyntax `term) := []
  for inputAxis in [:dims.length] do
    let outPos := axes.idxOf inputAxis
    if outPos == axes.length then
      Macro.throwError "internal error: validated permutation lost an axis"
    inputCoords := inputCoords ++ [← coordProjTerm idx outPos]
  let mapBody ← indexTupleTerm inputCoords
  keepFloatingPrecision "tl.permute" (← `(Op.remap $outShape (fun idx => $mapBody) $e'.term))
    e' e'.dtype (.dims outDims)

/-- `tl.flip(e, dim)`. As Triton 3.7.1 (`standard.flip`) asserts
`-rank <= dim < rank` and then adds `rank` to a negative `dim`. -/
partial def expandFlip (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) (dimArg : Int) : MacroM EOut := do
  let e' ← expandExpr env e
  let dims := match e'.shape with | .dims ds => ds
  if dims.isEmpty then
    Macro.throwError "tl.flip: rank-≥ 1 input required"
  let rank : Int := dims.length
  if dimArg < -rank || dimArg ≥ rank then
    Macro.throwError
      ("tl.flip: axis `" ++ toString dimArg ++ "` out of bounds for rank " ++
       toString dims.length)
  -- Triton splits the axis into axes of length 2. A tensor with one axis of
  -- length 1 has none left, and `tl.flip` does not compile.
  if (match e'.shape with | .dims [length] => termIsOne length | _ => Bool.false) then
    Macro.throwErrorAt e "tl.flip: Triton rejects a tensor with one element and one axis"
  let axisIdx : Nat := (if dimArg < 0 then dimArg + rank else dimArg).toNat
  if let [length] := dims then
    if (lengthValue? length).isNone then
      -- Keep the last of Triton's binary axes separate. For a valid block
      -- length this has exactly the original size, except at length one
      -- where [0, 2] fails the launch's shape check.
      let shape ← e'.shape.term
      let pairs ← `(Op.remap [$length / 2, 2] (TileShape.flipPairIndex $length) $e'.term)
      return ← keepFloatingPrecision "tl.flip" (← `(Op.reshape $shape $pairs)) e' e'.dtype e'.shape
  reverseAxis e' axisIdx

partial def parseFlipKwargs (kwargs : TSyntaxArray `tritonReduceKwarg) :
    MacroM Int := do
  let mut axis? : Option Int := none
  for kw in kwargs do
    match kw with
    -- Triton 3.7.1's `flip(x, dim=None)` has no `axis` parameter.
    | `(tritonReduceKwarg| axis = $_:num) | `(tritonReduceKwarg| axis = - $_:num)
    | `(tritonReduceKwarg| axis=None) =>
        Macro.throwError "tl.flip: Triton has no `axis` keyword here; write `dim = N`"
    | `(tritonReduceKwarg| - $n:num) =>
        if axis?.isSome then
          Macro.throwError "tl.flip: duplicate dim argument"
        axis? := some (-(n.getNat : Int))
    | `(tritonReduceKwarg| $name:ident = $val:tritonExpr) =>
        let nm := name.getId.toString
        unless nm == "dim" do
          Macro.throwError
            ("tl.flip: unsupported kwarg `" ++ nm ++ "`. Only `dim = N` is supported.")
        if axis?.isSome then
          Macro.throwError "tl.flip: duplicate dim argument"
        match pythonIntegerLiteralValue? val with
        | some v => axis? := some v
        | none => Macro.throwError "tl.flip: `dim=` must be a numeric literal"
    | `(tritonReduceKwarg| keep_dims=False)
    | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) =>
        Macro.throwError "tl.flip: `keep_dims` is not supported"
    | `(tritonReduceKwarg| keep_dims=True)
    | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) =>
        Macro.throwError "tl.flip: `keep_dims` is not supported"
    | other => ErrorText.unsupported other.raw "argument"
  match axis? with
  | some ax => pure ax
  | none => Macro.throwError "tl.flip: explicit `dim = N` is required"

/-- `tl.reshape`, `tl.ravel` and `tl.unsqueeze` of Triton 3.7.1 count the
elements of a block; a scalar tensor has none and does not compile. -/
def rejectScalarTensor (what : String) (e : TSyntax `tritonExpr) (value : EOut) : MacroM Unit := do
  let .dims dims := value.shape
  if dims.isEmpty then
    Macro.throwErrorAt e (what ++ ": a scalar tensor cannot be reshaped; Triton rejects this. " ++
      "Use tl.expand_dims")

partial def expandReshapeLike (expandExpr : ExprExpander) (env : Env) (ctx : String)
    (e : TSyntax `tritonExpr) (dims : Array (TSyntax `tritonExpr)) :
    MacroM EOut := do
  rejectCompileTimeConstant env ctx e
  let e' ← expandExpr env e
  -- `tl.reshape(x, [])` of a scalar tensor is the tensor.
  if dims.isEmpty && e'.shape.eq SInfo.scalar then return e'
  rejectScalarTensor ctx e e'
  for d in dims do checkPowerOfTwoDim ctx d
  let (outShape, outDims) ← natListTerm ctx dims
  checkTensorNumel ctx (SInfo.dims outDims)
  let inDims := match e'.shape with | .dims ds => ds
  match literalProduct? inDims, literalProduct? outDims with
  | some inProduct, some outProduct =>
      unless inProduct == outProduct do
        Macro.throwError (ctx ++ ": literal element-count mismatch (" ++ toString inProduct ++
           " input elements vs " ++ toString outProduct ++ " output elements)")
  | _, _ => pure ()
  -- Reshaping only changes coordinates. Keep the operand's arithmetic
  -- precision so later operations still use its FP32/FP64 backend.
  let operand ← if e'.dtype == .real && e'.computeDType?.isSome then
      e'.scopedFloatingTerm else pure e'.term
  let term ← `(Op.reshape $outShape $operand)
  let (computeTerm?, computeDType?) ← floatingComputeArith? ctx term e' e'
  pure ⟨term, e'.dtype, .dims outDims, computeTerm?, computeDType?⟩

partial def expandRavel (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) : MacroM EOut := do
  rejectCompileTimeConstant env "tl.ravel" e
  let e' ← expandExpr env e
  rejectScalarTensor "tl.ravel" e e'
  let dims := match e'.shape with | .dims ds => ds
  let product ←
    match dims with
    | [] => `((1 : Nat))
    | d :: rest => do
        let mut acc := d
        for next in rest do
          acc ← `($acc * $next)
        pure acc
  let outShape ← shapeTermOfDims [product]
  keepFloatingPrecision "tl.ravel" (← `(Op.reshape $outShape $e'.term)) e' e'.dtype (.dims [product])

/-- `tl.squeeze(x, dim)`. Triton 3.7.1 asserts `x.shape[dim] == 1` and
reshapes to `x.shape[:dim] + x.shape[dim + 1:]`. With `dim = -1` that second
slice is the whole shape, so Triton keeps every axis; the form is rejected
here. -/
partial def expandSqueeze (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) (at_ : Int) : MacroM EOut := do
  let e' ← expandExpr env e
  let dims := match e'.shape with | .dims ds => ds
  let rank := dims.length
  if at_ == -1 then
    Macro.throwError "tl.squeeze: with dim=-1 Triton 3.7.1 reshapes to `x.shape[:-1] + x.shape[0:]`, which keeps the axis; write the axis as a nonnegative number"
  if at_ < 0 && at_.natAbs > rank then
    Macro.throwError s!"tl.squeeze: axis `{at_}` out of bounds for rank {rank}"
  let idx : Nat := if at_ ≥ 0 then at_.toNat else rank - at_.natAbs
  let some dim := dims[idx]? |
    Macro.throwError s!"tl.squeeze: axis `{at_}` out of bounds for rank {rank}"
  unless literalProduct? [dim] == some 1 do
    Macro.throwError s!"tl.squeeze: axis `{at_}` does not have size 1; Triton rejects this"
  let outDims := dims.eraseIdx idx
  let outShape ← shapeTermOfDims outDims
  let operand ← if e'.dtype == .real && e'.computeDType?.isSome then
      e'.scopedFloatingTerm else pure e'.term
  let term ← `(Op.reshape $outShape $operand)
  let (computeTerm?, computeDType?) ← floatingComputeArith? "tl.squeeze" term e' e'
  pure ⟨term, e'.dtype, .dims outDims, computeTerm?, computeDType?⟩

/-- `tl.umulhi(a, b)`: the high half of the product of the two operands'
bits read as unsigned (`tt.mulhiui`), at the wider operand type. Triton 3.7.1
takes int32, int64, uint32 and uint64. -/
partial def expandUmulhi (expandExpr : ExprExpander) (env : Env)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  let ctx := "tl.umulhi"
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  let integer (d : DInfo) := d == .nat || d == .int || d == .int32
  unless integer a'.dtype && integer b'.dtype do
    Macro.throwError (ctx ++ ": Triton takes int32, int64, uint32 and uint64 operands")
  if pythonIntegerSyntax env a || pythonIntegerSyntax env b then
    Macro.throwError (ctx ++ ": a Python integer operand is not supported; convert it with tl.to_tensor or tl.full")
  ensureAlgorithmOnly ctx a'
  ensureAlgorithmOnly ctx b'
  let (bc, shape) ← broadcastTerm a'.shape b'.shape ctx
  let (bcCount, _) ← broadcastTerm shape SInfo.scalar ctx
  let narrow (w : Nat) : MacroM Unit := do
    if w < 32 then
      Macro.throwError (ctx ++ ": Triton takes int32, int64, uint32 and uint64 operands")
  match unsignedWidth? env a, unsignedWidth? env b with
  | some wa, some wb =>
      narrow wa; narrow wb
      let width : TSyntax `num := ⟨Syntax.mkNumLit (toString (max wa wb))⟩
      pure ⟨← `(Op.shiftRight $bcCount (Op.mul NumericDType.nat $bc $a'.term $b'.term)
        (Op.constNat $width)), .nat, shape, none, none⟩
  | none, none =>
      let wa := (signedWidthIn env a).getD 32
      let wb := (signedWidthIn env b).getD 32
      narrow wa; narrow wb
      let width : TSyntax `num := ⟨Syntax.mkNumLit (toString (max wa wb))⟩
      let signed (e : EOut) : MacroM (TSyntax `term) :=
        if e.dtype == .nat then `(Op.castNatToInt $e.term) else pure e.term
      let x ← signed a'
      let y ← signed b'
      pure ⟨← `(Op.unsignedToInt $width (Op.shiftRight $bcCount
        (Op.mul NumericDType.nat $bc (Op.intToUnsigned $width $x) (Op.intToUnsigned $width $y))
        (Op.constNat $width))), .int, shape, none, none⟩
  | _, _ =>
      Macro.throwError (ctx ++ ": one operand is unsigned and the other signed; convert one of them explicitly")

/-- `tl.topk(x, k)`: the `k` largest values of the last dimension, largest
first. -/
partial def expandTopk (expandExpr : ExprExpander) (env : Env) (e : TSyntax `tritonExpr)
    (k : TSyntax `num) (dim? : Option (TSyntax `num)) : MacroM EOut := do
  -- Triton 3.7.1 `topk` is `sort_impl(x, k, dim, descending=True)`: the
  -- `k` largest values of the last dimension, largest first. That is the
  -- first `k` lanes of the descending sort; the first half of a
  -- dimension is taken `log2 (n / k)` times.
  let e' ← expandExpr env e
  let .dims dims := e'.shape
  let rank := dims.length
  if rank == 0 then Macro.throwError "tl.topk: rank-≥ 1 input required"
  if let some d := dim? then
    unless d.getNat + 1 == rank do
      Macro.throwErrorAt d "tl.topk: only the last dimension is supported, as in Triton"
  let some n := literalProduct? [dims.getLast!] |
    Macro.throwError "tl.topk: the last dimension must be a literal"
  let isPow2 (m : Nat) : Bool := m > 0 && m &&& (m - 1) == 0
  unless isPow2 n do
    Macro.throwError "tl.topk: the last dimension must be a power of two; Triton rejects another"
  unless isPow2 k.getNat && k.getNat ≥ 2 do
    Macro.throwErrorAt k "tl.topk: k must be a power of two, at least 2; Triton 3.7.1 rejects k = 1 and rounds another k down"
  unless k.getNat ≤ n do
    Macro.throwErrorAt k "tl.topk: k is larger than the last dimension"
  let numLit (m : Nat) : TSyntax `num := ⟨Syntax.mkNumLit (toString m)⟩
  let order : Array (TSyntax `num) :=
    ((List.range (rank - 1)) ++ [rank, rank - 1]).toArray.map numLit
  let mut leading : Array (TSyntax `tritonExpr) := #[]
  for d in dims.dropLast do
    leading := leading.push (← `(tritonExpr| $($d)))
  let descending := mkIdent `descending
  let mut cur ← `(tritonExpr| tl.sort($e, $descending:ident = True))
  let mut size := n
  while size > k.getNat do
    let half := numLit (size / 2)
    let halves := leading ++ #[← `(tritonExpr| 2), ← `(tritonExpr| $half:num)]
    cur ← `(tritonExpr| tl.__split_part(tl.permute(tl.reshape($cur, [$halves,*]), [$order,*]), 0))
    size := size / 2
  expandExpr env cur

/-- The element type a tensor descriptor reads, from a load through it:
`"f"`, `"i"` or `"u"` with the bit width, when both are known. Triton
3.7.1 requires at least 16 bytes in the last block dimension and has no
Bool descriptor. -/
def descriptorElement (env : Env) (ctx : String) (probe : EOut)
    (probeStx last : TSyntax `tritonExpr) (realBits : Option Nat := none) :
    MacroM (Option (String × Nat)) := do
  let element : Option (String × Nat) ← match probe.dtype with
    | .bool => Macro.throwError (ctx ++ ": a Bool tensor descriptor is not supported; Triton rejects this")
    | .fp16 | .bf16 => pure (some ("f", 16))
    | .f8e4 | .f8e5 => pure (some ("f", 8))
    | .fp32 => pure (some ("f", 32))
    | .real => pure (match probe.computeDType? with
        | some .fp32 => some ("f", 32)
        | some .real => some ("f", 64)
        | _ => realBits.map fun bits => ("f", bits))
    | .nat => pure ((unsignedWidth? env probeStx).map fun w => ("u", w))
    | .int | .int32 | .int8 => pure ((signedWidthIn env probeStx).map fun w => ("i", w))
    | _ => Macro.throwError (ctx ++ ": the base must be a pointer to numbers")
  if let (some (_, bits), some n) := (element, pythonIntegerLiteralValue? last) then
    unless n.toNat * (bits / 8) ≥ 16 do
      Macro.throwError (ctx ++ ": Descriptor block shape must have at least 16 bytes in the last dimension, but got " ++
        toString n ++ " * " ++ toString (bits / 8) ++ " = " ++ toString (n.toNat * (bits / 8)) ++ " bytes")
  return element

/-- The row offsets of a descriptor `gather` or `scatter`: Triton 3.7.1
takes a rank-1 integer tensor of at least 8 rows, and a block of at least
`32 / bits * 8` columns. -/
def checkDescriptorRows (ctx : String) (rows : EOut) (element : Option (String × Nat))
    (last : TSyntax `tritonExpr) : MacroM Unit := do
  unless [DInfo.nat, .int, .int32, .int8].contains rows.dtype do
    Macro.throwError (ctx ++ ": x offsets must be an integer tensor")
  let .dims dims := rows.shape
  unless dims.length == 1 do
    Macro.throwError (ctx ++ ": x offsets must be 1D; Triton rejects another")
  if let some n := lengthValue? dims[0]! then
    unless n ≥ 8 do
      Macro.throwError (ctx ++ ": at least 8 rows are required, but got " ++ toString n ++ "; Triton rejects this")
  if let (some (_, bits), some n) := (element, pythonIntegerLiteralValue? last) then
    let minCols := 32 / bits * 8
    unless n.toNat ≥ minCols do
      Macro.throwError (ctx ++ ": at least " ++ toString minCols ++ " columns are required, but got " ++
        toString n ++ "; Triton rejects this")

/-- The offsets of a tensor descriptor in the address that `DescriptorInfo.blockAccess` or
`rowAccess` wrote. -/
partial def descriptorOffsets (address : Syntax) : List (TSyntax `tritonExpr) :=
  match (⟨address⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| (tl.to_tensor($offset).to(tl.int64) + tl.arange(0, $_).to(tl.int64))) => [offset]
  | _ => address.getArgs.toList.flatMap descriptorOffsets

/-- What a check of an offset calls it. -/
def descriptorOffset : String := "an offset"

/-- Triton 3.7.1 takes scalars for the offsets, the shape and the strides of a tensor
descriptor, also no tensor with one lane. -/
def checkDescriptorScalar (expandExpr : ExprExpander) (env : Env) (ctx what : String)
    (e : TSyntax `tritonExpr) : MacroM Unit := withRef e do
  if what == descriptorOffset && pythonBoolean env e then
    Macro.throwErrorAt e (ctx ++ ": " ++ what ++ " must be an integer; Triton rejects a Python bool")
  if (pythonConstant? e).isSome || certainPythonInteger env e || pythonBoolean env e then return
  unless (← expandExpr env e).shape.eq SInfo.scalar do
    Macro.throwErrorAt e (ctx ++ ": " ++ what ++ " must be a scalar; Triton rejects a tensor")

def checkDescriptorOffsets (expandExpr : ExprExpander) (env : Env) (ctx : String) (address : Syntax) :
    MacroM Unit := do
  let offsets := descriptorOffsets address
  if offsets.isEmpty then Macro.throwError (ctx ++ ": internal error: the address has no offset")
  for offset in offsets do checkDescriptorScalar expandExpr env ctx descriptorOffset offset

/-- A tensor-descriptor `load` or `gather`, already written as the masked
load of the block's lanes. Triton 3.7.1 reads zero outside the tensor; the
mask is the in-bounds condition. -/
def expandDescriptorRead (expandExpr : ExprExpander) (env : Env)
    (last read : TSyntax `tritonExpr) (rows? : Option (TSyntax `tritonExpr)) : MacroM EOut := do
  let ctx := if rows?.isSome then "tensor descriptor gather" else "tensor descriptor load"
  checkDescriptorOffsets expandExpr env ctx read
  let read' ← expandExpr env read
  let element ← descriptorElement env ctx read' read last
  -- The internal read carries `other=float("nan")` exactly for NaN padding.
  if (read.raw.find? (fun s => s.isStrLit? == some "nan")).isSome &&
      !([DInfo.real, .fp32, .fp16, .bf16, .f8e4, .f8e5].contains read'.dtype) then
    Macro.throwError s!"{ctx}: padding option `nan` is not supported for integer blocks; Triton rejects this"
  if let some rows := rows? then
    checkDescriptorRows ctx (← expandExpr env rows) element last
  pure read'

/-- `tl.bitonic_merge(x, dim=None, descending=False)`: Triton's fixed
compare-and-swap network on the last dimension. -/
partial def expandBitonicMerge (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM EOut := do
  -- Triton 3.7.1 `standard.bitonic_merge` views the whole tensor as a
  -- hypercube of 2s and runs `log2` of the last dimension rounds of
  -- `_compare_and_swap`, from the widest pairing down to neighbours. The
  -- rounds touch only the bits of the last dimension, so every row is merged
  -- on its own. The result is ordered when the row is bitonic.
  let e' ← expandExpr env e
  let .dims dims := e'.shape
  let rank := dims.length
  if rank == 0 then Macro.throwError "tl.bitonic_merge: rank-≥ 1 input required"
  let mut descending := Bool.false
  let mut dim? : Option Int := none
  for kw in kwargs do
    let mut given : Option Int := none
    match kw with
    | `(tritonReduceKwarg| $n:num) => given := some n.getNat
    | `(tritonReduceKwarg| - $n:num) => given := some (-(n.getNat : Int))
    | `(tritonReduceKwarg| $name:ident = $val:tritonExpr) =>
        let nm := name.getId.toString
        if nm == "dim" then
          match pythonIntegerLiteralValue? val with
          | some v => given := some v
          | none => Macro.throwError "tl.bitonic_merge: `dim=` must be a numeric literal"
        else if nm == "descending" then
          match pythonBoolean? val with
          | some b => descending := b
          | none => Macro.throwError "tl.bitonic_merge: `descending=` must be True or False"
        else
          Macro.throwError ("tl.bitonic_merge: unsupported kwarg `" ++ nm ++ "`")
    | _ => Macro.throwError "tl.bitonic_merge: only `dim = N` and `descending = …` are supported"
    if let some v := given then
      if dim?.isSome then Macro.throwError "tl.bitonic_merge: duplicate dim argument"
      dim? := some v
  if let some v := dim? then
    unless v == (rank : Int) - 1 do
      Macro.throwError ("tl.bitonic_merge: dim " ++ toString v ++ " is not the last dimension " ++
        toString (rank - 1) ++ "; Triton rejects this")
  let isPow2 (m : Nat) : Bool := m > 0 && m &&& (m - 1) == 0
  for d in dims do
    let some n := lengthValue? d |
      Macro.throwError "tl.bitonic_merge: every dimension must be a literal"
    unless isPow2 n do
      Macro.throwError "tl.bitonic_merge: every dimension must be a power of two; Triton rejects another"
  if literalProduct? [dims.getLast!] == some 1 then
    Macro.throwError "tl.bitonic_merge: the last dimension must be at least 2; Triton rejects a single lane"
  let flag := mkIdent `descending
  let order ← if descending then `(tritonExpr| True) else `(tritonExpr| False)
  -- The merge moves elements, so a bf16 or fp16 result keeps its type. The
  -- values are compared after an exact widening and narrowed back unchanged.
  if [DInfo.bf16, .fp16, .f8e4, .f8e5].contains e'.dtype then
    let wide ← expandExpr env
      (← `(tritonExpr| tl.bitonic_merge(($e:tritonExpr).to(tl.float32), $flag:ident = $order:tritonExpr)))
    return ← explicitFloatCast e'.dtype wide
  -- A Bool tile is merged as its 0/1 values.
  if e'.dtype == .bool then
    return ← expandExpr env
      (← `(tritonExpr| tl.bitonic_merge(($e:tritonExpr).to(tl.uint8), $flag:ident = $order:tritonExpr) != 0))
  let axisAt ← axisTerm (rank - 1) rank
  let desc ← if descending then `(Bool.true) else `(Bool.false)
  -- An integer merge moves exact integers and keeps the element type.
  if [DInfo.nat, .int, .int32, .int8].contains e'.dtype then
    if e'.dtype == .nat then
      return { e' with term := ← `(Op.castIntToNat
        (Op.bitonicMergeInt $desc $axisAt (Op.castNatToInt $e'.term))) }
    return { e' with term := ← `(Op.bitonicMergeInt $desc $axisAt $e'.term) }
  let eTerm ← widenedMathTerm "tl.bitonic_merge" e'
  keepFloatingPrecision "tl.bitonic_merge"
    (← `(Op.bitonicMerge $desc $axisAt $eTerm)) e' .real e'.shape

/-- `tl.gather(src, index, axis)`: lane `i` of the result is the source lane
whose `axis` coordinate is `index[i]` and whose other coordinates are those
of `i`. -/
partial def expandGather (expandExpr : ExprExpander) (env : Env)
    (src index : TSyntax `tritonExpr) (axisArg : Int) : MacroM EOut := do
  -- Triton 3.7.1 `semantic.gather`: the index is an integer tensor of the
  -- source's rank whose dimensions match the source's outside `axis`; a
  -- negative `axis` counts from the end; the result has the index's shape
  -- and the source's element type. An index outside the gathered dimension
  -- has no stated meaning, so the expression has no value there.
  let s' ← expandExpr env src
  let i' ← expandExpr env index
  if [DInfo.ptr, .blockPtr].contains s'.dtype then
    Macro.throwError "tl.gather: a pointer source is not supported"
  if i'.dtype == .bool then
    Macro.throwError "tl.gather: a Bool index is not supported"
  unless [DInfo.nat, .int, .int32, .int8].contains i'.dtype do
    Macro.throwError "tl.gather: index must be an integer tensor"
  let .dims ds := s'.shape
  let .dims di := i'.shape
  let rank : Int := ds.length
  if ds.isEmpty then Macro.throwError "tl.gather: rank-≥ 1 source required"
  unless di.length == ds.length do
    Macro.throwError "tl.gather: source and index must have the same rank; Triton rejects another"
  if axisArg < -rank || axisArg ≥ rank then
    Macro.throwError ("tl.gather: axis `" ++ toString axisArg ++ "` out of bounds for rank " ++
      toString ds.length)
  let ax : Nat := (if axisArg < 0 then axisArg + rank else axisArg).toNat
  let lanes := SInfo.dims (ds.set ax di[ax]!)
  unless lanes.sameLengths i'.shape do
    Macro.throwError "tl.gather: every index dimension other than `axis` must match the source's; Triton rejects another"
  let i' ← valueAtShape "tl.gather" i' lanes
  let idx : TSyntax `term ← `(idx)
  let k : TSyntax `term ← `(k)
  let h : TSyntax `term ← `(h)
  let mut coords : List (TSyntax `term) := []
  for pos in [:ds.length] do
    if pos == ax then
      coords := coords ++ [← `(⟨Int.toNat $k, ($h).2⟩)]
    else
      coords := coords ++ [← coordProjTerm idx pos]
  let lane ← indexTupleTerm coords
  let size := ds[ax]!
  let outShape ← i'.shape.term
  let indexTerm ← if i'.dtype == .nat then `(Op.castNatToInt $i'.term) else pure i'.term
  let term ← `(Op.gather $outShape
    (fun idx k => if h : 0 ≤ k ∧ Int.toNat k < $size then some $lane else none)
    $s'.term $indexTerm)
  let out ← keepFloatingPrecision "tl.gather" term s' s'.dtype i'.shape
  pure out

/-- `tl.histogram(x, bins)`: an int32 count of each value `0 … bins - 1`. -/
partial def expandHistogram (expandExpr : ExprExpander) (env : Env) (e : TSyntax `tritonExpr)
    (n : TSyntax `num) (mask? : Option (TSyntax `tritonExpr)) : MacroM EOut := do
  -- Triton 3.7.1 `histogram`: bin `b` of the int32 result counts the
  -- unmasked lanes whose value is `b`. A value outside the bins has no
  -- stated meaning (the generated code files it by its low bits), so the
  -- expression has no value when an unmasked lane holds one.
  let e' ← expandExpr env e
  unless [DInfo.nat, .int, .int32, .int8].contains e'.dtype do
    Macro.throwError "tl.histogram: histogram only supports integer input"
  let .dims dims := e'.shape
  unless dims.length == 1 do
    Macro.throwError "tl.histogram: histogram only supports 1D input"
  unless n.getNat > 0 && n.getNat &&& (n.getNat - 1) == 0 do
    Macro.throwErrorAt n "tl.histogram: the number of bins must be a power of two; Triton rejects another"
  let hit ← match mask? with
    | none => `(tritonExpr| (tl.expand_dims($e, 0) == tl.expand_dims(tl.arange(0, $n:num), 1)))
    | some m => `(tritonExpr|
        ((tl.expand_dims($e, 0) == tl.expand_dims(tl.arange(0, $n:num), 1)) & tl.expand_dims($m, 0)))
  let outside ← match mask? with
    | none => `(tritonExpr| (($e < 0) | ($e >= $n:num)))
    | some m => `(tritonExpr| ((($e < 0) | ($e >= $n:num)) & $m))
  let counts ← expandExpr env (← `(tritonExpr| tl.sum($hit, axis=1).to(tl.int32)))
  let inside ← expandExpr env (← `(tritonExpr| tl.sum($outside, axis=0) == 0))
  unless inside.dtype == .bool && [DInfo.int, .int32].contains counts.dtype do
    Macro.throwError "tl.histogram: unsupported operands"
  let shape ← counts.shape.term
  return { counts with
    term := ← `(Op.intRequire (Op.full $shape $inside.term) $counts.term) }

/-- `tl.xor_sum` and `tl.reduce_or`: a bitwise reduction of an integer tensor.
An unsigned operand, or a signed value held as a natural number, is reduced
as it is. A signed operand is reduced on its two's-complement bits in the
element type and the result read back as signed. -/
partial def expandBitReduce (expandExpr : ExprExpander) (env : Env) (ctx : String)
    (op : TSyntax `term) (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM EOut := do
  let e' ← expandExpr env e
  let dims := match e'.shape with | .dims ds => ds
  if dims.isEmpty then
    Macro.throwError (ctx ++ ": reduction expects a tile, got scalar")
  unless e'.dtype == .nat || e'.dtype == .int || e'.dtype == .int32 do
    Macro.throwError (ctx ++ ": only supported for integers; Triton rejects this")
  ensureAlgorithmOnly ctx e'
  let mut seenAxis := Bool.false
  let mut seenKeepDims := Bool.false
  let mut keepDims := Bool.false
  let mut axis? : Option Nat := none
  for kw in (← wrapNegativeAxes ctx dims.length kwargs) do
    match kw with
    | `(tritonReduceKwarg| axis=None) =>
        if seenAxis then Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
        seenAxis := Bool.true
    | `(tritonReduceKwarg| $n:num)
    | `(tritonReduceKwarg| axis = $n:num) =>
        if seenAxis then Macro.throwError (ctx ++ ": duplicate `axis=` kwarg")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError (ctx ++ ": axis `" ++ toString n.getNat ++ "` out of bounds for rank "
            ++ toString dims.length)
        axis? := some n.getNat
    | `(tritonReduceKwarg| keep_dims=False)
    | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) =>
        if seenKeepDims then Macro.throwError (ctx ++ ": duplicate `keep_dims=` kwarg")
        seenKeepDims := Bool.true
    | `(tritonReduceKwarg| keep_dims=True)
    | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) =>
        if seenKeepDims then Macro.throwError (ctx ++ ": duplicate `keep_dims=` kwarg")
        seenKeepDims := Bool.true
        keepDims := Bool.true
    | _ => Macro.throwError (ctx ++ ": the arguments are `axis` and `keep_dims`")
  let signedWidth? : Option Nat :=
    if e'.dtype == .nat then none else some ((signedWidthIn env e).getD 32)
  let source ← match signedWidth? with
    | none => pure e'.term
    | some width =>
        let widthLit : TSyntax `num := ⟨Syntax.mkNumLit (toString width)⟩
        `(Op.intToUnsigned $widthLit $e'.term)
  let finish (term : TSyntax `term) (outDims : List (TSyntax `term)) : MacroM EOut := do
    match signedWidth? with
    | none => pure ⟨term, .nat, SInfo.dims outDims, none, none⟩
    | some width =>
        let widthLit : TSyntax `num := ⟨Syntax.mkNumLit (toString width)⟩
        pure ⟨← `(Op.unsignedToInt $widthLit $term), .int, SInfo.dims outDims, none, none⟩
  let kdLit : TSyntax `term ← if keepDims then `(Bool.true) else `(Bool.false)
  match axis? with
  | some axisIdx =>
      let outDims ← if keepDims then setNthOne dims axisIdx else eraseNth dims axisIdx
      let axisAt ← axisTerm axisIdx dims.length
      finish (← `(Op.reduceBitNat $op $axisAt $kdLit $source)) outDims
  | none =>
      let axisAt ← axisTerm 0 1
      if dims.length == 1 then
        let outDims ← if keepDims then setNthOne dims 0 else pure []
        finish (← `(Op.reduceBitNat $op $axisAt $kdLit $source)) outDims
      else
        if keepDims then
          Macro.throwError (ctx ++ ": keep_dims=True without an axis on a tensor of rank above 1 is not supported")
        let mut product := dims.head!
        for dim in dims.tail do
          product ← `($product * $dim)
        let flatShape ← (SInfo.dims [product]).term
        finish (← `(Op.reduceBitNat $op $axisAt Bool.false (Op.reshape $flatShape $source))) []

/-- Triton 3.7.1 `join` and `interleave` broadcast their two operands to a
common shape first (`semantic.join`, which calls `broadcast_impl_value`). -/
partial def broadcastPair (ctx : String) (a b : EOut) : MacroM (EOut × EOut) := do
  if a.shape.eq b.shape then return (a, b)
  let (_, common) ← broadcastTerm a.shape b.shape ctx
  return (← valueAtShape ctx a common, ← valueAtShape ctx b common)

partial def expandJoin (expandExpr : ExprExpander) (env : Env)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  requireOneElementType env "tl.join" a b a' b'
  ensureSameDType a'.dtype b'.dtype "tl.join"
  let (a', b') ← broadcastPair "tl.join" a' b'
  let dims := match a'.shape with | .dims ds => ds
  let two : TSyntax `term ← `((2 : Nat))
  let term ← `(Op.join $a'.term $b'.term)
  if a'.dtype == .real then
    let (computeTerm?, computeDType?) ← floatingComputeArith? "tl.join" term a' b'
    return ⟨term, a'.dtype, .dims (dims ++ [two]), computeTerm?, computeDType?⟩
  pure ⟨term, a'.dtype, .dims (dims ++ [two]), none, none⟩

/-- Interleave two tensors, broadcast to a common shape, along their last axis
(or join two scalars). The typed
join/reshape graph retains every operand and its floating precision context. -/
partial def expandInterleave (expandExpr : ExprExpander) (env : Env)
    (a b : TSyntax `tritonExpr) : MacroM EOut := do
  let a' ← expandExpr env a
  let b' ← expandExpr env b
  requireOneElementType env "tl.interleave" a b a' b'
  ensureSameDType a'.dtype b'.dtype "tl.interleave"
  let (a', b') ← broadcastPair "tl.interleave" a' b'
  let dims := match a'.shape with | .dims ds => ds
  if dims.isEmpty then
    let term ← `(Op.join $a'.term $b'.term)
    let (computeTerm?, computeDType?) ← floatingComputeArith? "tl.interleave" term a' b'
    return ⟨term, a'.dtype, .dims [← `((2 : Nat))], computeTerm?, computeDType?⟩
  let lastDim := dims[dims.length - 1]!
  let rec bareDim (t : TSyntax `term) : TSyntax `term :=
    match t with
    | `(($e:term)) | `(($e:term : $_:term)) => bareDim e
    | _ => t
  let doubledRaw ← match lengthValue? lastDim with
    | some n => pure (⟨Syntax.mkNumLit (toString (n * 2))⟩ : TSyntax `term)
    | none => do
        let d := bareDim lastDim
        `($d * 2)
  let doubled ← `(($doubledRaw : Nat))
  let outDims := dims.dropLast ++ [doubled]
  let outShape ← shapeTermOfDims outDims
  let term ← `(Op.reshape $outShape (Op.join $a'.term $b'.term))
  ensureComputeArithComposable "tl.interleave" a'
  ensureComputeArithComposable "tl.interleave" b'
  let (computeTerm?, computeDType?) ← floatingComputeArith? "tl.interleave" term a' b'
  pure ⟨term, a'.dtype, .dims outDims, computeTerm?, computeDType?⟩

partial def expandSplit (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) (side : Nat) : MacroM EOut := do
  let e' ← expandExpr env e
  unless side == 0 || side == 1 do
    Macro.throwError "tl.split: side must be literal 0 or 1"
  let dims := match e'.shape with | .dims ds => ds
  if dims.isEmpty then
    Macro.throwError "tl.split: rank-≥ 1 input required"
  let lastDim := dims[dims.length - 1]!
  unless lengthValue? lastDim == some 2 do
    Macro.throwError "tl.split: final dimension must be the literal 2"
  let outDims := dims.dropLast
  let outShape ← shapeTermOfDims outDims
  let sideLit : TSyntax `num := ⟨Syntax.mkNumLit (toString side)⟩
  keepFloatingPrecision "tl.split" (← `(Op.split (shape := $outShape) (⟨$sideLit, by decide⟩) $e'.term))
    e' e'.dtype (.dims outDims)

/-- Lower `tl.expand_dims(e, axis=N)` / `tl.expand_dims(e, N)` to
`Op.expandDim`. The axis must be a literal in `[0, rank]`; dimensions are
typed by inserting a unit axis into the macro-tracked shape. -/
partial def expandExpandDimsOf (e' : EOut) (axisIdx : Nat) : MacroM EOut := do
  let dims := match e'.shape with | .dims ds => ds
  if axisIdx > dims.length then
    Macro.throwError
      ("tl.expand_dims: axis `" ++ toString axisIdx ++
       "` out of bounds for rank " ++ toString dims.length)
  let axisAt ← axisTerm axisIdx (dims.length + 1)
  let outDims : List (TSyntax `term) :=
    dims.take axisIdx ++ [← `((1 : Nat))] ++ dims.drop axisIdx
  let term ← `(Op.expandDim $axisAt $e'.term)
  -- A view changes shape, not the register's computation precision. Rebuild
  -- the compute expression around the expanded operand so its shape agrees
  -- with the algorithm expression; reusing e'.computeTerm would be ill-typed.
  let (computeTerm?, computeDType?) ← floatingComputeArith? "tl.expand_dims" term e' e'
  pure ⟨term, e'.dtype, .dims outDims, computeTerm?, computeDType?⟩

partial def expandExpandDims (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) (axisIdx : Nat) : MacroM EOut := do
  expandExpandDimsOf (← expandExpr env e) axisIdx

/-- `tl.argmax` and `tl.argmin` with `keep_dims`: `keep_dims=True` leaves the
searched axis with one element. -/
partial def expandArgReduceKeeping (expandExpr : ExprExpander) (env : Env) (ctx : String)
    (op : TSyntax `term) (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) : MacroM EOut := do
  let keeps (kw : TSyntax `tritonReduceKwarg) : Option Bool := match kw with
    | `(tritonReduceKwarg| keep_dims=True) | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) => some Bool.true
    | `(tritonReduceKwarg| keep_dims=False) | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) => some Bool.false
    | `(tritonReduceKwarg| $name:ident = $value:tritonExpr) =>
        if name.getId.eraseMacroScopes == `keep_dims then pythonBoolean? value else none
    | _ => none
  let rest : TSyntaxArray `tritonReduceKwarg := kwargs.filter fun kw => (keeps kw).isNone
  let index ← expandArgReduce expandExpr env ctx op e rest
  unless kwargs.any fun kw => keeps kw == some Bool.true do return index
  let dims := match (← expandExpr env e).shape with | .dims ds => ds
  let axes : TSyntaxArray `tritonReduceKwarg := rest.filter fun kw => match kw with
    | `(tritonReduceKwarg| $name:ident = $_:tritonExpr) => name.getId.eraseMacroScopes != `tie_break_left
    | _ => Bool.true
  expandExpandDimsOf index (← parseAxisOnlyKwargs ctx dims axes)

/-- `tl.expand_dims(e, -n)`: Triton 3.7.1 wraps the axis by the result rank
(`_wrap_axis(axis, rank + 1)`), so `-1` appends a trailing unit axis. -/
partial def expandExpandDimsNegative (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) (n : Nat) : MacroM EOut := do
  let e' ← expandExpr env e
  let rank := match e'.shape with | .dims ds => ds.length
  if n == 0 || n > rank + 1 then
    Macro.throwError ("tl.expand_dims: axis `-" ++ toString n ++ "` out of bounds for rank "
      ++ toString rank ++ ": Triton rejects this")
  expandExpandDimsOf e' (rank + 1 - n)

/-- `e[…]` with entries `:` and `None` (`true`). As `tensor.__getitem__` of
Triton 3.7.1 does, read the entries from the left: `None` at position `d`
inserts a unit axis at axis `d` of the value built so far, and `:` does
nothing. `m[:, None]` of shape `[2, 4]` is `[2, 1, 4]`.

A scalar takes its first `None` at any position: `s[:, None]` is `[1]`. On a
tensor a `None` past the last axis does not compile, and neither does an
index of a compile-time constant. -/
partial def expandIndex (expandExpr : ExprExpander) (env : Env)
    (e : TSyntax `tritonExpr) (entries : List Bool) : MacroM EOut := do
  rejectCompileTimeConstant env "index" e
  let mut result ← expandExpr env e
  for (position, isNone) in (List.range entries.length).zip entries do
    if isNone then
      let .dims dims := result.shape
      if dims.isEmpty then
        result ← expandExpandDimsOf result 0
      else if position > dims.length then
        Macro.throwErrorAt e ("index: `None` at position " ++ toString position ++
          " of a tensor of rank " ++ toString dims.length ++ "; Triton rejects this")
      else
        result ← expandExpandDimsOf result position
  pure result

end VeriTile.Triton.DSL
