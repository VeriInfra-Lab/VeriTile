import VeriTile.Triton.Core.FixedInteger
import VeriTile.Triton.DSL.Expansion.Constants

/-! Python integers that no single Lean number stands for: arithmetic on the index
of a `tl.static_range` loop, and on a choice under a condition the Lean context
does not evaluate.

Triton 3.7.1 unrolls such a loop when it compiles the kernel, so its index is a
Python integer and arithmetic on it is Python's: unbounded, with `//` rounding
toward minus infinity and `%` having the sign of the divisor. Triton sees one
number, which it checks against a type where that number meets a tensor.

* In an iteration that is written out the index has a value: `resolveIndices`
  gives a statement as Triton receives it.
* In a loop that stays a loop the index is a register: `expandIndexNumber`
  computes the same number from the register, with no check inside, and
  `indexFit` decides the check where the number meets a tensor. -/
namespace VeriTile.Triton.DSL
open Lean

/-- The kinds of the constexpr names an expression may read. -/
def constantKinds (env : Env) : List (String × Constants.Kind) :=
  env.filterMap fun entry =>
    let name (key : String → String) : Option String :=
      let mark := key ""
      if entry.1.startsWith mark then some (entry.1.drop mark.length).toString else none
    let kind? := ((name integerConstantKey).map fun n => (n, Constants.Kind.nat)) <|>
      ((name realConstantKey).map fun n => (n, Constants.Kind.real)) <|>
      ((name boolConstantKey).map fun n => (n, Constants.Kind.bool))
    -- A variable of the kernel hides the constant of its name.
    kind?.filter fun (n, _) => !env.any (·.1 == n)

private def readsPythonInteger (env : Env) (raw : Syntax) : Bool :=
  (raw.find? fun node => node.isIdent && (envPythonInteger? env node.getId.toString).isSome).isSome

/-- The branch Triton visits of each conditional expression whose condition is a
known one (`visit_IfExp`). -/
private partial def chooseKnown (raw : Syntax) : MacroM Syntax := do
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match literalTruth? c with
      | some first =>
          let chosen := if first then a else b
          chooseKnown (← `(tritonExpr| ($chosen:tritonExpr))).raw
      | none => return raw.setArgs (← raw.getArgs.mapM chooseKnown)
  | _ => return raw.setArgs (← raw.getArgs.mapM chooseKnown)

/-- Whether `e` is Python arithmetic that reads the index of a
`tl.static_range` loop that stays a loop. -/
def indexExpression (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  (e.raw.find? fun node => node.isIdent && envIsPythonIndex env node.getId.toString).isSome &&
    integerType? env e == some .python

/-- Whether `e` is a Python integer that kernel operations would compute with
another meaning: one with a part `~x`, arithmetic on a Python Bool, `x << y`, `x >> y`, `x & y`, `x | y`,
`x ^ y`, a conditional expression or a division by a written zero, which
`Constants.evaluate` left in place. A conditional expression that is no part of a
computation is not one. -/
partial def computedInteger (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  let rec foreign (raw : Syntax) : Bool :=
    (match (⟨raw⟩ : TSyntax `tritonExpr) with
      | `(tritonExpr| -$e:tritonExpr) => pythonBoolean env e
      | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
      | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => pythonBoolean env a || pythonBoolean env b
      | `(tritonExpr| ~$_:tritonExpr)
      | `(tritonExpr| $_:tritonExpr << $_:tritonExpr) | `(tritonExpr| $_:tritonExpr >> $_:tritonExpr)
      | `(tritonExpr| $_:tritonExpr & $_:tritonExpr) | `(tritonExpr| $_:tritonExpr | $_:tritonExpr)
      | `(tritonExpr| $_:tritonExpr ^ $_:tritonExpr) => Bool.true
      | `(tritonExpr| $_:tritonExpr // $b:tritonExpr) | `(tritonExpr| $_:tritonExpr % $b:tritonExpr)
      | `(tritonExpr| tl.cdiv($_:tritonExpr, $b:tritonExpr)) =>
          raw.getArgs.any (fun arg => !arg.isAtom && pythonBoolean env ⟨arg⟩) || literalInteger? b == some 0
      | e => Constants.isChoice e) || raw.getArgs.any foreign
  !Constants.isChoice e && (pythonConstant? e).isNone && foreign e.raw && certainPythonInteger env e

/-- Whether `expandIndexNumber` computes `e`. -/
def pythonExpression (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  indexExpression env e || computedInteger env e

/-- `raw` with each index of an unrolled loop replaced by its value and the
Python arithmetic on it evaluated. -/
def resolveIndices (env : Env) (raw : Syntax) : MacroM Syntax := do
  unless readsPythonInteger env raw do return raw
  let known ← foldPythonLiterals (← substitutePythonIntegers env raw)
  Constants.evaluate (constantKinds env) (← foldPythonLiterals (← chooseKnown known))

/-- An expression without the parentheses around it. -/
partial def withoutParentheses : TSyntax `tritonExpr → TSyntax `tritonExpr
  | `(tritonExpr| ($e:tritonExpr)) => withoutParentheses e
  | e => e

/-- The names at a statement, for `Constants.writeLogic`. -/
def logicNames (env : Env) : Constants.Names where
  kinds := constantKinds env ++ ((env.map (·.1)).eraseDups.filterMap fun name =>
    if (name.splitOn ": ").length > 1 then none
    else if nameIsPythonInteger env name then some (name, .int)
    else none)
  boolTensor? e := some <| (numberTensor? e).isNone
  tensorTruth? e := match numberTensor? e with
    | some Bool.true => some <$> `(tritonExpr| ($e != 0.0))
    | some Bool.false => some <$> `(tritonExpr| ($e != 0))
    | none => return none
where
  /-- Whether a tensor of numbers holds floats; `none` for another expression. -/
  numberTensor? (e : TSyntax `tritonExpr) : Option Bool :=
    match integerType? env e with
    | some type => if type == .bool then none else some Bool.false
    | none => match withoutParentheses e with
      | `(tritonExpr| $i:ident) => do
          let (_, stored, _, _) ← env.find? (·.1 == i.getId.toString)
          if [DInfo.real, .fp32, .fp16, .bf16].contains stored then some Bool.true else none
      | _ => none

/-- The part of a statement that Triton evaluates before the suites in it, with each
`and` and `or` that gives a number written as a conditional expression. -/
def resolveLogic (env : Env) (st : TSyntax `tritonStmt) : MacroM (TSyntax `tritonStmt) := do
  let isLogic (raw : Syntax) : Bool := raw.isAtom && ["and", "or"].contains (raw.getAtomVal.trimAscii.toString)
  unless (st.raw.find? isLogic).isSome do return st
  return ⟨← Constants.writeLogic (logicNames env) Bool.false st.raw⟩

/-- The part of a statement that Triton evaluates before the suites in it. -/
partial def resolveStatement (env : Env) (st : TSyntax `tritonStmt) : MacroM (TSyntax `tritonStmt) := do
  -- The statement that gives an unrolled loop its index keeps its literal.
  if st.raw.getNumArgs == 3 && st.raw[0].isIdent && isPythonIndexLiteral st.raw[2] then return st
  return ⟨← go st.raw⟩
where
  go (raw : Syntax) : MacroM Syntax := do
    let args := raw.getArgs
    let brace (i : Nat) : Bool := args[i]?.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{"
    unless (List.range args.size).any brace do
      if raw.isOfKind nullKind then return raw.setArgs (← args.mapM go)
      return ← resolveIndices env raw
    let mut out := args
    for i in [0:args.size] do
      unless i > 0 && brace (i - 1) do out := out.set! i (← go args[i]!)
    return raw.setArgs out

/-- The head of the error that asks for a loop to be written out: some iteration
gives a number that the tensor beside it cannot hold, divides by zero or is not
computed on registers. Triton's verdict on that iteration is the one of the
statements written out. What follows the head is the message for a loop too
long for that; without one it is `indexRangeMessage`. -/
def indexRangePrefix : String := "a number computed from a tl.static_range index leaves its type: "

/-- An integer computed from the registers of kept loops: on the natural carrier
where every part is natural, on the signed one otherwise. -/
private structure IndexNumber where
  term : TSyntax `term
  natural : Bool
  /-- The value, for a literal. -/
  literal : Option Int := none

private def IndexNumber.signed (x : IndexNumber) : MacroM (TSyntax `term) := do
  let term := x.term
  if !x.natural then return term
  match term with
  | `(Op.constNat $n:num) => `(Op.constInt $n)
  | _ => `(Op.castNatToInt $term)

/-- Python's arithmetic on constexprs, as `Constants.number?` writes it, with one double
for each operand and each result. -/
partial def pythonDoubleTerm (t : TSyntax `term) : MacroM (TSyntax `term) := do
  let isInteger (t : TSyntax `term) : Bool := match t with
    | `((($_:term : Nat) : ℝ)) | `((($_:term : Int) : ℝ)) => Bool.true
    | `(($n:num : ℝ)) => Bool.true
    | _ => Bool.false
  let both (op a b : TSyntax `term) : MacroM (TSyntax `term) := do
    let a ← pythonDoubleTerm a
    let b ← pythonDoubleTerm b
    `($op NumericDType.real Broadcast.nil $a $b)
  match t with
  | `(($a:term + $b:term : ℝ)) => both (← `(Op.add)) a b
  | `(($a:term - $b:term : ℝ)) => both (← `(Op.sub)) a b
  | `(($a:term * $b:term : ℝ)) => both (← `(Op.mul)) a b
  | `(($a:term / $b:term : ℝ)) =>
      -- The quotient of two integers is rounded once.
      if isInteger a && isInteger b then `(Op.const $t)
      else both (← `(Op.div)) a b
  | `((-$a:term : ℝ)) => let a ← pythonDoubleTerm a; `(Op.negFloat FloatDType.real $a)
  | `(((if $c:term then $a:term else $b:term) : ℝ)) =>
      let a ← pythonDoubleTerm a
      let b ← pythonDoubleTerm b
      `(Op.ite (Op.constBool $c) $a $b)
  | _ => `(Op.const $t)

/-- The number that a constexpr float or integer, or a written number, is for Python in
arithmetic on doubles. -/
def pythonDouble? (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `term)) := do
  let number ← if let some value := pythonIntegerLiteralValue? e then
      let magnitude := Syntax.mkNumLit (toString value.natAbs)
      pure (some (← if value < 0 then `((-$magnitude : ℝ)) else `(($magnitude : ℝ))))
    else if let some x := namedPythonFloat? e then pure (some x)
    else if let some x ← namedRealNumber? env e then pure (namedPythonFloat? x)
    else match withoutParentheses e with
      | `(tritonExpr| $x:scientific) => pure (some ⟨x.raw⟩)
      | `(tritonExpr| -$x:scientific) => pure (some (← `(-$x)))
      | _ => pure none
  number.mapM fun x => do
    let value ← pythonDoubleTerm x
    `(Op.withPrecision FloatDType.real IndexComputePrecision.fp64 $value)

/-- An integer beside a written float in a comparison. Python compares the two exactly.
As doubles they compare in the same way up to 2^53, and a float from there on is an
integer. -/
def comparedIntegers? (env : Env) (op : TSyntax `term) (a b : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  let integer? (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `term)) := do
    match pythonConstant? e with
    | some (_, n, d) =>
        unless n.natAbs % d == 0 do return none
        let magnitude := Syntax.mkNumLit (toString (n.natAbs / d))
        return some (← if n < 0 then `((-$magnitude : Int)) else `(($magnitude : Int)))
    | none =>
        let some x ← Constants.number? (constantKinds env) e | return none
        if x.kind == .real then return none else return some (← x.integer)
  let large (e : TSyntax `tritonExpr) : Bool := (pythonConstant? e).any fun (isFloat, n, d) => isFloat && d * 2 ^ 53 ≤ n.natAbs
  unless large a || large b do return none
  let some x ← integer? a | return none
  let some y ← integer? b | return none
  -- Python integers have no limit, so this is no comparison of integer constants of the kernel.
  let holds ← match op.raw.getId.eraseMacroScopes.getString! with
    | "lt" => `($x < $y) | "le" => `($x ≤ $y) | "gt" => `($x > $y) | "ge" => `($x ≥ $y)
    | "eq" => `($x = $y) | _ => `($x ≠ $y)
  return some ⟨← `(Op.constBool (decide ($holds))), .bool, SInfo.scalar, none, none⟩

/-- The Python integer that `namedPythonNumber?` gave a floating type. -/
def withoutRealCast (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  let `(tritonExpr| $($cast:term)) := withoutParentheses e | return e
  if cast.raw.isIdent then return ⟨cast.raw⟩
  let `($f:ident ($t:term : $_:term)) := cast | return e
  match f.getId.eraseMacroScopes with
  | ``Nat.cast => `(tritonExpr| $(($t : Nat)))
  | ``Int.cast => `(tritonExpr| $(($t : Int)))
  | _ => return e

/-- A comparison of two Python numbers, one of them a float: Python compares floats as
doubles, and no tensor is made of either. -/
def pythonComparison? (env : Env) (op : TSyntax `term) (a b : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  let isFloat (e : TSyntax `tritonExpr) : Bool := floatConstantSyntax e || (namedPythonFloat? e).isSome
  unless isFloat a || isFloat b do return none
  let (a, b) := (← withoutRealCast a, ← withoutRealCast b)
  let isNumber (e : TSyntax `tritonExpr) : MacroM Bool := do
    if isPythonNumber env e then return Bool.true
    return (← Constants.number? (constantKinds env) e).isSome
  unless (← isNumber a) && (← isNumber b) do return none
  if let some out ← comparedIntegers? env op a b then return out
  let some x ← pythonDouble? env a | return none
  let some y ← pythonDouble? env b | return none
  return some ⟨← `($op ComparableDType.real Broadcast.nil $x $y), .bool, SInfo.scalar, none, none⟩

mutual
/-- A division by zero and a shift by a negative count have no value here. The walk
(`Typing/Walk.lean`) rejects a kernel that comes to one for all constants. -/
private partial def indexNumber? (env : Env) (e : TSyntax `tritonExpr) :
    MacroM (Option IndexNumber) := do
  let ofBoolean (condition : TSyntax `tritonExpr) (whenTrue whenFalse : TSyntax `term) (natural : Bool) :
      MacroM (Option IndexNumber) := do
    let some test ← indexCondition? env condition
      | Macro.throwErrorAt e "Python computes on a Bool as an integer, and the DSL does not compute this one; \
          write the integer, for example `(1 if c else 0)`"
    return some ⟨← `(Op.ite $test $whenTrue $whenFalse), natural, none⟩
  -- A Python Bool is the integer 0 or 1 in arithmetic.
  let operand (e : TSyntax `tritonExpr) : MacroM (Option IndexNumber) := do
    if pythonBoolean env e then ofBoolean e (← `(Op.constNat 1)) (← `(Op.constNat 0)) Bool.true
    else indexNumber? env e
  let both (a b : TSyntax `tritonExpr) (build : IndexNumber → IndexNumber → MacroM IndexNumber) := do
    let some x ← operand a | return none
    let some y ← operand b | return none
    some <$> build x y
  let arith (op : TSyntax `term) (natural : Bool) (x y : IndexNumber) : MacroM IndexNumber := do
    if natural && x.natural && y.natural then
      let (a, b) := (x.term, y.term)
      return ⟨← `($op NumericDType.nat Broadcast.nil $a $b), Bool.true, none⟩
    let a ← x.signed
    let b ← y.signed
    return ⟨← `($op NumericDType.int Broadcast.nil $a $b), Bool.false, none⟩
  let nonzero (x y : IndexNumber) : MacroM (TSyntax `term) := do
    if let some n := y.literal then
      if n != 0 then return y.term
      let zero := y.term
      if y.natural then return ← `(Op.natRequire (Op.constBool Bool.false) $zero)
      return ← `(Op.intRequire (Op.constBool Bool.false) $zero)
    let out (n : IndexNumber) : EOut := ⟨n.term, if n.natural then .nat else .int, SInfo.scalar, none, none⟩
    return (← requireNonzeroDivisor "Python division" (out x) (out y)).term
  let divide (quotient : Bool) (x y : IndexNumber) : MacroM IndexNumber := do
    let y := { y with term := ← nonzero x y }
    if x.natural && y.natural then
      let op ← if quotient then `(Op.floorDiv) else `(Op.mod)
      let (a, b) := (x.term, y.term)
      return ⟨← `($op IntegralDType.nat Broadcast.nil $a $b), Bool.true, none⟩
    let a ← x.signed
    let b ← y.signed
    if y.natural then
      let op ← if quotient then `(Op.floorDiv) else `(Op.mod)
      return ⟨← `($op IntegralDType.int Broadcast.nil $a $b), Bool.false, none⟩
    return ⟨← if quotient then `(Op.pythonDiv $a $b) else `(Op.pythonMod $a $b), Bool.false, none⟩
  let extremum (compare : TSyntax `term) (x y : IndexNumber) : MacroM IndexNumber := do
    if x.natural && y.natural then
      let (a, b) := (x.term, y.term)
      return ⟨← `(Op.ite ($compare ComparableDType.nat Broadcast.nil $a $b) $a $b), Bool.true, none⟩
    let a ← x.signed
    let b ← y.signed
    return ⟨← `(Op.ite ($compare ComparableDType.int Broadcast.nil $a $b) $a $b), Bool.false, none⟩
  -- A negative count is an error of Python, and the number has no value.
  let shift (left : Bool) (x y : IndexNumber) : MacroM IndexNumber := do
    let count := y.term
    let count ← if y.natural then pure count else
      `(Op.castIntToNat (Op.intRequire (Op.ge ComparableDType.int Broadcast.nil $count (Op.constInt 0)) $count))
    let value := x.term
    if x.natural then
      return ⟨← if left then `(Op.shiftLeft Broadcast.nil $value $count)
        else `(Op.shiftRight Broadcast.nil $value $count), Bool.true, none⟩
    return ⟨← if left then `(Op.intShiftLeft Broadcast.nil $value $count)
      else `(Op.intShiftRight Broadcast.nil $value $count), Bool.false, none⟩
  let bitwise (op : TSyntax `term) (x y : IndexNumber) : MacroM IndexNumber := do
    unless x.natural && y.natural do
      let limit := "`&`, `|` and `^` of a Python integer that may be negative: for the index of a " ++
        "`tl.static_range` loop the DSL computes them only where the loop count is a number of at most 64"
      Macro.throwErrorAt e (if indexExpression env e then indexRangePrefix ++ limit else limit)
    let (a, b) := (x.term, y.term)
    return ⟨← `($op Broadcast.nil $a $b), Bool.true, none⟩
  if pythonBoolean env e then return none
  match e with
  | `(tritonExpr| $n:num) => return some ⟨← `(Op.constNat $n), Bool.true, some n.getNat⟩
  | `(tritonExpr| ($e:tritonExpr)) => indexNumber? env e
  | `(tritonExpr| $i:ident) =>
      let name := i.getId.toString
      match env.find? (·.1 == name) with
      | some (_, dtype, _, _) =>
          unless envIsPythonIndex env name do return none
          let nameLit : TSyntax `term := Syntax.mkStrLit name
          let type ← dtype.term
          let shape ← SInfo.scalar.term
          return some ⟨← `(Op.ref $type $shape $nameLit), dtype == .nat, none⟩
      | none =>
          if env.any fun entry => entry.1 == realConstantKey name || entry.1 == boolConstantKey name then return none
          let t : TSyntax `term := ⟨i.raw⟩
          return some ⟨← `(Op.constNat $t), Bool.true, none⟩
  | `(tritonExpr| $(($t:term : Int))) =>
      if mentionsCallValue t then return none
      return some ⟨← `(Op.constInt $t), Bool.false, none⟩
  | `(tritonExpr| $($t:term)) =>
      if mentionsCallValue t then return none
      return some ⟨← `(Op.constNat $t), Bool.true, none⟩
  | `(tritonExpr| -$e:tritonExpr) =>
      if pythonBoolean env e then return ← ofBoolean e (← `(Op.constInt (-1))) (← `(Op.constInt 0)) Bool.false
      let some x ← indexNumber? env e | return none
      if let some n := x.literal then
        let magnitude := Syntax.mkNumLit (toString n.natAbs)
        return some ⟨← if n > 0 then `(Op.constInt (-$magnitude)) else `(Op.constInt $magnitude),
          Bool.false, some (-n)⟩
      let value ← x.signed
      return some ⟨← `(Op.sub NumericDType.int Broadcast.nil (Op.constInt 0) $value), Bool.false, none⟩
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => both a b (arith (← `(Op.add)) Bool.true)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => both a b (arith (← `(Op.sub)) Bool.false)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => both a b (arith (← `(Op.mul)) Bool.true)
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => both a b (divide Bool.true)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => both a b (divide Bool.false)
  -- `triton.cdiv(x, div)` is `(x + (div - 1)) // div`.
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr)) =>
      both a b fun x y => do
        let sum ← match y.literal with
          | some n =>
              if n > 0 then
                let less := Syntax.mkNumLit (toString (n.natAbs - 1))
                arith (← `(Op.add)) Bool.true x ⟨← `(Op.constNat $less), Bool.true, none⟩
              else
                let less := Syntax.mkNumLit (toString (n.natAbs + 1))
                arith (← `(Op.add)) Bool.true x ⟨← `(Op.constInt (-$less)), Bool.false, none⟩
          | none => do
              let one : IndexNumber := ⟨← `(Op.constNat 1), Bool.true, some 1⟩
              arith (← `(Op.add)) Bool.true x (← arith (← `(Op.sub)) Bool.false y one)
        divide Bool.true sum y
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => both a b (extremum (← `(Op.lt)))
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => both a b (extremum (← `(Op.gt)))
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) => both a b (shift Bool.true)
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) => both a b (shift Bool.false)
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) => both a b (bitwise (← `(Op.bitAnd)))
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) => both a b (bitwise (← `(Op.bitOr)))
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) => both a b (bitwise (← `(Op.bitXor)))
  | `(tritonExpr| ~$e:tritonExpr) =>
      if pythonBoolean env e then return ← ofBoolean e (← `(Op.constInt (-2))) (← `(Op.constInt (-1))) Bool.false
      let some x ← indexNumber? env e | return none
      let value ← x.signed
      return some ⟨← `(Op.sub NumericDType.int Broadcast.nil (Op.constInt (-1)) $value), Bool.false, none⟩
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      if let some first := literalTruth? c then
        return ← indexNumber? env (if first then a else b)
      let some test ← indexCondition? env c | return none
      let some x ← indexNumber? env a | return none
      let some y ← indexNumber? env b | return none
      if x.natural && y.natural then
        let (a, b) := (x.term, y.term)
        return some ⟨← `(Op.ite $test $a $b), Bool.true, none⟩
      let a ← x.signed
      let b ← y.signed
      return some ⟨← `(Op.ite $test $a $b), Bool.false, none⟩
  | _ => return none

/-- A condition that Triton knows when it compiles, as a Bool register. -/
private partial def indexCondition? (env : Env) (c : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `term)) := do
  let operand (e : TSyntax `tritonExpr) : MacroM (Option IndexNumber) := do
    unless pythonBoolean env e do return ← indexNumber? env e
    let some test ← indexCondition? env e | return none
    return some ⟨← `(Op.ite $test (Op.constNat 1) (Op.constNat 0)), Bool.true, none⟩
  let compared (a b : TSyntax `tritonExpr) (op : TSyntax `term) : MacroM (Option (TSyntax `term)) := do
    if let some out ← pythonComparison? env op a b then return some out.term
    let isFloat (e : TSyntax `tritonExpr) : Bool := floatConstantSyntax e || (namedPythonFloat? e).isSome
    if isFloat a != isFloat b then
      -- A Bool or the index of a loop beside a float: Python compares the exact integer.
      let real (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `term)) := do
        if isFloat e then return ← pythonDouble? env e
        let some x ← operand e | return none
        let x ← x.signed
        return some (← `(Op.intToReal $x))
      let some x ← real a | return none
      let some y ← real b | return none
      return some (← `($op ComparableDType.real Broadcast.nil $x $y))
    let some x ← operand a | return none
    let some y ← operand b | return none
    if x.natural && y.natural then
      let (a, b) := (x.term, y.term)
      return some (← `($op ComparableDType.nat Broadcast.nil $a $b))
    let a ← x.signed
    let b ← y.signed
    return some (← `($op ComparableDType.int Broadcast.nil $a $b))
  let named (i : Ident) : Bool := !env.any (·.1 == i.getId.toString)
  if let some known := literalTruth? c then
    return some (← if known then `(Op.constBool Bool.true) else `(Op.constBool Bool.false))
  match c with
  | `(tritonExpr| ($c:tritonExpr)) => indexCondition? env c
  | `(tritonExpr| $(($t:term : Bool))) =>
      if mentionsCallValue t then return none
      return some (← `(Op.constBool $t))
  | `(tritonExpr| not $c:tritonExpr) =>
      let some test ← indexCondition? env c | return none
      return some (← `(Op.boolNot $test))
  -- Python reads the second operand only where the first one does not decide.
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      let some x ← indexCondition? env a | return none
      let some y ← indexCondition? env b | return none
      return some (← `(Op.ite $x $y (Op.constBool Bool.false)))
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      let some x ← indexCondition? env a | return none
      let some y ← indexCondition? env b | return none
      return some (← `(Op.ite $x (Op.constBool Bool.true) $y))
  | `(tritonExpr| ($a:tritonExpr if $test:tritonExpr else $b:tritonExpr)) =>
      let some test ← indexCondition? env test | return none
      let some x ← indexCondition? env a | return none
      let some y ← indexCondition? env b | return none
      return some (← `(Op.ite $test $x $y))
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) | `(tritonExpr| $a:tritonExpr | $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) =>
      unless pythonBoolean env c do
        let some x ← indexNumber? env c | return none
        let value ← x.signed
        return some (← `(Op.ne ComparableDType.int Broadcast.nil $value (Op.constInt 0)))
      let some x ← indexCondition? env a | return none
      let some y ← indexCondition? env b | return none
      match c with
      | `(tritonExpr| $_:tritonExpr & $_:tritonExpr) => return some (← `(Op.ite $x $y (Op.constBool Bool.false)))
      | `(tritonExpr| $_:tritonExpr | $_:tritonExpr) => return some (← `(Op.ite $x (Op.constBool Bool.true) $y))
      | _ => return some (← `(Op.ite $x (Op.boolNot $y) $y))
  | `(tritonExpr| $i:ident == $s:str) =>
      unless named i do return none
      return some (← `(Op.constBool ($i:ident == $s)))
  | `(tritonExpr| $i:ident != $s:str) =>
      unless named i do return none
      return some (← `(Op.constBool ($i:ident != $s)))
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) => compared a b (← `(Op.eq))
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => compared a b (← `(Op.ne))
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) => compared a b (← `(Op.lt))
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) => compared a b (← `(Op.le))
  | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) => compared a b (← `(Op.gt))
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) => compared a b (← `(Op.ge))
  | _ =>
      if let `(tritonExpr| $i:ident) := c then
        if named i && !env.any (·.1 == integerConstantKey i.getId.toString) then
          return some (← `(Op.constBool $i:ident))
      let some x ← indexNumber? env c | return none
      let value ← x.signed
      return some (← `(Op.ne ComparableDType.int Broadcast.nil $value (Op.constInt 0)))
end

/-- A Python integer without a written value, as a scalar register expression. -/
def pythonNumber? (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  let some x ← indexNumber? env e | return none
  return some ⟨x.term, if x.natural then .nat else .int, SInfo.scalar, none, none⟩

/-- The number that `e` is when it may be negative: a constexpr of type `Int`, a
difference, a choice with such a branch. A literal is not one. -/
def signedPythonNumber? (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  if (literalInteger? e).isSome then return none
  unless indexExpression env e || certainPythonInteger env e do return none
  return (← pythonNumber? env e).filter (·.dtype == .int)

/-- The number a Python expression stands for that the constexpr names and the
literals do not give: arithmetic on the index of a loop, and `computedInteger`. -/
def expandIndexNumber (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  unless pythonExpression env e do return none
  pythonNumber? env e

/-- `expandIndexNumber` where a natural number is needed: a negative value has
none. -/
def expandIndexNatural (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  let some out ← expandIndexNumber env e | return none
  if out.dtype == .nat then return some out
  return some { out with
    dtype := .nat
    term := ← `(Op.castIntToNat (Op.intRequire
      (Op.ge ComparableDType.int Broadcast.nil $out.term (Op.constInt 0)) $out.term)) }

/-- `expandIndexNumber` on the signed carrier. -/
def expandIndexInteger (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  let some out ← expandIndexNumber env e | return none
  if out.dtype == .int then return some out
  return some { out with dtype := .int, term := ← `(Op.castNatToInt $out.term) }

/-- The most combinations of index values that are checked one by one. -/
private def maxIndexCombinations : Nat := 4096

/-- Python comes to a quotient by zero or a shift by a negative count in this
expression, whose names are numbers. -/
private partial def hasNoValue (stx : Syntax) : Bool :=
  let visit (e : TSyntax `tritonExpr) : Bool := hasNoValue e.raw
  match (⟨stx⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      visit c || (literalTruth? c).any fun first => if first then visit a else visit b
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => visit a || (literalTruth? a == some Bool.true && visit b)
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => visit a || (literalTruth? a == some Bool.false && visit b)
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) | `(tritonExpr| $a:tritonExpr % $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr)
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) =>
      visit a || visit b || ((pythonConstant? a).isSome && (pythonConstant? b).any (·.2.1 == 0))
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
      visit a || visit b || (literalInteger? b).any (· < 0)
  | _ => stx.getArgs.any hasNoValue

/-- The values `e` takes over the iterations of the loops around it, when their
counts are numbers and nothing else in it has a name. `none` for an expression
without an index. -/
def indexValues? (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option (List Int)) := do
  let mut names : List (String × Nat) := []
  let mut combinations := 1
  for node in e.raw.topDown do
    if node.isIdent then
      let name := node.getId.toString
      if (names.lookup name).isSome then continue
      let some count := envPythonIndexCount? env name | return none
      names := (name, count) :: names
      combinations := combinations * count
  if names.isEmpty || combinations > maxIndexCombinations then return none
  let mut points : List (List (String × Nat)) := [[]]
  for (name, count) in names do
    points := points.flatMap fun point => (List.range count).map fun value => (name, value) :: point
  let mut values := []
  let mut undefined := Bool.false
  for point in points do
    let replaced ← e.raw.replaceM fun node => do
      let `(tritonExpr| $i:ident) := (⟨node⟩ : TSyntax `tritonExpr) | return none
      let some value := point.lookup i.getId.toString | return none
      let literal := Syntax.mkNumLit (toString value)
      return some (← `(tritonExpr| $literal:num)).raw
    match pythonConstant? ⟨replaced⟩ with
    | some (Bool.false, value, _) => values := value :: values
    | _ =>
        undefined := Bool.true
        -- Where one iteration has no value, each is written out.
        if hasNoValue (← foldPythonLiterals replaced) then Macro.throwErrorAt e indexRangePrefix
  return if undefined then none else some values

/-- What the message of a loop too long to write out says. -/
def indexRangeMessage : String :=
  "a number computed from the index of this `tl.static_range` loop does not fit the type of the tensor \
    beside it in every iteration. Triton checks each iteration; the DSL writes out at most 64 iterations \
    and cannot check a longer loop or one with a named count"

/-- Whether a number computed from a loop index needs a check that the integer
type `[low, high]` holds it. An error with `indexRangePrefix` when it does not
in some iteration. -/
partial def indexNeedsFit (env : Env) (e : TSyntax `tritonExpr) (low high : Int) : MacroM Bool := do
  match ← indexValues? env e with
  | some values =>
      unless values.all fun value => low ≤ value && value ≤ high do Macro.throwErrorAt e indexRangePrefix
      return Bool.false
  | none =>
      -- A choice between written integers has one of these values.
      if Constants.isChoice e then
        return (choices e).any fun choice => match literalInteger? choice with
          | some value => value < low || high < value
          | none => Bool.true
      -- The index counts from zero, and Triton writes out each iteration.
      let `(tritonExpr| $i:ident) := withoutParentheses e | return Bool.true
      return !(envPythonIndexFromZero env i.getId.toString && high ≥ 2 ^ 31 - 1)
where
  choices : TSyntax `tritonExpr → List (TSyntax `tritonExpr)
    | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
        match literalTruth? c with
        | some first => choices (if first then a else b)
        | none => choices a ++ choices b
    | `(tritonExpr| ($e:tritonExpr)) => choices e
    | e => [e]

/-- The integers of a Triton integer type. -/
def integerTypeRange (signed : Bool) (width : Nat) : Int × Int :=
  if signed then (-(2 ^ (width - 1) : Int), 2 ^ (width - 1) - 1) else (0, 2 ^ width - 1)

/-- A named Python integer or one computed from a loop index, and the type
Triton gives it: that of the integer tensor beside it. -/
def namedIntegerBesideTensor? (env : Env) (stx : TSyntax `tritonExpr) :
    Option (TSyntax `tritonExpr × Bool × Nat) := do
  let (a, b) ← typedIntegerOperands? stx
  let pick (tensor constant : TSyntax `tritonExpr) : Option (TSyntax `tritonExpr × Bool × Nat) :=
    if namedPythonInteger env constant || pythonExpression env constant then
      (tensorIntegerType? env tensor).map fun (signed, width) => (constant, signed, width)
    else none
  pick a b <|> pick b a

/-- The Python integers without a written value that become tensors of their own
type in `stx` (Triton 3.7.1 `to_tensor`): an operand of a comparison,
`tl.maximum`, `tl.minimum` or `tl.umulhi` beside a tensor, an operand of
arithmetic beside a Bool tensor, the offset that a pointer is moved back by, a
branch of `tl.where` whose other branch is a Python integer too, a branch of `x if c else y` under a tensor `c`, and the
argument of `tl.to_tensor` and `tl.abs`. Triton takes the first of int32,
uint32, int64 and uint64 that holds the value; a named integer has no value when
the kernel is written and is int32, the type of every value below 2^31. -/
def namedIntegersOfOwnType (env : Env) (stx : TSyntax `tritonExpr) : List (TSyntax `tritonExpr) :=
  let named (e : TSyntax `tritonExpr) : List (TSyntax `tritonExpr) :=
    if (namedPythonInteger env e || pythonExpression env e) && !pythonBoolean env e then [e] else []
  let python (e : TSyntax `tritonExpr) : Bool := pythonIntegerSyntax env e || pythonExpression env e
  let boolTensor (e : TSyntax `tritonExpr) : Bool := operandInteger? env e == some .bool && !pythonBoolean env e
  let movedBack : List (TSyntax `tritonExpr) := match stx with
    | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) =>
        let offset := named b
        if !offset.isEmpty && (pointerElementIn? env a).isSome then offset else []
    | _ => []
  if !movedBack.isEmpty then movedBack else
  match stx with
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) | `(tritonExpr| $a:tritonExpr & $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
      -- Most operands name no such integer, and then no type is needed.
      let first := named a
      let second := named b
      if first.isEmpty && second.isEmpty then []
      else if boolTensor b then first else if boolTensor a then second else []
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      if staticConditionSyntax env c then [] else named a ++ named b
  | `(tritonExpr| tl.to_tensor($a:tritonExpr)) | `(tritonExpr| tl.abs($a:tritonExpr)) => named a
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) | `(tritonExpr| $a:tritonExpr > $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
      -- Two Python numbers are compared by Python.
      let number (e : TSyntax `tritonExpr) : Bool := python e || (pythonConstant? e).isSome ||
        match withoutParentheses e with
        | `(tritonExpr| $i:ident) =>
            !env.any (·.1 == i.getId.toString) && env.any (·.1 == realConstantKey i.getId.toString)
        | _ => Bool.false
      if number a && number b then [] else named a ++ named b
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.umulhi($a:tritonExpr, $b:tritonExpr)) => named a ++ named b
  | `(tritonExpr| tl.where($_:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
      if python a && python b then named a ++ named b else []
  | _ => []

/-- The values of a conditional expression, and of those in its branches, when
Triton knows each condition; `none` for another expression. -/
partial def staticValues? (env : Env) (e : TSyntax `tritonExpr) : Option (List (TSyntax `tritonExpr)) := do
  let (a, c, b) ← Constants.choiceParts? e
  unless staticConditionSyntax env c do none
  return (staticValues? env a).getD [a] ++ (staticValues? env b).getD [b]

/-- A written float outside the normal fp32 range as the fp64 tensor that Triton
3.7.1 makes of it (`float64Tensor?`), at every operand that an operation makes a
tensor of: of a function that takes tensors, of a conversion, of a comparison with a
tensor, beside an integer tensor in arithmetic, and beside an integer or another number
in `tl.where`. Beside a floating tensor in the last two it has the type of that tensor.
`none` when `stx` has no such operand. -/
def doubleNumbers? (env : Env) (stx : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let args := stx.raw.getArgs
  let number (e : TSyntax `tritonExpr) : Bool := ((staticValues? env e).getD [e]).all (isPythonNumber env)
  let integerTensor (e : TSyntax `tritonExpr) : Bool :=
    (operandInteger? env e).any (· != .python) && !pythonBoolean env e
  let operator := if args.size == 3 && args[1]!.isAtom then args[1]!.getAtomVal.trimAscii.toString else ""
  let other (i : Nat) : TSyntax `tritonExpr := ⟨args[2 - i]!⟩
  let called := calledFunction stx
  let takes (i : Nat) : Bool :=
    if ["<", ">", "<=", ">=", "==", "!="].contains operator then (pythonConstant? (other i)).isNone
    else if ["+", "-", "*", "/", "%"].contains operator then integerTensor (other i)
    else if called == "tl.where(" then
      i != 1 && (let other : TSyntax `tritonExpr := ⟨args[8 - i]!⟩
        number other || pythonBoolean env other || integerTensor other)
    else takesTensors stx ||
      ["tl.clamp(", "tl.fma(", "tl.fdiv(", "tl.div_rn(", "tl.to_tensor(", "tl.cast(",
       "tl.implicit_store_cast("].contains called
  let places := (List.range args.size).filter fun i =>
    !args[i]!.isAtom && isFloat64Number ⟨args[i]!⟩ && takes i
  if places.isEmpty then return none
  let mut args := args
  for i in places do
    let some tensor ← float64Tensor? ⟨args[i]!⟩ | continue
    args := args.set! i tensor.raw
  return some ⟨stx.raw.setArgs args⟩

/-- A conditional expression without the parentheses and signs in front of it. -/
partial def withoutSign : TSyntax `tritonExpr → TSyntax `tritonExpr
  | `(tritonExpr| ($e:tritonExpr)) => if Constants.isChoice e then e else withoutSign e
  | `(tritonExpr| -$e:tritonExpr) => withoutSign e
  | e => e

/-- Whether `e` is a choice of written integers, on constexprs, with one outside
int32. The chosen integer has its own type in Triton. -/
def wideChoice (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  let branches := indexNeedsFit.choices e
  Constants.isChoice e && certainPythonInteger env e && branches.all (literalInteger? · |>.isSome) &&
    branches.any fun branch => (literalInteger? branch).any fun value => value < -(2 ^ 31) || 2 ^ 31 ≤ value

/-- The values of an atomic, without its pointer and its keywords. Triton makes a
Python integer there a tensor of its own type before it converts it. -/
def atomicValues (raw : Syntax) : List (TSyntax `tritonExpr) :=
  let args := raw.getArgs.toList
  if (args.head?.any fun head => head.isAtom && head.getAtomVal.trimAscii.toString.startsWith "tl.atomic_") then
    ((args.drop 2).filter fun arg => !arg.isAtom && !arg.isOfKind nullKind).map (⟨·⟩)
  else []

/-- A choice of `wideChoice` that the statement makes a tensor of its own type. -/
partial def wideChoice? (env : Env) (raw : Syntax) : Option (TSyntax `tritonExpr) :=
  (namedIntegersOfOwnType env ⟨raw⟩ ++ atomicValues raw).find? (wideChoice env) <|>
    raw.getArgs.findSome? (wideChoice? env)

/-- Whether a value is a Python integer without a written value. -/
def unwrittenInteger (env : Env) (e : TSyntax `tritonExpr) : Bool :=
  namedPythonInteger env e || pythonExpression env e

/-- Check every number that a statement computes from the index of a kept loop
where it meets a tensor or becomes one, before the suites in the statement. -/
partial def checkIndexNumbers (env : Env) (pointer : String → Bool) (raw : Syntax) : MacroM Unit := do
  unless env.any (·.1.startsWith (pythonIndexKey "")) do return
  let args := raw.getArgs
  for i in [0:args.size] do
    let suite := i > 0 && args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == "{"
    if suite || args[i]!.isAtom || args[i]!.isIdent || args[i]!.isMissing then continue
    let e : TSyntax `tritonExpr := ⟨args[i]!⟩
    let namesPointer := (e.raw.find? fun node => node.isIdent && pointer node.getId.toString).isSome
    if !namesPointer && indexExpression env e then
      -- Triton has no integer outside 64 bits.
      discard <| indexNeedsFit env e (-(2 ^ 63)) (2 ^ 64 - 1)
    else
      let targets := (namedIntegerBesideTensor? env e).toList ++
        (namedIntegersOfOwnType env e).map fun constant => (constant, Bool.true, 32)
      for (number, signed, width) in targets do
        if indexExpression env number then
          let (low, high) := integerTypeRange signed width
          discard <| indexNeedsFit env number low high
      checkIndexNumbers env pointer args[i]!

end VeriTile.Triton.DSL
