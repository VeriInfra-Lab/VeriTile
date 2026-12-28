import VeriTile.Triton.Core.PythonInteger
import VeriTile.Triton.DSL.Expansion.Constants

/-! Python arithmetic on the index of a `tl.static_range` loop.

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
private def constantKinds (env : Env) : List (String × Constants.Kind) :=
  env.filterMap fun entry =>
    let name (key : String → String) : Option String :=
      let mark := key ""
      if entry.1.startsWith mark then some (entry.1.drop mark.length).toString else none
    let kind? := match name integerConstantKey, name realConstantKey with
      | some n, _ => some (n, Constants.Kind.nat)
      | _, some n => some (n, Constants.Kind.real)
      | _, _ => none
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

/-- `~e` of a Python integer is the Python integer `-1 - e`. -/
private partial def complement (env : Env) (raw : Syntax) : MacroM Syntax := do
  let raw := raw.setArgs (← raw.getArgs.mapM (complement env))
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| ~$e:tritonExpr) =>
      if certainPythonInteger env e || indexExpression env e then return (← `(tritonExpr| (-1 - $e))).raw
      else return raw
  | _ => return raw

/-- `raw` with each index of an unrolled loop replaced by its value and the
Python arithmetic on it evaluated. Without such an index only `~` is rewritten. -/
def resolveIndices (env : Env) (raw : Syntax) : MacroM Syntax := do
  let raw ← if (raw.find? fun node => node.isAtom && node.getAtomVal.trimAscii.toString == "~").isSome then
      complement env raw else pure raw
  unless readsPythonInteger env raw do return raw
  let known ← foldPythonLiterals (← substitutePythonIntegers env raw)
  Constants.evaluate (constantKinds env) (← foldPythonLiterals (← chooseKnown known))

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

/-- An expression without the parentheses around it. -/
partial def withoutParentheses : TSyntax `tritonExpr → TSyntax `tritonExpr
  | `(tritonExpr| ($e:tritonExpr)) => withoutParentheses e
  | e => e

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

private partial def indexNumber? (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option IndexNumber) := do
  let both (a b : TSyntax `tritonExpr) (build : IndexNumber → IndexNumber → MacroM IndexNumber) := do
    let some x ← indexNumber? env a | return none
    let some y ← indexNumber? env b | return none
    some <$> build x y
  let arith (op : TSyntax `term) (natural : Bool) (x y : IndexNumber) : MacroM IndexNumber := do
    if natural && x.natural && y.natural then
      let (a, b) := (x.term, y.term)
      return ⟨← `($op NumericDType.nat Broadcast.nil $a $b), Bool.true, none⟩
    let a ← x.signed
    let b ← y.signed
    return ⟨← `($op NumericDType.int Broadcast.nil $a $b), Bool.false, none⟩
  let nonzero (x y : IndexNumber) : MacroM (TSyntax `term) := do
    if y.literal.isSome then return y.term
    let out (n : IndexNumber) : EOut := ⟨n.term, if n.natural then .nat else .int, SInfo.scalar, none, none⟩
    return (← requireNonzeroDivisor "Python division" (out x) (out y)).term
  let divide (quotient : Bool) (x y : IndexNumber) : MacroM IndexNumber := do
    if y.literal == some 0 then
      Macro.throwErrorAt e "division by zero: Python raises ZeroDivisionError when Triton compiles this"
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
          let t : TSyntax `term := ⟨i.raw⟩
          return some ⟨← `(Op.constNat $t), Bool.true, none⟩
  | `(tritonExpr| $(($t:term : Int))) =>
      if mentionsCallValue t then return none
      return some ⟨← `(Op.constInt $t), Bool.false, none⟩
  | `(tritonExpr| $($t:term)) =>
      if mentionsCallValue t then return none
      return some ⟨← `(Op.constNat $t), Bool.true, none⟩
  | `(tritonExpr| -$e:tritonExpr) =>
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
  | _ => return none

/-- The number a Python expression over a loop index stands for, when `e` is
one: arithmetic, not the bare index. -/
def expandIndexNumber (env : Env) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  unless indexExpression env e do return none
  let some x ← indexNumber? env e | return none
  return some ⟨x.term, if x.natural then .nat else .int, SInfo.scalar, none, none⟩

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

/-- The head of the error that asks for a loop to be written out: some iteration
gives a number that the tensor beside it cannot hold, or divides by zero.
Triton's verdict on that iteration is the one of the statements written out. -/
def indexRangePrefix : String := "a number computed from a tl.static_range index leaves its type: "

/-- The most combinations of index values that are checked one by one. -/
private def maxIndexCombinations : Nat := 4096

/-- The values `e` takes over the iterations of the loops around it, when their
counts are numbers and nothing else in it has a name. -/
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
  if combinations > maxIndexCombinations then return none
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
        let folded ← foldPythonLiterals replaced
        let zero ← try rejectZeroDivision (fun _ => Bool.false) folded; pure Bool.false catch _ => pure Bool.true
        if zero then Macro.throwErrorAt e indexRangePrefix
  return if undefined then none else some values

/-- What the message of a loop too long to write out says. -/
def indexRangeMessage : String :=
  "a number computed from the index of this `tl.static_range` loop does not fit the type of the tensor \
    beside it in every iteration. Triton checks each iteration; the DSL writes out at most 64 iterations \
    and cannot check a longer loop"

/-- Whether a number computed from a loop index needs a check that the integer
type `[low, high]` holds it. An error with `indexRangePrefix` when it does not
in some iteration. -/
def indexNeedsFit (env : Env) (e : TSyntax `tritonExpr) (low high : Int) : MacroM Bool := do
  match ← indexValues? env e with
  | some values =>
      unless values.all fun value => low ≤ value && value ≤ high do Macro.throwErrorAt e indexRangePrefix
      return Bool.false
  | none =>
      -- The index counts from zero, and Triton writes out each iteration.
      let `(tritonExpr| $i:ident) := withoutParentheses e | return Bool.true
      return !(envPythonIndexFromZero env i.getId.toString && high ≥ 2 ^ 31 - 1)

/-- The integers of a Triton integer type. -/
def integerTypeRange (signed : Bool) (width : Nat) : Int × Int :=
  if signed then (-(2 ^ (width - 1) : Int), 2 ^ (width - 1) - 1) else (0, 2 ^ width - 1)

/-- A named Python integer or one computed from a loop index, and the type
Triton gives it: that of the integer tensor beside it. -/
def namedIntegerBesideTensor? (env : Env) (stx : TSyntax `tritonExpr) :
    Option (TSyntax `tritonExpr × Bool × Nat) := do
  let (a, b) ← typedIntegerOperands? stx
  let pick (tensor constant : TSyntax `tritonExpr) : Option (TSyntax `tritonExpr × Bool × Nat) :=
    if namedPythonInteger env constant || indexExpression env constant then
      (tensorIntegerType? env tensor).map fun (signed, width) => (constant, signed, width)
    else none
  pick a b <|> pick b a

/-- The Python integers without a written value that become tensors of their own
type in `stx` (Triton 3.7.1 `to_tensor`): an operand of a comparison,
`tl.maximum`, `tl.minimum` or `tl.umulhi` beside a tensor, and a branch of
`tl.where` whose other branch is a Python integer too. Triton takes the first of
int32, uint32, int64 and uint64 that holds the value; a named integer has no
value when the kernel is written and is int32, the type of every value below
2^31. -/
def namedIntegersOfOwnType (env : Env) (stx : TSyntax `tritonExpr) : List (TSyntax `tritonExpr) :=
  let named (e : TSyntax `tritonExpr) : List (TSyntax `tritonExpr) :=
    if namedPythonInteger env e || indexExpression env e then [e] else []
  let python (e : TSyntax `tritonExpr) : Bool := pythonIntegerSyntax env e || indexExpression env e
  match stx with
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) | `(tritonExpr| $a:tritonExpr > $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
      -- Two Python integers are compared by Python.
      if python a && python b then [] else named a ++ named b
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.umulhi($a:tritonExpr, $b:tritonExpr)) => named a ++ named b
  | `(tritonExpr| tl.where($_:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
      if python a && python b then named a ++ named b else []
  | _ => []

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
