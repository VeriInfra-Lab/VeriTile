import VeriTile.Triton.DSL.Expansion.Common

/-! Python numbers made of constexpr names.

An expression of constexpr arguments and literals is evaluated by Python before
Triton sees it (`constexpr` in `language/core.py`): `r * 3` is one double and
`k // 2` rounds toward minus infinity. The kernel operations would compute the
first in the type of a tensor and truncate the second. Such an expression
becomes one Lean number here. Sums, products and quotients of natural numbers
have the same value as kernel operations and stay as they are written. -/
namespace VeriTile.Triton.DSL.Constants
open Lean

/-- The type of a constexpr name of the kernel. -/
inductive Kind where
  | nat | int | real | bool
  deriving BEq, Inhabited

/-- A Python number: its Lean term, its type, whether it reads a name, and
whether the kernel operations would give another value. -/
structure Number where
  term : TSyntax `term
  kind : Kind
  named : Bool := Bool.false
  evaluated : Bool := Bool.false

def Number.integer (x : Number) : MacroM (TSyntax `term) :=
  let term := x.term
  if x.kind == .nat then `((($term : Nat) : Int)) else pure term

private def Number.real (x : Number) : MacroM (TSyntax `term) :=
  let term := x.term
  if term.raw.isNatLit?.isSome then `(($term : ℝ))
  else match x.kind with
  | .nat => `((($term : Nat) : ℝ))
  | .int => `((($term : Int) : ℝ))
  | _ => pure term

private def binary (op : String) (x y : Number) : MacroM (Option Number) := do
  let named := x.named || y.named
  let evaluated := x.evaluated || y.evaluated
  if op == "/" || ((x.kind == .real || y.kind == .real) && ["+", "-", "*"].contains op) then
    let a ← x.real
    let b ← y.real
    let term ← match op with
      | "+" => `(($a + $b : ℝ))
      | "-" => `(($a - $b : ℝ))
      | "*" => `(($a * $b : ℝ))
      | _ => `(($a / $b : ℝ))
    return some {term, kind := .real, named, evaluated := Bool.true}
  if x.kind == .real && y.kind == .real && ["min", "max"].contains op then
    let a := x.term
    let b := y.term
    let term ← if op == "min" then `((min $a $b : ℝ)) else `((max $a $b : ℝ))
    return some {term, kind := .real, named, evaluated := Bool.true}
  if x.kind == .real || y.kind == .real then return none
  if x.kind == .nat && y.kind == .nat && !["-", "cdiv"].contains op then
    let a := x.term
    let b := y.term
    let term ← match op with
      | "+" => `(($a + $b : Nat))
      | "*" => `(($a * $b : Nat))
      | "//" => `(($a / $b : Nat))
      | "min" => `((min $a $b : Nat))
      | "max" => `((max $a $b : Nat))
      | _ => `(($a % $b : Nat))
    return some {term, kind := .nat, named, evaluated}
  if op == "cdiv" && x.kind == .nat && y.kind == .nat then
    let a := x.term
    let b := y.term
    return some {term := ← `((($a + $b - 1) / $b : Nat)), kind := .nat, named, evaluated}
  let a ← x.integer
  let b ← y.integer
  let term ← match op with
    -- `(a + b - 1) // b` of Python integers (`triton.cdiv` in Triton 3.7.1).
    | "cdiv" => `((Int.fdiv ($a + $b - 1) $b : Int))
    | "min" => `((min $a $b : Int))
    | "max" => `((max $a $b : Int))
    | "+" => `(($a + $b : Int))
    | "-" => `(($a - $b : Int))
    | "*" => `(($a * $b : Int))
    | "//" => `((Int.fdiv $a $b : Int))
    | _ => `((Int.fmod $a $b : Int))
  return some {term, kind := .int, named, evaluated := evaluated || ["//", "%", "cdiv"].contains op}

/-- `x << y`, `x >> y`, `x & y`, `x | y` and `x ^ y` of Python integers. A
negative shift count is a Python error, so a count must be a natural number. -/
private def bitwise (op : String) (x y : Number) : MacroM (Option Number) := do
  let named := x.named || y.named
  if x.kind == .real || y.kind == .real then return none
  if op == "<<" || op == ">>" then
    unless y.kind == .nat do return none
    let count := y.term
    let value := x.term
    let term ← match x.kind == .nat, op == "<<" with
      | Bool.true, Bool.true => `(($value * 2 ^ $count : Nat))
      | Bool.true, Bool.false => `(($value / 2 ^ $count : Nat))
      | Bool.false, Bool.true => `(($value * 2 ^ $count : Int))
      | Bool.false, Bool.false => `((Int.fdiv $value (2 ^ $count) : Int))
    return some {term, kind := x.kind, named, evaluated := Bool.true}
  if x.kind == .nat && y.kind == .nat then
    let (a, b) := (x.term, y.term)
    let term ← match op with
      | "&" => `(($a &&& $b : Nat))
      | "|" => `(($a ||| $b : Nat))
      | _ => `(($a ^^^ $b : Nat))
    return some {term, kind := .nat, named, evaluated := Bool.true}
  let a ← x.integer
  let b ← y.integer
  let term ← match op with
    | "&" => `((pythonAnd $a $b : Int))
    | "|" => `((pythonOr $a $b : Int))
    | _ => `((pythonXor $a $b : Int))
  return some {term, kind := .int, named, evaluated := Bool.true}

/-- `x if c else y` of Python numbers. -/
private def choose (c : TSyntax `term) (x y : Number) : MacroM (Option Number) := do
  let named := Bool.true
  let evaluated := Bool.true
  if x.kind == .real && y.kind == .real then
    let (a, b) := (x.term, y.term)
    return some {term := ← `(((if $c then $a else $b) : ℝ)), kind := .real, named, evaluated}
  -- The type of the number would depend on the condition.
  if x.kind == .real || y.kind == .real then return none
  if x.kind == .nat && y.kind == .nat then
    let (a, b) := (x.term, y.term)
    return some {term := ← `(((if $c then $a else $b) : Nat)), kind := .nat, named, evaluated}
  let a ← x.integer
  let b ← y.integer
  return some {term := ← `(((if $c then $a else $b) : Int)), kind := .int, named, evaluated}

mutual
/-- The number that `e` is, when it is made of names of `kinds` and literals.
`none` where Python stops with an error whatever the names are: a divisor that
is zero, a negative shift count. -/
partial def number? (kinds : List (String × Kind)) (e : TSyntax `tritonExpr) : MacroM (Option Number) := do
  -- A Python Bool in arithmetic is the number 0 or 1.
  let operand (op : String) (e : TSyntax `tritonExpr) : MacroM (Option Number) := do
    if let some x ← number? kinds e then return some x
    unless ["+", "-", "*", "/", "//", "%"].contains op do return none
    match literalTruth? e, ← boolean? kinds e with
    | some holds, some _ => return some {term := ⟨Syntax.mkNumLit (if holds then "1" else "0")⟩, kind := .nat}
    | none, some test =>
        return some {term := ← `(((if $test then 1 else 0) : Nat)), kind := .nat, named := Bool.true, evaluated := Bool.true}
    | _, none => return none
  let both (op : String) (a b : TSyntax `tritonExpr) : MacroM (Option Number) := do
    let some x ← operand op a | return none
    let some y ← operand op b | return none
    binary op x y
  let divided (op : String) (a b : TSyntax `tritonExpr) : MacroM (Option Number) := do
    if (pythonConstant? b).any (·.2.1 == 0) then return none
    both op a b
  let bits (op : String) (a b : TSyntax `tritonExpr) : MacroM (Option Number) := do
    let some x ← number? kinds a | return none
    let some y ← number? kinds b | return none
    bitwise op x y
  match e with
  | `(tritonExpr| $n:num) => return some {term := ⟨n.raw⟩, kind := .nat}
  | `(tritonExpr| $x:scientific) => return some {term := ⟨x.raw⟩, kind := .real}
  | `(tritonExpr| $i:ident) =>
      return ((kinds.lookup i.getId.toString).filter (· != .bool)).map fun kind => {term := ⟨i.raw⟩, kind, named := Bool.true}
  -- A name of type `Int`, or a number that was evaluated before. A runtime
  -- argument of the call is a tensor and no such number.
  | `(tritonExpr| $(($t:term : Int))) =>
      if mentionsCallValue t then return none
      return some {term := t, kind := .int, named := Bool.true}
  | `(tritonExpr| $(($t:term : Nat))) =>
      if mentionsCallValue t then return none
      return some {term := ← `(($t : Nat)), kind := .nat, named := Bool.true}
  | `(tritonExpr| $(($t:ident : ℝ))) => return some {term := t, kind := .real, named := Bool.true}
  | `(tritonExpr| ($e:tritonExpr)) => number? kinds e
  | `(tritonExpr| -$e:tritonExpr) =>
      if let some test ← boolean? kinds e then
        return some {term := ← `((if $test then -1 else 0 : Int)), kind := .int, named := Bool.true, evaluated := Bool.true}
      let some x ← number? kinds e | return none
      let value ← if x.kind == .real then x.real else x.integer
      if x.kind == .real then return some {x with term := ← `((-$value : ℝ)), evaluated := Bool.true}
      return some {x with term := ← `((-$value : Int)), kind := .int}
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => both "+" a b
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => both "-" a b
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => both "*" a b
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => divided "/" a b
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => divided "//" a b
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => divided "%" a b
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr)) => divided "cdiv" a b
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => both "min" a b
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => both "max" a b
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) => bits "<<" a b
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) => bits ">>" a b
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) => bits "&" a b
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr) => bits "|" a b
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) => bits "^" a b
  | `(tritonExpr| ~$e:tritonExpr) =>
      if let some test ← boolean? kinds e then
        return some {term := ← `((if $test then -2 else -1 : Int)), kind := .int, named := Bool.true, evaluated := Bool.true}
      let some x ← number? kinds e | return none
      if x.kind == .real then return none
      let value ← x.integer
      return some {x with term := ← `((-1 - $value : Int)), kind := .int, evaluated := Bool.true}
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      if let some first := literalTruth? c then return ← number? kinds (if first then a else b)
      let some test ← condition? kinds c | return none
      let some x ← number? kinds a | return none
      let some y ← number? kinds b | return none
      choose test x y
  | _ => return none

/-- The Lean Bool that `e` is, when its Python type is `bool`: `and`, `or` and a
choice give one of their operands, which must be Bools too. -/
partial def boolean? (kinds : List (String × Kind)) (e : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `term)) := do
  let both (a b : TSyntax `tritonExpr) (build : TSyntax `term → TSyntax `term → MacroM (TSyntax `term)) :
      MacroM (Option (TSyntax `term)) := do
    let some x ← boolean? kinds a | return none
    let some y ← boolean? kinds b | return none
    return some (← build x y)
  match e with
  | `(tritonExpr| ($e:tritonExpr)) => boolean? kinds e
  -- A constexpr of type `Bool` as the kernel is read.
  | `(tritonExpr| $(($t:term : Bool))) => return if mentionsCallValue t then none else some t
  | `(tritonExpr| not $c:tritonExpr) =>
      let some test ← boolean? kinds c | condition? kinds e
      return some (← `((!$test)))
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => both a b fun x y => `(($x && $y))
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => both a b fun x y => `(($x || $y))
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      let some test ← (do return (← boolean? kinds c) <|> (← condition? kinds c)) | return none
      both a b fun x y => `((if $test then $x else $y : Bool))
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) =>
      if let some equal ← both a b fun x y => `(($x == $y)) then return some equal
      condition? kinds e
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
      if let some differ ← both a b fun x y => `(($x != $y)) then return some differ
      condition? kinds e
  | `(tritonExpr| $_:tritonExpr < $_:tritonExpr) | `(tritonExpr| $_:tritonExpr > $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr <= $_:tritonExpr) | `(tritonExpr| $_:tritonExpr >= $_:tritonExpr)
  | `(tritonExpr| true) | `(tritonExpr| false) => condition? kinds e
  | `(tritonExpr| $i:ident) =>
      let name := i.getId
      if kinds.lookup name.toString == some .bool then return some ⟨i.raw⟩
      if name.eraseMacroScopes == `True || name.eraseMacroScopes == `False then return ← condition? kinds e
      return none
  | _ => return none

/-- The Lean Bool that a condition is, when it is made of names of `kinds` and
literals. -/
partial def condition? (kinds : List (String × Kind)) (c : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `term)) := do
  let compared (a b : TSyntax `tritonExpr) (relation : TSyntax `term → TSyntax `term → MacroM (TSyntax `term)) :
      MacroM (Option (TSyntax `term)) := do
    let some x ← number? kinds a | return none
    let some y ← number? kinds b | return none
    -- A comparison of reals is no computation.
    if x.kind == .real || y.kind == .real then return none
    if x.kind == .nat && y.kind == .nat then
      let a := x.term
      let holds ← relation (← `(($a : Nat))) y.term
      return some (← `((decide $holds)))
    let a ← x.integer
    let holds ← relation (← `(($a : Int))) (← y.integer)
    return some (← `((decide $holds)))
  if let some known := literalTruth? c then
    return some (← if known then `(Bool.true) else `(Bool.false))
  match c with
  | `(tritonExpr| ($c:tritonExpr)) => condition? kinds c
  | `(tritonExpr| not $c:tritonExpr) =>
      let some test ← condition? kinds c | return none
      return some (← `((!$test)))
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      let some x ← condition? kinds a | return none
      let some y ← condition? kinds b | return none
      return some (← `(($x && $y)))
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      let some x ← condition? kinds a | return none
      let some y ← condition? kinds b | return none
      return some (← `(($x || $y)))
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) => compared a b fun x y => `(($x = $y))
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => compared a b fun x y => `(($x ≠ $y))
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) => compared a b fun x y => `(($x < $y))
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) => compared a b fun x y => `(($x ≤ $y))
  | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) => compared a b fun x y => `(($x > $y))
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) => compared a b fun x y => `(($x ≥ $y))
  | _ =>
      if let `(tritonExpr| $i:ident) := c then
        if kinds.lookup i.getId.toString == some .bool then return some ⟨i.raw⟩
      let some x ← number? kinds c | return none
      if x.kind == .real then return none
      let value ← x.integer
      return some (← `((decide (($value : Int) ≠ 0))))
end

/-- A conditional expression, with or without more parentheses. -/
partial def isChoice : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($_:tritonExpr if $_:tritonExpr else $_:tritonExpr)) => Bool.true
  | `(tritonExpr| ($e:tritonExpr)) => isChoice e
  | _ => Bool.false

/-- `a`, `c` and `b` of `a if c else b`. -/
partial def choiceParts? : TSyntax `tritonExpr →
    Option (TSyntax `tritonExpr × TSyntax `tritonExpr × TSyntax `tritonExpr)
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) => some (a, c, b)
  | `(tritonExpr| ($e:tritonExpr)) => choiceParts? e
  | _ => none

/-- A condition without `not` and parentheses in front of it, and whether it is negated. -/
partial def testOf : TSyntax `tritonExpr → TSyntax `tritonExpr × Bool
  | `(tritonExpr| ($e:tritonExpr)) => testOf e
  | `(tritonExpr| not $e:tritonExpr) => let (c, negated) := testOf e; (c, !negated)
  | e@`(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match literalCondition? a, literalCondition? b with
      | some Bool.true, some Bool.false => testOf c
      | some Bool.false, some Bool.true => let (c, negated) := testOf c; (c, !negated)
      | _, _ => (e, Bool.false)
  | e => (e, Bool.false)

/-- `raw` where `condition` has the value `holds`: that branch of every choice under it. -/
partial def chooseUnder (condition : TSyntax `tritonExpr) (holds : Bool) (raw : Syntax) : MacroM Syntax := do
  if let `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) := (⟨raw⟩ : TSyntax `tritonExpr) then
    let (c, negated) := testOf c
    if c.raw == condition.raw then
      let branch : TSyntax `tritonExpr := ⟨← chooseUnder condition holds (if holds != negated then a else b).raw⟩
      return (← `(tritonExpr| ($branch))).raw
  return raw.setArgs (← raw.getArgs.mapM (chooseUnder condition holds))

/-- The most conditions under which the values of one Python number are written out: each
of them doubles these values. A number under more of them is computed on the choices as
they stand, exactly, and rounded once where it is used. -/
def maxConditions : Nat := 8

/-- A computation or a comparison on choices of Python numbers, under conditions known
when the kernel is compiled, as a choice of the results: `(0.1 if c else 0.2) * 3` is
`0.1 * 3 if c else 0.2 * 3`. Python computes on the numbers of the path in double
precision before Triton gives the result a type. A condition decides all the choices
under it together. `none` where no path computes on a written float, divides by a
written zero or gives an integer outside int32, whose type is that of its value: the
operations on the choices then give the same numbers. -/
partial def decideChoices? (kinds : List (String × Kind)) (e : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  unless (operands? e).isSome && (← isNumber e) do return none
  let some (condition, _) ← undecided? e.raw | return none
  if (conditions e.raw).length > maxConditions then return none
  let (results, perPath) ← decided condition e
  return if perPath then some results else none
where
  /-- The operands of an operation on Python numbers. -/
  operands? : TSyntax `tritonExpr → Option (List (TSyntax `tritonExpr))
    | `(tritonExpr| ($e:tritonExpr)) => operands? e
    | `(tritonExpr| -$e:tritonExpr) => some [e]
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr / $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) | `(tritonExpr| $a:tritonExpr % $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) | `(tritonExpr| $a:tritonExpr > $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => some [a, b]
    | _ => none
  isNumber (e : TSyntax `tritonExpr) : MacroM Bool := do
    if let some (a, c, b) := choiceParts? e then
      return (← condition? kinds c).isSome && (← isNumber a) && (← isNumber b)
    match operands? e with
    | some operands => operands.allM isNumber
    | none => return (← number? kinds e).isSome
  conditions (raw : Syntax) : List Syntax :=
    let own := match choiceParts? ⟨raw⟩ with
      | some (_, c, _) => [(testOf c).1.raw]
      | none => []
    (raw.getArgs.toList.flatMap conditions ++ own).eraseDups
  /-- Whether Python divides by a written zero in an expression without choices. -/
  dividesByZero (raw : Syntax) : Bool :=
    (match (⟨raw⟩ : TSyntax `tritonExpr) with
      | `(tritonExpr| $_:tritonExpr / $b:tritonExpr) | `(tritonExpr| $_:tritonExpr // $b:tritonExpr)
      | `(tritonExpr| $_:tritonExpr % $b:tritonExpr) => (pythonConstant? b).any (·.2.1 == 0)
      | _ => Bool.false) || raw.getArgs.any dividesByZero
  undecided? (raw : Syntax) : MacroM (Option (TSyntax `tritonExpr × Bool)) := do
    if let some (_, c, _) := choiceParts? ⟨raw⟩ then return some (testOf c)
    raw.getArgs.toList.findSomeM? undecided?
  /-- Whether Python computes on a written float in an expression without choices, has
  no value for it, or gives an integer outside int32. -/
  ownValue (e : TSyntax `tritonExpr) : Bool :=
    dividesByZero e.raw || (pythonConstant? e).any (fun (isFloat, value, _) =>
      isFloat || value < -(2 ^ 31) || 2 ^ 31 ≤ value) || ((literalCondition? e).isSome &&
      ((operands? e).getD []).any fun operand => (pythonConstant? operand).any (·.1))
  decided (condition e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr × Bool) := do
    let path (holds : Bool) : MacroM (TSyntax `tritonExpr × Bool) := do
      let chosen : TSyntax `tritonExpr := ⟨← chooseUnder condition holds e.raw⟩
      match ← undecided? chosen.raw with
      | some (next, _) => decided next chosen
      | none => return (⟨← foldPythonLiterals chosen.raw⟩, ownValue chosen)
    let (first, firstOwn) ← path Bool.true
    let (second, secondOwn) ← path Bool.false
    let anyOwn := firstOwn || secondOwn
    match literalCondition? first, literalCondition? second with
    | some Bool.true, some Bool.true => return (← `(tritonExpr| true), anyOwn)
    | some Bool.false, some Bool.false => return (← `(tritonExpr| false), anyOwn)
    | _, _ => return (← `(tritonExpr| ($first if $condition else $second)), anyOwn)

/-- A comparison of written numbers, one of them a float, as `True` or `False`: Python
compares the two as doubles. -/
def comparedFloats? (e : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := do
  let withFloat (a b : TSyntax `tritonExpr) : Bool := (pythonConstant? a).any (·.1) || (pythonConstant? b).any (·.1)
  let compares := match e with
    | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) | `(tritonExpr| $a:tritonExpr > $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => withFloat a b
    | _ => Bool.false
  unless compares do return none
  match literalCondition? e with
  | some Bool.true => return some (← `(tritonExpr| true))
  | some Bool.false => return some (← `(tritonExpr| false))
  | none => return none

/-- Whether `args[i]` is the name of a keyword argument or the target of an
assignment: a name before `=`. -/
def isLabel (args : Array Syntax) (i : Nat) : Bool :=
  args[i]!.isIdent && (args[i+1]?.any fun next => next.isAtom && next.getAtomVal.trimAscii.toString == "=")

/-! `and`, `or` and `not` of Python values.

Python gives `a and b` the value of `a` where that is false and of `b` otherwise, so
`b and 2.5` is 2.5 or False. `writeLogic` writes the value as the conditional
expression that it is, once one of the operands is a number. A condition is only read
for its truth, which `and` of Bools has too, and stays, unless its value may be a float. -/

/-- What `writeLogic` knows about the names at a statement. -/
structure Names where
  kinds : List (String × Kind)
  /-- Whether an expression that is no Python value is a tensor of Bools; `none` before
  the variables of the kernel are known. -/
  boolTensor? (_ : TSyntax `tritonExpr) : Option Bool := none
  /-- The comparison with zero that a scalar tensor of numbers is as a condition. -/
  tensorTruth? (_ : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonExpr)) := return none

/-- The type of a Python value; `mixed` where it depends on a condition. -/
inductive ValueKind where
  | bool | integer | float | mixed
  deriving BEq, Inhabited

/-- An expression of literals and of names in `kinds`. -/
partial def compileTime (names : Names) (e : TSyntax `tritonExpr) : Bool :=
  go e.raw
where
  go (raw : Syntax) : Bool :=
    let e : TSyntax `tritonExpr := ⟨raw⟩
    if raw.isMissing then Bool.false
    else match e with
    | `(tritonExpr| $_:num) | `(tritonExpr| $_:scientific) | `(tritonExpr| true) | `(tritonExpr| false) => Bool.true
    | `(tritonExpr| $i:ident) =>
        (names.kinds.lookup i.getId.toString).isSome || [`True, `False].contains i.getId.eraseMacroScopes
    | `(tritonExpr| $(($t:term : Int))) | `(tritonExpr| $(($t:term : Nat))) | `(tritonExpr| $(($t:term : Bool)))
    | `(tritonExpr| $(($t:term : ℝ))) => !mentionsCallValue t
    | `(tritonExpr| $a:tritonExpr == $_:str) | `(tritonExpr| $a:tritonExpr != $_:str) => a.raw.isIdent || go a.raw
    | _ =>
        let args := raw.getArgs
        args.size > 0 && args.all fun arg =>
          if arg.isAtom then ["(", ")", "+", "-", "*", "/", "//", "%", "<<", ">>", "&", "|", "^", "~", "<", ">", "<=",
              ">=", "==", "!=", "not", "and", "or", "if", "else", ",", "min(", "max(", "tl.cdiv(", "triton.cdiv("].contains
                arg.getAtomVal.trimAscii.toString
          else go arg

/-- The type of `e` in Python; `none` for a tensor, and for a name not in `kinds`. -/
partial def valueKind? (names : Names) (e : TSyntax `tritonExpr) : MacroM (Option ValueKind) := do
  let joined (a b : TSyntax `tritonExpr) : MacroM (Option ValueKind) := do
    let some x ← valueKind? names a | return none
    let some y ← valueKind? names b | return none
    return some (if x == y then x else .mixed)
  unless compileTime names e do return none
  match e with
  | `(tritonExpr| ($e:tritonExpr)) => valueKind? names e
  | `(tritonExpr| $_:tritonExpr < $_:tritonExpr) | `(tritonExpr| $_:tritonExpr > $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr <= $_:tritonExpr) | `(tritonExpr| $_:tritonExpr >= $_:tritonExpr)
  | `(tritonExpr| $_:tritonExpr == $_:tritonExpr) | `(tritonExpr| $_:tritonExpr != $_:tritonExpr)
  | `(tritonExpr| not $_:tritonExpr) => return some .bool
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) | `(tritonExpr| $a:tritonExpr or $b:tritonExpr)
  | `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) => joined a b
  | _ =>
      if (← boolean? names.kinds e).isSome then return some .bool
      if let some (isFloat, _, _) := pythonConstant? e then return some (if isFloat then .float else .integer)
      let some x ← number? names.kinds e | return some .mixed
      return some (if x.kind == .real then .float else .integer)

/-- Whether an operand of `and` and `or` or a branch of a choice in `e` is a Python float. -/
partial def mayBeFloat (names : Names) (e : TSyntax `tritonExpr) : MacroM Bool := do
  match e with
  | `(tritonExpr| ($e:tritonExpr)) => mayBeFloat names e
  | `(tritonExpr| not $_:tritonExpr) => return Bool.false
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) | `(tritonExpr| $a:tritonExpr or $b:tritonExpr)
  | `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) =>
      return (← mayBeFloat names a) || (← mayBeFloat names b)
  | _ => return (← valueKind? names e) == some .float

/-- A chain of one operator with `write` applied to each operand, and the written operands
in order. Parentheses around a part of the chain change no value. -/
partial def writeOperands (isAnd : Bool) (write : Syntax → MacroM Syntax) (raw : Syntax) :
    MacroM (Syntax × Array (TSyntax `tritonExpr)) := do
  let pair (inChain : Bool) : MacroM (Syntax × Array (TSyntax `tritonExpr)) := do
    unless inChain do
      let written ← write raw
      return (written, #[⟨written⟩])
    let (first, before) ← writeOperands isAnd write raw[0]
    let (second, after) ← writeOperands isAnd write raw[2]
    return (raw.setArgs #[first, raw[1], second], before ++ after)
  let rec isChain (e : TSyntax `tritonExpr) : Bool := match e with
    | `(tritonExpr| ($inner:tritonExpr)) => isChain inner
    | `(tritonExpr| $_:tritonExpr and $_:tritonExpr) => isAnd
    | `(tritonExpr| $_:tritonExpr or $_:tritonExpr) => !isAnd
    | _ => Bool.false
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| ($inner:tritonExpr)) =>
      unless isChain inner do return ← pair Bool.false
      let (written, operands) ← writeOperands isAnd write inner.raw
      return (raw.setArgs (raw.getArgs.set! 1 written), operands)
  | e => pair (isChain e)

/-- A constexpr Bool as an operand of `and` and `or`, where a bare name is a variable. -/
partial def namedBool (names : Names) (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  match e with
  | `(tritonExpr| ($inner:tritonExpr)) => namedBool names inner
  | `(tritonExpr| $i:ident) =>
      if names.kinds.lookup i.getId.toString == some .bool then `(tritonExpr| $(($i : Bool))) else return e
  | _ => return e

/-- A condition with the truth of the Python value `e`. -/
partial def truthOf (names : Names) (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  if let some known := literalTruth? e then
    return ← if known then `(tritonExpr| true) else `(tritonExpr| false)
  let deeper ← match e with
    | `(tritonExpr| ($inner:tritonExpr)) => some <$> truthOf names inner
    | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => do
        let (a, b) := (← truthOf names a, ← truthOf names b)
        some <$> `(tritonExpr| ($a and $b))
    | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => do
        let (a, b) := (← truthOf names a, ← truthOf names b)
        some <$> `(tritonExpr| ($a or $b))
    | _ => pure none
  if let some test := deeper then
    return if (← valueKind? names e) == some .bool then e else test
  if let some (a, c, b) := choiceParts? e then
    let (a, b) := (← truthOf names a, ← truthOf names b)
    let choice ← `(tritonExpr| ($a if $c else $b))
    let c ← namedBool names c
    match literalCondition? a, literalCondition? b with
    | some Bool.true, some Bool.false => return c
    | _, some Bool.false => return ← `(tritonExpr| (($c) and ($a)))
    | some Bool.true, _ => return ← `(tritonExpr| (($c) or ($b)))
    | _, _ => return choice
  match ← valueKind? names e with
  | some .float => `(tritonExpr| ($e != 0.0))
  | some .integer | some .mixed => `(tritonExpr| ($e != 0))
  | some .bool => namedBool names e
  | none => return (← names.tensorTruth? e).getD e

/-- `and` (`isAnd`) or `or` of `operands`. -/
def joined (isAnd : Bool) (operands : List (TSyntax `tritonExpr)) : MacroM (TSyntax `tritonExpr) := do
  let first :: rest := operands | Macro.throwError "`and`, `or`: an operand is missing"
  rest.foldlM (init := first) fun a b => if isAnd then `(tritonExpr| $a and $b) else `(tritonExpr| $a or $b)

/-- The value of `and` (`isAnd`) or `or` of `operands`, some of them Python values
(`visit_BoolOp`): the first Python value that decides, and otherwise the tensors joined,
or the last Python value where there is no tensor. Operands in a row that give the same
value where they decide are one condition. -/
partial def logicValue (names : Names) (isAnd : Bool) (operands : List (TSyntax `tritonExpr))
    (tensors : List (TSyntax `tritonExpr) := []) : MacroM (TSyntax `tritonExpr) := do
  let e :: rest := operands | return ← joined isAnd tensors
  let some kind ← valueKind? names e | return ← logicValue names isAnd rest (tensors ++ [e])
  if rest.isEmpty && tensors.isEmpty then return e
  if let some holds := literalTruth? e then
    return ← if holds == isAnd then logicValue names isAnd rest tensors else pure e
  let mut tests := [← if kind == .bool then pure e else truthOf names e]
  let mut rest := rest
  -- The last operand is a value and no test, unless a tensor stands before it.
  while kind == .bool || (isAnd && kind != .mixed) do
    let next :: later := rest | break
    if (later.isEmpty && tensors.isEmpty) || (literalTruth? next).isSome then break
    unless (← valueKind? names next) == some kind do break
    tests := tests ++ [← if kind == .bool then pure next else truthOf names next]
    rest := later
  let together ← joined isAnd tests
  let test ← if tests.length == 1 then pure together else `(tritonExpr| ($together:tritonExpr))
  let other ← logicValue names isAnd rest tensors
  if isAnd then
    let decided ← match kind with
      | .bool => `(tritonExpr| false)
      | .integer => `(tritonExpr| 0)
      | .float => `(tritonExpr| 0.0)
      | .mixed => pure e
    `(tritonExpr| ($other if $test else $decided))
  else
    let decided ← if kind == .bool then `(tritonExpr| true) else pure e
    `(tritonExpr| ($decided if $test else $other))

/-- A bound of `range`, where a branch of a conditional expression may be a Bool: False is
0. Triton reads True as an int1 number, which is -1. -/
partial def boundOf (names : Names) (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  match ← valueKind? names e with
  | some .bool =>
      if literalTruth? e == some Bool.false then `(tritonExpr| 0)
      else Macro.throwErrorAt e "range: for some values of the constexprs a bound is a Bool, and Triton reads True as -1 here; \
        write the integer, for example `(1 if c else 0)`"
  | some .mixed => match choiceParts? e with
      | some (a, c, b) => do
          let (a, b) := (← boundOf names a, ← boundOf names b)
          `(tritonExpr| ($a if $c else $b))
      | none => return e
  | _ => return e

/-- An argument of `range` with its bounds as integers. -/
partial def boundsOf (names : Names) (raw : Syntax) : MacroM Syntax := do
  if raw.isAtom || raw.isIdent then return raw
  if (← valueKind? names ⟨raw⟩) == some .mixed then return (← boundOf names ⟨raw⟩).raw
  return raw.setArgs (← raw.getArgs.mapM (boundsOf names))

/-- `raw` with each `and` and `or` that gives a number written as a conditional
expression. `truth` says that only the truth of `raw` is read. `suites` includes the
statements in its suites. -/
partial def writeLogic (names : Names) (suites : Bool) (raw : Syntax) (truth : Bool := Bool.false) :
    MacroM Syntax := withRef raw do
  let e : TSyntax `tritonExpr := ⟨raw⟩
  let word (raw : Syntax) : String := if raw.isAtom then raw.getAtomVal.trimAscii.toString else ""
  let below (names : Names) (raw : Syntax) (truth : Bool) : MacroM Syntax := do
    let args := raw.getArgs
    let mut out := args
    let inRange := args.any fun arg => ["range(", "tl.range("].contains (word arg)
    for i in [0:args.size] do
      let before := if i > 0 then word args[i-1]! else ""
      if args[i]!.isAtom || args[i]!.isIdent || isLeanTerm args i || (before == "{" && !suites) then continue
      if ["range(", "tl.range("].contains before || (before == "," && inRange) then
        out := out.set! i (← boundsOf names (← writeLogic names suites args[i]! Bool.false))
        continue
      -- Triton rejects a Python float as a condition, so the choices that give one stay.
      let truth ← if ["if", "elif", "while", "tl.if"].contains before then pure !(← mayBeFloat names ⟨args[i]!⟩)
        else pure (truth || ["not", "tl.static_assert(", "tl.__required("].contains before ||
          (before == "," && word args[0]! == "tl.__required_unchecked("))
      out := out.set! i (← writeLogic names suites args[i]! truth)
    return raw.setArgs out
  match e with
  | `(tritonExpr| ($inner:tritonExpr)) =>
      let written ← writeLogic names suites inner.raw truth
      return if written == inner.raw then raw else raw.setArgs (raw.getArgs.set! 1 written)
  | `(tritonExpr| $_:tritonExpr and $_:tritonExpr) | `(tritonExpr| $_:tritonExpr or $_:tritonExpr) =>
      let isAnd := word raw[1] == "and"
      -- The operands are written once each, and the chain is read as a whole.
      let (written, operands) ← writeOperands isAnd (writeLogic names suites · truth) raw
      let operands := operands.toList
      let kinds ← operands.mapM (valueKind? names)
      if truth then
        -- One tensor beside Python values is the value, and one of numbers is compared with zero.
        unless (kinds.filter (·.isNone)).length == 1 && kinds.length > 1 do return written
        if (operands.zip kinds).all (fun (e, kind) => kind == some .bool || (kind.isNone && names.boolTensor? e != some Bool.false)) then
          return written
        return (← joined isAnd (← operands.mapM (truthOf names))).raw
      let tensors := (operands.zip kinds).filterMap fun (e, kind) => if kind.isNone then some (names.boolTensor? e) else none
      if tensors.length == operands.length || tensors.contains none then return written
      if kinds.all (fun kind => kind.isNone || kind == some .bool) && !tensors.contains (some Bool.false) then
        return written
      return (← logicValue names isAnd operands).raw
  | `(tritonExpr| not $_:tritonExpr) =>
      -- Triton rejects `not` of an integer tensor, which is not compared with zero here.
      let written ← below { names with tensorTruth? := fun _ => return none } raw Bool.false
      if truth then return written
      -- As a value it needs Bools.
      let operand : TSyntax `tritonExpr := ⟨written[1]⟩
      if [none, some .bool].contains (← valueKind? names operand) then return written
      let test ← truthOf names operand
      return (← `(tritonExpr| not $test:tritonExpr)).raw
  | `(tritonExpr| ($_:tritonExpr if $_:tritonExpr else $_:tritonExpr)) =>
      let written := (⟨← below names raw truth⟩ : TSyntax `tritonExpr)
      let some (a, c, b) := choiceParts? written | return written.raw
      unless (← valueKind? names written) == some .mixed do return written.raw
      if let some holds := literalTruth? c then return (if holds then a else b).raw
      return (← if truth then truthOf names written else pure written).raw
  | _ => below names raw Bool.false

/-- Replace each largest expression that Python evaluates to another value
than the kernel operations, and give a name of type `Int` or `ℝ` its type; a
bare name is a `Nat` to the rest of the expansion. A Lean term in `$( … )` is
no kernel expression and stays as it is. -/
partial def evaluateNumbers (kinds : List (String × Kind)) (raw : Syntax) : MacroM Syntax := withRef raw do
  let parts (args : Array Syntax) : MacroM (Array Syntax) := do
    let mut out := #[]
    for i in [0:args.size] do
      out := out.push (← if isLabel args i || isLeanTerm args i then pure args[i]! else evaluateNumbers kinds args[i]!)
    return out
  let e : TSyntax `tritonExpr := ⟨raw⟩
  -- A number in parentheses is that number.
  if let `(tritonExpr| ($number:tritonExpr)) := e then
    match number with
    | `(tritonExpr| $_:num) | `(tritonExpr| $_:scientific) | `(tritonExpr| -$_:num) | `(tritonExpr| -$_:scientific)
    | `(tritonExpr| ($_:tritonExpr)) => return ← evaluateNumbers kinds number.raw
    | _ => pure ()
  if let some chosen ← decideChoices? kinds e then return ← evaluateNumbers kinds chosen.raw
  if let some known ← comparedFloats? e then return known.raw
  if let some x ← number? kinds e then
    let typedName := x.kind != .nat && (match e with
      | `(tritonExpr| $_:ident) => Bool.true
      | _ => Bool.false)
    -- A choice that is no part of a computation has an expansion of its own.
    unless x.named && ((x.evaluated && !isChoice e) || typedName) do
      let .node info kind args := raw | return raw
      return .node info kind (← parts args)
    let term := x.term
    return (← withRef raw (match x.kind with
      | .real => `(tritonExpr| $(($term : ℝ)))
      | .nat => `(tritonExpr| $(($term : Nat)))
      | _ => `(tritonExpr| $(($term : Int))))).raw
  -- Triton reads the sign of a constexpr step when it compiles the loop: a
  -- negative one counts down. `-m` for a natural `m` has its sign written.
  if let `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $step:tritonExpr) { $body:tritonStmt* }) := raw then
    let rec signWritten : TSyntax `tritonExpr → MacroM Bool
      | `(tritonExpr| ($e:tritonExpr)) => signWritten e
      | `(tritonExpr| -$e:tritonExpr) => return (← number? kinds e).any (·.kind == .nat)
      | _ => return Bool.false
    if let some x ← number? kinds step then
      if x.kind == .int && x.named && !(← signWritten step) then
        let step := x.term
        let start : TSyntax `tritonExpr := ⟨← evaluateNumbers kinds start.raw⟩
        let stop : TSyntax `tritonExpr := ⟨← evaluateNumbers kinds stop.raw⟩
        let body : Array (TSyntax `tritonStmt) ← body.mapM fun st => return ⟨← evaluateNumbers kinds st.raw⟩
        return (← withRef raw `(tritonStmt| if $(($step : Int)) < 0 {
            for $i:ident in range($start:tritonExpr, $stop:tritonExpr, -$((Int.toNat (-$step) : Nat))) { $body* }
          } else {
            for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $((Int.toNat $step : Nat))) { $body* }
          })).raw
  match raw with
  | .node info kind args => return .node info kind (← parts args)
  | other => return other

/-- `evaluateNumbers`, after `and` and `or` of Python numbers. -/
def evaluate (kinds : List (String × Kind)) (raw : Syntax) : MacroM Syntax := do
  evaluateNumbers kinds (← writeLogic {kinds} Bool.true raw)

mutual
/-- The names a statement assigns, loop indices and nested suites included. A
keyword argument (`mask=`) assigns nothing: only the statement itself and the
suites in its braces are read. -/
partial def assignedNames (statement : Syntax) : List Name :=
  let args := statement.getArgs.toList
  let word (arg : Syntax) := if arg.isAtom then arg.getAtomVal.trimAscii.toString else ""
  let assignment := (args.findIdx? fun arg =>
    ["=", ":=", "+=", "-=", "*=", "/=", "//=", "%=", "&=", "|=", "^=", "<<=", ">>="].contains (word arg)).filter
    -- In a call, `=` follows a keyword: what stands before a target is no call.
    fun index => (args.take index).all fun arg => !arg.isAtom ||
      [",", ":", "(", ")", "[", "]", "+", "-", "*", "/", "//", "%", "&", "|", "^", "<<", ">>", "tl.constexpr"].contains (word arg)
  let rec names (raw : Syntax) : List Name :=
    if raw.isIdent then [raw.getId] else raw.getArgs.toList.flatMap names
  let targets := match assignment with
    | some index => (args.take index).flatMap names
    | none => match args with
      | head :: index :: _ => if head.isAtom && head.getAtomVal.trimAscii.toString == "for" then names index else []
      | _ => []
  targets ++ suiteNames statement

/-- The names that the suites of a statement assign. -/
partial def suiteNames (raw : Syntax) : List Name := Id.run do
  let args := raw.getArgs
  let mut out := []
  for i in [0:args.size] do
    let suite := i > 0 && args[i-1]!.isAtom && args[i-1]!.getAtomVal.trimAscii.toString == "{"
    if suite then out := out ++ args[i]!.getArgs.toList.flatMap assignedNames
    else if args[i]!.getKind == nullKind then out := out ++ suiteNames args[i]!
  return out
end

end VeriTile.Triton.DSL.Constants
