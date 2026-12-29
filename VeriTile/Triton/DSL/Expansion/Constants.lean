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

private def Number.integer (x : Number) : MacroM (TSyntax `term) :=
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
  let both (op : String) (a b : TSyntax `tritonExpr) : MacroM (Option Number) := do
    let some x ← number? kinds a | return none
    let some y ← number? kinds b | return none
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

/-- `+`, `-`, `*` or `/` on a choice, under a condition known when the kernel is
compiled, as a choice of the results: `(0.1 if c else 0.2) * 3` is
`0.1 * 3 if c else 0.2 * 3`. Python computes the number on the chosen path in double
precision before Triton gives it a type. `none` where no path has a computed float
that Lean would round otherwise: one of literals, or one beside a path with a tensor. -/
partial def chosenArithmetic? (kinds : List (String × Kind)) (e : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  if let `(tritonExpr| ($e:tritonExpr)) := e then return ← chosenArithmetic? kinds e
  let some (a, b, build) := operation? e | return none
  let first ← parts? a
  let second ← parts? b
  if first.isNone && second.isNone then return none
  let results ← paths a b
  let computed ← results.filterM fun (a, b) => do
    return (← number? kinds (← build a b)).any (·.kind == .real)
  let written ← computed.anyM fun (a, b) => return (pythonConstant? (← build a b)).isSome
  -- Each operand is a number or a choice; of a tensor no path is lifted.
  let operand (e : TSyntax `tritonExpr) (parts : Bool) : MacroM Bool := do
    if parts then return Bool.true else return (← number? kinds e).isSome
  unless (← operand a first.isSome) && (← operand b second.isSome) do return none
  let tensor ← results.anyM fun (a, b) => return (← number? kinds a).isNone || (← number? kinds b).isNone
  unless written || (tensor && !computed.isEmpty) do return none
  match first, second with
  | some (x, c, y), _ =>
      let x ← build x b
      let y ← build y b
      return some (← `(tritonExpr| ($x if $c else $y)))
  | _, some (x, c, y) =>
      let x ← build a x
      let y ← build a y
      return some (← `(tritonExpr| ($x if $c else $y)))
  | _, _ => return none
where
  operation? : TSyntax `tritonExpr → Option (TSyntax `tritonExpr × TSyntax `tritonExpr ×
      (TSyntax `tritonExpr → TSyntax `tritonExpr → MacroM (TSyntax `tritonExpr)))
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => some (a, b, fun a b => `(tritonExpr| $a + $b))
    | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => some (a, b, fun a b => `(tritonExpr| $a - $b))
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => some (a, b, fun a b => `(tritonExpr| $a * $b))
    | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => some (a, b, fun a b => `(tritonExpr| $a / $b))
    | _ => none
  /-- The parts of a choice under a known condition, through a sign and arithmetic. -/
  parts? (e : TSyntax `tritonExpr) :
      MacroM (Option (TSyntax `tritonExpr × TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
    if let some (a, c, b) := choiceParts? e then
      return if (← condition? kinds c).isSome then some (a, c, b) else none
    match e with
    | `(tritonExpr| ($e:tritonExpr)) => parts? e
    | `(tritonExpr| -$e:tritonExpr) =>
        let some (a, c, b) ← parts? e | return none
        return some (← `(tritonExpr| -$a), c, ← `(tritonExpr| -$b))
    | _ =>
        let some chosen ← chosenArithmetic? kinds e | return none
        parts? chosen
  /-- The operands on each path. -/
  paths (a b : TSyntax `tritonExpr) : MacroM (List (TSyntax `tritonExpr × TSyntax `tritonExpr)) := do
    if let some (x, _, y) ← parts? a then return (← paths x b) ++ (← paths y b)
    if let some (x, _, y) ← parts? b then return (← paths a x) ++ (← paths a y)
    return [(a, b)]

/-- Whether `args[i]` is the name of a keyword argument or the target of an
assignment: a name before `=`. -/
def isLabel (args : Array Syntax) (i : Nat) : Bool :=
  args[i]!.isIdent && (args[i+1]?.any fun next => next.isAtom && next.getAtomVal.trimAscii.toString == "=")

/-- Replace each largest expression that Python evaluates to another value
than the kernel operations, and give a name of type `Int` or `ℝ` its type; a
bare name is a `Nat` to the rest of the expansion. A Lean term in `$( … )` is
no kernel expression and stays as it is. -/
partial def evaluate (kinds : List (String × Kind)) (raw : Syntax) : MacroM Syntax := withRef raw do
  let parts (args : Array Syntax) : MacroM (Array Syntax) := do
    let mut out := #[]
    for i in [0:args.size] do
      out := out.push (← if isLabel args i || isLeanTerm args i then pure args[i]! else evaluate kinds args[i]!)
    return out
  let e : TSyntax `tritonExpr := ⟨raw⟩
  if let some chosen ← chosenArithmetic? kinds e then
    return ← evaluate kinds (← foldPythonLiterals chosen.raw)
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
        let start : TSyntax `tritonExpr := ⟨← evaluate kinds start.raw⟩
        let stop : TSyntax `tritonExpr := ⟨← evaluate kinds stop.raw⟩
        let body : Array (TSyntax `tritonStmt) ← body.mapM fun st => return ⟨← evaluate kinds st.raw⟩
        return (← withRef raw `(tritonStmt| if $(($step : Int)) < 0 {
            for $i:ident in range($start:tritonExpr, $stop:tritonExpr, -$((Int.toNat (-$step) : Nat))) { $body* }
          } else {
            for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $((Int.toNat $step : Nat))) { $body* }
          })).raw
  match raw with
  | .node info kind args => return .node info kind (← parts args)
  | other => return other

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
