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
  | nat | int | real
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
  | .real => pure term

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

/-- The number that `e` is, when it is made of names of `kinds` and literals. -/
partial def number? (kinds : List (String × Kind)) (e : TSyntax `tritonExpr) : MacroM (Option Number) := do
  let both (op : String) (a b : TSyntax `tritonExpr) : MacroM (Option Number) := do
    let some x ← number? kinds a | return none
    let some y ← number? kinds b | return none
    binary op x y
  match e with
  | `(tritonExpr| $n:num) => return some {term := ⟨n.raw⟩, kind := .nat}
  | `(tritonExpr| $x:scientific) => return some {term := ⟨x.raw⟩, kind := .real}
  | `(tritonExpr| $i:ident) =>
      return (kinds.lookup i.getId.toString).map fun kind => {term := ⟨i.raw⟩, kind, named := Bool.true}
  -- A name of type `Int`, or a number that was evaluated before. A runtime
  -- argument of the call is a tensor and no such number.
  | `(tritonExpr| $(($t:term : Int))) =>
      if mentionsCallValue t then return none
      return some {term := t, kind := .int, named := Bool.true}
  | `(tritonExpr| $(($t:ident : ℝ))) => return some {term := t, kind := .real, named := Bool.true}
  | `(tritonExpr| ($e:tritonExpr)) => number? kinds e
  | `(tritonExpr| -$e:tritonExpr) =>
      let some x ← number? kinds e | return none
      let value ← if x.kind == .real then x.real else x.integer
      if x.kind == .real then return some {x with term := ← `((-$value : ℝ)), evaluated := Bool.true}
      return some {x with term := ← `((-$value : Int)), kind := .int}
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => both "+" a b
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) => both "-" a b
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => both "*" a b
  | `(tritonExpr| $a:tritonExpr / $b:tritonExpr) => both "/" a b
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => both "//" a b
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => both "%" a b
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr)) => both "cdiv" a b
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => both "min" a b
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => both "max" a b
  | _ => return none

/-- Whether `args[i]` is the name of a keyword argument or the target of an
assignment: a name before `=`. -/
def isLabel (args : Array Syntax) (i : Nat) : Bool :=
  args[i]!.isIdent && (args[i+1]?.any fun next => next.isAtom && next.getAtomVal.trimAscii.toString == "=")

/-- Replace each largest expression that Python evaluates to another value
than the kernel operations, and give a name of type `Int` or `ℝ` its type; a
bare name is a `Nat` to the rest of the expansion. A Lean term in `$( … )` is
no kernel expression and stays as it is. -/
partial def evaluate (kinds : List (String × Kind)) (raw : Syntax) : MacroM Syntax := do
  let parts (args : Array Syntax) : MacroM (Array Syntax) := do
    let mut out := #[]
    for i in [0:args.size] do
      out := out.push (← if isLabel args i || isLeanTerm args i then pure args[i]! else evaluate kinds args[i]!)
    return out
  let e : TSyntax `tritonExpr := ⟨raw⟩
  if let some x ← number? kinds e then
    let typedName := x.kind != .nat && (match e with
      | `(tritonExpr| $_:ident) => Bool.true
      | _ => Bool.false)
    unless x.named && (x.evaluated || typedName) do
      let .node info kind args := raw | return raw
      return .node info kind (← parts args)
    let term := x.term
    return (← withRef raw (if x.kind == .real then `(tritonExpr| $(($term : ℝ))) else `(tritonExpr| $(($term : Int))))).raw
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
