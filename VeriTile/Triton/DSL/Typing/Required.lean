import VeriTile.Triton.DSL.Typing.Walk
import VeriTile.Triton.Core.PythonInteger

/-
A kernel that Triton rejects for some values of its constexprs only.

The DSL reads one kernel for all values. So it accepts such a kernel, and the kernel has
no value where Triton rejects it: `requiring` writes the other cases as the test of a
`tl.__required`, which stands before the first statement and is a `tl.static_assert` for the kernel. A question that has no form in
Python here, such as one about the index of a loop, does not appear in it. The test
fails then only where the kernel is rejected for every answer.

`without` leaves out the arms and loops that Triton visits only in the cases that the
assertion excludes. So a part that Triton never compiles together with the rest does not have
to fit it.
-/

open Lean

namespace VeriTile.Triton.DSL.Walk
open Types View

/-! ## The test -/

/-- An integer as Python writes it. -/
private def integerSyntax (n : Int) : MacroM Node := do
  let size := Syntax.mkNumLit (toString n.natAbs)
  if n < 0 then `(tritonExpr| (-$size:num)) else `(tritonExpr| $size:num)

/-- The expression in the syntax of the DSL, if it has one. `names` gives that of a constant. -/
private partial def expression? (names : Name → Option Node) (e : PyExpr) : OptionT MacroM Node := do
  let sub (e : PyExpr) : OptionT MacroM Node := expression? names e
  -- An integer beside a float needs no conversion: Python makes the same one.
  let beside (a b : PyExpr) : OptionT MacroM Node := match a with
    | .toFloat own => if b.kind == .float && !(b matches .toFloat _) then sub own else sub a
    | _ => sub a
  match e with
  | .name n _ => OptionT.mk (pure (names n))
  -- Only the index after its loop is one number.
  | .index (.num (.str _ "last") 1) start stop step => sub (← OptionT.mk (pure (PyExpr.lastIndex? start stop step)))
  | .index .. => failure
  | .bool b => if b then `(tritonExpr| True) else `(tritonExpr| False)
  | .int n => integerSyntax n
  | .float bits =>
      let x := Float.ofBits bits
      if x.isNaN || x.isInf then failure
      let size : TSyntax `scientific := ⟨Syntax.mkScientificLit (PyFloat.repr x.abs)⟩
      if x < 0 then `(tritonExpr| (-$size:scientific)) else `(tritonExpr| $size:scientific)
  | .string _ => failure
  | .neg a => let a ← sub a; `(tritonExpr| (-$a))
  | .invert a => let a ← sub a; `(tritonExpr| (~$a))
  | .not a => let a ← sub a; `(tritonExpr| (not $a))
  | .toFloat a => let a ← sub a; `(tritonExpr| ($a * 1.0))
  | .extremum largest a b =>
      let (a, b) := (← sub a, ← sub b)
      if largest then `(tritonExpr| max($a, $b)) else `(tritonExpr| min($a, $b))
  | .compare op (.name n .string) (.string text) =>
      let `(tritonExpr| $name:ident) := (← sub (.name n .string)) | failure
      let text := Syntax.mkStrLit text
      match op with
      | .eq => `(tritonExpr| $(($name == $text : Bool)))
      | .ne => `(tritonExpr| $(($name != $text : Bool)))
      | _ => failure
  | .compare op a b =>
      let (x, y) := (← sub a, ← sub b)
      match op with
      | .lt => `(tritonExpr| ($x < $y))
      | .le => `(tritonExpr| ($x <= $y))
      | .gt => `(tritonExpr| ($x > $y))
      | .ge => `(tritonExpr| ($x >= $y))
      | .eq => `(tritonExpr| ($x == $y))
      | .ne => `(tritonExpr| ($x != $y))
  | .binary op a b =>
      let (x, y) := (← beside a b, ← beside b a)
      match op with
      | .add => `(tritonExpr| ($x + $y))
      | .sub => `(tritonExpr| ($x - $y))
      | .mul => `(tritonExpr| ($x * $y))
      | .truediv => `(tritonExpr| ($x / $y))
      | .floordiv => `(tritonExpr| ($x // $y))
      | .mod => `(tritonExpr| ($x % $y))
      | .and => `(tritonExpr| ($x & $y))
      | .or => `(tritonExpr| ($x | $y))
      | .xor => `(tritonExpr| ($x ^ $y))
      | .shl => `(tritonExpr| ($x << $y))
      | .shr => `(tritonExpr| ($x >> $y))
      | .pow => failure

/-- The number as a Lean integer. The operations of the DSL have the integers of Triton, and a
number that Python computes may be larger. A count of a shift and an exponent are not negative:
the condition has this as a question of its own. -/
private partial def integerTerm? (names : Name → Option Node) (e : PyExpr) : OptionT MacroM Term := do
  let sub (e : PyExpr) : OptionT MacroM Term := integerTerm? names e
  match e with
  | .name n kind =>
      let value : Term ← match ← OptionT.mk (pure (names n)) with
        | `(tritonExpr| $name:ident) => pure (⟨name.raw⟩ : Term)
        | `(tritonExpr| $(($value:term : $_))) => pure value
        | _ => failure
      match kind with
      | .natural => `((($value : Nat) : Int))
      | .integer => `(($value : Int))
      | .bool => `((if ($value : Bool) then 1 else 0 : Int))
      | _ => failure
  | .index (.num (.str _ "last") 1) start stop step => sub (← OptionT.mk (pure (PyExpr.lastIndex? start stop step)))
  | .int n =>
      let size := Syntax.mkNumLit (toString n.natAbs)
      if n < 0 then `((-$size : Int)) else `(($size : Int))
  | .bool b => if b then `((1 : Int)) else `((0 : Int))
  | .neg a => let a ← sub a; `((-$a : Int))
  | .invert a => let a ← sub a; `((-1 - $a : Int))
  | .extremum largest a b =>
      let (a, b) := (← sub a, ← sub b)
      if largest then `((max $a $b : Int)) else `((min $a $b : Int))
  | .binary op a b =>
      let (a, b) := (← sub a, ← sub b)
      match op with
      | .add => `(($a + $b : Int))
      | .sub => `(($a - $b : Int))
      | .mul => `(($a * $b : Int))
      | .floordiv => `((Int.fdiv $a $b : Int))
      | .mod => `((Int.fmod $a $b : Int))
      | .and => `((pythonAnd $a $b : Int))
      | .or => `((pythonOr $a $b : Int))
      | .xor => `((pythonXor $a $b : Int))
      | .shl => `(($a * 2 ^ Int.toNat $b : Int))
      | .shr => `((Int.fdiv $a (2 ^ Int.toNat $b) : Int))
      | .pow => `(($a ^ Int.toNat $b : Int))
      | .truediv => failure
  | _ => failure

private def both (a b : Node) : MacroM Node := `(tritonExpr| ($a and $b))
private def either (a b : Node) : MacroM Node := `(tritonExpr| ($a or $b))

private def anyOf (first : Node) (rest : List Node) : MacroM Node := rest.foldlM either first

/-- The integer `e` is in `values`, as a Lean term. -/
private def lies (names : Name → Option Node) (e : PyExpr) (values : Interval.Set) : OptionT MacroM Node := do
  let x ← integerTerm? names e
  let possible := e.possible
  let number (n : Int) : OptionT MacroM Term := integerTerm? names (.int n)
  let parts ← (Interval.Set.meet values possible).mapM fun (part : Interval) => (do
    let low ← (part.low.filter (some · != possible.low)).mapM number
    let high ← (part.high.filter (some · != possible.high)).mapM number
    match low, high with
    | some low, some high => `($low ≤ $x ∧ $x ≤ $high)
    | some low, none => `($low ≤ $x)
    | none, some high => `($x ≤ $high)
    | none, none => `(True) : OptionT MacroM Term)
  let first :: rest := parts | failure
  let whole ← rest.foldlM (fun all part => `($all ∨ $part)) first
  `(tritonExpr| $((decide ($whole) : Bool)))

/-- The integer `e` is in `values`. -/
private def within (names : Name → Option Node) (e : PyExpr) (values : Interval.Set) : OptionT MacroM Node := do
  let possible := e.possible
  let fits (n : Option Int) : Bool := n.all fun n => -2 ^ 63 ≤ n && n < 2 ^ 63
  unless (Interval.Set.meet values possible).all fun part => fits part.low && fits part.high do return ← lies names e values
  let x ← expression? names e
  if let [⟨some n, some k⟩] := values.foldl Interval.Set.without [possible] then
    if n == k then
      let n ← integerSyntax n
      return ← `(tritonExpr| ($x != $n))
  let parts ← (Interval.Set.meet values possible).mapM fun (part : Interval) => (do
    let low ← (part.low.filter (some · != possible.low)).mapM (integerSyntax ·)
    let high ← (part.high.filter (some · != possible.high)).mapM (integerSyntax ·)
    match low, high, part.low == part.high, part.low with
    | _, _, Bool.true, some n => let n ← integerSyntax n; `(tritonExpr| ($x == $n))
    | some low, some high, _, _ => both (← `(tritonExpr| ($low <= $x))) (← `(tritonExpr| ($x <= $high)))
    | some low, none, _, _ => `(tritonExpr| ($x >= $low))
    | none, some high, _, _ => `(tritonExpr| ($x <= $high))
    | none, none, _, _ => `(tritonExpr| True) : OptionT MacroM Node)
  let first :: rest := parts | failure
  anyOf first rest

/-- The test for each part to which the answers of a question lead. -/
private def tests (names : Name → Option Node) (dtype : Name → Option Term) (n : Fork) : OptionT MacroM (List (Node × Part)) := do
  let parts := n.next.toList.eraseDups
  match n.question with
  | .integer e =>
      parts.mapM fun part => return (← within names e ((Family.pieces n).flatMap fun (values, p) => if p == part then values else []), part)
  | .condition c =>
      let .truth e := c | failure
      let x ← expression? names e
      -- Python's truth of a number.
      let holds ← match e.kind with
        | .bool => pure x
        | .float => `(tritonExpr| ($x != 0.0))
        | .natural | .integer => `(tritonExpr| ($x != 0))
        | .string => failure
      let fails ← `(tritonExpr| (not $holds))
      return (n.next.toList.zip [holds, fails]).map fun (part, test) => (test, part)
  | .dtype p =>
      let p ← OptionT.mk (pure (dtype p))
      let syntaxOf (d : FloatDType) : Ident := mkCIdent (match d with
        | .real => ``FloatDType.real | .fp32 => ``FloatDType.fp32 | .fp16 => ``FloatDType.fp16
        | .bf16 => ``FloatDType.bf16 | .f8e4 => ``FloatDType.f8e4 | .f8e5 => ``FloatDType.f8e5)
      parts.mapM fun part => do
        let (own, others) := (dtypes.zip n.next.toList).partition (·.2 == part)
        let test ← match own, others with
          | [(d, _)], _ => let d := syntaxOf d; `(decide ($p = $d))
          | _, [(d, _)] => let d := syntaxOf d; `(decide ($p ≠ $d))
          | own, _ =>
              let own := (own.map (syntaxOf ·.1)).toArray
              `(List.contains [$own,*] $p)
        return (← `(tritonExpr| $(($test : Bool))), part)

/-- So many questions has the test of one error at most. -/
def largestTest : Nat := 512

/-- A test with more questions is written in parts if this makes it shorter. -/
def longTest : Nat := 32

/-- The test that holds where `rejected` is false, and the number of its questions, unless
these are more than `largestTest`. -/
private def test? (names : Name → Option Node) (dtype : Name → Option Term) (rejected : Family Bool) : OptionT MacroM (Node × Nat) := do
  -- What each part gives: always, never, or a test with its length.
  let mut found : Std.HashMap Part (Bool ⊕ (Node × Nat)) := {}
  for (fails, i) in rejected.results.zipIdx do found := found.insert (.result i) (.inl !fails)
  for (n, i) in rejected.nodes.zipIdx do
    let cases ← tests names dtype n
    let cases := cases.filterMap fun (test, part) => found[part]?.map (test, ·)
    let always := cases.filter fun (_, below) => below matches .inl Bool.true
    let open_ := cases.filterMap fun | (test, .inr below) => some (test, below) | _ => none
    let length := open_.foldl (fun all (_, _, n) => all + n) cases.length
    if length > largestTest then failure
    let never := cases.any fun (_, below) => below matches .inl Bool.false
    let parts ← open_.mapM fun (test, below, _) => do
      -- With two answers of which one is enough, the other one need not be asked.
      if !never && open_.length == 1 then return below else both test below
    let some whole ← (match always.map (·.1) ++ parts with
      | [] => return none
      | first :: rest => some <$> anyOf first rest : OptionT MacroM (Option Node)) | failure
    found := found.insert (.node i) (.inr (whole, length))
  let some (.inr whole) := found[rejected.root]? | failure
  return whole

/-- `x` holds, and `y` does not. -/
private def except (x y : Family Bool) : Family Bool := Family.map₂ (fun x y => x && !y) x y

/-- Tables of cases in `rejected`, each with two questions only, and the cases that are left. A
test that asks many questions is long, and most errors come from one or two. -/
private def pairs (rejected : Family Bool) : List (Family Bool) × Family Bool := Id.run do
  let questions := (rejected.nodes.toList.map (·.question)).eraseDups.toArray
  let mut left := rejected
  let mut parts := []
  -- Questions about one value mostly follow each other.
  for distance in [1:questions.size] do
    for i in [0:questions.size - distance] do
      let kept := (questions[i]?.toList ++ questions[i + distance]?.toList)
      let part := rejected.certain (!kept.contains ·)
      unless part.any id do continue
      let rest := except left part
      if rest.sameTable left then continue
      left := rest
      parts := part :: parts
      unless left.any id do return (parts.reverse, left)
  return (parts.reverse, left)

/-- What one way through the table to `true` says. -/
private def wayToTrue? (x : Family Bool) : Option Facts := do
  -- Each part with the facts from there to the result. A node leads to nodes before it.
  let mut ways : Std.HashMap Part Facts := {}
  for (holds, i) in x.results.zipIdx do
    if holds then ways := ways.insert (.result i) []
  for (n, i) in x.nodes.zipIdx do
    if let some way := n.answers.findSome? fun (fact, part) => ways[part]?.map (fact :: ·) then
      ways := ways.insert (.node i) way
  ways[x.root]?

/-- The cases in which all `facts` hold. -/
private def allOf (facts : Facts) : Family Bool :=
  facts.foldr (init := .one Bool.true) fun fact rest => match fact with
    | .condition c holds => if holds then .ofCondition c rest (.one Bool.false) else .ofCondition c (.one Bool.false) rest
    | .dtype p d => .ofDType p (dtypes.map fun other => if other == d then rest else .one Bool.false)
    | .mixed _ | .allAnswers => rest

/-- Tables that have the cases of `rejected` together, each for a few facts that are enough for
Triton to reject the kernel. `none` if there are more than `count`. -/
private def causes? (rejected left : Family Bool) (count : Nat := 128) : Option (List (Family Bool)) :=
  match wayToTrue? left, count with
  | none, _ => some []
  | _, 0 => none
  | some facts, count + 1 => do
      let enough (facts : Facts) : Bool := (rejected.restrict facts).all id
      -- Each fact goes if the others are enough, or one end of its interval.
      let less := facts.foldr (init := (facts, ([] : Facts))) (fun fact (before, after) =>
        let before := before.dropLast
        let weaker : List Facts := [] :: match fact with
          | .condition (.between e (some low) (some high)) Bool.true =>
              [[.condition (.between e (some low) none) Bool.true], [.condition (.between e none (some high)) Bool.true]]
          | _ => []
        (before, ((weaker.find? fun fact => enough (before ++ fact ++ after)).getD [fact]) ++ after)) |>.2
      let cause := allOf less
      return cause :: (← causes? rejected (except left cause) count)

/-- The test for the cases that are not `rejected`. -/
private def required (names : Name → Option Node) (dtype : Name → Option Term) (rejected : Family Bool) : MacroM Node := do
  let whole ← (test? names dtype rejected).run
  if let some (test, length) := whole then
    if length ≤ longTest then return test
  let (parts, left) := pairs rejected
  let tests ← (OptionT.mk (pure (causes? rejected left)) >>= fun causes => (parts ++ causes).mapM (test? names dtype)).run
  match whole, tests with
  | some (test, length), some tests =>
      if tests.foldl (fun all test => all + test.2) 0 ≥ length then return test
      let first :: rest := tests | return test
      rest.foldlM (both · ·.1) first.1
  | some (test, _), none => return test
  | none, some (first :: rest) => rest.foldlM (both · ·.1) first.1
  | none, _ =>
      Macro.throwError "Triton rejects this kernel for so many combinations of its constexprs that the DSL does not write them down"

/-! ## The parts that are left -/

/-- The statements without the parts that Triton does not visit. A statement that it does not
come to at all stays as it is, and so does one without a place. -/
private partial def without (visited : Std.HashSet Visited) (statements : Array (TSyntax `tritonStmt)) : MacroM (Array (TSyntax `tritonStmt)) :=
  return (← statements.mapM one).flatten
where
  sees (place : Syntax) (part : Nat) : Bool := (Visited.of? place part).all visited.contains
  /-- The arms that Triton visits. The last of them needs no condition if it is certain that
  one of them is taken. -/
  arms : List (Node × Body) → Body → List (Node × Body) × Body
    | [], otherwise => ([], otherwise)
    | (test, body) :: rest, otherwise =>
        let (yes, no) := (sees test (Visited.arm Bool.true), sees test (Visited.arm Bool.false))
        if yes && !no then ([], body)
        else
          let (more, last) := arms rest otherwise
          if no && !yes then (more, last) else ((test, body) :: more, last)
  write : List (Node × Body) → Body → MacroM (Array (TSyntax `tritonStmt))
    | [], otherwise => return otherwise
    | (test, body) :: rest, otherwise => withRef test do
        let last ← write rest otherwise
        if last.isEmpty then return #[← `(tritonStmt| if $test:tritonExpr { $body* })]
        return #[← `(tritonStmt| if $test:tritonExpr { $body* } else { $last* })]
  one (st : TSyntax `tritonStmt) : MacroM (Array (TSyntax `tritonStmt)) := do
    match viewStmt st with
    | .ok (.branch given otherwise) =>
        let (left, last) := arms given otherwise
        if left.length == given.length then return #[← inside st]
        (← write left last).flatMapM one
    | .ok (.staticFor ..) =>
        if sees st.raw Visited.loop && !sees st.raw Visited.loopBody then return #[] else return #[← inside st]
    | .ok (.while_ ..) | .ok (.for_ ..) => return #[← inside st]
    | .ok (.staticAssert _) =>
        let has (part : Nat) : Bool := (Visited.of? st.raw part).any visited.contains
        if has Visited.implied && !has Visited.asserted then return #[] else return #[st]
    | _ => return #[st]
  /-- The same in the blocks of the statement. -/
  inside (st : TSyntax `tritonStmt) : MacroM (TSyntax `tritonStmt) := do
    let args ← st.raw.getArgs.mapIdxM fun i arg => do
      let isBlock := i > 0 && (st.raw[i - 1].isAtom && st.raw[i - 1].getAtomVal.trimAscii.toString == "{")
      if isBlock then return arg.setArgs ((← without visited (arg.getArgs.map (⟨·⟩))).map (·.raw)) else return arg
    return ⟨st.raw.setArgs args⟩

/-! ## An index that only its loop binds -/

/-- For each statement that gives `name` a value: whether it is a `tl.static_range` loop with this index. -/
private partial def bindings (name : Name) (st : TSyntax `tritonStmt) : List Bool :=
  let all (body : Body) : List Bool := body.toList.flatMap (bindings name)
  let rec of : StmtView → List Bool
    | .assign (.name n) _ | .assignConstexpr n _ | .update n .. | .argument n _ => if n == name then [Bool.false] else []
    | .assign (.tuple names) _ => if names.contains name then [Bool.false] else []
    | .compileTime _ view => of view
    | .branch arms otherwise => arms.flatMap (all ·.2) ++ all otherwise
    | .while_ _ body => all body
    | .for_ index _ _ _ body => (if index == name then [Bool.false] else []) ++ all body
    | .staticFor index _ _ _ body => (if index == name then [Bool.true] else []) ++ all body
    | .pointers names => if names.any (·.1 == name) then [Bool.false] else []
    | _ => []
  match viewStmt st with
  | .ok view => of view
  | .error _ => [Bool.false]

/-- The statements with the number of the last index `name` in place of each read of it after its
loop. For Triton it is a Python integer there. The condition of the kernel excludes that the loop
has no iteration, but the lowering does not know this and would find no value. Nothing changes if
a read has more than one such number. -/
private partial def readLast (name : Name) (names : Name → Option Node) (visited : Std.HashSet Visited)
    (statements : Array (TSyntax `tritonStmt)) : MacroM (Array (TSyntax `tritonStmt)) := do
  if statements.toList.flatMap (bindings name) |>.contains Bool.false then return statements
  let some (new, _) ← (block none (statements.map (·.raw))).run | return statements
  return new.map (⟨·⟩)
where
  /-- The last index of the loop, or `before` if it may have no iteration. -/
  last (before : Option Node) (loop : Syntax) : OptionT MacroM Node := do
    let ranges := visited.toList.filterMap fun part => do
      let range ← part.range
      if Visited.range? loop range == some part then some range else none
    let [range] := ranges | failure
    let last ← expression? names (← OptionT.mk (pure (PyExpr.lastIndex? range.1 range.2.1 range.2.2)))
    let some before := before | return last
    if before == last then return last
    match range with
    | (.int start, .int stop, .int step) => return if (if step > 0 then start < stop else stop < start) then last else before
    | (start, stop, .int step) =>
        let runs ← expression? names (if step > 0 then .compare .lt start stop else .compare .lt stop start)
        `(tritonExpr| ($last if $runs else $before))
    | _ => failure
  /-- The syntax with `value` for the name, and what the name holds after it. -/
  block (value : Option Node) (statements : Array Syntax) : OptionT MacroM (Array Syntax × Option Node) :=
    statements.foldlM (init := (#[], value)) fun (done, value) st => do
      let (st, value) ← one value st
      return (done.push st, value)
  one (value : Option Node) (st : Syntax) : OptionT MacroM (Syntax × Option Node) := do
    match viewStmt ⟨st⟩ with
    | .ok (.staticFor index _ _ _ body) =>
        if index == name then
          if body.toList.flatMap (bindings name) |>.isEmpty then
            -- The statements inside read the index of their own iteration.
            let args ← st.getArgs.mapIdxM fun i arg => if i == 1 || isBlock st i then pure arg else reads value arg
            return (st.setArgs args, some (← last value st))
          else failure
        else repeated value st
    | .ok (.while_ ..) | .ok (.for_ ..) => repeated value st
    | .ok (.compileTime ..) => return (← reads value st, value)
    | _ => arms value st
  isBlock (st : Syntax) (i : Nat) : Bool := i > 0 && st[i - 1].isAtom && st[i - 1].getAtomVal.trimAscii.toString == "{"
  /-- A loop reads at its start what its body leaves. -/
  repeated (value : Option Node) (st : Syntax) : OptionT MacroM (Syntax × Option Node) := do
    let (new, after) ← arms value st
    if value.isSome && value != after then failure
    return (new, after)
  /-- The value is the one that an arm leaves. Where another arm leaves none, no read follows. -/
  arms (value : Option Node) (st : Syntax) : OptionT MacroM (Syntax × Option Node) := do
    let mut args := #[]
    let mut after := value
    for i in [0:st.getNumArgs] do
      if isBlock st i then
        let (body, left) ← block value st[i].getArgs
        if after.isSome && left.isSome && after != left then failure
        after := after.or left
        args := args.push (st[i].setArgs body)
      else args := args.push (← reads value st[i])
    return (st.setArgs args, after)
  reads (value : Option Node) (part : Syntax) : OptionT MacroM Syntax := do
    if let `(tritonExpr| $x:ident) := (⟨part⟩ : Node) then
      if x.getId.eraseMacroScopes == name then
        let some value := value | failure
        return (← `(tritonExpr| ($value))).raw
    match part with
    | .ident _ _ x _ => if x.eraseMacroScopes.getRoot == name.getRoot then failure else return part
    | .node info kind args => return .node info kind (← args.mapM (reads value))
    | _ => return part

/-- The names of the indices of `tl.static_range` loops. -/
private partial def staticIndices (st : TSyntax `tritonStmt) : List Name :=
  let all (body : Body) : List Name := body.toList.flatMap staticIndices
  match viewStmt st with
  | .ok (.staticFor index _ _ _ body) => index :: all body
  | .ok (.branch arms otherwise) => arms.flatMap (all ·.2) ++ all otherwise
  | .ok (.while_ _ body) | .ok (.for_ _ _ _ _ body) => all body
  | _ => []

/-- The statements have a part that Triton does not visit for all constants. -/
private def hasParts (statements : Array (TSyntax `tritonStmt)) : Bool :=
  statements.any fun st => match viewStmt st with
    | .ok (.staticAssert _) | .ok (.branch ..) | .ok (.staticFor ..) | .ok (.while_ ..) | .ok (.for_ ..) => Bool.true
    | _ => Bool.false

/-- The kernel with the assertion that it is not one of the cases that Triton rejects, or
nothing if the statements have these errors themselves. `names` and `dtype` give the syntax
of the constants. -/
def requiring (ctx : Context) (slots : List (Name × Family Slot)) (cases : List TypeState.Rejected) (names : Name → Option Node)
    (dtype : Name → Option Term) (statements : Array (TSyntax `tritonStmt)) : MacroM (Option (Array (TSyntax `tritonStmt))) := do
  unless cases.any (·.unstated.any id) do return none
  -- Where a question has no form, the kernel is rejected if it is for each answer.
  let mut formless : List Question := []
  for rejected in cases do
    for n in (rejected.all :: rejected.parts).flatMap (·.nodes.toList) do
      if (← (tests names dtype n).run).isNone then formless := n.question :: formless
  let certain (x : Family Bool) : Family Bool := x.certain (formless.contains ·)
  -- The indices that are read without a value only in cases that the test has.
  let reads := cases.flatMap fun rejected => rejected.unbound.map fun (name, fails) =>
    (name, (Family.map₂ (fun fails known => !fails || known) fails (certain rejected.all)).all id)
  let excluded := (statements.toList.flatMap staticIndices).eraseDups.filter fun name => reads.all fun read => read.1 != name || read.2
  let cases := cases.map fun rejected =>
    if (rejected.all :: rejected.parts).any (·.nodes.any (formless.contains ·.question)) then
      let all := certain rejected.all
      { rejected with all, unstated := certain rejected.unstated, parts := [all] }
    else rejected
  unless cases.any (·.unstated.any id) do return none
  let mut assertions : Array Node := #[]
  -- A part that `without` leaves out takes its own assertions with it, so the test has all cases.
  for rejected in cases.flatMap (·.parts.filter (·.any id)) do
    let assertion ← required names dtype rejected
    unless assertions.contains assertion do assertions := assertions.push assertion
  let some first := assertions[0]? | return none
  let test ← (assertions.toList.drop 1).foldlM both first
  let visited := if !hasParts statements then {} else
    (walkKernel ctx slots statements.toList ((cases.map (·.all)).filter (·.any id)) (allAnswers := Bool.true)).visited
  let kept ← if !hasParts statements then pure statements else without visited statements
  let kept ← excluded.foldlM (fun kept name => readLast name names visited kept) kept
  return some (#[← `(tritonStmt| tl.__required($test:tritonExpr))] ++ kept)

end VeriTile.Triton.DSL.Walk
