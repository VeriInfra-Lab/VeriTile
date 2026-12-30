import VeriTile.Triton.DSL.Typing.Walk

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
  match e with
  | .name n _ => OptionT.mk (pure (names n))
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
  | .toFloat _ => failure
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
      let (x, y) := (← sub a, ← sub b)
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

private def both (a b : Node) : MacroM Node := `(tritonExpr| ($a and $b))
private def either (a b : Node) : MacroM Node := `(tritonExpr| ($a or $b))

private def anyOf (first : Node) (rest : List Node) : MacroM Node := rest.foldlM either first

/-- The integer `x`, which lies in `possible`, is in `values`. -/
private def within (x : Node) (possible : Interval) (values : Interval.Set) : OptionT MacroM Node := do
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
      let x ← expression? names e
      parts.mapM fun part => return (← within x e.possible ((Family.pieces n).flatMap fun (values, p) => if p == part then values else []), part)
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

/-- The test that holds where `rejected` is false, unless it is longer than `largestTest`. -/
private def test? (names : Name → Option Node) (dtype : Name → Option Term) (rejected : Family Bool) : OptionT MacroM Node := do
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
  let some (.inr (whole, _)) := found[rejected.root]? | failure
  return whole

/-- Tables that have the same cases together, each with two questions only. A test that asks
many of them is long, and most errors come from one or two. -/
private def pairs? (rejected : Family Bool) : Option (List (Family Bool)) := do
  let questions := (rejected.nodes.toList.map (·.question)).eraseDups.toArray
  let mut left := rejected
  let mut parts := []
  -- Questions about one value mostly follow each other.
  for distance in [1:questions.size] do
    for i in [0:questions.size - distance] do
      let kept := (questions[i]?.toList ++ questions[i + distance]?.toList)
      let part := rejected.certain (!kept.contains ·)
      unless part.any id do continue
      let rest := Family.map₂ (fun fails known => fails && !known) left part
      if rest.sameTable left then continue
      left := rest
      parts := part :: parts
      unless left.any id do return parts.reverse
  none

/-- The test for the cases that are not `rejected`. -/
private def required (names : Name → Option Node) (dtype : Name → Option Term) (rejected : Family Bool) : MacroM Node := do
  if let some test ← (test? names dtype rejected).run then return test
  let tests ← (OptionT.mk (pure (pairs? rejected)) >>= (·.mapM (test? names dtype))).run
  let some (first :: rest) := tests |
    Macro.throwError "Triton rejects this kernel for so many combinations of its constexprs that the DSL does not write them down"
  rest.foldlM both first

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

/-- The statements with a value for `name` before the first loop that has it as the index.
The lowering asks for one, as a loop may have no iteration. The assertion excludes that where
the kernel reads the index afterwards, so nothing reads this value. -/
private def startIndex (name : Name) (statements : Array (TSyntax `tritonStmt)) : MacroM (Array (TSyntax `tritonStmt)) := do
  let found := statements.map (bindings name)
  if found.toList.flatten.contains Bool.false then return statements
  let some first := found.findIdx? (!·.isEmpty) | return statements
  let index := mkIdent name
  let start ← `(tritonStmt| $index:ident = 0)
  return statements[0:first].toArray ++ #[start] ++ statements[first:].toArray

/-- The statements have a part that Triton does not visit for all constants. -/
private def hasParts (statements : Array (TSyntax `tritonStmt)) : Bool :=
  statements.any fun st => match viewStmt st with
    | .ok (.branch ..) | .ok (.staticFor ..) | .ok (.while_ ..) | .ok (.for_ ..) => Bool.true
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
    for n in rejected.all.nodes do
      if (← (tests names dtype n).run).isNone then formless := n.question :: formless
  let certain (x : Family Bool) : Family Bool := x.certain (formless.contains ·)
  -- The names that are read without a value only in cases that the test has.
  let reads := cases.flatMap fun rejected => rejected.unbound.map fun (name, fails) =>
    (name, (Family.map₂ (fun fails known => !fails || known) fails (certain rejected.all)).all id)
  let excluded := (reads.map (·.1)).eraseDups.filter fun name => reads.all fun read => read.1 != name || read.2
  let cases := cases.map fun rejected =>
    if rejected.all.nodes.toList.any (formless.contains ·.question) then
      let all := certain rejected.all
      { rejected with all, unstated := certain rejected.unstated, parts := [all] }
    else rejected
  unless cases.any (·.unstated.any id) do return none
  let mut assertions := #[]
  -- A part that `without` leaves out takes its own assertions with it, so the test has all cases.
  for rejected in cases.flatMap (·.parts.filter (·.any id)) do
    assertions := assertions.push (← required names dtype rejected)
  let some first := assertions[0]? | return none
  let test ← (assertions.toList.drop 1).foldlM both first
  let kept ← if !hasParts statements then pure statements else
    without (walkKernel ctx slots statements.toList ((cases.map (·.all)).filter (·.any id))).visited statements
  let kept ← excluded.foldlM (fun kept name => startIndex name kept) kept
  return some (#[← `(tritonStmt| tl.__required($test:tritonExpr))] ++ kept)

end VeriTile.Triton.DSL.Walk
