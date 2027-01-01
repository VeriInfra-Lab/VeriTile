import VeriTile.Triton.DSL.NamedConstant
import Std.Data.HashMap
import Std.Data.HashSet

/-
Values that depend on the named constants of a kernel.

A `Cases` is a program: whoever reads it answers one question after the other, and
what follows a question exists once for each answer. A `Family` is the table of
its results, an ordered decision diagram: the questions stand in one order that all
families share, a part that several answers lead to is there once, and a question
whose answers lead to the same result is left out. So the type of a sum of twelve
names, each int32 or int64, is a table with two results and twelve questions, and a
part of a kernel that comes after an `if` is visited once, with tables for the types
of its names.

For an integer the question is where it lies, and the table has one part for each
interval. So `n == 0`, `n == 1`, … up to `n == 30` is one question with 32 parts,
however many conditions the kernel has. The questions about its remainders, such as
`n % 2 == 1`, come right after it, because a small interval may decide them.

Two families meet in time and size of at most the product of their sizes. The number
of questions is not the bound but the number of parts that differ. What remains is a
table whose results differ in many ways at once, such as the sums of twenty different
powers of two; `Typing/State.lean` says what is done about it.
-/

namespace VeriTile.Triton.DSL

/-! ## Indices -/

namespace PyExpr

/-- The expression reads the index `index` of a loop. -/
def readsIndex (index : Lean.Name) : PyExpr → Bool
  | .index loop start stop step =>
      index.isPrefixOf loop || start.readsIndex index || stop.readsIndex index || step.readsIndex index
  | .name .. | .bool _ | .int _ | .float _ | .string _ => false
  | .neg a | .invert a | .not a | .toFloat a => a.readsIndex index
  | .binary _ a b | .compare _ a b | .extremum _ a b => a.readsIndex index || b.readsIndex index

/-- The number of `carried`. No name of a kernel begins so. -/
private def isCarriedName : Lean.Name → Bool
  | .str front text => text == "__carried" || isCarriedName front
  | .num front _ => isCarriedName front
  | .anonymous => false

/-- Some loop in the expression has a range that reads the index of the same loop: a visit of it began
with the number that the visit before left, as in `for g in tl.static_range(m):` around
`for h in tl.static_range(h):`. -/
def readsItself : PyExpr → Bool
  | .index loop start stop step =>
      isCarriedName loop || start.readsIndex loop || stop.readsIndex loop || step.readsIndex loop ||
        start.readsItself || stop.readsItself || step.readsItself
  | .name .. | .bool _ | .int _ | .float _ | .string _ => false
  | .neg a | .invert a | .not a | .toFloat a => a.readsItself
  | .binary _ a b | .compare _ a b | .extremum _ a b => a.readsItself || b.readsItself

/-- A number that `name` has after some visit of the body of the loop `index`, with no more said about it.
A number that each visit computes from the one before would never be the same for two visits. -/
def carried (index name : Lean.Name) (e : PyExpr) : PyExpr :=
  let carried := Lean.Name.num (index ++ `__carried ++ name) 0
  let unknown : PyExpr := .name carried .integer
  .index carried (if e.nonneg then .int 0 else unknown) unknown (.int 1)

/-- The last number of a loop with this range, if it has one. -/
def lastIndex? (start stop step : PyExpr) : Option PyExpr := do
  let .int step := step | none
  if step == 0 then none
  match start, stop with
  | .int start, .int stop => return .int (start + (-(start - stop).fdiv step - 1) * step)
  | _, _ =>
      -- The pass that computes a sum of written numbers is over, so a number is one here.
      let next (n : Int) : PyExpr := match stop with
        | .int stop => .int (stop + n)
        | _ => if n < 0 then .binary .sub stop (.int (-n)) else .binary .add stop (.int n)
      if step.natAbs == 1 then return next (-step)
      -- The number of steps from the first to the last.
      let way := if step > 0 then PyExpr.binary .sub stop start else .binary .sub start stop
      let steps := PyExpr.binary .floordiv (.binary .sub way (.int 1)) (.int step.natAbs)
      return .binary .add start (.binary .mul steps (.int step))

/-- The expression with the last number of the loop for its index `index`. -/
def atLastIndex? (index : Lean.Name) (e : PyExpr) : Option PyExpr := do
  match e with
  | .index loop start stop step =>
      if loop == index then lastIndex? start stop step else
        return .index loop (← start.atLastIndex? index) (← stop.atLastIndex? index) (← step.atLastIndex? index)
  | .neg a => return .neg (← a.atLastIndex? index)
  | .invert a => return .invert (← a.atLastIndex? index)
  | .not a => return .not (← a.atLastIndex? index)
  | .toFloat a => return .toFloat (← a.atLastIndex? index)
  | .binary op a b => return .binary op (← a.atLastIndex? index) (← b.atLastIndex? index)
  | .compare op a b => return .compare op (← a.atLastIndex? index) (← b.atLastIndex? index)
  | .extremum op a b => return .extremum op (← a.atLastIndex? index) (← b.atLastIndex? index)
  | e => return e

/-- How an integer changes from one index of a loop to the next: not at all, up, down, or in one
of these ways that is not known. So its least and its largest number are those of the first and
the last index. -/
inductive Course where
  | constant | up | down | oneWay
  deriving DecidableEq

def Course.neg : Course → Course
  | .up => .down | .down => .up | c => c

/-- That of a sum, and of the larger or the smaller one of two numbers. -/
def Course.both : Course → Course → Option Course
  | .constant, c | c, .constant => some c
  | .up, .up => some .up
  | .down, .down => some .down
  | _, _ => none

/-- The course of an integer over the indices of the loop `index`, if its form shows it. A shift passes
int64 after few iterations, so its first indices are visited (`Family.asksFarIndex`). -/
partial def course? (index : Lean.Name) (e : PyExpr) : Option Course := do
  if !e.readsIndex index then return .constant
  match e with
  | .index loop start stop (.int step) =>
      if loop != index || start.readsIndex index || stop.readsIndex index then none
      return if step > 0 then .up else .down
  | .neg a | .invert a => return (← a.course? index).neg
  | .extremum _ a b => (← a.course? index).both (← b.course? index)
  | .binary .floordiv a b => if b.nonneg && !b.readsIndex index then a.course? index else none
  | .binary .shl a b | .binary .shr a b => if b.readsIndex index then none else a.course? index
  | .binary op .. =>
      unless op matches .add | .sub | .mul do none
      -- Each product has one part that changes.
      let products ← (e.sum.filter (·.1.any (·.readsIndex index))).mapM fun (part, n) => do
        let [own] := part.filter (·.readsIndex index) | none
        if own == e then none
        let others := part.filter (!·.readsIndex index)
        return (own, if !others.all (·.nonneg) then Course.oneWay else if n > 0 then .up else .down)
      let turn (c way : Course) : Course := match way with | .down => c.neg | .up => c | _ => .oneWay
      let (own, _) :: rest := products | return .constant
      -- The sum is one part with a factor then.
      if rest.all (·.1 == own) then
        let ways := (products.map (·.2)).eraseDups
        return turn (← own.course? index) (match ways with | [way] => way | _ => .oneWay)
      products.foldlM (init := .constant) fun all (own, way) => do all.both (turn (← own.course? index) way)
  | _ => none

/-- The expression with `value` for the index `index`. -/
def replaceIndex (e : PyExpr) (index : Lean.Name) (value : PyExpr) : PyExpr := match e with
  | .index loop start stop step =>
      if loop == index then value
      else .index loop (start.replaceIndex index value) (stop.replaceIndex index value) (step.replaceIndex index value)
  | .neg a => .neg (a.replaceIndex index value)
  | .invert a => .invert (a.replaceIndex index value)
  | .not a => .not (a.replaceIndex index value)
  | .toFloat a => .toFloat (a.replaceIndex index value)
  | .binary op a b => .binary op (a.replaceIndex index value) (b.replaceIndex index value)
  | .compare op a b => .compare op (a.replaceIndex index value) (b.replaceIndex index value)
  | .extremum op a b => .extremum op (a.replaceIndex index value) (b.replaceIndex index value)
  | e => e

end PyExpr

/-! ## Families -/

local instance : Ord Lean.Name := ⟨Lean.Name.cmp⟩

/-- Results that a table can compare. Equal ones have equal numbers, so a table with many results
finds one of them without a look at the others. -/
class Distinct (α : Type) extends BEq α where
  number : α → UInt64

instance (priority := low) {α : Type} [BEq α] : Distinct α := ⟨fun _ => 0⟩

instance {α β : Type} [Distinct α] [Distinct β] : Distinct (α × β) :=
  ⟨fun (a, b) => mixHash (Distinct.number a) (Distinct.number b)⟩

instance {α : Type} [Distinct α] : Distinct (Option α) :=
  ⟨fun | none => 1 | some a => mixHash 2 (Distinct.number a)⟩

instance {ε α : Type} [BEq ε] [BEq α] : BEq (Except ε α) where
  beq
    | .ok a, .ok b => a == b
    | .error a, .error b => a == b
    | _, _ => false

instance {ε α : Type} [Distinct ε] [Distinct α] : Distinct (Except ε α) :=
  ⟨fun | .ok a => mixHash 1 (Distinct.number a) | .error e => mixHash 2 (Distinct.number e)⟩

/-- What a family depends on. -/
inductive Question where
  /-- Where the integer lies. -/
  | integer (e : PyExpr)
  /-- Any other condition. -/
  | condition (condition : Condition)
  | dtype (parameter : Lean.Name)
  deriving DecidableEq, Hashable, Repr

namespace Question

/-- The expression that a question is about. -/
def expr? : Question → Option PyExpr
  | .integer e => some e
  | .condition c => some c.expr
  | .dtype _ => none

/-- The order in every family: first by the expression that a question is about. An
integer stands before its remainders, and these before the other conditions. -/
def compare (p q : Question) : Ordering :=
  if p == q then .eq else match p, q with
  | .dtype p, .dtype q => Ord.compare p q
  | .dtype _, _ => .gt
  | _, .dtype _ => .lt
  | .integer a, .integer b => ((Ord.compare a.base b.base).then (Ord.compare (a.base != a) (b.base != b))).then (Ord.compare a b)
  | .integer a, .condition c => (Ord.compare a.base c.expr.base).then .lt
  | .condition c, .integer a => (Ord.compare c.expr.base a.base).then .gt
  | .condition c, .condition d => (operands c.expr d.expr).then ((Ord.compare c.expr.base d.expr.base).then (Ord.compare c d))
where
  /-- Two comparisons stand in the order of what they compare, so `r > 0.5` and `r < 1.0`
  follow each other also between other ones of `r`. -/
  operands : PyExpr → PyExpr → Ordering
    | .compare _ a b, .compare _ c d => (Ord.compare a c).then (Ord.compare b d)
    | _, _ => .eq

/-- The questions are about the same expression or its remainders, so an answer to one may
answer the other. -/
def related (p q : Question) : Bool := match p, q with
  | .dtype p, .dtype q => p == q
  | p, q => p.expr?.isSome && p.expr?.map (·.base) == q.expr?.map (·.base)

end Question

def dtypes : List FloatDType := [.real, .fp32, .fp16, .bf16, .f8e4, .f8e5]

/-- A part of a family: one of its results, or one of its questions. -/
inductive Part where
  | result (place : Nat)
  | node (place : Nat)
  deriving DecidableEq, Hashable, Repr

/-- A question with a part for each answer. A condition has two, the first for true. A
dtype has one for each of `dtypes`. -/
structure Fork where
  question : Question
  /-- For an integer: the first number of each interval but the first one. -/
  cuts : Array Int := #[]
  next : Array Part
  deriving BEq, Hashable, Repr

namespace Fork

/-- The numbers for which the part `i` counts. -/
def interval (f : Fork) (i : Nat) : Interval := ⟨if i == 0 then none else f.cuts[i - 1]?, f.cuts[i]?.map (· - 1)⟩

/-- Each part with its answer to the question. -/
def answers (f : Fork) : List (Fact × Part) := match f.question with
  | .integer e => f.next.toList.zipIdx.map fun (part, i) => let a := f.interval i; (.condition (.between e a.low a.high) true, part)
  | .condition c => [Fact.condition c true, .condition c false].zip f.next.toList
  | .dtype p => (dtypes.map (Fact.dtype p)).zip f.next.toList

/-- The question of a condition with the parts for true and false. -/
def ofCondition (c : Condition) (yes no : Part) : Fork := match c with
  | .between e low high =>
      let (before, after) := (low.toList, high.toList.map (· + 1))
      ⟨.integer e, (before ++ after).toArray, (before.map (fun _ => no) ++ [yes] ++ after.map fun _ => no).toArray⟩
  | c => ⟨.condition c, #[], #[yes, no]⟩

end Fork

/-- A value for each case of the named constants and dtype parameters. A node leads
to nodes that stand before it and have later questions. -/
structure Family (α : Type) where
  results : Array α
  nodes : Array Fork
  root : Part
  deriving Repr

namespace Family
variable {α β γ : Type}

def one (value : α) : Family α := ⟨#[value], #[], .result 0⟩

/-- The value, if it does not depend on anything. -/
def only? (x : Family α) : Option α := match x.root with
  | .result i => x.results[i]?
  | .node _ => none

/-! ### Building -/

/-- The parts of a family that is being built. -/
private structure Store (α : Type) where
  results : Array α := #[]
  /-- The places of the results with this number. -/
  numbered : Std.HashMap UInt64 (List Nat) := {}
  nodes : Array Fork := #[]
  places : Std.HashMap Fork Nat := {}

private abbrev Build (α : Type) := StateM (Store α)

/-- Without `merge` the result gets a place of its own. -/
private def addResult (merge : Option (Distinct α)) (a : α) : Build α Part := do
  let s ← get
  let some merge := merge | do
    set { s with results := s.results.push a }
    return .result s.results.size
  let places := (s.numbered[merge.number a]?).getD []
  if let some i := places.find? fun i => s.results[i]?.any (merge.beq a) then return .result i
  set { s with results := s.results.push a, numbered := s.numbered.insert (merge.number a) (s.results.size :: places) }
  return .result s.results.size

private def addNode (n : Fork) : Build α Part := do
  let s ← get
  match s.places[n]? with
  | some i => return .node i
  | none =>
      set { s with nodes := s.nodes.push n, places := s.places.insert n s.nodes.size }
      return .node s.nodes.size

private def nodeOf? (part : Part) : Build α (Option Fork) := do
  match part with
  | .result _ => return none
  | .node i => return (← get).nodes[i]?

/- Lean asks for a value of the type of a function that calls itself. -/
local instance : Nonempty (Build α Part) := ⟨pure (.result 0)⟩
local instance {σ : Type} : Nonempty (StateT σ (Build α) Part) := ⟨pure (.result 0)⟩

/-- Some values of an integer, with the part for them. -/
abbrev Piece := Interval.Set × Part

/-- The parts of a question about an integer with the values for which each counts. -/
def pieces (f : Fork) : List Piece := f.next.toList.zipIdx.map fun (part, i) => ([f.interval i], part)

mutual
/-- The part for the values of `e` in `known`, which may decide questions about its remainders. -/
private partial def narrow (e : PyExpr) (known : Interval.Set) (part : Part) : StateT (Std.HashMap Part Part) (Build α) Part := do
  -- An interval without an end has every remainder.
  if known.any fun a => a.low.isNone || a.high.isNone then return part
  let some n ← nodeOf? (α := α) part | return part
  let .integer x := n.question | return part
  unless x.base == e do return part
  if let some done := (← get)[part]? then return done
  let below ← (pieces n).mapM fun (values, part) => return (values, ← narrow e known part)
  let pieces := match x with
    | .binary .mod _ (.int period) => match known.remainders period with
        | some possible => below.filterMap fun (values, part) =>
            let values := possible.flatMap (Interval.Set.meet values)
            if values.isEmpty then none else some (values, part)
        | none => below
    | _ => below
  let found ← askInteger x pieces
  modify (·.insert part found)
  return found

/-- The question where `e` lies, with the pieces in their order. Other values than those of
the pieces are not possible. Pieces that need no question between them are put together. -/
private partial def askInteger (e : PyExpr) (pieces : List Piece) : Build α Part := do
  let within (values : Interval.Set) (part : Part) : Build α Part := (narrow e values part).run' {}
  -- The last piece stands first.
  let rec add : List Piece → Piece → Build α (List Piece)
    | [], piece => return [piece]
    | (values, part) :: rest, (more, next) => do
        let both := values ++ more
        if part == next then return (both, part) :: rest
        -- A question about a remainder may do for both.
        if (← within more part) == next then return (both, part) :: rest
        if (← within values next) == part then add rest (both, next)
        else return (more, next) :: (values, part) :: rest
  let mut found : List Piece := []
  for (values, part) in pieces do found ← add found (values, ← within values part)
  match found.reverse with
  | [(_, part)] => return part
  | first :: rest => addNode ⟨.integer e, (rest.filterMap fun (values, _) => values.head?.bind (·.low)).toArray, (first.2 :: rest.map (·.2)).toArray⟩
  | [] => return .result 0
end

/-- The question with these parts for its answers, unless it does not matter. No part
has a question that stands before it. -/
private def ask (f : Fork) : Build α Part := do
  if let .integer e := f.question then return ← askInteger e (pieces f)
  let first := f.next[0]?.getD (.result 0)
  if f.next.all (· == first) then return first
  addNode f

/-- The same question where the parts may begin with questions that stand before it, or
with this one. -/
private partial def choose (f : Fork) : StateT (Std.HashMap (Array Part) Part) (Build α) Part := do
  if let some done := (← get)[f.next]? then return done
  let nodes ← f.next.mapM fun part => nodeOf? (α := α) part
  let top := nodes.foldl (init := f.question) fun top n => match n with
    | some n => if n.question.compare top == .lt then n.question else top
    | none => top
  let asks (n : Option Fork) : Option Fork := n.filter (·.question == top)
  let found ← match top with
    | .integer e =>
        if top == f.question then
          let pieces := (pieces f).zip nodes.toList |>.flatMap fun ((values, part), n) => match asks n with
            | none => [(values, part)]
            | some n => (Family.pieces n).filterMap fun (own, part) =>
                let own := values.flatMap (Interval.Set.meet own)
                if own.isEmpty then none else some (own, part)
          askInteger (α := α) e pieces
        else
          let cuts := (nodes.toList.flatMap fun n => ((asks n).map (·.cuts.toList)).getD []).mergeSort.eraseReps
          -- Between two cuts each part has one answer.
          let answer (n : Fork) (low : Option Int) : Nat := match low with
            | none => 0
            | some low => (n.cuts.takeWhile (· ≤ low)).size
          let ends := cuts.map (some <| · - 1) ++ [none]
          let pieces ← ((none :: cuts.map some).zip ends).mapM fun (low, high) => do
            let next := (f.next.zip nodes).map fun (part, n) => match asks n with
              | some n => n.next[answer n low]?.getD part
              | none => part
            return ([(⟨low, high⟩ : Interval)], ← choose { f with next })
          askInteger (α := α) e pieces
    | _ =>
        let below (i : Nat) (part : Part) (n : Option Fork) : Part := ((asks n).bind (·.next[i]?)).getD part
        if top == f.question then ask (α := α) { f with next := (f.next.zip nodes).mapIdx fun i (part, n) => below i part n }
        else
          let count := if top matches .dtype _ then dtypes.length else 2
          let next ← (List.range count).mapM fun i => choose { f with next := (f.next.zip nodes).map fun (part, n) => below i part n }
          ask (α := α) ⟨top, #[], next.toArray⟩
  modify (·.insert f.next found)
  return found

/-- The family with this root, without the parts that it does not reach. -/
private def Store.family (s : Store α) (root : Part) : Family α :=
  -- A node leads only to nodes before it, so one pass from the end finds all.
  let used := s.nodes.size.fold (init := (Std.HashSet.ofList [root] : Std.HashSet Part)) fun k _ used =>
    let i := s.nodes.size - 1 - k
    if used.contains (.node i) then (s.nodes[i]?.map (·.next)).getD #[] |>.foldl (·.insert ·) used else used
  let (results, places) := s.results.zipIdx.foldl (init := ((#[] : Array α), ({} : Std.HashMap Part Part)))
    fun (results, places) (a, i) =>
      if used.contains (.result i) then (results.push a, places.insert (.result i) (.result results.size)) else (results, places)
  let (nodes, places) := s.nodes.zipIdx.foldl (init := ((#[] : Array Fork), places)) fun (nodes, places) (n, i) =>
    if used.contains (.node i) then
      (nodes.push { n with next := n.next.map fun part => places.getD part part }, places.insert (.node i) (.node nodes.size))
    else (nodes, places)
  ⟨results, nodes, places.getD root root⟩

private def build (action : Build α Part) : Family α :=
  let (root, s) := action.run {}
  s.family root

/-- The parts of `x` that are left if `facts` hold, each once, from the end to the
root. Every result keeps its place. -/
private partial def copy (merge : Option (Distinct α)) (facts : Facts) (x : Family α) : Build α Part := do
  return (← (go x.root).run {}).1
where
  go (part : Part) : StateT (Std.HashMap Part Part) (Build α) Part := do
    if let some done := (← get)[part]? then return done
    let found ← match part with
      | .result i => match x.results[i]? with
          | some a => addResult (α := α) merge a
          | none => pure part
      | .node i => match x.nodes[i]? with
          | none => pure part
          | some n => match n.question with
              | .integer e => do
                  let possible := facts.integers e
                  let left := (pieces n).filterMap fun (values, part) =>
                    let values := possible.flatMap (Interval.Set.meet values)
                    if values.isEmpty then none else some (values, part)
                  -- Facts that exclude each other leave nothing to say.
                  let left := if left.isEmpty then (pieces n).take 1 else left
                  askInteger (α := α) e (← left.mapM fun (values, part) => return (values, ← go part))
              | .condition c => match facts.answer c with
                  | some holds => go (n.next[if holds then 0 else 1]?.getD part)
                  | none => do ask (α := α) { n with next := ← n.next.mapM go }
              | .dtype p => match (facts.dtype p).bind fun d => dtypes.findIdx? (· == d) with
                  | some k => go (n.next[k]?.getD part)
                  | none => do ask (α := α) { n with next := ← n.next.mapM go }
    modify (·.insert part found)
    return found

/-- The part for a whole family. -/
private def addFamily (merge : Option (Distinct α)) (x : Family α) : Build α Part := copy merge [] x

/-- `yes` where the condition holds, and `no` elsewhere. -/
def ofCondition [Distinct α] (c : Condition) (yes no : Family α) : Family α := build do
  return (← (choose (.ofCondition c (← addFamily (some inferInstance) yes) (← addFamily (some inferInstance) no))).run {}).1

/-- `next i` is the family for the dtype `i` of `dtypes`. -/
def ofDType [Distinct α] (parameter : Lean.Name) (next : List (Family α)) : Family α := build do
  return (← (choose ⟨.dtype parameter, #[], ← next.toArray.mapM (addFamily (some inferInstance))⟩).run {}).1

/-! ### Reading -/

/-- The value where every condition and dtype parameter has the given value. -/
def resolve (holds : Condition → Bool) (dtype : Lean.Name → FloatDType) (x : Family α) : Option α :=
  let isSo : Fact → Bool
    | .condition c b => holds c == b
    | .dtype p d => dtype p == d
    | .mixed _ | .allAnswers => false
  -- The path goes to nodes that stand before.
  let root := x.nodes.size.fold (init := x.root) fun k _ part =>
    let i := x.nodes.size - 1 - k
    if part != .node i then part else ((x.nodes[i]?.bind fun n => (n.answers.find? (isSo ·.1)).map (·.2))).getD part
  match root with
  | .result i => x.results[i]?
  | .node _ => none

/-- What the table takes: its results and its questions, one for each cut of an integer. -/
def size (x : Family α) : Nat := x.results.size + x.nodes.foldl (fun all n => all + max 1 n.cuts.size) 0

/-- What all paths to a part say. -/
private inductive Known where
  | integer (e : PyExpr) (values : Interval.Set)
  | fact (fact : Fact)
  deriving BEq

private def Known.facts : Known → Facts
  | .integer e values => .ofIntegers e (Interval.Set.meet values e.possible)
  | .fact f => [f]

private def Known.meet (a b : List Known) : List Known := a.filterMap fun
  | .fact f => if b.contains (.fact f) then some (.fact f) else none
  | .integer e values => b.findSome? fun
      | .integer other more => if e == other then some (.integer e (values.union more)) else none
      | _ => none

/-- Each result with the facts that hold in all its cases. -/
def common (x : Family α) : List (Facts × α) :=
  -- From the root to the results, each node after all that lead to it.
  let paths := x.nodes.size.fold (init := (Std.HashMap.ofList [(x.root, ([] : List Known))])) fun k _ paths =>
    let i := x.nodes.size - 1 - k
    match x.nodes[i]?, paths[Part.node i]? with
    | some n, some known =>
        let answers : List (Known × Part) := match n.question with
          | .integer e => (pieces n).map fun (values, part) => (.integer e values, part)
          | _ => n.answers.map fun (fact, part) => (.fact fact, part)
        answers.foldl (init := paths) fun paths (answer, part) =>
          let known := known ++ [answer]
          paths.insert part ((paths[part]?.map (Known.meet known)).getD known)
    | _, _ => paths
  x.results.toList.zipIdx.filterMap fun (a, i) => paths[Part.result i]?.map (·.flatMap Known.facts, a)

/-- Every path to a result. Their number may be much larger than the table, so this is
for a small one. -/
partial def leaves (x : Family α) : List (Facts × α) := go x.root []
where
  go (part : Part) (facts : Facts) : List (Facts × α) := match part with
    | .result i => (x.results[i]?.map (facts, ·)).toList
    | .node i => match x.nodes[i]? with
        | some n => n.answers.flatMap fun (fact, part) => go part (facts ++ [fact])
        | none => []

/-! ### Rules on families -/

/-- `f` of every result, with what holds there. `f` is called once for each result, with
the facts that all its cases share. `merge` compares the new results; without it each stays. -/
def bindWith (merge : Option (Distinct β)) (facts : Facts) (x : Family α) (f : Facts → α → Family β) : Family β :=
  let x := build (copy none facts x)
  let results := x.common.map fun (own, a) => f (facts.and own) a
  match x.nodes.size, results with
  | 0, [only] => only
  | _, _ => build do
      let mut parts : Std.HashMap Part Part := {}
      for (result, i) in results.zipIdx do parts := parts.insert (.result i) (← addFamily merge result)
      for (n, i) in x.nodes.zipIdx do
        let part ← (choose { n with next := n.next.map fun part => parts.getD part part }).run' {}
        parts := parts.insert (.node i) part
      return parts.getD x.root x.root

/-- Only what the facts leave open, with equal results merged. -/
def restrict [Distinct α] (facts : Facts) (x : Family α) : Family α :=
  if x.nodes.isEmpty then x else build (copy (some inferInstance) facts x)

/-- `bindWith` for results that can be compared. -/
def bind [Distinct β] (x : Family α) (f : Facts → α → Family β) (facts : Facts := []) : Family β :=
  (bindWith (some inferInstance) facts x f).restrict []

def map [Distinct β] (f : α → β) (x : Family α) (facts : Facts := []) : Family β :=
  let x := build (copy none facts x)
  restrict [] { x with results := x.results.map f }

def map₂ [Distinct γ] (f : α → β → γ) (x : Family α) (y : Family β) (facts : Facts := []) : Family γ :=
  x.bind (fun facts a => y.map (f a) facts) facts

def any (test : α → Bool) (x : Family α) : Bool := x.results.any test
def all (test : α → Bool) (x : Family α) : Bool := x.results.all test

/-- The same table. It is quick, and equal families may have two tables. -/
def sameTable [Distinct α] (x y : Family α) : Bool :=
  x.root == y.root && x.results.size == y.results.size && x.nodes == y.nodes &&
    (x.results.zip y.results).all fun (a, b) => a == b

/-- The two have the same result in every case. -/
def same [Distinct α] (x y : Family α) (facts : Facts := []) : Bool :=
  sameTable x y || (map₂ (· == ·) x y facts).all id

/-- What holds in every case in which `region` does. -/
def holding (region : Family Bool) : Facts :=
  ((region.restrict []).common.find? (·.2)).elim [] (·.1)

/-! ### The indices of a loop -/

private def _root_.VeriTile.Triton.DSL.Question.readsIndex (index : Lean.Name) (q : Question) : Bool :=
  q.expr?.any (·.readsIndex index)

/-- A question of the family reads the index of the loop `index`. -/
def readsIndex (index : Lean.Name) (x : Family α) : Bool := x.nodes.any (·.question.readsIndex index)

/-- An end of these integers is outside int64, which the integers of the DSL are. -/
def hasLargeEnd (e : PyExpr) (values : Interval.Set) : Bool :=
  let large (n : Option Int) : Bool := n.any fun n => n < -2 ^ 63 || 2 ^ 63 ≤ n
  (Interval.Set.meet values e.possible).any fun part => large part.low || large part.high

/-- The family asks whether a number with the index `index` is one outside int64. -/
def asksLargeIndex (index : Lean.Name) (x : Family α) : Bool := x.nodes.any fun n => match n.question with
  | .integer e => e.readsIndex index && (pieces n).any fun (values, _) => hasLargeEnd e values
  | _ => Bool.false

/-- Each question about the index `index` is about large numbers only, which the first indices do not
answer, and the condition of the kernel can say in which iterations it counts: in a loop of its own, or, for
a number outside int64, with the first and the last index. -/
def asksFarIndex (index : Lean.Name) (x : Family α) : Bool := x.nodes.all fun n =>
  !n.question.readsIndex index || match n.question with
    | .integer e => n.cuts.all (·.natAbs ≥ 2 ^ 15) &&
        (!(pieces n).any (fun (values, _) => hasLargeEnd e values) || (e.course? index).isSome)
    | _ => Bool.false

/-- The family without the questions `open_`. A part that has one becomes the parts for its
answers, put together with `join`, which begins with `start`. -/
def answerAll [Distinct β] (open_ : Question → Bool) (start : β) (join : Family β → Family β → Family β) (f : α → β) (x : Family α) : Family β :=
  let parts := x.results.zipIdx.foldl (init := ({} : Std.HashMap Part (Family β))) fun parts (a, i) =>
    parts.insert (.result i) (one (f a))
  let parts := x.nodes.zipIdx.foldl (init := parts) fun parts (n, i) =>
    parts.insert (.node i) <| if open_ n.question then
        -- Many answers lead to the same part once other questions are gone.
        let answers := (n.next.toList.eraseDups.filterMap (parts[·]?)).foldl (init := []) fun known x =>
          if known.any (sameTable x) then known else known ++ [x]
        match answers with
        | [only] => only
        | answers => answers.foldl join (one start)
      else build do
        let next ← n.next.mapM fun part => addFamily (some inferInstance) (parts[part]?.getD (one start))
        (choose { n with next }).run' {}
  parts[x.root]?.getD (one start)

/-- Both hold. -/
private def both (x y : Family Bool) : Family Bool :=
  let holds (x : Family Bool) (truth : Bool) : Bool := x.results.all (· == truth)
  if holds x Bool.true || holds y Bool.false then y
  else if holds y Bool.true || holds x Bool.false then x
  else map₂ (· && ·) x y

/-- What holds for every answer to the questions `open_`. -/
def certain (open_ : Question → Bool) (x : Family Bool) : Family Bool := x.answerAll open_ Bool.true both id

/-- The errors that the family has whatever the numbers outside int64 are that it asks for with the index
`index`. The others are those of the first and the last index (`atLastIndex?`). -/
def withoutLargeIndex {ε : Type} [Distinct ε] (index : Lean.Name) (x : Family (Option ε)) : Family (Option ε) :=
  let large : List Question := x.nodes.toList.filterMap fun n =>
    if asksLargeIndex index { x with nodes := #[n] } then some n.question else none
  -- `none` stands for no answer.
  let both : Option (Option ε) → Option (Option ε) → Option (Option ε)
    | none, x | x, none => x
    | some x, some y => some (if y.isNone then none else x)
  (x.answerAll large.contains none (map₂ both) some).map (·.getD none)

/-- The values that the family may have if the index of the loop is any of its
indices, without repetition. -/
def possible [Distinct α] (index : Lean.Name) (x : Family α) : Family (List α) :=
  x.answerAll (·.readsIndex index) [] (map₂ union) fun a => [a]
where
  union (l m : List α) : List α := l ++ m.filter (!l.contains ·)

/-- The value that a visit of a loop body left, for the visit after it and for the
statements after the loop. There the index has another value, or none.

`after` is what the visit left and `before` what it started from. If no question
of `after` reads the index, it stays. Else its value is one of those that it may
have for some index, or that `before` may have. Which one is a question about
`index.owner.k`, which stands for an index that the DSL does not name. The values
of `before` come first, so repeated visits add values at the end and come to rest. -/
def forgetIndex [Distinct α] (index owner : Lean.Name) (before after : Family α) : Family α :=
  if !after.readsIndex index then after else
  (map₂ possible.union (possible index before) (possible index after)).bind fun _ => chain 0
where
  chain (k : Nat) : List α → Family α
    | [] => after
    | [a] => one a
    | a :: rest => ofCondition (.truth (.index (.num (index ++ owner) k) (.int 0) (.int 0) (.int 1))) (one a) (chain (k + 1) rest)

end Family

/-! ## From rules to families -/

/-- The result of a rule for every case that `facts` leaves open.

A question with `Role.both` stays a question. One with `Role.expect` has its usual
answer, which the caller of the kernel has to ensure (`Kernel.ConstantsFit`). The
other answer counts only if the usual one gives no result that a program can use, as
`usable` says, or if the facts have `Fact.allAnswers`. `note` adds the usual answers that were taken to a result.

Equal results are not merged here, because a rule may have results that cannot be
compared; `Family.restrict` does it. -/
def Cases.family {ε α : Type} (note : Facts → Except ε α → Except ε α) (facts : Facts) (rule : Cases ε α)
    (usable : α → Bool := fun _ => true) : Family (Except ε α) :=
  go facts [] rule
where
  /-- No result is compared, so none is lost. -/
  apart : Distinct (Except ε α) := { beq := fun _ _ => false, number := fun _ => 0 }
  go (facts taken : Facts) : Cases ε α → Family (Except ε α)
    | .ok a => .one (note taken (.ok a))
    | .error e => .one (note taken (.error e))
    | .ask c role next => match facts.answer c with
        | some b => go facts taken (next b)
        | none =>
            let both (_ : Unit) := @Family.ofCondition _ apart c (go (facts ++ [.condition c true]) taken (next true))
              (go (facts ++ [.condition c false]) taken (next false))
            match role with
            | .both => both ()
            | .expect b =>
                if facts.contains .allAnswers then both () else
                let usual := go (facts ++ [.condition c b]) (taken ++ [.condition c b]) (next b)
                if usual.any (fun | .ok a => usable a | .error _ => false) then usual else both ()
    | .askDType p next => match facts.dtype p with
        | some d => go facts taken (next d)
        | none => @Family.ofDType _ apart p (dtypes.map fun d =>
            go (facts ++ [.dtype p d]) taken (next d))

/-- What the family gives in the last iteration of the loop `index`. -/
def Family.atLastIndex? {α : Type} [Distinct α] (index : Lean.Name) (x : Family α) : Option (Family α) := do
  let select (test : Cases Unit Bool) (yes no : Family α) : Family α :=
    (test.family (fun _ answer => answer) []).bind fun _ answer => if answer matches .ok true then yes else no
  let mut parts : Std.HashMap Part (Family α) := {}
  for (a, i) in x.results.zipIdx do parts := parts.insert (.result i) (one a)
  for (n, i) in x.nodes.zipIdx do
    let first :: rest ← n.next.toList.mapM (parts[·]?) | none
    let found ← match n.question with
      | .integer e => do
          let e ← e.atLastIndex? index
          -- The part for a number is the one after the last cut that it reaches.
          pure ((n.cuts.toList.zip rest).foldl (fun before (cut, part) => select (Cases.between e (some cut) none .both) part before) first)
      | .condition c => do
          let e ← c.expr.atLastIndex? index
          let some no := rest.head? | none
          pure (select (match c with
            | .truth _ => Cases.truth e .both
            | c => .ask (c.about e) .both .ok) first no)
      | .dtype p => pure (.ofDType p (first :: rest))
    parts := parts.insert (.node i) found
  parts[x.root]?

end VeriTile.Triton.DSL
