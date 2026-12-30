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

Questions about one integer expression stand next to each other, because the answer
of one may decide another: `n > 5`, `n > 3` and `n % 2 == 1`.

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

/-- What a family depends on. -/
inductive Question where
  | condition (condition : Condition)
  | dtype (parameter : Lean.Name)
  deriving DecidableEq, Hashable, Repr

namespace Question

/-- The order in every family: first by the expression that a question is about. -/
def compare : Question → Question → Ordering
  | .condition a, .condition b =>
      if a.expr == b.expr then Ord.compare a b else
        let (x, y) := (a.expr.base, b.expr.base)
        ((Ord.compare x y).then (Ord.compare (a.expr != x) (b.expr != y))).then (Ord.compare a.expr b.expr)
  | .condition _, .dtype _ => .lt
  | .dtype _, .condition _ => .gt
  | .dtype p, .dtype q => Ord.compare p q

/-- The facts for the answers, in their order. -/
def answers : Question → List Fact
  | .condition c => [.condition c true, .condition c false]
  | .dtype p => [FloatDType.real, .fp32, .fp16, .bf16, .f8e4, .f8e5].map (.dtype p)

/-- The place among `answers` of the answer that the facts give. -/
def answer (q : Question) (facts : Facts) : Option Nat :=
  match q with
  | .condition c => (facts.answer c).map fun holds => if holds then 0 else 1
  | .dtype p => (facts.dtype p).bind fun d => q.answers.findIdx? (· == .dtype p d)

/-- The questions are about the same expression or its remainders, so facts for one may
answer the other. -/
def related : Question → Question → Bool
  | .condition a, .condition b => a.expr.base == b.expr.base
  | .dtype p, .dtype q => p == q
  | _, _ => false

end Question

/-- A part of a family: one of its results, or one of its questions. -/
inductive Part where
  | result (place : Nat)
  | node (place : Nat)
  deriving DecidableEq, Hashable, Repr

/-- A question with a part for each answer. -/
structure Fork where
  question : Question
  next : Array Part
  deriving BEq, Hashable, Repr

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
  nodes : Array Fork := #[]
  places : Std.HashMap Fork Nat := {}

private abbrev Build (α : Type) := StateM (Store α)

private def addResult (same : α → α → Bool) (a : α) : Build α Part := do
  let s ← get
  match s.results.findIdx? (same a) with
  | some i => return .result i
  | none =>
      set { s with results := s.results.push a }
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

mutual
/-- The part without the questions that `facts` answer. They are about the
expression of `about`. -/
private partial def narrow (about : Question) (facts : Facts) (part : Part) : Build α Part := do
  let some n ← nodeOf? part | return part
  unless n.question.related about do return part
  match n.question.answer facts with
  | some i => narrow about facts (n.next[i]?.getD part)
  | none => ask n.question facts n.next

/-- The question with these parts for its answers, unless it does not matter. No part
has a question that stands before it. -/
private partial def ask (q : Question) (facts : Facts) (next : Array Part) : Build α Part := do
  let next ← (next.zip q.answers.toArray).mapM fun (part, fact) => narrow q (facts ++ [fact]) part
  let first := next[0]?.getD (.result 0)
  if next.all (· == first) then return first
  -- A part with a question about the same expression may do for both answers.
  if let (some second, [yes, no]) := (next[1]?, q.answers) then
    let asks (part : Part) : Build α Bool := do return (← nodeOf? part).any (·.question.related q)
    if (← asks second) && (← narrow q (facts ++ [yes]) second) == first then return second
    if (← asks first) && (← narrow q (facts ++ [no]) first) == second then return first
  addNode ⟨q, next⟩
end

/-- The question with these parts for its answers. The parts may begin with questions
that stand before it. `facts` are the answers so far about the last expression. -/
private partial def choose (q : Question) (next : Array Part) (last : Question := q) (facts : Facts := []) :
    StateT (Std.HashMap (Array Part × Facts) Part) (Build α) Part := do
  let mut top := q
  for part in next do
    if let some n ← nodeOf? (α := α) part then
      if n.question.compare top == .lt then top := n.question
  let facts := if last.related top then facts else []
  if let some done := (← get)[(next, facts)]? then return done
  let found ← if top == q then match q.answer facts with
      | some i => match next[i]? with
          | some part => narrow (α := α) q facts part
          | none => ask (α := α) q facts next
      | none => ask (α := α) q facts next
    else do
      let below (i : Nat) : Build α (Array Part) := next.mapM fun part => do
        let some n ← nodeOf? (α := α) part | return part
        return if n.question == top then n.next[i]?.getD part else part
      match top.answer facts with
      | some i => choose q (← below i) top facts
      | none => do
          let parts ← top.answers.toArray.mapIdxM fun i fact => do choose q (← below i) top (facts ++ [fact])
          ask (α := α) top facts parts
  modify (·.insert (next, facts) found)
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
private partial def copy (same : α → α → Bool) (facts : Facts) (x : Family α) : Build α Part := do
  return (← (go x.root [] none).run {}).1
where
  /-- `own` are the answers so far about the expression of the question `last`. -/
  go (part : Part) (own : Facts) (last : Option Question) : StateT (Std.HashMap (Part × Facts) Part) (Build α) Part := do
    let question? : Option Question := match part with
      | .result _ => none
      | .node i => x.nodes[i]?.map (·.question)
    let own := if question?.any fun q => last.any q.related then own else []
    if let some done := (← get)[(part, own)]? then return done
    let found ← match part with
      | .result i => match x.results[i]? with
          | some a => addResult (α := α) same a
          | none => pure part
      | .node i => match x.nodes[i]? with
          | none => pure part
          | some n => match n.question.answer (facts ++ own) with
              | some k => go (n.next[k]?.getD part) own (some n.question)
              | none => do
                  let next ← (n.next.zip n.question.answers.toArray).mapM fun (part, fact) =>
                    go part (own ++ [fact]) (some n.question)
                  ask (α := α) n.question (facts ++ own) next
    modify (·.insert (part, own) found)
    return found

/-- The part for a whole family. -/
private def addFamily (same : α → α → Bool) (x : Family α) : Build α Part := copy same [] x

/-- `next i` is the family for the answer `i` of the question. -/
def choice [BEq α] (q : Question) (next : List (Family α)) : Family α := build do
  let parts ← next.toArray.mapM (addFamily (· == ·))
  return (← (choose q parts).run {}).1

/-! ### Reading -/

/-- The value where every condition and dtype parameter has the given value. -/
def resolve (holds : Condition → Bool) (dtype : Lean.Name → FloatDType) (x : Family α) : Option α :=
  let answer (q : Question) : Option Nat := match q with
    | .condition c => q.answer [.condition c (holds c)]
    | .dtype p => q.answer [.dtype p (dtype p)]
  -- The path goes to nodes that stand before.
  let root := x.nodes.size.fold (init := x.root) fun k _ part =>
    let i := x.nodes.size - 1 - k
    if part != .node i then part else ((x.nodes[i]?.bind fun n => do n.next[← answer n.question]?)).getD part
  match root with
  | .result i => x.results[i]?
  | .node _ => none

/-- What the table takes: its results and its questions. -/
def size (x : Family α) : Nat := x.results.size + x.nodes.size

/-- Each result with the facts that hold in all its cases. -/
def common (x : Family α) : List (Facts × α) :=
  let meet (a : Facts) : Option Facts → Facts
    | none => a
    | some b => a.filter (b.contains ·)
  -- From the root to the results, each node after all that lead to it.
  let paths := x.nodes.size.fold (init := (Std.HashMap.ofList [(x.root, ([] : Facts))])) fun k _ paths =>
    let i := x.nodes.size - 1 - k
    match x.nodes[i]?, paths[Part.node i]? with
    | some n, some facts => (n.next.zip n.question.answers.toArray).foldl (init := paths) fun paths (part, fact) =>
        paths.insert part (meet (facts ++ [fact]) paths[part]?)
    | _, _ => paths
  x.results.toList.zipIdx.filterMap fun (a, i) => paths[Part.result i]?.map (·, a)

/-- Every path to a result. Their number may be much larger than the table, so this is
for a small one. -/
partial def leaves (x : Family α) : List (Facts × α) := go x.root []
where
  go (part : Part) (facts : Facts) : List (Facts × α) := match part with
    | .result i => (x.results[i]?.map (facts, ·)).toList
    | .node i => match x.nodes[i]? with
        | some n => (n.next.toList.zip n.question.answers).flatMap fun (part, fact) => go part (facts ++ [fact])
        | none => []

/-! ### Rules on families -/

/-- `f` of every result, with what holds there. `f` is called once for each result, with
the facts that all its cases share. `same` says which new results are equal; without
it they are not compared. -/
def bindWith (same : β → β → Bool) (facts : Facts) (x : Family α) (f : Facts → α → Family β) : Family β :=
  let x := build (copy (fun _ _ => false) facts x)
  let results := x.common.map fun (own, a) => f (facts ++ own) a
  match x.nodes.size, results with
  | 0, [only] => only
  | _, _ => build do
      let mut parts : Std.HashMap Part Part := {}
      for (result, i) in results.zipIdx do parts := parts.insert (.result i) (← addFamily same result)
      for (n, i) in x.nodes.zipIdx do
        let part ← (choose n.question (n.next.map fun part => parts.getD part part)).run' {}
        parts := parts.insert (.node i) part
      return parts.getD x.root x.root

/-- Only what the facts leave open, with equal results merged. -/
def restrict [BEq α] (facts : Facts) (x : Family α) : Family α :=
  if x.nodes.isEmpty then x else build (copy (· == ·) facts x)

/-- `bindWith` for results that can be compared. -/
def bind [BEq β] (x : Family α) (f : Facts → α → Family β) (facts : Facts := []) : Family β :=
  (bindWith (· == ·) facts x f).restrict []

def map [BEq β] (f : α → β) (x : Family α) (facts : Facts := []) : Family β :=
  let x := build (copy (fun _ _ => false) facts x)
  restrict [] { x with results := x.results.map f }

def map₂ [BEq γ] (f : α → β → γ) (x : Family α) (y : Family β) (facts : Facts := []) : Family γ :=
  x.bind (fun facts a => y.map (f a) facts) facts

def any (test : α → Bool) (x : Family α) : Bool := x.results.any test
def all (test : α → Bool) (x : Family α) : Bool := x.results.all test

/-- The same table. It is quick, and equal families may have two tables. -/
def sameTable [BEq α] (x y : Family α) : Bool :=
  x.root == y.root && x.results.size == y.results.size && x.nodes == y.nodes &&
    (x.results.zip y.results).all fun (a, b) => a == b

/-- The two have the same result in every case. -/
def same [BEq α] (x y : Family α) (facts : Facts := []) : Bool :=
  sameTable x y || (map₂ (· == ·) x y facts).all id

/-- What holds in every case in which `region` does. -/
def holding (region : Family Bool) : Facts :=
  ((region.restrict []).common.find? (·.2)).elim [] (·.1)

/-! ### The indices of a loop -/

/-- A question of the family reads the index of the loop `index`. -/
def readsIndex (index : Lean.Name) (x : Family α) : Bool := x.nodes.any fun n => match n.question with
  | .condition c => c.expr.readsIndex index
  | .dtype _ => false

/-- The values that the family may have if the index of the loop is any of its
indices, without repetition. -/
def possible [BEq α] (index : Lean.Name) (x : Family α) : Family (List α) :=
  let parts := x.results.zipIdx.foldl (init := ({} : Std.HashMap Part (Family (List α)))) fun parts (a, i) =>
    parts.insert (.result i) (one [a])
  let parts := x.nodes.zipIdx.foldl (init := parts) fun parts (n, i) =>
    let next := n.next.toList.filterMap (parts[·]?)
    let reads : Bool := match n.question with
      | .condition c => c.expr.readsIndex index
      | .dtype _ => false
    parts.insert (.node i) <| if reads then next.foldl (map₂ union) (one []) else choice n.question next
  parts[x.root]?.getD (one [])
where
  union (l m : List α) : List α := l ++ m.filter (!l.contains ·)

/-- The value that a visit of a loop body left, for the visit after it and for the
statements after the loop. There the index has another value, or none.

`after` is what the visit left and `before` what it started from. If no question
of `after` reads the index, it stays. Else its value is one of those that it may
have for some index, or that `before` may have. Which one is a question about
`index.owner.k`, which stands for an index that the DSL does not name. The values
of `before` come first, so repeated visits add values at the end and come to rest. -/
def forgetIndex [BEq α] (index owner : Lean.Name) (before after : Family α) : Family α :=
  if !after.readsIndex index then after else
  (map₂ possible.union (possible index before) (possible index after)).bind fun _ => chain 0
where
  chain (k : Nat) : List α → Family α
    | [] => after
    | [a] => one a
    | a :: rest => choice (.condition (.truth (.index (.num (index ++ owner) k) (.int 0) (.int 0) (.int 1)))) [one a, chain (k + 1) rest]

end Family

/-! ## From rules to families -/

instance {ε α : Type} [BEq ε] [BEq α] : BEq (Except ε α) where
  beq
    | .ok a, .ok b => a == b
    | .error a, .error b => a == b
    | _, _ => false

/-- The result of a rule for every case that `facts` leaves open.

A question with `Role.both` stays a question. One with `Role.expect` has its usual
answer, which the caller of the kernel has to ensure (`Kernel.ConstantsFit`). The
other answer counts only if the usual one gives no result that a program can use, as
`usable` says. `note` adds the usual answers that were taken to a result.

Equal results are not merged here, because a rule may have results that cannot be
compared; `Family.restrict` does it. -/
def Cases.family {ε α : Type} (note : Facts → Except ε α → Except ε α) (facts : Facts) (rule : Cases ε α)
    (usable : α → Bool := fun _ => true) : Family (Except ε α) :=
  go facts [] rule
where
  /-- No result is compared, so none is lost. -/
  choice (q : Question) (next : List (Family (Except ε α))) : Family (Except ε α) :=
    letI : BEq (Except ε α) := ⟨fun _ _ => false⟩
    Family.choice q next
  go (facts taken : Facts) : Cases ε α → Family (Except ε α)
    | .ok a => .one (note taken (.ok a))
    | .error e => .one (note taken (.error e))
    | .ask c role next => match facts.answer c with
        | some b => go facts taken (next b)
        | none =>
            let both (_ : Unit) := choice (.condition c) [go (facts ++ [.condition c true]) taken (next true),
              go (facts ++ [.condition c false]) taken (next false)]
            match role with
            | .both => both ()
            | .expect b =>
                let usual := go (facts ++ [.condition c b]) (taken ++ [.condition c b]) (next b)
                if usual.any (fun | .ok a => usable a | .error _ => false) then usual else both ()
    | .askDType p next => match facts.dtype p with
        | some d => go facts taken (next d)
        | none => choice (.dtype p) ([FloatDType.real, .fp32, .fp16, .bf16, .f8e4, .f8e5].map fun d =>
            go (facts ++ [.dtype p d]) taken (next d))

end VeriTile.Triton.DSL
