import VeriTile.Triton.DSL.Types
import VeriTile.Triton.DSL.Typing.Family
import VeriTile.Triton.DSL.ErrorText
import Lean.Data.NameMap

/-
What the names of a kernel hold while its statements are visited.

Each name has a family of its own (`Typing/Family.lean`). After an `if` on a named
constant the states of the two arms are joined name by name, and the statements
after it are visited once. Errors are a part of the state: each holds in the cases
in which Triton comes to it, and the visit goes on for the others. The kernel is
rejected if every case has an error.

The errors stay in tables of their own, one for each place, until the end. Only
those that ask about the same constants are put together then, so errors that have
nothing to do with each other do not multiply.

What remains expensive: loops around each other, since each is visited at least
twice, and up to thirteen times if the names change from one iteration to the next;
and a set of errors that hang together through many constants in an order that the
tables do not follow. `TypeState.work` measures both. A Python number that has more than `largestNumbers`
values counts as a named constant of its own (`Typing/Walk.lean`).
-/

namespace VeriTile.Triton.DSL
open Types

/-! ## Equality

Two floats are equal here if they have the same bits, so a nan is equal to itself. -/

def PyNum.same : PyNum → PyNum → Bool
  | .bool a, .bool b => a == b
  | .int a, .int b => a == b
  | .float a, .float b => bits a == bits b
  | _, _ => false
where
  bits : PyValue Float → PyExpr
    | .known x => .float x.toBits
    | .unknown e => e

instance : BEq PyNum := ⟨PyNum.same⟩

namespace Types

mutual
def TTy.same : TTy → TTy → Bool
  | .tensor a, .tensor b | .ptr a, .ptr b | .blockPtr a, .blockPtr b | .descriptor a, .descriptor b
  | .dtype a, .dtype b => a == b
  | .py a, .py b => a == b
  | .none, .none => true
  | .string a, .string b => a == b
  | .tuple as, .tuple bs => TTy.sameAll as bs
  | _, _ => false
def TTy.sameAll : List TTy → List TTy → Bool
  | [], [] => true
  | a :: as, b :: bs => TTy.same a b && TTy.sameAll as bs
  | _, _ => false
end

instance : BEq TTy := ⟨TTy.same⟩
deriving instance BEq for Held, Reject

mutual
/-- Equal types have equal numbers. -/
def TTy.number : TTy → UInt64
  | .tensor e => mixHash 1 (elem e)
  | .ptr e => mixHash 2 (elem e)
  | .blockPtr e => mixHash 3 (elem e)
  | .descriptor e => mixHash 4 (elem e)
  | .dtype e => mixHash 5 (elem e)
  | .py n => mixHash 6 (hash n.expr)
  | .none => 7
  | .string _ => 8
  | .tuple parts => mixHash 9 (TTy.numbers parts)
where elem (e : Elem) : UInt64 := hash e.name
def TTy.numbers : List TTy → UInt64
  | [] => 0
  | t :: rest => mixHash t.number (TTy.numbers rest)
end

instance : Distinct TTy := ⟨TTy.number⟩

mutual
/-- The type with `value` for the index `index`. -/
def TTy.replaceIndex (index : Lean.Name) (value : PyExpr) : TTy → TTy
  | .py (.bool (.unknown e)) => .py (.bool (.unknown (e.replaceIndex index value)))
  | .py (.int (.unknown e)) => .py (.int (.unknown (e.replaceIndex index value)))
  | .py (.float (.unknown e)) => .py (.float (.unknown (e.replaceIndex index value)))
  | .string (.unknown e) => .string (.unknown (e.replaceIndex index value))
  | .tuple parts => .tuple (TTy.replaceIndices index value parts)
  | t => t
def TTy.replaceIndices (index : Lean.Name) (value : PyExpr) : List TTy → List TTy
  | [] => []
  | t :: rest => t.replaceIndex index value :: TTy.replaceIndices index value rest
end

end Types

/-! ## Errors and rules -/

/-- An error of the kernel, and the syntax to which it belongs. -/
structure Failure where
  error : Reject
  place : Lean.Syntax
  /-- The name that has no value, if this is the error. -/
  unbound : Option Lean.Name := none
  /-- The lowered statement has no value for these cases itself: a false `tl.static_assert`
  that every run of the kernel comes to. -/
  stated : Bool := false

instance : BEq Failure := ⟨fun a b => a.error == b.error && a.place.getRange? == b.place.getRange? && a.stated == b.stated⟩

instance : Distinct Failure :=
  ⟨fun f => mixHash (hash (f.place.getPos?.map (·.byteIdx))) (mixHash (hash f.error.subject) (hash f.error.when))⟩

/-- A result for every case, or an error. -/
abbrev Result (α : Type) := Family (Except Failure α)

/-! ## Values

Beside its type, a value has two things that a later statement may ask for: which
value it is, and what the backend cannot compute in it. A tuple has them for each
of its parts. -/

/-- The assignment, join or argument that made a value. A loop makes a new one in every
visit, so an assignment takes the name of its value away from all others
(`TypeState.assign`). -/
structure Source where
  place : Nat
  name : Lean.Name
  deriving BEq, DecidableEq, Repr

inductive Trace where
  /-- Two values with one source are the same. `limit` is an operation of the backend that
  does not exist and on which the value depends. Triton removes the operation if the
  value reaches no write to memory and no other effect. -/
  | one (source : Option Source := none) (limit : Option Failure := none)
  | parts (all : List Trace)

namespace Trace

mutual
/-- All parts, from left to right. -/
def all : Trace → List (Option Source × Option Failure)
  | .one source limit => [(source, limit)]
  | .parts ts => allOf ts
def allOf : List Trace → List (Option Source × Option Failure)
  | [] => []
  | t :: rest => t.all ++ allOf rest
end

mutual
def map (f : Option Source → Option Failure → Option Source × Option Failure) : Trace → Trace
  | .one source limit => let (source, limit) := f source limit; .one source limit
  | .parts ts => .parts (mapAll f ts)
def mapAll (f : Option Source → Option Failure → Option Source × Option Failure) : List Trace → List Trace
  | [] => []
  | t :: rest => t.map f :: mapAll f rest
end

mutual
def same : Trace → Trace → Bool
  | .one a l, .one b m => a == b && l == m
  | .parts as, .parts bs => sameAll as bs
  | _, _ => false
def sameAll : List Trace → List Trace → Bool
  | [], [] => true
  | a :: as, b :: bs => a.same b && sameAll as bs
  | _, _ => false
end

instance : BEq Trace := ⟨same⟩

instance : Distinct Trace :=
  ⟨fun t => t.all.foldl (init := 0) fun all (source, limit) =>
    mixHash all (mixHash (hash (source.map fun source => (source.place, source.name))) (Distinct.number limit))⟩

mutual
/-- The trace of a value of this type that `source` makes. A part that was a value
before stays that value. -/
def fill (source : Source) : TTy → Trace → Trace
  | .tuple types, .parts ts => .parts (fillAll source 0 types ts)
  | .tuple types, .one _ limit => .parts (fillAll source 0 types (types.map fun _ => .one none limit))
  | _, .one none limit => .one (some source) limit
  | _, t => t
def fillAll (source : Source) (i : Nat) : List TTy → List Trace → List Trace
  | type :: types, t :: ts => fill { source with name := .num source.name i } type t :: fillAll source (i + 1) types ts
  | _, _ => []
end

/-- The first limit of any part. -/
def limit? (t : Trace) : Option Failure := t.all.findSome? (·.2)

/-- Every part depends on `limit` too. -/
def limited (t : Trace) (limit : Option Failure) : Trace :=
  if limit.isNone then t else t.map fun source old => (source, old.or limit)

def part (t : Trace) (i : Nat) : Trace := match t with
  | .parts ts => ts[i]?.getD (.one none t.limit?)
  | .one _ limit => .one none limit

/-- The parts have the same values. -/
def identical (a b : Trace) : Bool :=
  let (a, b) := (a.all.map (·.1), b.all.map (·.1))
  a == b && a.all (·.isSome)

end Trace

/-- A type with the trace of the value. -/
structure Typed where
  type : TTy
  trace : Trace := .one
  folded : TensorConst := .runtime
  deriving BEq

instance : HasType Typed := ⟨Typed.type⟩

def Typed.constant (x : Typed) : TensorConst := .ofValue x.type x.folded

instance : Distinct TensorConst := ⟨number⟩ where
  number : TensorConst → UInt64
    | .runtime => 0
    | .integer n tests => mixHash (mixHash 1 (hash n.expr)) (hash tests)
    | .throughFloat => 2
    | .cons x xs => mixHash (number x) (number xs)
    | .guarded i a b => mixHash (hash i) (mixHash (number a) (number b))

instance : Distinct Typed := ⟨fun x => mixHash (mixHash x.type.number (Distinct.number x.trace)) (Distinct.number x.folded)⟩

/-! ## Rules at work -/

/-- Rules at work on families. The context has what holds and the syntax to which
an error belongs. A result has the first limit of the backend among the operations
and operands that it needs. Equal results are merged by `Typing.run` only, so an
action takes one operation, never a row of statements. -/
def Typing (α : Type) := Facts → Lean.Syntax → Result (α × Option Failure)

namespace Typing

private def bindResult {α β : Type} (facts : Facts) (x : Result α) (f : Facts → α → Result β) : Result β :=
  x.bindWith none facts fun facts => fun
    | .ok a => f facts a
    | .error e => .one (.error e)

instance : Monad Typing where
  pure a := fun _ _ => .one (.ok (a, none))
  bind x f := fun facts place => bindResult facts (x facts place) fun facts (a, limit) =>
    let y := f a facts place
    if limit.isNone then y else
      { y with results := y.results.map fun | .ok (b, other) => .ok (b, limit.or other) | .error e => .error e }

instance : MonadLift Rule Typing where
  monadLift {α} rule := fun facts place =>
    let given : Family (Except Reject (α × Option Reject)) := (rule.run none).family (fun taken => fun
      | .ok (a, limit) => .ok (a, limit.map fun r => { r with when := taken ++ r.when })
      | .error r => .error { r with when := taken ++ r.when }) facts (·.2.isNone)
    { given with results := given.results.map fun
        | .ok (a, limit) => .ok (a, limit.map fun error => { error, place })
        | .error error => .error { error, place } }

/-- A result that is computed already. -/
def result {α} (x : Result α) : Typing α := fun facts _ => bindResult facts x fun _ a => .one (.ok (a, none))

def family {α} (x : Family α) : Typing α := fun facts _ => x.bindWith none facts fun _ a => .one (.ok (a, none))

/-- What a part of the operation gave. The rules of `Types` for `and`, `or` and
`... if ... else ...` take a function that types an operand. The caller has typed
the operands before, each once, and gives this function. The operand may be left out
of the result. -/
def typed (x : Result Typed) : Typing Typed := result x

/-- The type of an operand that the result depends on. -/
def of (x : Result Typed) : Typing TTy := fun facts _ =>
  bindResult facts x fun _ a => .one (.ok (a.type, a.trace.limit?))

/-- The result depends on this too. -/
def needs (limit : Option Failure) : Typing Unit := fun _ _ => .one (.ok ((), limit))

/-- The results, with the limit of each. -/
def runLimited {α} [Distinct α] (action : Typing α) (facts : Facts) (place : Lean.Syntax) : Result (α × Option Failure) :=
  (action facts place).restrict facts

/-- For an action whose limit does not matter. -/
def run {α} [Distinct α] (action : Typing α) (facts : Facts) (place : Lean.Syntax) : Result α :=
  (action facts place).map (facts := facts) fun | .ok (a, _) => .ok a | .error e => .error e

/-- The value of an expression. -/
def value (action : Typing TTy) (facts : Facts) (place : Lean.Syntax) : Result Typed :=
  (action facts place).map (facts := facts) fun
    | .ok (type, limit) => .ok { type, trace := .one none limit }
    | .error e => .error e

/-- The value of an expression that may be an operand as it stands. -/
def valueTyped (action : Typing Typed) (facts : Facts) (place : Lean.Syntax) : Result Typed :=
  (action facts place).map (facts := facts) fun
    | .ok (x, limit) => .ok { x with trace := x.trace.limited limit }
    | .error e => .error e

/-- An action that Triton does not remove, such as a write to memory: a limit is an
error. -/
def effect {α} (action : Typing α) : Typing α := fun facts place =>
  let x := action facts place
  { x with results := x.results.map fun
      | .ok (_, some limit) => .error limit
      | r => r }

end Typing

/-! ## States -/

/-- What a name holds. -/
inductive Slot where
  | unbound
  | held (value : Held) (trace : Trace := .one)
  /-- The index of a `for` loop over `range` that is finished. Triton compiles a
  read of it, and the value is not defined. -/
  | finishedIndex (type : Elem)
  deriving BEq

instance : Distinct Slot := ⟨fun
  | .unbound => 0
  | .held value trace => mixHash (mixHash value.type.number (Distinct.number trace)) (Distinct.number value.folded)
  | .finishedIndex type => TTy.number (.tensor type)⟩

namespace Slot

def held? : Slot → Option Held
  | .unbound => none
  | .held value _ => some value
  | .finishedIndex type => some { type := .tensor type }

def folded : Slot → TensorConst
  | .held h _ => .ofValue h.type h.folded.common
  | _ => .runtime

private def inArm (test : Option Nat) (truth : Bool) (slot : Slot) : Slot :=
  match test, slot with
  | some i, .held h trace => .held { h with folded := h.folded.inArm i truth } trace
  | _, _ => slot

def trace : Slot → Trace
  | .held _ trace => trace
  | _ => .one

def limited (s : Slot) (limit : Option Failure) : Slot := match s with
  | .held h trace => .held h (trace.limited limit)
  | s => s

/-- The value without the names of its parts. -/
private def withoutSources : Slot → Slot
  | .held h trace => .held h (trace.map fun _ limit => (none, limit))
  | s => s

def filled (source : Source) : Slot → Slot
  | .held h trace => .held h (trace.fill source h.type)
  | s => s

/-- Results that differ only in which value they are count as one new value, so the
table does not grow with every arm that assigns a value of the same type. -/
def settle (source : Source) (x : Family Slot) : Family Slot :=
  if x.nodes.isEmpty then x else
  -- Every kind of result without its source, with the place of the first of its kind and
  -- whether all of that kind are equal.
  let kinds := x.results.zipIdx.foldl (init := ({} : Std.HashMap UInt64 (List (Slot × Nat × Slot × Bool)))) fun kinds (s, i) =>
    let plain := withoutSources s
    kinds.alter (Distinct.number plain) fun known =>
      let known := known.getD []
      if known.any (·.1 == plain) then
        some (known.map fun (kind, first, one, equal) => (kind, first, one, equal && (kind != plain || one == s)))
      else some ((plain, i, s, true) :: known)
  let results := x.results.map fun s =>
    let plain := withoutSources s
    match ((kinds[Distinct.number plain]?).getD []).find? (·.1 == plain) with
    | some (_, first, _, false) => filled { source with name := .num source.name first } plain
    | _ => s
  Family.restrict [] { x with results }

end Slot

/-- What an assignment gives a name. The value has the limits of the action. -/
def Typing.slot (action : Typing Slot) (facts : Facts) (place : Lean.Syntax) : Result Slot :=
  (action facts place).map (facts := facts) fun
    | .ok (slot, limit) => .ok (slot.limited limit)
    | .error e => .error e

/-- What a part of a kernel does with a name. -/
inductive Write where
  | kept
  /-- It is the index of a `tl.static_range` or defined with the annotation
  `tl.constexpr`. Triton does not count it among the names that an arm of an `if` assigns. -/
  | outside
  | assigned
  deriving BEq, DecidableEq, Repr

/-- An error in some cases. -/
abbrev Failures := Family (Option Failure)

/-- A part of the kernel that Triton may leave out: the arm of an `if`, by the place of its
condition, or the body of a loop. The iterations that a pass wrote out have the same places. -/
structure Visited where
  start : Nat
  stop : Nat
  part : Nat
  deriving BEq, Hashable

/-- The cases in which Triton visits a part: those of `region` in which `facts` hold. -/
structure Visit where
  facts : Facts
  region : Family Bool
  /-- For a `tl.static_assert` that the lowering may not write: the cases in which it fails. -/
  fails : Option (Family Bool) := none

instance : BEq Visit := ⟨fun a b => a.facts == b.facts && a.region.sameTable b.region && match a.fails, b.fails with
  | some x, some y => x.sameTable y
  | none, none => true
  | _, _ => false⟩

/-- `none` for syntax without a place. -/
def Visited.of? (place : Lean.Syntax) (part : Nat) : Option Visited :=
  place.getRange?.map fun range => { start := range.start.byteIdx, stop := range.stop.byteIdx, part }

/-- The numbers of the parts. -/
def Visited.arm (truth : Bool) : Nat := if truth then 0 else 1
def Visited.loop : Nat := 2
def Visited.loopBody : Nat := 3
/-- A `tl.static_assert` that the condition of the kernel has, and that has no term. -/
def Visited.implied : Nat := 4
/-- One that stays in the kernel. -/
def Visited.asserted : Nat := 5
/-- The condition of an `if` with an error. -/
def Visited.failed : Nat := 6

/-- Triton comes to the `if` with this test in some of the cases, and takes this arm in none of them. If the test has
an error in one of them, the arms stay. -/
def Visited.leavesArm (visited : Std.HashSet Visited) (test : Lean.Syntax) (truth : Bool) : Bool :=
  let sees (truth : Bool) : Bool := (Visited.of? test (Visited.arm truth)).all visited.contains
  sees (!truth) && !sees truth && !(Visited.of? test Visited.failed).any visited.contains

/-- Triton comes to the `tl.static_range` loop in some of the cases, and the loop has no iteration in any of them. -/
def Visited.leavesBody (visited : Std.HashSet Visited) (loop : Lean.Syntax) : Bool :=
  let sees (part : Nat) : Bool := (Visited.of? loop part).all visited.contains
  sees Visited.loop && !sees Visited.loopBody

/-- What the names hold at the start of a suite: an arm of an `if`, or the body of a loop. -/
structure Start where
  /-- `Visited.arm` or `Visited.loopBody`. -/
  part : Nat
  facts : Facts
  names : Lean.NameMap (Family Slot)
  control : Failures
  returned : Bool
  inLoop : Bool
  optional : Bool
  depth : Nat

structure TypeState where
  /-- A name that is not here is not bound. -/
  names : Lean.NameMap (Family Slot) := {}
  /-- What was done to the names since the start of the arm or the loop body. -/
  written : Lean.NameMap (Family Write) := {}
  /-- The errors in the order in which Triton comes to them. -/
  failures : List Failures := []
  /-- A limit of a value that decides whether the next statement runs. -/
  control : Failures := .one none
  /-- A `return` was visited. -/
  returned : Bool := false
  /-- The parts of the kernel that Triton visits, if these are of interest. -/
  visits : Option (Std.HashMap Visited (List Visit)) := none
  /-- The starts of the suites of one statement, if these are of interest (`Walk.Context.starts`). The
  body of a loop has one for each visit that counts. -/
  starts : List Start := []
  /-- The size of all tables that the visits so far made, also those of visits that found nothing. -/
  work : Nat := 0

private def placeOf (stx : Lean.Syntax) : Nat := (stx.getPos?.map (·.byteIdx)).getD 0

namespace TypeState

def slot (s : TypeState) (name : Lean.Name) : Family Slot := (s.names.find? name).getD (.one .unbound)
def write (s : TypeState) (name : Lean.Name) : Family Write := (s.written.find? name).getD (.one .kept)

private def keys (maps : List TypeState) : List Lean.Name :=
  (maps.foldl (init := ({} : Lean.NameSet)) fun all s =>
    s.written.foldl (fun all name _ => all.insert name) (s.names.foldl (fun all name _ => all.insert name) all)).toList

private def writtenKeys (maps : List TypeState) : List Lean.Name := keys (maps.map fun s => { s with names := {} })

/-- The next statement begins with the same in both states, whatever errors there are before it. -/
def sameNames (s t : TypeState) : Bool :=
  s.returned == t.returned && s.control.same t.control && (keys [s, t]).all fun name =>
    (s.slot name).same (t.slot name) && (s.write name).same (t.write name)

/-- The errors of `s` that `before` does not have. -/
private def newFailures (before s : TypeState) : List Failures := s.failures.filter fun x => !before.failures.any (·.sameTable x)

/-- The two states say the same of every name, and have the same errors. -/
def same (s t : TypeState) : Bool :=
  -- Two tables with different errors are different.
  let mayBeSame (x y : Failures) : Bool := x.results.all y.results.contains && y.results.all x.results.contains
  let within (a b : TypeState) := (newFailures b a).all fun x => b.failures.any fun y => mayBeSame x y && y.same x
  within s t && within t s && s.sameNames t

/-- A table of this size was made. -/
private def spend (s : TypeState) (size : Nat) : TypeState := { s with work := s.work + size }

private def addFailures (s : TypeState) (failures : List Failures) : TypeState :=
  failures.foldl (init := s) fun s failure =>
    if failure.all (·.isNone) || s.failures.any (·.sameTable failure) then s
    else { s with failures := s.failures ++ [failure] }

/-- One of the tables of `failing` says that each case of `region` has no value. -/
private def excludes (failing : List (Family Bool)) (facts : Facts) (region : Family Bool) : Bool :=
  -- A table about other constants says nothing of the region.
  let asked := region.nodes.toList.map (·.question) ++ facts.filterMap fun
    | .condition (.between e ..) _ => some (.integer e)
    | .condition c _ => some (.condition c)
    | .dtype p _ => some (.dtype p)
    | .mixed _ | .allAnswers => none
  let mayHold (failing : Family Bool) : Bool :=
    failing.nodes.isEmpty || failing.nodes.any fun n => asked.any n.question.related
  !region.any id || failing.any fun failing =>
    mayHold failing && (Family.map₂ (fun visited fails => !visited || fails) region failing facts).all id

private def see (s : TypeState) (part : Visited) (visits : List Visit) : TypeState :=
  { s with visits := s.visits.map (·.alter part fun known => some (visits.foldl (fun known visit =>
      if known.contains visit then known else visit :: known) (known.getD []))) }

/-- Triton visits the part `part` of the statement at `place` in the cases of `region`. -/
def visit (s : TypeState) (facts : Facts) (place : Lean.Syntax) (part : Nat) (region : Family Bool := .one true)
    (fails : Option (Family Bool) := none) : TypeState :=
  match Visited.of? place part with
  | some part => s.see part [{ facts, region, fails }]
  | none => s

/-- What `more` visited too, and the work for it. `more` began with the work of `s`. -/
private def alsoVisited (s more : TypeState) : TypeState :=
  (more.visits.getD {}).fold (·.see · ·) { s with work := max s.work more.work, starts := s.starts ++ more.starts }

/-- The parts of the kernel that Triton visits outside the cases of `failing`, in which the kernel has no value. -/
def visitedOutside (s : TypeState) (failing : List (Family Bool)) : Std.HashSet Visited :=
  (s.visits.getD {}).fold (init := {}) fun all part visits =>
    let visits := visits.filter fun visit => !excludes failing visit.facts visit.region
    let (implied, others) := visits.partition fun visit => visit.fails.any (excludes failing visit.facts)
    let all := if implied.isEmpty then all else all.insert { part with part := Visited.implied }
    if others.isEmpty then all else all.insert part

/-- The error counts where `facts` hold. -/
def fail (s : TypeState) (facts : Facts) (failure : Failures) : TypeState := s.addFailures [failure.restrict facts]

def set (s : TypeState) (name : Lean.Name) (value : Family Slot) (write : Family Write := .one .assigned) : TypeState :=
  { s.spend value.size with names := s.names.insert name value, written := s.written.insert name write }

/-- The errors of `value` count. -/
def check {α} (s : TypeState) (facts : Facts) (value : Result α) : TypeState :=
  (s.spend value.size).fail facts <| value.map (facts := facts) fun
    | .ok _ => none
    | .error e => some e

/-- `action` runs when the kernel does. A limit of what it takes, or of what decides
whether it runs, is an error. -/
def perform (s : TypeState) (facts : Facts) (place : Lean.Syntax) (action : Typing Unit) : TypeState :=
  s.check facts <| Typing.run (facts := facts) (place := place) <| Typing.effect do
    action
    Typing.needs (← Typing.family s.control)

/-- `name = value`, where `value` is what the rule for the assignment gave. In the
cases with an error the name keeps its value, which nobody reads. -/
def assign (s : TypeState) (facts : Facts) (place : Lean.Syntax) (name : Lean.Name) (value : Result Slot) : TypeState :=
  let source : Source := { place := placeOf place, name }
  let slot := value.bind (facts := facts) fun facts => fun
    | .ok slot => .one (slot.filled source)
    | .error _ => (s.slot name).restrict facts
  -- A value that an earlier visit of this statement made is another one.
  let isOld (other : Option Source) : Bool := other.any fun other => other.place == source.place && name.isPrefixOf other.name
  let names := s.names.foldl (init := s.names) fun names other held =>
    if other != name && held.any fun slot => slot.trace.all.any (isOld ·.1) then
      names.insert other (held.map fun
        | .held h trace => .held h (trace.map fun source limit => (if isOld source then none else source, limit))
        | s => s)
    else names
  ({ s with names }.set name slot).check facts value

/-- One state for all cases of the family. -/
def combine (states : Family TypeState) (facts : Facts) (place : Lean.Syntax) : TypeState :=
  let all := states.results.toList
  match states.only? with
  | some s => s
  | none =>
  let each {α} [Distinct α] (part : TypeState → Family α) : Family α :=
    match all with
    | first :: rest => if rest.all fun s => (part s).sameTable (part first) then (part first).restrict facts
        else states.bind (facts := facts) fun facts s => (part s).restrict facts
    | [] => states.bind (facts := facts) fun facts s => (part s).restrict facts
  let failures := (all.flatMap (·.failures)).foldl (init := []) fun found (failure : Failures) =>
    if found.any (·.sameTable failure) then found else found ++ [failure]
  let start : TypeState := { control := each (·.control), returned := all.any (·.returned), visits := (all.head?.map (·.visits)).getD none }
  let start := all.foldl alsoVisited start
  let start := start.addFailures <| failures.map fun failure =>
    each fun s => if s.failures.any (·.sameTable failure) then failure else .one none
  (keys all).foldl (init := start) fun s name =>
    s.set name (Slot.settle { place := placeOf place, name } (each (·.slot name))) (each (·.write name))

/-! ## The error of a kernel -/

/-- The error where `facts` hold. A fact about an index says nothing to the reader of
the message. -/
private def _root_.VeriTile.Triton.DSL.Failure.under (f : Failure) (facts : Facts) : Failure :=
  { f with error := { f.error with when := (facts.and f.error.when).filter fun
      | .condition c _ | .mixed c => !c.expr.hasIndex
      | .dtype .. => true
      | .allAnswers => false } }

/-- The tables that ask about the same expressions, put together. -/
private def groups (tables : List Failures) : List (List (Nat × Failures)) :=
  let add (all : List (List Question × List (Nat × Failures))) (entry : Failures × Nat) :=
    let (table, i) := entry
    let questions := table.nodes.toList.map (·.question)
    let (with_, without) := all.partition fun (asked, _) => asked.any fun q => questions.any q.related
    ((with_.flatMap (·.1) ++ questions).eraseDups, with_.flatMap (·.2) ++ [(i, table)]) :: without
  let all := (tables.zipIdx.foldl add []).map fun (_, tables) => tables.mergeSort fun a b => a.1 ≤ b.1
  all.mergeSort fun a b => (a.head?.map (·.1)).getD 0 ≤ (b.head?.map (·.1)).getD 0

/-- The first error of each case, with the number of its table, for each group of tables. `none` if the
tables of the walk and those made here take more than `limit`. -/
def firstErrorsWithin? (limit : Option Nat) (s : TypeState) (facts : Facts := []) : Option (List (Family (Option (Nat × Failure)))) := do
  let within (work : Nat) : Bool := limit.all (work ≤ ·)
  let mut work := s.work
  unless within work do none
  let mut found := #[]
  for tables in groups s.failures do
    let mut all : Family (Option (Nat × Failure)) := .one none
    for (i, table) in tables do
      unless all.any (·.isNone) do break
      all := all.bind (facts := facts) fun facts => fun
        | some first => .one (some first)
        | none => (table.map fun failure => failure.map (i, ·)).restrict facts
      work := work + all.size
      unless within work do none
    found := found.push all
  return found.toList

def firstErrors (s : TypeState) (facts : Facts := []) : List (Family (Option (Nat × Failure))) :=
  (s.firstErrorsWithin? none facts).getD []

/-- Why no case of the kernel is accepted, `none` if a case is. Two tables that ask
about different constants have a case without an error together if each has one. `errors` are
the first errors of the kernel, which its other readers need too. -/
def rejection? (s : TypeState) (facts : Facts := []) (errors := s.firstErrors facts) : Option Failure :=
  errors.findSome? fun first => do
    let failures ← ((first.restrict facts).common.mapM fun (own, failure) => failure.map fun (i, f) =>
      (i, f.under (facts.and own)))
    let failures := failures.mergeSort fun a b => a.1 ≤ b.1
    let (_, first) :: rest := failures | none
    return { first with error := rest.foldl (fun error (_, f) => error.or f.error) first.error }

/-- The cases in which Triton rejects the kernel, for one group of errors. An error that is a
limit of the DSL says nothing about Triton. -/
structure Rejected where
  all : Family Bool
  /-- Those in which the lowered statement does not have the error itself. -/
  unstated : Family Bool
  /-- Tables that have the same cases together. They are smaller than `all`, as an error asks
  about few constants. -/
  parts : List (Family Bool)
  /-- The reads of names without a value among them. -/
  unbound : List (Lean.Name × Family Bool)

def rejectedCases (s : TypeState) (errors := s.firstErrors) : List Rejected :=
  ((groups s.failures).zip errors).map fun (tables, first) =>
    let cases (counts : Failure → Bool) : Family Bool := first.map (·.any (counts ·.2))
    let isTritons (f : Failure) : Bool := f.error.kind != .unsupported
    let all := cases isTritons
    -- After a limit of the DSL a name may have no value because of it.
    let limited := (cases (!isTritons ·)).any id
    let add : Family Bool × List (Family Bool) → Nat × Family (Option Failure) → Family Bool × List (Family Bool) :=
      fun (seen, parts) (_, table) =>
        let fails := table.map (·.any fun f => isTritons f && (f.unbound.isNone || !limited))
        if (Family.map₂ (fun seen fails => fails && !seen) seen fails).any id then
          (Family.map₂ (· || ·) seen fails, fails :: parts)
        else (seen, parts)
    let parts := (tables.foldl add (.one Bool.false, [])).2.reverse
    let parts := if limited then parts ++ [cases fun f => isTritons f && f.unbound.isSome] else parts
    let names := (first.results.toList.filterMap (·.bind (·.2.unbound))).eraseDups
    { all, unstated := cases fun f => isTritons f && !f.stated, parts
      unbound := names.map fun name => (name, cases (·.unbound == some name)) }

/-- The reads of a name without a value, also where only some constants lead to them. After
an error a name has no value either, so only the first error of a case counts. A name that
the kernel never assigns has no value for any constant, and the result does not name it
in `unbound`. -/
def unboundReads (s : TypeState) (errors := s.firstErrors) : List Failure :=
  errors.flatMap fun first => first.common.filterMap fun (own, failure) =>
    failure.bind fun (_, f) => f.unbound.map fun name =>
      if s.names.contains name then f.under own else { f with unbound := none }

/-! ## Branches -/

/-- What Triton visits of an `if`. -/
private inductive Route where
  | arm (truth : Bool)
  /-- The kernel has both arms, and a value with this limit chooses one. -/
  | both (limit : Option Failure)
  | failed (failure : Failure)
  deriving BEq

/-- A repeated runtime test refines only the constant information. -/
private def enterArm (s : TypeState) (test : Option Nat) (truth : Bool) : TypeState :=
  match test with
  | none => s
  | some _ =>
    { s with names := s.names.foldl (fun m n v => m.insert n (v.map (Slot.inArm test truth))) s.names }

/-- An `if` (G 928-957). `test` is the condition. `arm true` visits the
body and `arm false` the `else` part. Each is visited once at most, from the state
before the `if`, with the facts that hold in all cases in which Triton visits it. The
first argument of `arm` says whether the kernel may have both arms. `stops` is the error of
a kernel that has both. -/
def visitIf (before : TypeState) (facts : Facts) (place : Lean.Syntax) (test : Result Typed)
    (arm : Bool → Bool → Facts → TypeState → TypeState) (stops : Option Failure := none)
    (repeated : Option Nat := none) : TypeState :=
  let decided : Typing Route := do
    let test ← Typing.typed test
    match ← condition test.type with
    | .constant truth => return .arm (← decides truth)
    | .runtime _ => return .both test.trace.limit?
  let route : Family Route := (decided.runLimited facts place).map (facts := facts) fun
    | .ok (.both limit, other) => .both (limit.or other)
    | .ok (route, _) => route
    | .error e => .failed e
  let visits (truth : Bool) : Route → Bool
    | .arm t => t == truth
    | .both _ => true
    | .failed _ => false
  let atBoth (s : TypeState) : Failures := route.bind (facts := facts) fun facts => fun
    | .both limit => (s.control.map (·.or limit)).restrict facts
    | _ => s.control.restrict facts
  let control := atBoth before
  let visit (truth : Bool) (work : Nat) : TypeState :=
    let region := route.map (visits truth) facts
    let start := { before.enterArm repeated truth with written := {}, failures := [], returned := false, control, work }
    if !region.any id then start
    else arm (route.any (· matches .both _)) truth (facts.and region.holding) (start.visit facts place (Visited.arm truth) region)
  let yes := visit true before.work
  let no := visit false yes.work
  let names := writtenKeys [yes, no]
  -- What the rule for two arms that are both in the kernel says of a name.
  let joined (name : Lean.Name) (limit : Option Failure) (facts : Facts) : Result (Slot × Write) :=
    Typing.run (facts := facts) (place := place) do
      let (first, second) := (← Typing.family (yes.write name), ← Typing.family (no.write name))
      let old ← Typing.family (before.slot name)
      if first == .kept && second == .kept then return (old, .kept)
      -- An index or a constexpr that is new in an arm ends with it.
      let keeps (write : Write) : Bool := write == .kept || (write == .outside && old == .unbound)
      let left ← if keeps first then pure (old.inArm repeated true) else Typing.family (yes.slot name)
      let right ← if keeps second then pure (old.inArm repeated false) else Typing.family (no.slot name)
      let assigned (write : Write) (slot : Slot) : Option TTy := if keeps write then none else slot.held?.map (·.type)
      let new ← joinBranches (ErrorText.variableText name) old.held? (assigned first left) (assigned second right)
        (left.trace.identical right.trace)
      let limit := (left.trace.limit?.or right.trace.limit?).or limit
      return match new, old with
        | none, _ => (.unbound, .assigned)
        | some held, .held { type := .py _, .. } _ => (if some held == old.held? then old else .held held, .assigned)
        | some held, _ => (Slot.filled { place := placeOf place, name } (.held { held with folded := .joinAt repeated left.folded right.folded } (.one none limit)), .assigned)
  let later (name : Lean.Name) (new : Family Write) : Family Write :=
    Family.map₂ (fun old new => if new == .kept then old else new) (before.write name) new facts
  let join (state : TypeState) (name : Lean.Name) : TypeState :=
    let result : Result (Slot × Write) := route.bind (facts := facts) fun facts => fun
      | .arm truth =>
          let s := if truth then yes else no
          Family.map₂ (fun slot write => .ok (slot, write)) (s.slot name) (s.write name) facts
      | .both limit => joined name limit facts
      | .failed _ => (before.slot name).map (fun slot => .ok (slot, .kept)) facts
    let part {α} [Distinct α] (f : Slot × Write → α) (other : α) : Family α := result.map (facts := facts) fun
      | .ok x => f x
      | .error _ => other
    let slot := Slot.settle { place := placeOf place, name } (part (·.1) .unbound)
    (state.set name slot (later name (part (·.2) .assigned))).check facts result
  -- An error of an arm counts where Triton visits the arm.
  let ofArm (truth : Bool) (s : TypeState) : List Failures :=
    if route.all (visits truth) then s.failures else s.failures.map fun failure =>
      route.bind (facts := facts) fun facts r => if visits truth r then failure.restrict facts else .one none
  let failed := route.map (facts := facts) fun | .failed e => some e | .both _ => stops | .arm _ => none
  let returned := yes.returned || no.returned
  let state := ((before.addFailures (failed :: ofArm true yes ++ ofArm false no)).alsoVisited yes).alsoVisited no
  let state := state.visit facts place Visited.failed (route.map (· matches .failed _) facts)
  let state := { state with
    returned := before.returned || returned
    -- The statements after a `return` in an arm run only if the other arm was taken.
    control := if returned then atBoth before else before.control }
  names.foldl join state

/-! ## Loops that are in the kernel -/

/-- A `for` loop over `range` with its index and the type of the index, or a
`while` loop with its condition (G 453-491, 1077-1085). Triton visits the body from
the state before the loop, and every name keeps its type. A name that the body binds
first is not bound after it. The condition of `while` is typed in the state after it.

The body runs more than once, so a value that it leaves with a limit may be read at
its start. The visit is repeated until no limit is new. -/
def visitLoop (before : TypeState) (facts : Facts) (place : Lean.Syntax)
    (loop : (Lean.Name × Result (Elem × Option Failure)) ⊕ (TypeState → Result Typed))
    (body : TypeState → TypeState) : TypeState :=
  let before := match loop with
    | .inl (name, type) => before.assign facts place name <| type.map (facts := facts) fun
        | .ok (e, _) => .ok (.held { type := .tensor e })
        | .error e => .error e
    | .inr _ => before
  let limitOf (s : TypeState) : Failures := match loop with
    | .inl (_, type) => type.map (facts := facts) fun | .ok (_, limit) => limit | .error _ => none
    | .inr test => (test s).map (facts := facts) fun | .ok x => x.trace.limit? | .error _ => none
  let isIndex (name : Lean.Name) : Bool := match loop with
    | .inl (index, _) => index == name
    | .inr _ => false
  let rec visit (left : Nat) (start : TypeState) : TypeState × TypeState × Failures :=
    let limit := limitOf start
    let control := Family.map₂ (fun (a b : Option Failure) => a.or b) before.control limit facts
    let after := body { start with written := {}, failures := [], control }
    match left with
    | 0 => (start, after, limit)
    | left + 1 =>
        let limits := (writtenKeys [after]).filterMap fun name =>
          if isIndex name || (after.slot name).all (·.trace.limit?.isNone) then none else
          let slot := Family.map₂ (facts := facts) (fun old (new : Option Failure) =>
              if old.trace.limit?.isSome then old else old.limited new) (start.slot name)
            (Family.map₂ (fun slot write => if write == .kept then none else slot.trace.limit?) (after.slot name) (after.write name) facts)
          if slot.same (start.slot name) facts then none else some (name, slot)
        if limits.isEmpty then (start, after, limit)
        else visit left { start with names := limits.foldl (fun names (name, slot) => names.insert name slot) start.names }
  let (start, after, limit) := visit (keys [before]).length before
  let names := (writtenKeys [after]).filter (!isIndex ·)
  let state := names.foldl (init := (before.addFailures after.failures).alsoVisited after) fun state name =>
    let kept : Result Slot := Typing.run (facts := facts) (place := place) do
      let old ← Typing.family (start.slot name)
      if (← Typing.family (after.write name)) == .kept then return old
      let new ← Typing.family (after.slot name)
      let limit := (old.trace.limit?.or new.trace.limit?).or (← Typing.family limit)
      match ← loopCarried (ErrorText.variableText name) old.held? (new.held?.map (·.type)) with
      | some held => return if held.type matches .py _ then old
          else Slot.filled { place := placeOf place, name } (.held { held with folded := .runtime } (.one none limit))
      | none => return .unbound
    let slot := kept.map (facts := facts) fun
      | .ok slot => slot
      | .error _ => .unbound
    let bound := Family.map₂ (fun slot new => slot != Slot.unbound && new != .kept) (before.slot name) (after.write name) facts
    (state.set name slot (Family.map₂ (fun old bound => if bound then .assigned else old) (before.write name) bound facts)).check
      facts kept
  match loop with
  | .inl (name, type) =>
      state.set name (type.map (facts := facts) fun
        | .ok (e, _) => .finishedIndex e
        | .error _ => .unbound)
  | .inr test => state.check facts <| Typing.run (facts := facts) (place := place) do whileCondition (← Typing.of (test state))

/-! ## Loops over `tl.static_range` -/

/-- What a visit of the body of the loop `index` left in `name`, for the next visit (`PyExpr.carried`). -/
def _root_.VeriTile.Triton.DSL.Slot.carried (index name : Lean.Name) (s : Slot) : Slot := match s with
  | .held h trace => match h.type with
      | .py (.int (.unknown e)) => if e.readsItself then .held { h with type := .py (.int (.unknown (e.carried index name))) } trace else s
      | _ => s
  | s => s

/-- The state after a visit that stands for several indices. No family asks for
the index any more (`Family.forgetIndex`). A number that is computed from it is
computed from `last`, which stands for the index of a visit before.

An error may ask for the index. If the visit leaves the names as they were, every later index
has the same errors, and an error holds for the kernel if it does for one of the indices
(`Typing/Required.lean`). Else which index has it is not known. The error of the last index is
about the constants alone. It stands for a number that may be outside int64: that question
has no form with an index, and for a number that grows with the index this is the whole error. In
nested loops the error for the index is left out then (`rests`). -/
def forget (index : Lean.Name) (place : Lean.Syntax) (last : PyExpr) (isNested : Bool) (before after : TypeState) : TypeState :=
  let slot (s : Slot) : Slot := match s with
    | .held h trace =>
        let folded := h.folded.mapExpr (·.replaceIndex index last)
        .held { h with type := h.type.replaceIndex index last, folded } trace
    | s => s
  let start : TypeState := { failures := before.failures, returned := after.returned, visits := after.visits, starts := after.starts, work := after.work
                             control := before.control.forgetIndex index `control after.control }
  let state := (keys [after]).foldl (init := start) fun s name =>
    s.set name (Slot.settle { place := placeOf place, name }
        ((before.slot name).forgetIndex index (name ++ `slot) ((after.slot name).map fun s => (slot s).carried index name)))
      ((before.write name).forgetIndex index (name ++ `write) (after.write name))
  let new := newFailures before after
  if new.isEmpty then state.addFailures after.failures
  else if before.sameNames state then
    after.failures.foldl (init := state) fun state failure =>
      match if failure.asksLargeIndex index then failure.atLastIndex? index else none with
      | some atLast => state.addFailures [if isNested then failure.withoutLargeIndex index else failure, atLast]
      | none => state.addFailures [failure]
  else state.addFailures (after.failures.map fun failure => (Family.one none).forgetIndex index `error failure)

/-- A visit for several indices left the state `after`, and the visits for the next ones find nothing
new: every one of them begins with the same names, so it has the same errors. States without new
errors are the same (`same`). The visits of the first indices, which make the condition of the kernel
shorter, would multiply where loops stand in each other (`isNested`). A number outside int64 counts
there with the first and the last index of each loop only. -/
def rests (index : Lean.Name) (isNested : Bool) (before after : TypeState) : Bool :=
  let new := newFailures before after
  !new.isEmpty && (isNested || new.all (·.asksFarIndex index)) && before.sameNames after

/-- The name of the last index of the loop `index`, for a statement after the loop. Between two
visits of the body the last index is another one in each iteration. -/
def finalIndex (index : Lean.Name) : Lean.Name := .num (index ++ `last) 1

/-- `for name in tl.static_range(...)` (G 1165-1173). `number` tells this loop
from the other loops of the kernel. `body` visits the body for one index; the state
that it takes holds the index, and `reads` says whether it reads it. `isNested`: the loop is in
another one, or has one. -/
def visitStatic (before : TypeState) (facts : Facts) (place : Lean.Syntax) (name : Lean.Name) (number : Nat)
    (indices : Result StaticRange) (body : Facts → TypeState → TypeState) (reads : Bool := true) (isNested : Bool := false) : TypeState :=
  let index := Lean.Name.num name number
  let isInt (type : TTy) (i : PyInt) : Bool := type == .py (.int i)
  let visited (before : TypeState) : Typing TypeState := do
    let range ← Typing.result indices
    let last : PyExpr := .index (.num (index ++ `last) 0) range.start.expr range.stop.expr range.step.expr
    let final : PyExpr := .index (finalIndex index) range.start.expr range.stop.expr range.step.expr
    let bind (s : TypeState) (i : PyInt) : TypeState :=
      s.set name (.one (.held { type := .py (.int i) })) ((s.write name).map fun w => if w == .kept then .outside else w)
    -- What a visit leaves in a name is one value for the next visit. So the states of
    -- two visits are equal if the types are.
    let settled (after : TypeState) : TypeState :=
      let settle (names : Lean.NameMap (Family Slot)) (other : Lean.Name) (write : Family Write) : Lean.NameMap (Family Slot) :=
        if write.results.all (· == Write.kept) then names
        else names.insert other ((after.slot other).map fun slot =>
          (slot.carried index other).withoutSources.filled { place := placeOf place, name := other })
      { after with names := after.written.foldl settle after.names }
    let visit (i : PyInt) (s : TypeState) : Typing TypeState := fun facts _ =>
      let after := settled (body facts ((bind s i).visit facts place Visited.loopBody))
      -- The next visit has another index. After the loop it is the last one.
      let slot := (after.slot name).map fun s => match s with
        | .held h trace => if isInt h.type i then .held { h with type := .py (.int (.unknown last)) } trace else s
        | s => s
      .one (.ok ({ after with names := after.names.insert name slot }, none))
    let after ← staticFor index range visit same before (forget index place last isNested) reads (rests index isNested)
      alsoVisited fun s later => { s with work := later.work }
    let value : PyExpr := match range.count, range.start, range.step with
      | .known count, .known start, .known step => .int (start + (count - 1) * step)
      | _, _, _ => final
    let known (s : Slot) : Slot := match s with
      | .held h trace =>
          let type := if isInt h.type (.unknown last) then .py (.int (match value with | .int n => .known n | e => .unknown e))
            else h.type.replaceIndex (.num (index ++ `last) 0) value
          .held { h with type } trace
      | s => s
    return { after with names := after.names.insert name ((after.slot name).map known) }
  let before := before.visit facts place Visited.loop
  combine (facts := facts) (place := place) <| (visited before facts place).bindWith none facts fun facts => fun
    | .ok (s, _) => .one s
    | .error e => .one (before.fail facts (.one (some e)))

end TypeState

end VeriTile.Triton.DSL
