import VeriTile.Triton.DSL.Types
import VeriTile.Triton.DSL.Typing.Family
import VeriTile.Triton.DSL.ErrorText
import Lean.Data.NameMap

/-
What the names of a kernel hold while its statements are visited.

Each name has a family of its own (`Typing/Family.lean`). After an `if` on a named
constant the states of the two arms are joined name by name, and the statements
after it are visited once. An error is a part of the state: it holds in the cases
in which Triton comes to it, and the visit goes on for the others. The kernel is
rejected if every case has an error.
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

instance : BEq Failure := ⟨fun a b => a.error == b.error && a.place.getRange? == b.place.getRange?⟩

/-- A result for every case, or an error. -/
abbrev Result (α : Type) := Family (Except Failure α)

/-- Rules at work on families. The context has what holds and the syntax to which
an error belongs. Equal results are merged by `Typing.run` only, so an action takes
one operation, never a row of statements. -/
def Typing (α : Type) := Facts → Lean.Syntax → Result α

namespace Typing

instance : Monad Typing where
  pure a := fun _ _ => .one (.ok a)
  bind x f := fun facts place => (x facts place).bindWith (fun _ _ => false) facts fun facts => fun
    | .ok a => f a facts place
    | .error e => .one (.error e)

instance : MonadLift Rule Typing where
  monadLift rule := fun facts place =>
    let note (taken : Facts) (r : Reject) := { r with when := taken ++ r.when }
    (rule.family note facts).bindWith (fun _ _ => false) facts fun _ => fun
      | .ok a => .one (.ok a)
      | .error error => .one (.error { error, place })

/-- What a part of the operation gave. The rules of `Types` for `and`, `or` and
`... if ... else ...` take a function that types an operand. The caller has typed
the operands before, each once, and gives this function. -/
def of {α} (x : Result α) : Typing α := fun _ _ => x

def run {α} [BEq α] (action : Typing α) (facts : Facts) (place : Lean.Syntax) : Result α :=
  (action facts place).restrict facts

end Typing

/-! ## States -/

/-- What a name holds. -/
inductive Slot where
  | unbound
  | held (value : Held)
  /-- The index of a `for` loop over `range` that is finished. Triton compiles a
  read of it. -/
  | finishedIndex (type : Elem)
  deriving BEq, Repr

def Slot.held? : Slot → Option Held
  | .unbound => none
  | .held value => some value
  | .finishedIndex type => some { type := .tensor type }

/-- What a part of a kernel does with a name. -/
inductive Write where
  | kept
  /-- It is the index of a `tl.static_range`. Triton does not count it among the
  names that an arm of an `if` assigns. -/
  | index
  | assigned
  deriving BEq, DecidableEq, Repr

structure TypeState where
  /-- A name that is not here is not bound. -/
  names : Lean.NameMap (Family Slot) := {}
  /-- What was done to the names since the start of the arm or the loop body. -/
  written : Lean.NameMap (Family Write) := {}
  /-- The first error of each case. -/
  failure : Family (Option Failure) := .one none

namespace TypeState

def slot (s : TypeState) (name : Lean.Name) : Family Slot := (s.names.find? name).getD (.one .unbound)
def write (s : TypeState) (name : Lean.Name) : Family Write := (s.written.find? name).getD (.one .kept)

private def keys (maps : List TypeState) : List Lean.Name :=
  (maps.foldl (init := ({} : Lean.NameSet)) fun all s =>
    s.written.foldl (fun all name _ => all.insert name) (s.names.foldl (fun all name _ => all.insert name) all)).toList

/-- The two states say the same of every name. -/
def same (s t : TypeState) : Bool :=
  s.failure.same t.failure && (keys [s, t]).all fun name =>
    (s.slot name).same (t.slot name) && (s.write name).same (t.write name)

/-- The error counts in the cases that have none yet. -/
def fail (s : TypeState) (facts : Facts) (failure : Family (Option Failure)) : TypeState :=
  { s with failure := s.failure.bind (facts := facts) fun facts => fun
      | some first => .one (some first)
      | none => failure.restrict facts }

def set (s : TypeState) (name : Lean.Name) (value : Family Slot) (write : Family Write := .one .assigned) : TypeState :=
  { s with names := s.names.insert name value, written := s.written.insert name write }

/-- The errors of `value` count. -/
def check {α} (s : TypeState) (facts : Facts) (value : Result α) : TypeState :=
  s.fail facts <| value.map (facts := facts) fun
    | .ok _ => none
    | .error e => some e

/-- `name = value`, where `value` is what the rule for the assignment gave. In the
cases with an error the name keeps its value, which nobody reads. -/
def assign (s : TypeState) (facts : Facts) (name : Lean.Name) (value : Result Held) : TypeState :=
  let slot := value.bind (facts := facts) fun facts => fun
    | .ok held => .one (.held held)
    | .error _ => (s.slot name).restrict facts
  (s.set name slot).check facts value

/-- One state for all cases of the family. -/
def combine (states : Family TypeState) (facts : Facts := []) : TypeState :=
  let all := (states.leaves facts).map (·.2)
  let each {α} [BEq α] (part : TypeState → Family α) : Family α :=
    states.bind (facts := facts) fun facts s => (part s).restrict facts
  (keys all).foldl (init := { failure := each (·.failure) }) fun s name =>
    s.set name (each (·.slot name)) (each (·.write name))

/-- Why no case of the kernel is accepted, `none` if a case is. -/
def rejection? (s : TypeState) (facts : Facts := []) : Option Failure := do
  let failures ← (s.failure.leaves facts).mapM fun (facts, failure) => failure.map fun f =>
    { f with error := { f.error with when := (facts ++ f.error.when).filter named } }
  let first :: rest := failures | none
  return { first with error := rest.foldl (fun error f => error.or f.error) first.error }
where
  /-- A fact about an index says nothing to the reader of a message. -/
  named : Fact → Bool
    | .condition c _ | .mixed c => !c.expr.hasIndex
    | .dtype .. => true

/-! ## Branches -/

/-- What Triton visits of an `if`. -/
private inductive Route where
  | arm (truth : Bool)
  | both
  | failed (failure : Failure)
  deriving BEq

/-- An `if` (G 928-957). `test` is the type of the condition. `arm true` visits the
body and `arm false` the `else` part. Each is visited once at most, from the state
before the `if`, with the facts that hold in all cases in which Triton visits it. -/
def visitIf (before : TypeState) (facts : Facts) (place : Lean.Syntax) (test : Result TTy)
    (arm : Bool → Facts → TypeState → TypeState) : TypeState :=
  let decided : Typing Route := do
    match ← condition (← Typing.of test) with
    | .constant truth => return .arm (← decides truth)
    | .runtime _ => return .both
  let route : Family Route := (decided.run facts place).map (facts := facts) fun
    | .ok route => route
    | .error e => .failed e
  let visit (truth : Bool) : TypeState :=
    let region := route.map (facts := facts) fun
      | .arm t => t == truth
      | .both => true
      | .failed _ => false
    let start := { before with written := {} }
    if region == .one false then start
    else arm truth (facts ++ region.common.filter (!facts.contains ·)) start
  let (yes, no) := (visit true, visit false)
  let names := (keys [{ yes with names := {} }, { no with names := {} }])
  -- What the rule for two arms that are both in the kernel says of a name.
  let joined (name : Lean.Name) (facts : Facts) : Result (Slot × Write) :=
    Typing.run (facts := facts) (place := place) do
      let get {α} (x : Family α) : Typing α := Typing.of (x.bindWith (fun _ _ => false) [] fun _ a => .one (.ok a))
      let (first, second) := (← get (yes.write name), ← get (no.write name))
      let old ← get (before.slot name)
      if first == .kept && second == .kept then return (old, .kept)
      let assigned (s : TypeState) (write : Write) : Typing (Option TTy) := do
        -- An index that is new in an arm ends with it.
        if write == .kept || (write == .index && old == .unbound) then return none
        return (← get (s.slot name)).held?.map (·.type)
      let new ← joinBranches (ErrorText.variableText name) old.held? (← assigned yes first) (← assigned no second)
      return (match new with | some held => .held held | none => .unbound, .assigned)
  let later (name : Lean.Name) (new : Family Write) : Family Write :=
    Family.map₂ (fun old new => if new == .kept then old else new) (before.write name) new facts
  let join (state : TypeState) (name : Lean.Name) : TypeState :=
    let result : Result (Slot × Write) := route.bind (facts := facts) fun facts => fun
      | .arm truth =>
          let s := if truth then yes else no
          Family.map₂ (fun slot write => .ok (slot, write)) (s.slot name) (s.write name) facts
      | .both => joined name facts
      | .failed _ => (before.slot name).map (fun slot => .ok (slot, .kept)) facts
    let part {α} [BEq α] (f : Slot × Write → α) (other : α) : Family α := result.map (facts := facts) fun
      | .ok x => f x
      | .error _ => other
    (state.set name (part (·.1) .unbound) (later name (part (·.2) .assigned))).check facts result
  let failure : Family (Option Failure) := route.bind (facts := facts) fun facts => fun
    | .arm truth => (if truth then yes else no).failure.restrict facts
    | .both => (yes.fail facts no.failure).failure.restrict facts
    | .failed e => .one (some e)
  names.foldl join (before.fail facts failure)

/-! ## Loops that are in the kernel -/

/-- A `for` loop over `range` with its index and the type of the index, or a
`while` loop (G 453-491, 1077-1085). Triton visits the body from the state before
the loop, and every name keeps its type. A name that the body binds first is not
bound after it. For `while`, the caller types the condition in the state that this
gives and applies `whileCondition`. -/
def visitLoop (before : TypeState) (facts : Facts) (place : Lean.Syntax) (index : Option (Lean.Name × Result Elem))
    (body : TypeState → TypeState) : TypeState :=
  let held (type : Result Elem) : Result Held := type.map (facts := facts) fun
    | .ok e => .ok { type := .tensor e }
    | .error e => .error e
  let before := match index with
    | some (name, type) => before.assign facts name (held type)
    | none => before
  let after := body { before with written := {} }
  let names := (keys [{ after with names := {} }]).filter fun name => index.all (·.1 != name)
  let state := names.foldl (init := { before with failure := after.failure }) fun state name =>
    let kept : Result Slot := Typing.run (facts := facts) (place := place) do
      let get {α} (x : Family α) : Typing α := Typing.of (x.bindWith (fun _ _ => false) [] fun _ a => .one (.ok a))
      let old ← get (before.slot name)
      if (← get (after.write name)) == .kept then return old
      match ← loopCarried (ErrorText.variableText name) old.held? ((← get (after.slot name)).held?.map (·.type)) with
      | some held => return .held held
      | none => return .unbound
    let slot := kept.map (facts := facts) fun
      | .ok slot => slot
      | .error _ => .unbound
    let bound := Family.map₂ (fun slot new => slot != Slot.unbound && new != .kept) (before.slot name) (after.write name) facts
    (state.set name slot (Family.map₂ (fun old bound => if bound then .assigned else old) (before.write name) bound facts)).check
      facts kept
  match index with
  | some (name, type) =>
      state.set name (type.map (facts := facts) fun
        | .ok e => .finishedIndex e
        | .error _ => .unbound)
  | none => state

/-! ## Loops over `tl.static_range` -/

/-- The state after a visit that stands for several indices. No family asks for
the index any more (`Family.forgetIndex`). A number that is computed from it is
computed from `last`, which stands for the index of a visit before. -/
def forget (index : Lean.Name) (last : PyExpr) (before after : TypeState) : TypeState :=
  let slot (s : Slot) : Slot := match s with
    | .held h => .held { h with type := h.type.replaceIndex index last }
    | s => s
  (keys [after]).foldl (init := { failure := before.failure.forgetIndex index `error after.failure }) fun s name =>
    s.set name ((before.slot name).forgetIndex index (name ++ `slot) ((after.slot name).map slot))
      ((before.write name).forgetIndex index (name ++ `write) (after.write name))

/-- `for name in tl.static_range(...)` (G 1165-1173). `number` tells this loop
from the other loops of the kernel. `body` visits the body for one index; the state
that it takes holds the index. -/
def visitStatic (before : TypeState) (facts : Facts) (place : Lean.Syntax) (name : Lean.Name) (number : Nat)
    (indices : Result StaticRange) (body : Facts → TypeState → TypeState) : TypeState :=
  let index := Lean.Name.num name number
  let visited : Typing TypeState := do
    let range ← Typing.of indices
    let last : PyExpr := .index (.num (index ++ `last) 0) range.start.expr range.stop.expr range.step.expr
    let bind (s : TypeState) (i : PyInt) : TypeState :=
      s.set name (.one (.held { type := .py (.int i) })) ((s.write name).map fun w => if w == .kept then .index else w)
    let visit (i : PyInt) (s : TypeState) : Typing TypeState := fun facts _ =>
      let after := body facts (bind s i)
      -- The next visit has another index. After the loop it is the last one.
      let slot := (after.slot name).map fun s => if s == .held { type := .py (.int i) } then
        .held { type := .py (.int (.unknown last)) } else s
      .one (.ok { after with names := after.names.insert name slot })
    let after ← staticFor index range visit same before (forget index last)
    match range.count, range.start, range.step with
    | .known count, .known start, .known step =>
        let value := PyExpr.int (start + (count - 1) * step)
        let known (s : Slot) : Slot := match s with
          | .held { type := .py (.int (.unknown e)), .. } => if e == last then .held { type := .py (.int (.known (start + (count - 1) * step))) } else s
          | .held h => .held { h with type := h.type.replaceIndex (.num (index ++ `last) 0) value }
          | s => s
        return { after with names := after.names.insert name ((after.slot name).map known) }
    | _, _, _ => return after
  let result := visited facts place
  combine (facts := facts) <| result.bindWith (fun _ _ => false) facts fun facts => fun
    | .ok s => .one s
    | .error e => .one (before.fail facts (.one (some e)))

end TypeState

end VeriTile.Triton.DSL
