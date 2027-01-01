import VeriTile.Triton.DSL.Typing.Walk

/-
A position of the walk, for the lowering.

The lowering goes through a kernel in its own order: it writes a statement as several, tries one, and expands
a suite more than once. So it holds the place in the kernel as a value. `Position.visit` takes it over a
statement with `visit`, the function that types the whole kernel, and `typeOf` types an expression there
with `typeExpr`. Neither has a rule of its own, so they say what the check says.

The statements that the lowering writes itself may have forms that the walk does not know. The names that such a
statement assigns have no type then, and `typeOf` gives the reason.
-/

open Lean

namespace VeriTile.Triton.DSL.Walk
open Types View

/-- A place between two statements. -/
structure Position where
  ctx : Context := {}
  facts : Facts := []
  state : TypeState := {}
  /-- Why a name has no type here though the kernel gives it a value. -/
  untyped : NameMap String := {}

/-- A position, or why there is none. -/
abbrev Position? := Except String Position

/-- What the visit of one statement gives. -/
structure Position.Visited where
  after : Position?
  starts : List Start := []

namespace Position

/-- `stx` without what is there for the lowering only: the `dtype=` on a load, whose type is that of its
pointer, and the condition of the kernel, which does nothing where it holds. -/
partial def withoutNotes (stx : Syntax) : Syntax :=
  if (stx.find? fun stx => isType stx || isCondition stx).isNone then stx
  else match stx with
    | .node info kind args =>
        if isCondition stx then .node info kind #[]
        else .node info kind <| (if kind == nullKind then args.filter fun arg => !isType arg[1] else args).map withoutNotes
    | other => other
where
  isCondition (stx : Syntax) : Bool := stx[0].isAtom && stx[0].getAtomVal.startsWith "tl.__required"
  isType (stx : Syntax) : Bool :=
    let stx := if stx.isOfKind choiceKind then stx[0] else stx
    isMemoryArgument stx && stx[0].getId.eraseMacroScopes == `dtype

/-- The position before the first statement. `names` is what the names of the Lean context hold, and
`statements` is the kernel as the walk reads it. -/
def start (ctx : Context) (names : List (Name × Family Slot)) (statements : List (TSyntax `tritonStmt)) : Position :=
  { ctx := { declarations ctx statements with lowered := Bool.true }, state := { names := startNames names } }

/-- An error in all cases, `some` with the first one. -/
private def always? {α} (x : Family α) (error? : α → Option Failure) : Option Failure :=
  if x.any fun a => (error? a).isNone then none else x.results[0]?.bind error?

/-- The state with the types of the names only. What the walk keeps to decide whether the kernel is accepted, where a value comes
from and what it must not be used for, does not change a type, but makes the tables of a long kernel large. -/
private def typesOnly (s : TypeState) : TypeState :=
  let plain : Slot → Slot
    | .held value _ => .held value
    | other => other
  { s with names := s.names.foldl (init := s.names) fun names name slot =>
      if slot.any fun one => one != plain one then names.insert name (slot.map plain) else names }

/-- The visit of `st`, which has this view and assigns the names `written`. -/
def visitView (p : Position) (st : TSyntax `tritonStmt) (view : Except Reject StmtView) (written : List Name) : Visited :=
  let unknown (reason : String) (s : TypeState) : Position :=
    { p with
      state := { s with names := written.foldl (·.insert · (.one .unbound)) s.names }
      untyped := written.foldl (·.insert · reason) p.untyped }
  match view with
  | .error error => { after := .ok (unknown s!"a statement before has a form that the walk does not know: {error.message}" p.state) }
  | .ok view =>
      let before := { p.state with failures := [], starts := [] }
      let after := Walk.visit { p.ctx with starts := Bool.true } p.facts before st view
      let starts := after.starts
      -- An error in some cases means that the kernel does not come to later statements there. The kernel
      -- itself has no error in all cases, so such a one is about a form that the lowering wrote.
      let (always, partly) := after.failures.partition fun x => (always? x id).isSome
      let state := typesOnly { after with starts := [], failures := p.state.failures ++ partly }
      match always.findSome? (always? · id) with
      | some failure => { after := .ok (unknown s!"the walk has an error for a statement before: {failure.error.message}" state), starts }
      | none => { after := .ok { p with state, untyped := written.foldl (·.erase ·) p.untyped }, starts }

private def computeVisit (p : Position) (st : TSyntax `tritonStmt) (written : List Name) : Visited :=
  let st : TSyntax `tritonStmt := ⟨withoutNotes st.raw⟩
  p.visitView st (viewStmt st p.ctx.descriptors) written

/-- What is known of the statements that follow one position, by their text. -/
private structure KnownVisits where
  position : Position
  visits : Std.HashMap UInt64 (Syntax × List Name × Visited) := {}

/-- The positions whose statements were visited last, the newest first. -/
private initialize lastVisits : IO.Ref (List KnownVisits) ← IO.mkRef []

private unsafe def keptVisitImpl (p : Position) (text : Syntax) (written : List Name) (compute : Unit → Visited) : Visited := unsafeBaseIO do
  let known ← lastVisits.get
  let (here, others) := known.partition fun known => ptrAddrUnsafe known.position == ptrAddrUnsafe p
  let here := here.head?.getD { position := p }
  let key := textHash text
  if let some (other, names, visited) := here.visits[key]? then
    if names == written && other.structEq text then return visited
  let visited := compute ()
  lastVisits.set ({ here with visits := here.visits.insert key (text, written, visited) } :: others.take 63)
  return visited

/-- `compute ()`, which is the visit of `text`. The lowering tries a statement more than once, so the last visits are kept. -/
@[implemented_by keptVisitImpl]
private def keptVisit (_p : Position) (_text : Syntax) (_written : List Name) (compute : Unit → Visited) : Visited := compute ()

/-- The visit of a statement. -/
def visit (p : Position) (st : TSyntax `tritonStmt) (written : List Name) : Visited :=
  p.keptVisit st.raw written fun _ => computeVisit p st written

/-- The starts that say something of their own. -/
private def distinct (starts : List Start) : List Start :=
  let same (a b : Start) : Bool :=
    a.facts == b.facts && ({ names := a.names, control := a.control, returned := a.returned } : TypeState).sameNames
      { names := b.names, control := b.control, returned := b.returned }
  starts.foldl (init := []) fun known a => if known.any (same a) then known else known ++ [a]

/-- The iteration that the lowering expands stands for every visit of the body. Which visit it is, is a
question of the family then, about a number of this name. -/
def visitNumber : Name := `«visit of the loop»

local instance : BEq TypeState := ⟨TypeState.sameNames⟩

private def computeSuite (p : Position) (visited : Visited) (place : Syntax) (part : Nat) : Position? :=
  match distinct (visited.starts.filter (·.part == part)) with
  | [] => .error "Triton does not visit this suite"
  | first :: rest =>
      let state (s : Start) : TypeState := typesOnly { names := s.names, control := s.control, returned := s.returned }
      let states := rest.zipIdx.foldl (init := Family.one (state first)) fun states (s, i) =>
        Family.ofCondition (.between (.name visitNumber .natural) (some (i + 1)) (some (i + 1))) (.one (state s)) states
      let facts := if rest.all (·.facts == first.facts) then first.facts else p.facts
      .ok { p with
        ctx := { p.ctx with inLoop := first.inLoop, optional := first.optional, depth := first.depth }
        facts
        state := { TypeState.combine states facts place with failures := p.state.failures } }

/-- The suites asked last, by the visit and the part. -/
private initialize lastSuites : IO.Ref (List (Visited × Nat × Position?)) ← IO.mkRef []

private unsafe def suiteImpl (p : Position) (visited : Visited) (place : Syntax) (part : Nat) : Position? := unsafeBaseIO do
  let known ← lastSuites.get
  if let some (_, _, start) := known.find? fun (other, n, _) => n == part && ptrAddrUnsafe other == ptrAddrUnsafe visited then return start
  let start := computeSuite p visited place part
  lastSuites.set ((visited, part, start) :: known.take 63)
  return start

/-- The start of the suite `part` of a statement visited from `p`. It is the same position each time. -/
@[implemented_by suiteImpl]
def suite (p : Position) (visited : Visited) (place : Syntax) (part : Nat) : Position? := computeSuite p visited place part

/-- The start of the arm of an `if` with this condition. -/
def under (p : Position) (condition : Node) (holds : Bool) : Position? :=
  let visited := p.keptVisit condition.raw [] fun _ => p.visitView ⟨condition.raw⟩ (.ok (.branch [(condition, #[])] #[])) []
  p.suite visited condition.raw (Visited.arm holds)

/-- What `typeOf` says: the type in each case, or why there is no type in any case. A case with an error is
one in which Triton does not come here, or rejects the expression. -/
abbrev Answer := Except String (Result TTy)

/-- The type of `e`, also in the cases in which Triton does not come here. -/
private def typeAnywhere (p : Position) (e : Node) : Result TTy :=
  (withKnownTypes p.ctx p.state p.facts fun _ => typeExpr.sub p.ctx p.state p.facts ⟨withoutNotes e.raw⟩).map (facts := p.facts) fun | .ok x => .ok x.type | .error f => .error f

/-- `types` with an error in the cases of the `failures`, in which Triton does not come here. -/
private def withoutFailures (p : Position) (failures : List Failures) (types : Result TTy) : Result TTy :=
  failures.foldl (init := types) fun types failure =>
    failure.bind (facts := p.facts) fun facts => fun
      | some f => .one (.error f)
      | none => types.restrict facts

/-- The type of `e`. -/
def typeOf (p : Position) (e : Node) : Answer :=
  let type := p.typeAnywhere e
  let type := p.withoutFailures p.state.failures type
  match always? type fun | .ok _ => none | .error f => some f with
  | none => .ok type
  | some f => .error <| match f.unbound.bind p.untyped.find? with
      | some reason => reason
      | none => if isMissing f.error then s!"a form that the walk does not know: {f.error.message}"
          else s!"the walk has an error here: {f.error.message}"

/-- What the lowering asks of a type. Which Python number it is does not matter to it, and a table with the
numbers apart is large for a long condition. -/
private def kind : TTy → String
  | .py (.bool _) => "a Python bool"
  | .py (.int _) => "a Python integer"
  | type => type.describe

private def one? (types : Result TTy) : Option TTy := do
  let type :: rest := types.results.toList.filterMap (·.toOption) | none
  if rest.all (kind · == kind type) then some type else none

/-- The type of a condition whose parts are Python bools. So `a and b` is one too, in every case, and the walk need
not say which of its parts the value is. `some none` is a part that only has errors: it gives no type, as in `one?`. -/
private partial def pythonBool? (p : Position) (e : Node) : Option (Option TTy) :=
  match viewExpr e p.ctx.descriptors with
  | .ok (.same x) => pythonBool? p x
  | .ok (.not x) => pythonBool? p x
  | .ok (.boolOp _ first rest) => do
      let types ← (first :: rest).mapM (pythonBool? p)
      return types.findSome? id
  | _ => do
      let types := p.typeAnywhere e
      guard <| types.results.all fun type => type matches .ok (.py (.bool _)) | .error _
      return types.results.findSome? (·.toOption)

private def computeOneType? (p : Position) (e : Node) : Option TTy :=
  let condition? := match viewExpr e p.ctx.descriptors with
    | .ok (.same _) | .ok (.not _) | .ok (.boolOp ..) => (pythonBool? p e).join
    | _ => none
  condition? <|> do
  let types := p.typeAnywhere e
  one? types <|> do
    guard (types.size ≤ 200)
    let questions := types.nodes.map (·.question)
    let failures := p.state.failures.filter fun failure => failure.nodes.any fun node => questions.any node.question.related
    guard !failures.isEmpty
    let left := types.leaves.filter fun (facts, type) => type.isOk && !failures.any fun failure => (failure.restrict facts).all (·.isSome)
    let (_, .ok type) :: rest := left | none
    guard <| rest.all fun (_, other) => other.toOption.any (kind · == kind type)
    return type

/-- The answers for the expressions of one position, by their text. The lowering writes an expression anew in each try. -/
private structure Known where
  position : Position
  answers : Std.HashMap UInt64 (Syntax × Option TTy) := {}

/-- The answers for the positions asked last, the newest first. -/
private initialize lastKnown : IO.Ref (List Known) ← IO.mkRef []

private unsafe def oneTypeOfImpl? (p : Position) (e : Node) : Option TTy := unsafeBaseIO do
  let known ← lastKnown.get
  let (here, others) := known.partition fun known => ptrAddrUnsafe known.position == ptrAddrUnsafe p
  let here := here.head?.getD { position := p }
  let key := textHash e.raw
  if let some (text, answer) := here.answers[key]? then
    if text.structEq e.raw then return answer
  let answer := computeOneType? p e
  lastKnown.set ({ here with answers := here.answers.insert key (e.raw, answer) } :: others.take 63)
  return answer

/-- The one type that `e` has in every case in which Triton comes to it. `none` where it has several, or the walk has no
answer. Of the cases in which Triton does not come here, only those count that ask what the type asks: there may be many, and each has
constants of its own. The lowering asks for the same expression many times, so the last answers are kept. -/
@[implemented_by oneTypeOfImpl?]
def oneTypeOf? (p : Position) (e : Node) : Option TTy := computeOneType? p e

end Position

end VeriTile.Triton.DSL.Walk
