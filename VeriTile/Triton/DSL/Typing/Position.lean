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
      let state := { after with starts := [], failures := p.state.failures ++ partly }
      match always.findSome? (always? · id) with
      | some failure => { after := .ok (unknown s!"the walk has an error for a statement before: {failure.error.message}" state), starts }
      | none => { after := .ok { p with state, untyped := written.foldl (·.erase ·) p.untyped }, starts }

def visit (p : Position) (st : TSyntax `tritonStmt) (written : List Name) : Visited :=
  let st : TSyntax `tritonStmt := ⟨withoutNotes st.raw⟩
  p.visitView st (viewStmt st p.ctx.descriptors) written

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

/-- The start of the suite `part` of a visited statement. -/
def suite (p : Position) (visited : Visited) (place : Syntax) (part : Nat) : Position? :=
  match distinct (visited.starts.filter (·.part == part)) with
  | [] => .error "Triton does not visit this suite"
  | first :: rest =>
      let state (s : Start) : TypeState := { names := s.names, control := s.control, returned := s.returned }
      let states := rest.zipIdx.foldl (init := Family.one (state first)) fun states (s, i) =>
        Family.ofCondition (.between (.name visitNumber .natural) (some (i + 1)) (some (i + 1))) (.one (state s)) states
      let facts := if rest.all (·.facts == first.facts) then first.facts else p.facts
      .ok { p with
        ctx := { p.ctx with inLoop := first.inLoop, optional := first.optional, depth := first.depth }
        facts
        state := { TypeState.combine states facts place with failures := p.state.failures } }

/-- The start of the arm of an `if` with this condition. -/
def under (p : Position) (condition : Node) (holds : Bool) : Position? :=
  p.suite (p.visitView ⟨condition.raw⟩ (.ok (.branch [(condition, #[])] #[])) []) condition.raw (Visited.arm holds)

/-- What `typeOf` says: the type in each case, or why there is no type in any case. A case with an error is
one in which Triton does not come here, or rejects the expression. -/
abbrev Answer := Except String (Result TTy)

/-- The type of `e`. -/
def typeOf (p : Position) (e : Node) : Answer :=
  let e : Node := ⟨withoutNotes e.raw⟩
  let type := (typeExpr p.ctx p.state p.facts e).map (facts := p.facts) fun | .ok x => .ok x.type | .error f => .error f
  let type : Result TTy := p.state.failures.foldl (init := type) fun type failure =>
    failure.bind (facts := p.facts) fun facts => fun
      | some f => .one (.error f)
      | none => type.restrict facts
  match always? type fun | .ok _ => none | .error f => some f with
  | none => .ok type
  | some f => .error <| match f.unbound.bind p.untyped.find? with
      | some reason => reason
      | none => if isMissing f.error then s!"a form that the walk does not know: {f.error.message}"
          else s!"the walk has an error here: {f.error.message}"

end Position

end VeriTile.Triton.DSL.Walk
