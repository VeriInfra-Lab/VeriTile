import VeriTile.Triton.DSL.Typing.Required
import VeriTile.Triton.DSL.SourceBinding

/-
The index of a `tl.static_range` loop after the loop.

For Triton it is a Python integer there: the last one of the loop, or what the name held before
if the loop has no iteration. The lowering has a register for the index, which says neither.
So `lastIndices` follows what each of these names holds, and writes it in the place of each
read after the loop. If the name is a tensor for some constants, for example that of an
argument, the statement that reads it is written once for each case.

A kernel in which no such read needs a number of a loop stays as it is.
-/

open Lean

namespace VeriTile.Triton.DSL.Walk
open Types View

/-- What a name holds at a place of the kernel. -/
private inductive Holds where
  /-- Nothing, or a value that Triton rejects there. -/
  | missing
  /-- Something that is not followed. -/
  | unknown
  /-- The index of a `range` loop that has ended. Triton leaves it undefined. -/
  | ended
  /-- What the name holds in the kernel that is lowered: a tensor. -/
  | register
  /-- A Python integer. `written` says that the lowering knows it: the kernel gives the name this
  number, or the loop with this index is around the place. -/
  | number (value : Node) (written : Bool := Bool.false)
  | choice (test : Node) (yes no : Holds)
  deriving Inhabited

private def sameNode (a b : Node) : Bool := a.raw.structEq b.raw

private partial def Holds.same : Holds → Holds → Bool
  | .missing, .missing | .unknown, .unknown | .ended, .ended | .register, .register => Bool.true
  | .number a w, .number b v => sameNode a b && w == v
  | .choice t a b, .choice u c d => sameNode t u && a.same c && b.same d
  | _, _ => Bool.false

private def Holds.unwritten : Holds → Holds
  | .number e _ => .number e
  | .choice t yes no => .choice t yes.unwritten no.unwritten
  | h => h

/-- Whether both are the same for Triton. -/
private def Holds.sameValue (a b : Holds) : Bool := a.unwritten.same b.unwritten

private def Holds.join (test : Node) (yes no : Holds) : Holds :=
  if yes.same no then yes else if yes.sameValue no then yes.unwritten else .choice test yes no

/-- What is left if `test` is `truth`. -/
private partial def Holds.assume (test : Node) (truth : Bool) : Holds → Holds
  | .choice t yes no =>
      if sameNode t test then (if truth then yes else no).assume test truth
      else .join t (yes.assume test truth) (no.assume test truth)
  | h => h

private def Holds.if_ (test : Node) (yes no : Holds) : Holds :=
  .join test (yes.assume test Bool.true) (no.assume test Bool.false)

/-- The same for another number in the place of the index `index`. -/
private partial def Holds.replace (index : Name) (value : Node) : Holds → MacroM Holds
  | .number e written => return .number (← node e) (written && !(e.raw.isIdent || e.raw[0].isIdent))
  | .choice t yes no => return .if_ (← node t) (← yes.replace index value) (← no.replace index value)
  | h => return h
where
  node (e : Node) : MacroM Node := return ⟨← go e.raw⟩
  go (part : Syntax) : MacroM Syntax := do
    if let `(tritonExpr| $x:ident) := (⟨part⟩ : Node) then
      if x.getId.eraseMacroScopes == index then return value.raw
    match part with
    | .node info kind args => return .node info kind (← args.mapM go)
    | _ => return part

/-- Without the cases in which there is no value: no read comes to them, or the condition of
the kernel excludes them. -/
private partial def Holds.present : Holds → Holds
  | .choice t yes no => match yes.present, no.present with
      | .missing, h | h, .missing => h
      | yes, no => .if_ t yes no
  | h => h

private partial def Holds.number? : Holds → MacroM (Option Node)
  | .number e _ => return some e
  | .choice t yes no => do
      let some yes ← yes.number? | return none
      let some no ← no.number? | return none
      `(tritonExpr| ($yes if $t else $no))
  | _ => return none

private partial def Holds.any (p : Holds → Bool) : Holds → Bool
  | .choice _ yes no => yes.any p || no.any p
  | h => p h

/-- The number is written at each read, so its text has a limit in parts of syntax. -/
private def largestNumber : Nat := 400

/-- What is left of `limit` after the parts of `h`. -/
private partial def Holds.room (limit : Nat) : Holds → Nat
  | .number e _ => part limit e.raw
  | .choice t yes no => no.room (yes.room (part limit t.raw))
  | _ => limit
where
  part (limit : Nat) (raw : Syntax) : Nat :=
    if limit == 0 then 0 else raw.getArgs.foldl part (limit - 1)

private def Holds.limited (h : Holds) : Holds := if h.room largestNumber == 0 then .unknown else h

/-! ## The pass -/

private structure Config where
  context : Context
  names : Name → Option Node
  /-- What the names hold before the kernel. -/
  start : NameMap Holds
  /-- The names that are followed. -/
  tracked : List Name
  /-- Those whose loops get an index with a name of its own, because the name holds something else too. -/
  renamed : List Name
  /-- A read without a value is one that the condition of the kernel excludes. -/
  excluded : Name → Bool

private structure State where
  holds : NameMap Holds
  /-- The constants, and the indices of the loops around the place. -/
  known : TypeState
  next : Nat := 0
  /-- The names whose reads need a number that the lowering does not have. -/
  needed : List Name := []
  /-- The indices that the body of their loop gives another value, where a number depends on the iteration.
  The number has the name of the index in it, so this has to be one of its own. -/
  assignedIndices : List Name := []
  /-- Each name is written as its number, also where the lowering knows it. -/
  full : Bool := Bool.false

private abbrev Follow := ReaderT Config (StateT State MacroM)

private def lost {α} (name : Name) (place : Syntax) : Follow α :=
  Macro.throwErrorAt place s!"`{name}` is the index of a `tl.static_range` loop, and the DSL cannot tell which value it has \
    at this place; use another name for the index"

private def holds (name : Name) : Follow Holds := return ((← get).holds.find? name).getD .missing

/-- The cases in which the kernel may read the name. -/
private def cases (name : Name) : Follow Holds := do
  let h ← holds name
  return if (← read).excluded name then h.present else h

private def setHolds (name : Name) (value : Holds) : Follow Unit :=
  modify fun s => { s with holds := s.holds.insert name value.limited }

/-- So many cases of one statement are written at most. -/
private def largestCases : Nat := 64

private def isBlock (st : Syntax) (i : Nat) : Bool := i > 0 && st[i - 1].isAtom && st[i - 1].getAtomVal.trimAscii.toString == "{"

/-- The names that the statement gives a value outside its blocks, and whether it is a number that
a pass wrote for an iteration. -/
private def assigned : StmtView → List (Name × Bool)
  | .assign (.name n) value => [(n, isPythonIndexLiteral value.raw)]
  | .assign (.tuple names) _ => names.map (·, Bool.false)
  | .assignConstexpr n _ | .update n .. | .argument n _ | .for_ n .. => [(n, Bool.false)]
  | .pointers names => names.map (·.1, Bool.false)
  | .compileTime _ view => assigned view
  | _ => []

/-- The indices of the `tl.static_range` loops of the statement, also of those that a pass wrote out. -/
partial def allStaticIndices (st : TSyntax `tritonStmt) : List Name :=
  let all (body : Body) : List Name := body.toList.flatMap allStaticIndices
  match viewStmt st with
  | .error _ => []
  | .ok view => ((assigned view).filter (·.2)).map (·.1) ++ match view with
      | .staticFor index _ _ _ body => index :: all body
      | .branch arms otherwise => arms.flatMap (all ·.2) ++ all otherwise
      | .while_ _ body | .for_ _ _ _ _ body => all body
      | _ => []

/-- All names that the statement gives a value. -/
private partial def variablesOf (st : TSyntax `tritonStmt) : List Name :=
  let all (body : Body) : List Name := body.toList.flatMap variablesOf
  match viewStmt st with
  | .error _ => []
  | .ok view => (assigned view).map (·.1) ++ match view with
      | .branch arms otherwise => arms.flatMap (all ·.2) ++ all otherwise
      | .while_ _ body | .for_ _ _ _ _ body | .staticFor _ _ _ _ body => all body
      | _ => []

/-- For each statement that gives `name` a value: whether this value is a number of a
`tl.static_range` loop. -/
private partial def bindings (name : Name) (st : TSyntax `tritonStmt) : List Bool :=
  let all (body : Body) : List Bool := body.toList.flatMap (bindings name)
  match viewStmt st with
  | .error _ => [Bool.false]
  | .ok view => ((assigned view).filter (·.1 == name)).map (·.2) ++ match view with
      | .branch arms otherwise => arms.flatMap (all ·.2) ++ all otherwise
      | .while_ _ body | .for_ _ _ _ _ body => all body
      | .staticFor index _ _ _ body => (if index == name then [Bool.true] else []) ++ all body
      | _ => []

/-- Whether the expression is the name. -/
private def isName (name : Name) (value : Node) : Bool := match value with
  | `(tritonExpr| $id:ident) => id.getId.eraseMacroScopes == name
  | _ => Bool.false

/-- The statements that give `name` a value, in the order of the text: true for one inside a
`tl.static_range` loop with this index. The loop itself and `q = q` are not in the list:
after `q = q` both registers have the index. -/
private partial def assignments (name : Name) (own : Bool) (st : TSyntax `tritonStmt) : List Bool :=
  let all (own : Bool) (body : Body) : List Bool := body.toList.flatMap (assignments name own)
  match viewStmt st with
  | .ok (.staticFor index _ _ _ body) => all (own || index == name) body
  | .ok (.branch arms otherwise) => arms.flatMap (all own ·.2) ++ all own otherwise
  | .ok (.while_ _ body) => all own body
  | .ok (.for_ _ _ _ _ body) => (if (SourceBinding.loopIndex? st).map (·.eraseMacroScopes) == some name then [own] else []) ++ all own body
  | .ok (.assign (.name _) value) =>
      if isName name value then [] else (bindings name st).map fun _ => own
  | _ => (bindings name st).map fun _ => own

/-- A variable. Which tensor it is does not matter for what Triton knows when it compiles. -/
private def variable_ : Family Slot := .one (.held { type := .tensor .int32 })

/-- The type of an expression, for the constants for which Triton knows its value. -/
private def knownType (e : Node) : Follow (Family (Option TTy)) := do
  let s ← get
  let known := (← read).tracked.foldl (init := s.known.names) fun names name =>
    if ((s.holds.find? name).getD .missing) matches .register | .unknown | .ended then names.insert name variable_ else names
  return (typeExpr (← read).context { s.known with names := known } [] e).map fun
    | .ok x => if (pythonTruth x.type).isSome then some x.type else none
    | .error _ => none

/-- The same, if Triton knows the value for all constants. -/
private def pythonType? (e : Node) : Follow (Option (Family TTy)) := do
  let type ← knownType e
  return if type.any (·.isNone) then none else some (type.map (·.getD .none))

/-- The one Python integer that the expression is. -/
private def integer? (e : Node) : Follow (Option PyExpr) := do
  let some type ← pythonType? e | return none
  let some (.py n) := type.only? | return none
  return n.toInt?.map (·.expr)

/-- How many parts of the statement stand before what it reads, and whether it is an update such as `q += 1`. -/
private def targets (st : Syntax) : Nat × Bool :=
  match SourceBinding.assignment? st.getArgs with
  | some (equal, operator) => (equal, operator != "")
  | none =>
      let isLoop := (SourceBinding.loopIndex? st).isSome || (viewStmt ⟨st⟩) matches .ok (.staticFor ..)
      (if isLoop then 2 else 0, Bool.false)

mutual
/-- `reads` for the parts of a statement outside its blocks. A name that it assigns is no read. -/
private partial def outside (st : Syntax) : Follow Syntax := do
  return st.setArgs (← st.getArgs.mapIdxM fun i arg => if i < (targets st).1 || isBlock st i then pure arg else reads arg)

/-- The syntax with the number of each name in the place of its reads. -/
private partial def reads (part : Syntax) : Follow Syntax := do
  if let `(tritonExpr| $x:ident) := (⟨part⟩ : Node) then
    let name := x.getId.eraseMacroScopes
    if (← read).tracked.contains name then
      match ← cases name with
      | .unknown => lost name part
      | .number e Bool.true =>
          -- The register has the number, unless a loop with another index has written it.
          if (← get).full || (← read).renamed.contains name then return (← `(tritonExpr| ($e))).raw else return part
      | h =>
          -- The lowering has no value for the undefined index.
          if !h.any (· matches .number .. | .unknown) then return part
          let some e ← h.number? | lost name part
          unless (← get).full do modify fun s => { s with needed := name :: s.needed.filter (· != name) }
          return (← `(tritonExpr| ($e))).raw
  match part with
  | .ident _ _ x _ =>
      for name in (← read).tracked do
        if x.eraseMacroScopes.getRoot == name.getRoot then
          -- In a term of Lean, it is the constant with this name. If there is none, the lowering rejects a
          -- number that it knows itself.
          let h ← holds name
          let old := ((← read).start.find? name).getD .missing
          unless h matches .register | .ended || h.same old || old matches .missing && h matches .number _ Bool.true do
            Macro.throwErrorAt part s!"`{name}` is the index of a `tl.static_range` loop, and the DSL reads a constant of the kernel \
              at this place; use another name for the index, or write its number here"
      return part
  | .node info kind args => return .node info kind (← args.mapM reads)
  | _ => return part
end

/-- The expression without the names whose numbers are known. It stays true after another loop. -/
private def fully (e : Node) : Follow Node := do
  let old := (← get).full
  modify ({ · with full := Bool.true })
  let new ← reads e.raw
  modify ({ · with full := old })
  return ⟨new⟩

/-- A name that is read here and is a number for some constants and a tensor for others: the
test that tells them apart, and what it holds in both cases. -/
private partial def mixed? (part : Syntax) : Follow (Option (Name × Node × Holds × Holds)) := do
  match part with
  | .ident _ _ name _ =>
      let name := name.eraseMacroScopes
      unless (← read).tracked.contains name do return none
      let h ← cases name
      if (← h.number?).isSome || !h.any (· matches .number ..) then return none
      match h with
      | .choice t yes no => return some (name, t, yes, no)
      | _ => return none
  | .node _ _ args => args.findSomeM? mixed?
  | _ => return none

/-- The same outside the blocks and the targets of a statement. -/
private def mixedIn? (st : Syntax) : Follow (Option (Name × Node × Holds × Holds)) := do
  let (targets, isUpdate) := targets st
  (st.getArgs.toList.zipIdx).findSomeM? fun (arg, i) =>
    if i < targets && !isUpdate || isBlock st i then pure none else mixed? arg

/-- What the names hold where two ways come together. -/
private def merge (names : List Name) (yes no : NameMap Holds) (join : Name → Holds → Holds → Follow Holds) : Follow Unit := do
  for name in names do
    let (a, b) := ((yes.find? name).getD .missing, (no.find? name).getD .missing)
    setHolds name (← join name a b)

private def binary? (op : BinaryOp) (a b : Node) : Follow (Option Node) := match op with
  | .add => some <$> `(tritonExpr| $a + ($b))
  | .sub => some <$> `(tritonExpr| $a - ($b))
  | .mul => some <$> `(tritonExpr| $a * ($b))
  | .truediv => some <$> `(tritonExpr| $a / ($b))
  | .floordiv => some <$> `(tritonExpr| $a // ($b))
  | .mod => some <$> `(tritonExpr| $a % ($b))
  | _ => return none

mutual
private partial def block (statements : List (TSyntax `tritonStmt)) : Follow (Array (TSyntax `tritonStmt)) :=
  return (← statements.toArray.mapM (one 1)).flatten

/-- The statement. It may be written once for each of several cases. `way` is the number of this one: 1, and
`2 * way` and `2 * way + 1` for its two parts. -/
private partial def one (way : Nat) (st : TSyntax `tritonStmt) : Follow (Array (TSyntax `tritonStmt)) := withRef st do
  let tracked := (← read).tracked
  if let some (name, test, yes, no) ← mixedIn? st then
    if way ≥ largestCases then lost name st
    -- What Triton visits is asked by place, so each test has one of its own.
    let place := match st.raw.getPos?, st.raw.getTailPos? with
      | some start, some stop => .atom (.synthetic start ⟨stop.byteIdx + way⟩ (canonical := Bool.true)) ""
      | _, _ => st.raw
    let test : Node := ⟨SourceBinding.placeAt place test.raw⟩
    -- The name is undefined in one case: the kernel has no value there.
    let defined? := match yes, no with
      | .ended, h | .missing, h => some (Bool.true, h)
      | h, .ended | h, .missing => some (Bool.false, h)
      | _, _ => none
    if let some (isEnded, defined) := defined? then
      let whole ← holds name
      let isKept := !(← get).full && !(← read).renamed.contains name && defined matches .number _ Bool.true
      setHolds name defined
      let new ← one (2 * way) st
      if (← holds name).same defined then setHolds name whole
      if isKept then return new
      modify fun s => { s with needed := name :: s.needed.filter (· != name) }
      let guard ← if isEnded then `(tritonStmt| if $test:tritonExpr { tl.__required(0) })
        else do
          let none : Array (TSyntax `tritonStmt) := #[]
          `(tritonStmt| if $test:tritonExpr { $none* } else { tl.__required(0) })
      return #[guard] ++ new
    modify fun s => { s with needed := name :: s.needed.filter (· != name) }
    let part (truth : Bool) (value : Holds) : Follow (Array (TSyntax `tritonStmt) × NameMap Holds) := do
      let before := (← get).holds
      for name in tracked do setHolds name ((← holds name).assume test truth)
      setHolds name value
      let new ← one (if truth then 2 * way else 2 * way + 1) st
      let after := (← get).holds
      modify ({ · with holds := before })
      return (new, after)
    let (first, afterFirst) ← part Bool.true yes
    let (second, afterSecond) ← part Bool.false no
    merge tracked afterFirst afterSecond fun _ a b => return .if_ test a b
    return #[← `(tritonStmt| if $test:tritonExpr { $first* } else { $second* })]
  let changes := tracked.filter fun name => !(bindings name st).isEmpty
  -- The lowering wants a value from before the statement for a name that only a part of it assigns. No
  -- read of the register comes to this one, because the name is a number there.
  let starting : Follow (Array (TSyntax `tritonStmt)) := do
    let names ← changes.filterM fun name => return (← read).renamed.contains name &&
      !(assignments name Bool.false st).isEmpty && !(← holds name).any (!· matches .number ..)
    names.toArray.mapM fun name => do
      let name := mkIdent name
      `(tritonStmt| $name:ident = 0)
  match viewStmt st with
  | .ok (.staticFor index start stop step body) =>
      let first ← starting
      return first ++ (← staticLoop st index start stop step body changes)
  | .ok (.branch arms otherwise) =>
      let first ← starting
      let new ← branch arms otherwise changes
      return first ++ (if new.size == 1 && new.all (·.raw.structEq st) then #[st] else new)
  | .ok (.while_ ..) | .ok (.for_ ..) =>
      let isIndex (name : Name) : Bool := (SourceBinding.loopIndex? st).map (·.eraseMacroScopes) == some name
      let before := (← get).holds
      let new ← outside st
      for name in changes do
        if isIndex name then setHolds name .register
        -- From the second iteration on, the register has the index of the inner loop.
        else if (bindings name st).all id then setHolds name (← holds name).unwritten
      let start ← get
      let mut result ← inside new
      -- The index of a `range` loop in the body is undefined from the second iteration on.
      let ended := (← get).holds
      let undefined := changes.filter fun name => !isIndex name &&
        ((ended.find? name).getD .missing).any (· matches .ended) && !((start.holds.find? name).getD .missing).any (· matches .ended)
      if !undefined.isEmpty then
        set start
        for name in undefined do setHolds name .unknown
        result ← inside new
      let new := result
      let after := (← get).holds
      merge changes before after fun name a b => do
        -- Triton goes back to the number from before the loop. A tensor stays one.
        if isIndex name then return .ended
        if a.same b then return a
        -- The register has the index of the inner loop then.
        if (bindings name st).all id then return a.unwritten
        -- Triton does not let a number become a tensor there.
        if a.any (· matches .number ..) && b.any (· matches .register) then lost name st
        let hasTensor (h : Holds) : Bool := h.any fun part => part matches .register | .unknown | .ended
        return if a matches .missing then a else if !hasTensor a && !hasTensor b then a.unwritten else .unknown
      return #[⟨new⟩]
  | .ok view =>
      let own := (assigned view).filter fun (name, _) => tracked.contains name
      let new ← match view, own with
        | .update _ op value, [(name, _)] =>
            if (← holds name) matches .register | .ended then outside st else
              -- The number and the value make the tensor that the name holds then.
              let index := mkIdent name
              let e : Node := ⟨← reads (← `(tritonExpr| $index:ident)).raw⟩
              let value : Node := ⟨← reads value.raw⟩
              let some value ← binary? op e value | lost name st
              pure (← `(tritonStmt| $index:ident = $value:tritonExpr)).raw
        | _, _ => outside st
      -- The number of a loop that a pass wrote out.
      let index? := match view, own with
        | .assign _ value, [(_, Bool.true)] => literalInteger? value
        | _, _ => none
      for (name, _) in own do
        -- The literal itself says that its assignment is one of a loop.
        setHolds name (← match index? with
          | some k => return .number (← integerSyntax k) Bool.true
          | none => return .register)
      if let .assignConstexpr name value := view then
        if let some type ← pythonType? (← fully value) then
          let slot : Family Slot := type.map fun type => .held { type }
          modify fun s => { s with known := { s.known with names := s.known.names.insert name slot } }
      -- This number is in each read then.
      if let (some _, [(name, _)]) := (index?, own) then
        if (← read).renamed.contains name then return #[]
      return #[⟨new⟩]
  | .error _ => return #[⟨← outside st⟩]

/-- The blocks of a statement. -/
private partial def inside (st : Syntax) : Follow Syntax := do
  let args ← st.getArgs.mapIdxM fun i arg => do
    if isBlock st i then return arg.setArgs ((← block (arg.getArgs.toList.map (⟨·⟩))).map (·.raw)) else return arg
  return st.setArgs args

private partial def branch (arms : List (Node × Body)) (otherwise : Body) (changes : List Name) :
    Follow (Array (TSyntax `tritonStmt)) := do
  let (test, body) :: rest := arms | block otherwise.toList
  withRef test do
    let whole ← fully test
    let test : Node := ⟨← reads test.raw⟩
    -- Triton may know the condition when it compiles, also for some constants only.
    let type ← knownType whole
    let decided := !type.any (·.isNone)
    let isPartly := !decided && type.any (·.isSome)
    -- Triton does not visit the other arm.
    if let some type ← pythonType? whole then
      match (type.map fun t => match pythonTruth t with | some (.known b) => some b | _ => none).only? with
      | some (some Bool.true) => return ← block body.toList
      | some (some Bool.false) => return ← match rest with
          | [] => block otherwise.toList
          | (next, _) :: _ => do
              if let some (name, _) ← mixed? next.raw then lost name next
              branch rest otherwise changes
      | _ => pure ()
    let before := (← get).holds
    let way (truth : Bool) (body : Follow (Array (TSyntax `tritonStmt))) : Follow (Array (TSyntax `tritonStmt) × NameMap Holds) := do
      if decided then for name in (← read).tracked do setHolds name ((← holds name).assume whole truth)
      let new ← body
      let after := (← get).holds
      modify ({ · with holds := before })
      return (new, after)
    let (yes, afterYes) ← way Bool.true (block body.toList)
    let (no, afterNo) ← way Bool.false <| match rest with
      | [] => block otherwise.toList
      | (next, _) :: _ => do
          -- A condition of its own may need the statement more than once.
          if let some (name, _) ← mixed? next.raw then lost name next
          branch rest otherwise changes
    merge changes afterYes afterNo fun name a b => do
      -- The lowering does not read a name after such an `if` that only this gives a value.
      if decided then return .if_ whole a.unwritten b.unwritten
      let old := (before.find? name).getD .missing
      if a.same b && a.same old then return a
      if isPartly then return .unknown
      -- Triton makes the number a tensor here, which the register of the name does not hold. Only a read
      -- of the name is an error then.
      if old.any (· matches .number ..) && (a.any (· matches .register) || b.any (· matches .register)) then return .unknown
      match old, a, b with
      -- Triton joins no numbers, and a name without a value on one path has none.
      | .missing, .register, .register => return .register
      | .missing, _, _ => return .missing
      -- The register has the index of a loop in one of the arms then.
      | old, _, _ => return if onlyNumbers name then old.unwritten else .unknown
    if no.isEmpty then return #[← `(tritonStmt| if $test:tritonExpr { $yes* })]
    return #[← `(tritonStmt| if $test:tritonExpr { $yes* } else { $no* })]
where
  all (name : Name) (body : Body) : List Bool := body.toList.flatMap (bindings name)
  onlyNumbers (name : Name) : Bool := (arms.flatMap (all name ·.2) ++ all name otherwise).all id

private partial def staticLoop (st : TSyntax `tritonStmt) (index : Name) (start stop step : Option Node) (body : Body)
    (changes : List Name) : Follow (Array (TSyntax `tritonStmt)) := do
  let new ← outside st
  let s ← get
  let config ← read
  let own := if config.renamed.contains index then .mkSimple s!"__index_{index}_{s.next}" else index
  let new := if own == index then new else new.setArg 1 (mkIdentFrom new[1] own)
  let ident := mkIdent own
  let value : Node ← `(tritonExpr| $ident:ident)
  -- The numbers of the loop, if they are one expression each.
  let number (x : Option Node) (usual : Int) : Follow (Option PyExpr) := match x with
    | none => return some (.int usual)
    | some x => do integer? (← fully x)
  let range := (← number start 0, ← number stop 0, ← number step 1)
  let form (e : PyExpr) : Follow (Option Node) := liftM (m := MacroM) (expression? config.names e).run
  let (first?, last?, runs) ← match range with
    | (some start, some stop, some (.int step)) =>
        let runs : PyExpr := if step > 0 then .compare .lt start stop else .compare .lt stop start
        let hasForm := ((Cases.truth runs .both : Cases Reject Bool) matches .ok _) || (← form runs).isSome
        let runs : Sum Node Bool ← match (Cases.truth runs .both : Cases Reject Bool), ← form runs with
          | .ok b, _ => pure (.inr b)
          | _, some e => pure (.inl e)
          | _, none => pure (.inr Bool.true)
        let later ← match ← form start with
          | some start => some <$> `(tritonExpr| ($value != $start))
          | none => pure none
        let last ← match PyExpr.lastIndex? start stop (.int step) with
          | some e => form e
          | none => pure none
        let step ← integerSyntax step
        pure (later.map (·, ← `(tritonExpr| ($value - $step))), if hasForm then last else none, runs)
    | _ => pure (none, none, Sum.inr Bool.true)
  -- Triton does not visit the body.
  if let .inr Bool.false := runs then return #[]
  let isShort := match range with
    | (some (.int start), some (.int stop), some (.int step)) => RangeForms.literalCount start stop step ≤ RangeForms.maxIterations
    | _ => Bool.false
  let before := s.holds
  let slot : Family Slot := .one (.held { type := .py (.int (.unknown (.name own .integer))) })
  let enter (holds : NameMap Holds) : Follow (Syntax × NameMap Holds) := do
    modify fun t => { t with holds, next := s.next + 1
                             known := { s.known with names := s.known.names.insert own slot } }
    if config.tracked.contains index then setHolds index (.number value (own == index))
    let new ← inside new
    -- Triton gives the name the index in each iteration. The lowering has to see this if the body
    -- gives it another value on some paths only.
    let isPartial := own != index && !(body.toList.flatMap (assignments index Bool.true)).isEmpty &&
      !SourceBinding.alwaysAssigns index (body.toList.map (·.raw))
    let new ← if !isPartial then pure new else do
      let name := mkIdent index
      let first ← `(tritonStmt| $name:ident = $value:tritonExpr)
      pure (new.setArgs (new.getArgs.mapIdx fun i arg => if isBlock new i then arg.setArgs (#[first.raw] ++ arg.getArgs) else arg))
    let after := (← get).holds
    modify fun t => { t with known := s.known }
    return (new, after)
  let (once, left) ← enter before
  let after := left
  let changes := changes.filter fun name => name == index || !((after.find? name).getD .missing).same ((before.find? name).getD .missing)
  let others := changes.filter (· != index)
  if own == index && !others.isEmpty && !(body.toList.flatMap (bindings index)).isEmpty then
    modify fun s => { s with assignedIndices := index :: s.assignedIndices.filter (· != index) }
  -- From the second iteration on, such a name holds what the one before left.
  let mut again := before
  for name in others do
    let (left, old) := ((after.find? name).getD .missing, (before.find? name).getD .missing)
    let next : Holds ← match first? with
      | some (later, previous) => pure (Holds.if_ later (← left.replace own previous).unwritten old)
      | none => pure (if left matches .register && old matches .register then Holds.register else Holds.unknown)
    again := again.insert name next.limited
  let (new, after) ← if others.isEmpty then pure (once, after) else enter again
  -- Unless each iteration leaves the same, what a later one begins with is not known.
  let same := others.all fun name => ((after.find? name).getD .missing).sameValue ((left.find? name).getD .missing)
  if let (Bool.false, Bool.true, (some (.int start), some (.int stop), some (.int step))) := (same, isShort, range) then
    set s
    -- The lowering knows these numbers only if the iterations are written out here.
    modify fun t => { t with needed := others ++ t.needed.filter (!others.contains ·) }
    let count := RangeForms.literalCount start stop step
    let mut out := #[]
    for st in ← RangeForms.iterations ident ((List.range count).map fun k => start + step * (k : Int)) body do
      match viewStmt st with
      | .ok (.assign (.name n) value) =>
          if n == own && own != index then setHolds index (.number value) else out := out ++ (← one 1 st)
      | _ => out := out ++ (← one 1 st)
    return out
  -- A name is a tensor in all of them if each iteration leaves it one.
  let isTensor (holds : NameMap Holds) (name : Name) : Bool := ((holds.find? name).getD .missing) matches .register
  let mut tensors := others.filter fun name => isTensor before name && isTensor after name
  let mut (new, after) := (new, after)
  if !same then
    for _ in [0:others.length + 1] do
      let assumed := tensors
      (new, after) ← enter (others.foldl (init := before) fun all name =>
        if assumed.contains name then all else all.insert name .unknown)
      let left := after
      tensors := assumed.filter (isTensor left)
      if tensors.length == assumed.length then break
  modify ({ · with holds := before })
  for name in changes do
    let old := (before.find? name).getD .missing
    let left := (after.find? name).getD .missing
    let left ← match left, last? with
      | .register, _ => pure left
      -- The lowering knows the last index of a short loop, and forgets the numbers of its body.
      | .number e _, some last =>
          let isShort := isShort && sameNode e value
          if name == index && isShort then pure (.number last (own == index)) else pure (← left.replace own last).unwritten
      | _, some last => pure (← left.replace own last).unwritten
      | _, none => pure .unknown
    setHolds name <| match runs with
      | .inr b => if b then left else old
      | .inl test => .if_ test left old
  return #[⟨new⟩]
end

/-- The kernel in which each read of such an index after its loop is a number, if that is another one. `names` gives the
constants, and `excluded` says that the condition of the kernel has all cases in which a read of the name
finds no value. `indices` are those of the source, where a loop that never runs still stands. -/
def lastIndices (context : Context) (slots : List (Name × Family Slot)) (names : Name → Option Node) (excluded : Name → Bool)
    (indices : List Name) (statements : Array (TSyntax `tritonStmt)) : MacroM (Option (Array (TSyntax `tritonStmt))) := do
  if indices.isEmpty then return none
  let isAssigned (name : Name) : Bool := (statements.toList.flatMap (bindings name)).contains Bool.false
  -- A constexpr that the kernel gives another value has another name in the text.
  let isBound (name : Name) : Bool := indices.contains name || isAssigned name
  let assignedNames := statements.toList.flatMap variablesOf
  let mut known : TypeState := { names := assignedNames.foldl (·.insert · variable_) {} }
  let mut start : NameMap Holds := {}
  for (name, slot) in slots do
    if indices.contains name then
      let constant? ← match slot.only? with
        | some (.held { type := .py n, .. } _) => (expression? names n.expr).run
        | _ => pure none
      start := start.insert name ((constant?.map (.number · Bool.false)).getD .register)
    unless isBound name do known := { known with names := known.names.insert name slot }
    if isBound name then
      known := { known with names := known.names.insert (.mkSimple ((SourceBinding.argumentName name).toString (escape := Bool.false))) slot }
  -- A loop writes the signed register of its index too. If the name has no value before the loop, the
  -- lowering keeps what the body assigns in the natural register only, and a read after the loop
  -- would find the index in the signed one.
  let mut renamed := indices.filter fun name => (start.find? name).isNone &&
    match statements.toList.flatMap (assignments name Bool.false) with
    | Bool.true :: rest => rest.contains Bool.false
    | _ => Bool.false
  -- Each round finds a name that needs a new index.
  for _ in [0:indices.length + 1] do
    let config : Config := { context, names, start, tracked := indices, renamed, excluded }
    let (new, state) ← (block statements.toList).run config |>.run { holds := start, known }
    if state.needed.isEmpty && renamed.isEmpty then return none
    let more := (state.needed.filter fun name => isAssigned name || (start.find? name).isSome) ++ state.assignedIndices
    let more := more.eraseDups.filter (!renamed.contains ·)
    if more.isEmpty then return some new
    renamed := more ++ renamed
  return none

end VeriTile.Triton.DSL.Walk
