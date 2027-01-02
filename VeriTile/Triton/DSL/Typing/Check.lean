import VeriTile.Triton.Checked.Declare
import VeriTile.Triton.DSL.Typing.Condition
import VeriTile.Triton.DSL.Typing.LastIndex
import VeriTile.Triton.DSL.Typing.PythonNames
import VeriTile.Triton.DSL.Typing.Position
import VeriTile.Triton.DSL.SourceBinding

/-
The walk over the kernel that is being elaborated.

Here the names of the surrounding Lean context get their types: a number is a named
constant of the kernel, a region a pointer, and a `FloatDType` a dtype parameter.
`checkKernel` throws the error of the walk at its place in the kernel. A kernel that Triton
rejects for some constants only gets a condition on them: `Typing/Required.lean` says whether it needs
one, and `Typing/Condition.lean` which one. Every other kernel goes to the lowering as it is.
-/

open Lean Meta Elab Term

namespace VeriTile.Triton.DSL.Walk
open Types View

/-- The error for a pointer whose element type nothing says. -/
def noElementType (name : String) : String :=
  s!"pointer `{name}` has no element type. Triton takes it from the call: declare it before the body, \
    `triton ({name} : *fp32) \{ … }`, or in the call signature"

/-- The Lean values of the constants, by the names that the walk gives them. -/
private abbrev Constants := IO.Ref (NameMap Expr)

private def Constants.add (constants : Constants) (name : Name) (value : Expr) : TermElabM Unit := do
  let value ← instantiateMVars value
  if value.hasMVar then return
  constants.modify fun all => if all.contains name then all else all.insert name value

/-- What a Lean value is for the kernel, or why it cannot be read. -/
private inductive Meaning where
  | slot (value : Family Slot)
  | unreadable (reason : String)

private def Meaning.of (type : TTy) : Meaning := .slot (.one (.held { type, constexpr := Bool.true }))

/-- A dtype for each value of the parameter. -/
private def eachDType (parameter : Name) (f : Elem → TTy) : Meaning :=
  let slot (d : FloatDType) : Family Slot := .one (.held { type := f (.ofFloatDType d), constexpr := Bool.true })
  .slot (.ofDType parameter (dtypes.map slot))

private def floatDType? (e : Expr) : Option FloatDType :=
  [(``FloatDType.real, .real), (``FloatDType.fp32, .fp32), (``FloatDType.fp16, .fp16), (``FloatDType.bf16, .bf16),
    (``FloatDType.f8e4, .f8e4), (``FloatDType.f8e5, .f8e5)].findSome? fun (name, d) =>
      if e.isConstOf name then some d else none

private def nameOf (e : Expr) (text : String) : MetaM Name := do
  let .fvar id := e | return .mkSimple text
  return (← id.getDecl).userName

/-- What the walk may know of a value, but does not need. Lean may take any time to compute
the value, or fail: `sumTo 200` runs out of its recursion depth. So `find` has a small
part of the usual limits, a failure is no answer, and nothing else stays of it. -/
private def optional {α} (find : TermElabM (Option α)) : TermElabM (Option α) := do
  let limited (context : Core.Context) : Core.Context :=
    let heartbeats := 1000 * 1000
    { context with
      maxRecDepth := min context.maxRecDepth (context.currRecDepth + 256)
      maxHeartbeats := if context.maxHeartbeats == 0 then heartbeats else min context.maxHeartbeats heartbeats }
  tryCatchRuntimeEx (withCurrHeartbeats <| withTheReader Core.Context limited <| withoutModifyingState find) fun _ => return none

/-- A `FloatDType` that is known or a parameter. -/
private def dtypeMeaning (constants : Constants) (e : Expr) (text : String) (f : Elem → TTy) : TermElabM Meaning := do
  let e := (← optional do return some (← whnf (← zetaReduce e))).getD e
  match floatDType? e with
  | some d => return .of (f (.ofFloatDType d))
  | none =>
      let name ← nameOf e text
      constants.add name e
      return eachDType name f

/-- A pointer to a region, by the element type of the region. -/
private def pointerMeaning (constants : Constants) (type : Expr) (text : String) : TermElabM Meaning := do
  let elem ← instantiateMVars type
  if elem.isAppOfArity ``FloatDType.toTileDType 1 then return ← dtypeMeaning constants elem.appArg! text .ptr
  match (← whnf elem).constName? with
  | some ``TileDType.fp32 => return .of (.ptr .fp32)
  | some ``TileDType.fp16 => return .of (.ptr .fp16)
  | some ``TileDType.bf16 => return .of (.ptr .bf16)
  | some ``TileDType.f8e4 => return .of (.ptr .fp8e4nv)
  | some ``TileDType.f8e5 => return .of (.ptr .fp8e5)
  | some ``TileDType.int | some ``TileDType.nat => return .of (.ptr .int32)
  | some ``TileDType.bool => return .of (.ptr .int1)
  | _ => return .unreadable (noElementType text)

/-- The number that a value is, if Lean computes it: for example one that `let` or
`def` gives a name. -/
private def integer? (kind : ConstantKind) (value : Expr) : TermElabM (Option PyNum) := optional do
  let value ← whnf (← zetaReduce (← instantiateMVars value))
  match kind with
  | .bool =>
      if value.isConstOf ``Bool.true then return some (.bool (.known Bool.true))
      if value.isConstOf ``Bool.false then return some (.bool (.known Bool.false))
      return none
  | .natural => return (value.nat? <|> value.rawNatLit?).map fun n => .int (.known n)
  | .integer =>
      if value.isAppOfArity ``Int.ofNat 1 || value.isAppOfArity ``Int.negSucc 1 then
        let n ← whnf value.appArg!
        let some n := n.nat? <|> n.rawNatLit? | return none
        return some (.int (.known (if value.isAppOfArity ``Int.ofNat 1 then n else -(n + 1))))
      return value.int?.map fun n => .int (.known n)
  | _ => return none

/-- A natural number or an integer of Lean, as Python computes it. So `n + 1` in a term
is known to be positive, and is the same number as `n + 1` in the kernel. What is no sum,
product or the like is a constant with its text. -/
private partial def integerExpr (constants : Constants) (value : Expr) : TermElabM PyExpr := do
  let value := (← zetaReduce (← instantiateMVars value)).consumeMData
  let isNat := (← whnfR (← inferType value)).isConstOf ``Nat
  let kind : ConstantKind := if isNat then .natural else .integer
  if let some (.int (.known n)) ← integer? kind value then return .int n
  -- The value of a `let` may have numbers for which Lean has not found the instance yet.
  if value.isAppOfArity ``OfNat.ofNat 3 then
    if let some n := value.getAppArgs[1]!.rawNatLit? then return .int n
  let atom (_ : Unit) : TermElabM PyExpr := do
    -- Such a part cannot be written in the kernel. The whole value has a name then.
    if value.hasMVar then throwError "a part of the value is not known yet"
    let text ← match value with
      | .fvar id => pure (ErrorText.nameText (← id.getDecl).userName)
      | _ => pure s!"{← ppExpr value}"
    constants.add (.mkSimple text) value
    return .name (.mkSimple text) kind
  let args := value.getAppArgs
  let two (f : PyExpr → PyExpr → PyExpr) (a b : Expr) : TermElabM PyExpr := return f (← integerExpr constants a) (← integerExpr constants b)
  match value.getAppFn.constName?, args with
  | some ``HAdd.hAdd, #[_, _, _, _, a, b] => two (.binary .add) a b
  | some ``HMul.hMul, #[_, _, _, _, a, b] => two (.binary .mul) a b
  | some ``HSub.hSub, #[_, _, _, _, a, b] =>
      -- The difference of two natural numbers is not negative in Lean.
      let difference ← two (.binary .sub) a b
      return if isNat then .extremum Bool.true difference (.int 0) else difference
  | some ``HDiv.hDiv, #[_, _, _, _, a, b] | some ``HMod.hMod, #[_, _, _, _, a, b] =>
      let .int divisor ← integerExpr constants b | atom ()
      if divisor ≤ 0 then return ← atom ()
      return .binary (if value.getAppFn.constName? == some ``HDiv.hDiv then .floordiv else .mod) (← integerExpr constants a) (.int divisor)
  | some ``Neg.neg, #[_, _, a] => return .neg (← integerExpr constants a)
  | some ``Max.max, #[_, _, a, b] => two (.extremum Bool.true) a b
  | some ``Min.min, #[_, _, a, b] => two (.extremum Bool.false) a b
  | some ``Nat.succ, #[a] => return .binary .add (← integerExpr constants a) (.int 1)
  | some ``Nat.cast, #[_, _, a] | some ``Int.ofNat, #[a] => integerExpr constants a
  | _, _ => atom ()

/-- A number whose type Lean does not know yet, such as `m` of `let m := 4` or of
`fun m => …`. The lowering decides the type, by what the number is: a natural number
if nothing in it says more. -/
private def untypedNumber (constants : Constants) (type value : Expr) (text : String) : TermElabM Meaning := do
  constants.add (.mkSimple text) value
  let whole ← zetaReduce (← instantiateMVars value)
  let uses (name : Name) : Bool := (whole.find? (·.isConstOf name)).isSome
  if uses ``OfScientific.ofScientific then return .of (constantType .float text)
  let kind : ConstantKind := if uses ``Neg.neg || uses ``Int.negSucc then .integer else .natural
  let known ← optional <| withoutErrToSorry do
    unless ← isDefEq type (mkConst (if kind == .natural then ``Nat else ``Int)) do return none
    synthesizeSyntheticMVars
    integer? kind value
  return .of <| match known with
    | some n => .py n
    | none => constantType kind text

/-- The types of a constexpr, in the order in which the lowering tries them for a
value of another type. -/
private def numberTypes : List (Name × ConstantKind) :=
  [(``Nat, .natural), (``Int, .integer), (``Real, .float), (``Bool, .bool)]

private def meaning (constants : Constants) (value : Expr) (text : String) : TermElabM Meaning := do
  let written ← instantiateMVars (← inferType value)
  -- `def Size := Nat` is `Nat` too.
  let type ← whnfR written
  if type.getAppFn.isMVar then return ← untypedNumber constants type value text
  let type ← if numberTypes.any (type.isConstOf ·.1) || type.isAppOf ``Region then pure type else whnf type
  let constant (value : Expr) (kind : ConstantKind) : TermElabM Meaning := do
    match ← integer? kind value with
    | some n => return .of (.py n)
    | none =>
        if kind matches .natural | .integer then
          if let some e ← optional (some <$> integerExpr constants value) then
            -- A natural number `n` stays the same constant where Lean makes it an integer.
            let isOwnName := match e with
              | .name _ own => own == kind
              | _ => Bool.false
            unless isOwnName do return .of (.py (.int (.unknown e)))
        constants.add (.mkSimple text) value
        return .of (constantType kind text)
  match type.getAppFn.constName? with
  | some ``String =>
      constants.add (.mkSimple text) value
      return .of (constantType .string text)
  | some ``FloatDType => dtypeMeaning constants value text .dtype
  | some ``Region => pointerMeaning constants type.appArg! text
  | _ =>
      for (name, kind) in numberTypes do
        if type.isConstOf name then return ← constant value kind
      -- `Fin n`, `ℕ+` and a proposition that Lean decides: Lean has a coercion.
      for (name, kind) in numberTypes do
        let coerced? ← optional do match ← coerce? value (mkConst name) with
          | .some e => return some e
          | _ => return none
        if let some coerced := coerced? then return ← constant coerced kind
      return .unreadable s!"`{text}` has the Lean type `{← ppExpr written}`; a constexpr has the type \
        `Nat`, `Int`, `ℝ` or `Bool`"

/-- The value of a term as it stands, or nothing if Lean has an error there. -/
private def valueOf? (term : Syntax) : TermElabM (Option Expr) :=
  tryCatchRuntimeEx (withoutModifyingState <| withoutErrToSorry do
    let value ← elabTerm term none
    synthesizeSyntheticMVarsNoPostponing
    let value ← instantiateMVars value
    return if value.hasMVar then none else some value) fun _ => return none

private partial def names (stx : Syntax) (found : NameSet) : NameSet :=
  match stx with
  | .ident _ _ name _ => found.insert name
  | .node _ _ args => args.foldl (fun found arg => names arg found) found
  | _ => found

private partial def terms (stx : Syntax) (found : Std.HashMap String Syntax) : Std.HashMap String Syntax :=
  match (⟨stx⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $($term:term)) => match leanValue term.raw with
      | .argument _ | .integerArgument _ => found
      | .constant .. | .untyped _ => found.insertIfNew (termText term) term
  | _ =>
      let args := stx.getArgs
      args.zipIdx.foldl (init := found) fun found (arg, i) =>
        -- `tl.static_range($(term))` is a form of its own.
        let isTerm := i > 0 && (args[i - 1]?.any fun mark => mark.isAtom && mark.getAtomVal.trimAscii.toString == "$(")
        if !isTerm then terms arg found else match leanValue arg with
          | .argument _ | .integerArgument _ => found
          | .constant .. | .untyped _ => found.insertIfNew (termText arg) arg

/-- What the names of the Lean context are for the kernel. -/
private def readNames (constants : Constants) (statements : Array (TSyntax `tritonStmt)) :
    TermElabM (List (Name × Family Slot) × NameMap String) := do
  let context ← getLCtx
  let mut slots := []
  let mut unreadable := {}
  for name in (statements.foldl (fun found st => names st.raw found) {}).toList do
    for name in (if name.isAtomic then [name] else [name.getRoot, name]) do
      if slots.any (·.1 == name) || ["tl", "triton", "libdevice"].contains name.getRoot.toString then continue
      -- An argument that the kernel assigns has another name in the context.
      let decl? := (context.findFromUserName? name).or (context.findFromUserName? (SourceBinding.argumentName name))
      let value? ← match decl? with
        | some decl => pure (some decl.toExpr)
        | none => if name.isAtomic && (← resolveGlobalName name).isEmpty then pure none else valueOf? (mkIdent name)
      let some value := value? | continue
      match ← meaning constants value (ErrorText.nameText name) with
      | .slot value => slots := (name, value) :: slots
      -- The definition that Lean elaborates has its own name in the context.
      | .unreadable reason => unless decl?.any (·.isAuxDecl) do unreadable := unreadable.insert name reason
  -- The grammar has words of its own for two dtype parameters.
  for (word, name) in [(`DTYPE, `dtype), (`OUT_DTYPE, `out_dtype)] do
    if let some decl := context.findFromUserName? name then
      if let .slot value ← meaning constants decl.toExpr (ErrorText.nameText word) then slots := (word, value) :: slots
  return (slots, unreadable)

/-- A Lean value as a term, by its name where it has one that says which value it is. -/
private def valueSyntax (value : Expr) : TermElabM Term := do
  if let .fvar id := value then
    let name ← id.getUserName
    if ((← getLCtx).findFromUserName? name).any (·.fvarId == id) then return mkIdent name
  exprToSyntax value

/-- A constant in a kernel. The DSL reads the name of an integer or a real number as the
constant that it is, and the name of a Bool only where it stands alone. -/
private def constantSyntax (value : Expr) : TermElabM (Option Node) := do
  let term ← valueSyntax value
  let type ← whnfR (← instantiateMVars (← inferType value))
  let named := term.raw.isIdent && (type.isMVar || [``String, ``Nat, ``Int, ``Real].any (type.isConstOf ·))
  if named then
    let name : Ident := ⟨term.raw⟩
    return some (← `(tritonExpr| $name:ident))
  let is (name : Name) : TermElabM Bool := withoutModifyingState (isDefEq type (mkConst name))
  if ← is ``Bool then return some (← `(tritonExpr| $(($term : Bool))))
  if ← is ``Nat then return some (← `(tritonExpr| $(($term : Nat))))
  if ← is ``Int then return some (← `(tritonExpr| $(($term : Int))))
  if ← is ``Real then return some (← `(tritonExpr| $(($term : ℝ))))
  return none

/-- A kernel that the walk accepts. -/
structure Checked where
  /-- The reads of names that have no value for some constants. -/
  unbound : List Failure
  /-- The kernel that is lowered, if it is not the one that was given. -/
  statements : Option (Array (TSyntax `tritonStmt))
  /-- The place before the first statement, for the lowering. -/
  types : Thunk Position := .pure {}

/-- The same before the condition is written. -/
private structure Accepted extends Checked where
  /-- What the constants must satisfy. It stays an expression, as its syntax belongs to one elaboration. -/
  condition : Option Checked.KernelTest := none

private def Accepted.write (accepted : Accepted) (original : Array (TSyntax `tritonStmt)) : TermElabM Checked := do
  let some condition := accepted.condition | return accepted.toChecked
  let test ← exprToSyntax (← condition.term)
  let required ← `(tritonStmt| tl.__required($(($test : Bool))))
  return { accepted.toChecked with statements := some (#[required] ++ accepted.statements.getD original) }

/-- All that `checkKernel` knows of a kernel. -/
private structure Given where
  statements : Array (TSyntax `tritonStmt)
  places : Array (Option String.Pos.Raw)
  slots : List (Name × Family Slot)
  terms : List (String × Option (Family Slot))
  constants : List (Name × Expr)

private def Given.same (a b : Given) : Bool :=
  let sameSlot (x y : Family Slot) : Bool := x.sameTable y
  a.places == b.places && a.statements == b.statements && a.constants == b.constants
    && a.slots.length == b.slots.length && (a.slots.zip b.slots).all (fun (x, y) => x.1 == y.1 && sameSlot x.2 y.2)
    && a.terms.length == b.terms.length && (a.terms.zip b.terms).all fun
      | ((s, some x), (t, some y)) => s == t && sameSlot x y
      | ((s, none), (t, none)) => s == t
      | _ => Bool.false

/-- The last kernel that passed. Several elaborators may try a kernel with a call signature one after
another, and each asks for the same check. -/
private initialize lastChecked : IO.Ref (Option (Given × Accepted)) ← IO.mkRef none

/-- So much may the tables take that also have the numbers outside 64 bits and the zero divisors
(`TypeState.work`): about two seconds. The condition of a larger kernel does not have these numbers. -/
private def largestWork : Nat := 4000

/-- So much may the tables take for a kernel that reuses the index name of a loop around it: about half a minute. -/
private def largestReusedWork : Nat := 13000

/-- The condition of the kernel, as an expression from `check` or as the statements that the walk writes. -/
private def conditionStatements (ctx : Context) (slots : List (Name × Family Slot)) (constants : Constants) (statements : Array (TSyntax `tritonStmt))
    (requirement : Requirement) : TermElabM (Array (TSyntax `tritonStmt) × Option Checked.KernelTest) := do
  let reading : Checked.Reading := { slots, terms := ctx.terms, constants := ← constants.get, statements, visited := requirement.visited }
  match ← Checked.conditionOf reading with
  | .always => return (#[], none)
  | .never byTriton =>
      if byTriton then throwError "Triton rejects this kernel for every value of its constexprs"
      else throwError "this kernel has no value for any value of its constexprs: Triton rejects it, or accepts it only where a \
        constexpr is so large that it has another type than usual, and the DSL does not have the kernel with this type"
  | .on test => return (#[], some test)
  | .uncovered reason => return (← liftMacroM (requirement.conditions reason), none)

/-- Throws the error of the kernel, if Triton rejects it for every value of its constants. -/
def checkKernel (statements : Array (TSyntax `tritonStmt)) : TermElabM Checked := do
  profileitM Exception "triton typing" (← getOptions) do
  let constants : Constants ← IO.mkRef {}
  let (slots, unreadable) ← readNames constants statements
  let mut types := {}
  for (text, term) in (statements.foldl (fun found st => terms st.raw found) {}).toList do
    if let some value ← valueOf? term then
      types := types.insert text <| match ← meaning constants value text with
        | .slot slot => .ok slot
        | .unreadable reason => .error reason
  let ctx : Context := { terms := types, unreadable }
  let given : Given := {
    statements, places := statements.map (·.raw.getPos?), slots, terms := types.toList.map fun (text, slot) => (text, slot.toOption),
    constants := (← constants.get).toList }
  let known? := (← lastChecked.get).bind fun (last, accepted) => if last.same given then some accepted else none
  let accepted ← match known? with
    | some accepted => pure accepted
    | none => do
        let accepted ← check ctx slots constants statements
        lastChecked.set (some (given, accepted))
        pure accepted
  Checked.declareData { slots, terms := types, constants := ← constants.get, statements }
  return { ← accepted.write statements with types := .mk fun _ => .start ctx slots statements.toList }
where check (ctx : Context) (slots : List (Name × Family Slot)) (constants : Constants) (statements : Array (TSyntax `tritonStmt)) :
    TermElabM Accepted := do
  -- A loop reuses the index name of a loop around it.
  let isMarked := statements.any (RangeForms.isMark ·.raw)
  let limits := if isMarked then { ctx with largestWork := largestReusedWork, reusesIndex := Bool.true } else ctx
  let state := walkKernel limits slots statements.toList
  let errors? := if limits.stops state then none else state.firstErrorsWithin? limits.largestWork
  let some errors := errors?
    | throwError "loops of this kernel reuse the index names of loops around them, and its names then have so many values that the DSL \
        cannot follow them; use other names for the indices"
  if let some failure := state.rejection? (errors := errors) then
    throwErrorAt failure.place "{failure.error.message}"
  let unbound := state.unboundReads errors
  let indices := (statements.toList.flatMap allStaticIndices).eraseDups
  let usual := state.rejectedCases errors
  let needed := usual.any (·.unstated.any id)
  unless !indices.isEmpty || needed do return { unbound, statements := none }
  -- The syntax of the constants.
  let forms (_ : Unit) : TermElabM (NameMap Node × NameMap Term) := do
    let mut names : NameMap Node := {}
    let mut dtypes : NameMap Term := {}
    for (name, value) in (← constants.get).toList do
      if (← whnfR (← inferType value)).isConstOf ``FloatDType then dtypes := dtypes.insert name (← valueSyntax value)
      else if let some constant ← constantSyntax value then names := names.insert name constant
    return (names, dtypes)
  -- The kernel with its condition, which also has the numbers that are errors, but no usual ones.
  let condition (_ : Unit) : TermElabM Accepted := do
    let walk (ctx : Context) (allAnswers : Bool) : TypeState := walkKernel ctx slots statements.toList allAnswers (visits := Bool.true)
    -- The tables of this walk are not smaller than those of the usual one.
    let whole? : Option (TypeState × _) := do
      if state.work > largestWork then none
      let whole := walk { limits with largestWork } Bool.true
      if { limits with largestWork }.stops whole then none
      return (whole, ← whole.firstErrorsWithin? (some largestWork))
    let visited (_ : Unit) : TypeState := match whole? with
      | some (whole, _) => whole
      | none => walk ctx Bool.false
    let (state, errors) := whole?.getD (state, errors)
    if let some failure := state.rejection? (errors := errors) then
      throwErrorAt failure.place "{failure.error.message}"
    let unbound := state.unboundReads errors
    let cases := state.rejectedCases errors
    -- A number that is not usual may have another type, with which Triton accepts what it else
    -- rejects. The kernel that is lowered has the usual type, so it has no value there.
    let union (tables : List (Family Bool)) : Family Bool := tables.foldl (·.map₂ (· || ·) ·) (.one Bool.false)
    let outside (known : Family Bool) (part : Family Bool) : Bool := (part.map₂ (· && !·) known).any id
    let all := union (cases.map (·.all))
    let added := usual.map fun rejected => { rejected with parts := rejected.parts.filter (outside all) }
    let more := union (added.flatMap (·.parts))
    let cases := cases.map (fun rejected => { rejected with parts := rejected.parts.filter (outside more) }) ++
      added.filter (!·.parts.isEmpty)
    let (names, dtypes) ← forms ()
    let (requirement?, excluded, excluding) ← liftMacroM (requiring visited cases (names.find? ·) (dtypes.find? ·) statements)
    let (required, condition) ← match requirement? with
      | none => pure (none, none)
      | some requirement => do
          let (written, condition) ← conditionStatements ctx slots constants statements requirement
          pure (some (written ++ requirement.statements), condition)
    if isMarked then return { unbound, statements := some (← liftMacroM (pythonNames ctx slots (names.find? ·) (required.getD statements))), condition }
    let some new ← liftMacroM (lastIndices ctx slots (names.find? ·) excluded indices (required.getD statements))
      | return { unbound, statements := required, condition }
    -- The condition of the kernel may exclude one of the cases of a statement.
    -- A number that is not usual leads to no other part.
    let again (_ : Unit) : TypeState := walkKernel ctx slots new.toList (visits := Bool.true)
    return { unbound, statements := some (← liftMacroM (withoutExcluded again excluding new)).1, condition }
  if needed || isMarked then return ← condition ()
  -- A read of an index after its loop is a number that the DSL writes, so the kernel has the
  -- condition that this number fits.
  let (names, _) ← forms ()
  let excluded (name : Name) : Bool := !usual.any (·.unbound.any (·.1 == name))
  if (← liftMacroM (lastIndices ctx slots (names.find? ·) excluded indices statements)).isNone then return { unbound, statements := none }
  condition ()

/-- Runs `lower`, the lowering of a kernel with these reads of names that have no value
for some constants. The lowering has no such constants, and takes the name for a term
of Lean. So an error at the place of the read is that of the name. -/
def explainingUnbound {α} (reads : List Failure) (lower : TermElabM α) : TermElabM α := do
  if reads.isEmpty then return ← lower
  let at? (pos stop : String.Pos.Raw) : Option Failure := reads.find? fun read =>
    match read.place.getPos?, read.place.getTailPos? with
    | some first, some last => (pos ≤ first && last ≤ stop) || (first ≤ pos && stop ≤ last)
    | _, _ => Bool.false
  let throwRead (read : Failure) : TermElabM α :=
    if read.unbound.isNone then throwErrorAt read.place "{read.error.message}"
    else throwErrorAt read.place "{read.error.message}. The DSL lowers one kernel for every value of the constexprs, \
      so give the name a value on every path"
  let before ← Core.getAndEmptyMessageLog
  let result ← try Except.ok <$> lower catch error => pure (.error error)
  let messages ← Core.getMessageLog
  Core.setMessageLog (before ++ messages)
  if let .error error := result then
    let pos := error.getRef.getPos?.getD ⟨0⟩
    if let some read := at? pos (error.getRef.getTailPos?.getD pos) then return ← throwRead read
  let lines ← getFileMap
  for message in messages.toList do
    if message.severity == .error then
      let pos := lines.ofPosition message.pos
      if let some read := at? pos ((message.endPos.map lines.ofPosition).getD pos) then
        Core.setMessageLog before
        return ← throwRead read
  match result with
  | .ok value => return value
  | .error error => throw error

end VeriTile.Triton.DSL.Walk
