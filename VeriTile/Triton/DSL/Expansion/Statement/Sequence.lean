/-
VeriTile.Triton.DSL.Expansion.Statement.Sequence

The expansion of a list of statements, one after the other.
-/

import VeriTile.Triton.DSL.Expansion.Returns
import VeriTile.Triton.DSL.Expansion.Statement.Assignment
import VeriTile.Triton.DSL.Expansion.Statement.Memory
import VeriTile.Triton.DSL.Expansion.Statement.Check
import VeriTile.Triton.DSL.Expansion.Statement.ControlFlow
import VeriTile.Triton.DSL.Types

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000

namespace VeriTile.Triton.DSL

/-- The body of a `while` loop (`true`) or a `range` loop. -/
def loopSuite? (loop : Syntax) : Option (Bool × List (TSyntax `tritonStmt)) := do
  let args := loop.getArgs
  let word (raw : Syntax) : String := if raw.isAtom then raw.getAtomVal.trimAscii.toString else ""
  let first := word (args[0]?.getD .missing)
  guard (["for", "tl.for", "while"].contains first)
  guard !(args.any fun arg => (word arg).startsWith "tl.static_range")
  let place ← args.findIdx? (word · == "{")
  let suite ← args[place + 1]?
  return (first == "while", suite.getArgs.toList.map (⟨·⟩))

/-- Reject a loop that carries a block pointer which Triton cannot replace by its
offsets. `all` is for a `while` loop, where every carried one is such a pointer;
in a `range` loop it is one of `lost`. -/
def rejectCarriedPointer (env : Env) (all : Bool) (lost : List String) (loop : Syntax)
    (body rest : List (TSyntax `tritonStmt)) : MacroM Unit := do
  let written := (PythonForms.writtenNames loop).eraseDups.filter fun name => env.any (·.1 == name.toString)
  let (pointers, results) := written.partition fun name =>
    (env.find? (·.1 == name.toString)).any (·.2.1 == .blockPtr)
  for name in pointers do
    if (all || lost.contains name.toString) &&
        BlockPointers.carriedThrough (BlockPointers.pointerValue env) pointers body name &&
        BlockPointers.usesLoop results body rest then
      Macro.throwErrorAt loop ("`" ++ name.eraseMacroScopes.toString ++ "` is a block pointer that the loop carries \
        to its next iteration " ++ (if all then "of a `while` loop" else "after an `if` chose it") ++ "; Triton cannot \
        compile this. Make the block pointer inside the iteration and carry its offsets")

/-- The variables that the suites of a loop assign, loop indices left out. -/
def assignedInLoop (loop : Syntax) : List String :=
  let rec indices (fuel : Nat) (raw : Syntax) : List Name := match fuel with
    | 0 => []
    | fuel + 1 =>
        let here := if raw.getNumArgs ≥ 2 && raw[0].isAtom && raw[1].isIdent &&
            ["for", "tl.for", "tl.static_range"].contains raw[0].getAtomVal.trimAscii.toString then [raw[1].getId] else []
        here ++ raw.getArgs.toList.flatMap (indices fuel)
  let loops := indices 64 loop
  ((Constants.suiteNames loop).filter (!loops.contains ·)).map (·.toString) |>.eraseDups

/-- Whether a statement is a `tl.static_range` loop, in either spelling. -/
def isStaticLoop (raw : Syntax) : Bool :=
  (raw.getNumArgs ≥ 1 && raw[0].isAtom &&
      ["tl.static_range", "tl.__python_range"].contains (raw[0].getAtomVal.trimAscii.toString)) ||
    (RangeForms.staticLoop? raw).isSome

/-- Whether a kept `tl.static_range` loop is short enough to be written out. -/
def isShortStaticLoop (st : TSyntax `tritonStmt) : Bool :=
  match st with
  | `(tritonStmt| tl.static_range $_:ident in $n:num { $_:tritonStmt* }) => n.getNat ≤ RangeForms.maxIterations
  | _ => Bool.false

/-- The names that a suite assigns, and whether Triton holds each at the end of
the suite as a constexpr, the index of a `tl.static_range` loop, or as a tensor. -/
partial def namesAfterSuite (suite : List Syntax) : List (Name × Bool) :=
  suite.foldl (init := []) fun known st =>
    let now := namesAfter st
    now ++ known.filter fun (name, _) => !now.any (·.1 == name)
where
  namesAfter (st : Syntax) : List (Name × Bool) :=
    let word := if st.getNumArgs ≥ 1 && st[0].isAtom then st[0].getAtomVal.trimAscii.toString else ""
    let suites := (List.range st.getNumArgs).filterMap fun i =>
      if i > 0 && st[i-1].isAtom && st[i-1].getAtomVal.trimAscii.toString == "{" then
        some (st[i].getArgs.toList) else none
    if word == "if" || word == "tl.if" then
      match literalTruth? ⟨st[1]⟩, suites with
      | some Bool.true, yes :: _ => namesAfterSuite yes
      | some Bool.false, _ :: no :: _ => namesAfterSuite no
      | some Bool.false, _ => []
      | _, _ => suites.flatMap namesAfterSuite
    else if ["for", "tl.for", "while", "tl.while", "tl.static_range"].contains word then
      let static := isStaticLoop st
      let body := suites.flatMap namesAfterSuite
      if word.endsWith "while" then body else
        let index := st[1].getId
        (index, static) :: body.filter (·.1 != index)
    else if st.isOfKind nullKind then namesAfterSuite st.getArgs.toList
    -- An unrolled loop gives its index a number.
    else (Constants.assignedNames st).map (·, st.getNumArgs == 3 && isPythonIndexLiteral st[2])

/-- The loop indices that a statement leaves behind, and whether Triton holds
each as a constexpr. A `tl.static_range` loop and an `if` that Triton decides
leave the indices of the loops inside them too, a runtime `if` those that are
tensors on both paths, and a `range` or `while` loop none of its body. -/
partial def loopIndicesAfter (env : Env) (st : Syntax) : List (Name × Bool) :=
  after st
where
  own : List Name := Constants.assignedNames st
  word (st : Syntax) : String :=
    if st.getNumArgs ≥ 1 && st[0].isAtom then st[0].getAtomVal.trimAscii.toString else ""
  suites (st : Syntax) : List (List Syntax) := (List.range st.getNumArgs).filterMap fun i =>
    if i > 0 && st[i-1].isAtom && st[i-1].getAtomVal.trimAscii.toString == "{" then
      some (st[i].getArgs.toList) else none
  afterSuite (suite : List Syntax) : List (Name × Bool) :=
    suite.foldl (init := []) fun known st =>
      let assigned := Constants.assignedNames st
      after st ++ known.filter fun (name, _) => !assigned.contains name
  after (st : Syntax) : List (Name × Bool) :=
    if st.isOfKind nullKind then afterSuite st.getArgs.toList
    else if ["for", "tl.for", "tl.static_range"].contains (word st) then
      let index := st[1].getId
      let static := isStaticLoop st
      -- The body may leave the index of a loop inside it under the same name.
      let body := if static then (suites st).flatMap afterSuite else []
      (index, static && body.lookup index != some Bool.false) :: body.filter (·.1 != index)
    else if ["if", "tl.if"].contains (word st) then
      let paths := (suites st).map afterSuite
      -- What the statement itself assigns is not in the environment.
      let reads := st[1].find? fun part => part.isIdent && own.contains part.getId
      let decided := reads.isNone && (compileTimeConstant env ⟨st[1]⟩ || staticConditionSyntax env ⟨st[1]⟩)
      if decided then
        paths.flatten.filter fun (name, constexpr) =>
          paths.all fun path => (path.lookup name).all (· == constexpr)
      else match paths with
        | [yes, no] => yes.filter fun (name, constexpr) => !constexpr && no.lookup name == some Bool.false
        | _ => []
    else []

/-- `st` may give a tensor descriptor an entry of its shape or its strides
(`descriptorCreation?`), which must be a scalar number. Triton converts an entry of the
shape to int32, which changes a large number of a wider or an unsigned type; the result
is the statement with that conversion. -/
def descriptorExtent (env : Env) (st : TSyntax `tritonStmt) : MacroM (TSyntax `tritonStmt) := do
  let `(tritonStmt| $target:ident = $e:tritonExpr) := st | return st
  let name := target.getId.eraseMacroScopes.toString
  unless name.startsWith "__desc_" && !name.endsWith "_base" do return st
  let isShape := (name.splitOn "_shape_").length > 1
  let entry := match e with
    | `(tritonExpr| tl.to_tensor($entry:tritonExpr).to(tl.int64)) | `(tritonExpr| tl.cast($entry:tritonExpr, tl.int64)) => entry
    | _ => e
  let ctx := "tl.make_tensor_descriptor"
  if (pythonConstant? entry).any (·.1) || (isPythonNumber env entry && !certainPythonInteger env entry && !pythonBoolean env entry) then
    Macro.throwErrorAt entry (ctx ++ ": an entry of the shape or the strides must be an integer; Triton rejects a Python float")
  if let some value := literalInteger? entry then
    if isShape && !(-(2 ^ 31) ≤ value && value < 2 ^ 31) then
      Macro.throwErrorAt entry (ctx ++ s!": Triton holds an entry of the shape in int32, and {value} does not fit")
  checkDescriptorScalar expandExpr env ctx "an entry of the shape or the strides" entry
  match integerType? env entry with
  | some (.tensor signed width) =>
      if isShape && (width > 32 || (width == 32 && !signed)) then
        `(tritonStmt| $target:ident = tl.cast(tl.cast($entry:tritonExpr, tl.int32), tl.int64))
      else return st
  | _ => return st

/-- The register of the index of the kept `tl.static_range` loops over `name` in `st`;
`none` where they differ. -/
partial def staticIndexCarrier? (st : Syntax) (name : Name) : Option DInfo :=
  match (carriers st).eraseDups with
  | [carrier] => some carrier
  | _ => none
where
  carriers (raw : Syntax) : List DInfo :=
    let args := raw.getArgs
    let own := if isStaticLoop raw && raw[1].isIdent && raw[1].getId == name then
        let header := args.toList.takeWhile fun arg => !(arg.isAtom && arg.getAtomVal.trimAscii.toString == "{")
        let signed := header.any fun arg =>
          arg.isAtom && ["ascending", "descending"].contains (arg.getAtomVal.trimAscii.toString)
        [if signed then DInfo.int else DInfo.nat]
      else []
    own ++ args.toList.flatMap carriers

/-- An index in `indices` whose number before `st` is not in the register that the kept
loops over it in `st` have: the name, the same number in their register, and the
environment with it. A negative number has no natural register. -/
def convertedIndex? (st : Syntax) (indices : List (Name × Bool)) (env : Env) :
    MacroM (Option (String × DInfo × TSyntax `term × Env)) :=
  indices.findSomeM? fun (index, constexpr) => do
    let name := index.toString
    let known := envPythonInteger? env name
    unless constexpr && (known.isSome || envIsPythonIndex env name) do return none
    let some before := env.find? (·.1 == name) | return none
    let some carrier := staticIndexCarrier? st index | return none
    let converted := env.push (name, carrier, SInfo.scalar, none)
    if before.2.1 == carrier then
      -- The register may hold the number of another loop.
      let some value := known.filter fun _ => envIsStaleIndex env name | return none
      let literal := Syntax.mkNumLit (toString value.natAbs)
      let term ← if carrier == .nat then `(Op.constNat $literal)
        else if value < 0 then `(Op.constInt (-$literal)) else `(Op.constInt $literal)
      return some (name, carrier, term, markPythonInteger value converted)
    match before.2.1 == .nat, carrier == .nat, known with
    | Bool.true, Bool.false, some value =>
        let literal := Syntax.mkNumLit (toString value)
        return some (name, carrier, ← `(Op.constInt $literal), markPythonInteger value converted)
    | Bool.true, Bool.false, none =>
        let register := Syntax.mkStrLit name
        return some (name, carrier, ← `(Op.castNatToInt (Op.ref TileDType.nat [] $register)), markPythonIndex converted)
    | Bool.false, Bool.true, some value =>
        if value < 0 then return none
        let literal := Syntax.mkNumLit (toString value)
        return some (name, carrier, ← `(Op.constNat $literal), markPythonInteger value converted)
    | _, _, _ => return none

/-- The condition under which the kept `tl.static_range` loop `st` runs an iteration. One with
a written count does. -/
def staticLoopRuns? (st : Syntax) : MacroM (Option (TSyntax `tritonExpr)) := do
  match (⟨st⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| for $_:ident in tl.static_range($($n:term)) { $_* })
  | `(tritonStmt| tl.static_range $_:ident in $($n:term) { $_* }) =>
      some <$> `(tritonExpr| $(($n : Nat)) != 0)
  | `(tritonStmt| for $_:ident in tl.static_range($n:num) { $_* })
  | `(tritonStmt| tl.static_range $_:ident in $n:num { $_* }) => some <$> `(tritonExpr| $n:num != 0)
  | `(tritonStmt| tl.static_range $_:ident in $($start:term), $($stop:term), $($_:term) { $_* }) =>
      some <$> `(tritonExpr| $(($start : Nat)) < $(($stop : Nat)))
  | `(tritonStmt| tl.static_range $_:ident in ascending $($start:term), $($stop:term), $($_:term) { $_* }) =>
      some <$> `(tritonExpr| $(($start : Int)) < $(($stop : Int)))
  | `(tritonStmt| tl.static_range $_:ident in descending $($start:term), $($stop:term), $($_:term) { $_* }) =>
      some <$> `(tritonExpr| $(($start : Int)) > $(($stop : Int)))
  | _ => return none

/-- Whether the body of the loop `st` gives `name` a value in an assignment. -/
partial def assignsInBody (name : Name) (st : Syntax) : Bool :=
  let args := st.getArgs
  args.any (assignsInBody name) || (args.size ≥ 3 && args[0]!.isIdent && args[0]!.getId == name &&
    args[1]!.isAtom && args[1]!.getAtomVal.trimAscii.toString.endsWith "=")

/-- The register types of the assignments to `name` in the lowered statement `term`. -/
partial def assignedRegisters (name : String) (term : Syntax) : List DInfo :=
  let own := if term.isOfKind ``Lean.Parser.Term.app && term[0].getId.eraseMacroScopes == `Stmt.assign &&
      term[1][2].isStrLit? == some name then
      [if term[1][0].getId.eraseMacroScopes == `TileDType.nat then DInfo.nat
        else if term[1][0].getId.eraseMacroScopes == `TileDType.int then .int else .real]
    else []
  own ++ term.getArgs.toList.flatMap (assignedRegisters name)

/-- Whether `name` holds something else than an int32 number, which the register of an index
has. An int32 tensor is the same number there. -/
def holdsOtherType (env : Env) (name : String) : Bool :=
  (env.find? (·.1 == name)).any fun held =>
    if [DInfo.nat, .int, .int32, .int8].contains held.2.1 then
      (variableIntegerType? env name).any (· != (Bool.true, 32))
    else Bool.true

/-- `index` is that of a loop inside the loop `st`, and the name held another type before `st`.
An iteration of `st` need not run the loop inside it, so the name has no one type then. -/
def innerIndexOfOtherType (st : Syntax) (env : Env) (index : Name) : Bool :=
  st[1].getId != index && holdsOtherType env index.toString

/-- The environment where an iteration of the kept `tl.static_range` loop `st` has run if `ran`
holds. The indices of `range` loops in its body are undefined then. The index of a
`tl.static_range` loop is a number then, also where the name held something else than an
int32 number before. Where the body assigns the index, the value is in the register of the
assignments in `lowered?`, the loop as a term. -/
def leaveStaticLoop (st : Syntax) (ran : TSyntax `tritonExpr) (indices : List (Name × Bool)) (env : Env)
    (lowered? : Option Syntax := none) : Env :=
  indices.foldr (init := env) fun (index, constexpr) env =>
    let name := index.toString
    -- A new binding, so that nothing is known of the values before.
    let unknown := (env.push (name, .nat, SInfo.scalar, none)).note name .unknownIndex
    match env.find? (·.1 == name) with
    | none => env
    | some before =>
        if !constexpr then
          if envIsFinishedLoopIndex env name then env
          else markUndecidedVariable ran.raw (markFinishedLoopIndex env name) env name env
        else if innerIndexOfOtherType st env index then unknown
        else if assignsInBody index st then
          match lowered?.map fun lowered => (assignedRegisters name lowered).eraseDups with
          | some [register] =>
              if register == before.2.1 && !undecidedVariable env name then env
              else if register == .nat then
                markUndecidedVariable ran.raw (markPythonIndex (env.push (name, .nat, SInfo.scalar, none))) env name env
              else unknown
          | _ => unknown
        -- The natural register does not have the number of a loop with a signed one.
        else if !undecidedVariable env name && !holdsOtherType env name &&
            !(before.2.1 == .nat && staticIndexCarrier? st index == some .int) then env
        else match staticIndexCarrier? st index with
          | some carrier =>
              markUndecidedVariable ran.raw (markPythonIndex (env.push (name, carrier, SInfo.scalar, none))) env name env
          | none => unknown

/-- The environment after a statement that left the indices of the loops in `indices`
(`loopIndicesAfter`). The index of a `range` loop is undefined there. The index of a
`tl.static_range` loop that stays a loop is a number that only the register holds: the
last one of the loop, or the one from before where the loop ran no iteration. -/
def leaveLoops (st : Syntax) (indices : List (Name × Bool)) (env : Env) : Env :=
  indices.foldr (init := env) fun (index, constexpr) env =>
    let name := index.toString
    if !constexpr then markFinishedLoopIndex env name
    else if (envPythonInteger? env name).isNone && !envIsPythonIndex env name then env
    else match env.find? (·.1 == name), staticIndexCarrier? st index with
      | some before, some carrier =>
          if before.2.1 == carrier then markPythonIndex (env.push (name, carrier, SInfo.scalar, none))
          else env.note name .unknownIndex
      | _, _ => env.note name .unknownIndex

/-- The environment `after` a `range` or `while` loop or a runtime `if`, whose suites have
`tl.static_range` loops: Triton goes back to the numbers `before` the statement, and the
registers of these indices have the numbers of the loops. -/
partial def restoreIndices (before : Env) (st : Syntax) (after : Env) : Env :=
  let decided := ["if", "tl.if"].contains (word st) &&
    (compileTimeConstant before ⟨st[1]⟩ || staticConditionSyntax before ⟨st[1]⟩)
  if isStaticLoop st || decided || !["if", "tl.if", "for", "tl.for", "while", "tl.while"].contains (word st) then after
  -- The index of `st` itself is undefined after it.
  else ((indices st).eraseDups.filter (· != own)).foldl (init := after) fun after name =>
    match envPythonInteger? before name, before.find? (·.1 == name) with
    | some value, some entry =>
        (markPythonInteger value (after.push entry)).note name .staleIndex
    | _, some _ => after.note name .unknownIndex
    | _, none => after
where
  word (st : Syntax) : String :=
    if st.getNumArgs ≥ 1 && st[0].isAtom then st[0].getAtomVal.trimAscii.toString else ""
  own : String := if st.getNumArgs ≥ 2 && st[1].isIdent then st[1].getId.toString else ""
  indices (raw : Syntax) : List String :=
    (if isStaticLoop raw && raw[1].isIdent then [raw[1].getId.toString] else []) ++
      raw.getArgs.toList.flatMap indices

/-- The condition that an iteration of the kept `tl.static_range` loop `st` is not the first. -/
def laterIteration? (st : Syntax) : MacroM (Option (TSyntax `tritonExpr)) := do
  match (⟨st⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| for $i:ident in tl.static_range($($_:term)) { $_* })
  | `(tritonStmt| for $i:ident in tl.static_range($_:num) { $_* })
  | `(tritonStmt| tl.static_range $i:ident in $($_:term) { $_* })
  | `(tritonStmt| tl.static_range $i:ident in $_:num { $_* }) => some <$> `(tritonExpr| $i:ident != 0)
  | `(tritonStmt| tl.static_range $i:ident in $($start:term), $($_:term), $($_:term) { $_* }) =>
      some <$> `(tritonExpr| $i:ident != $(($start : Nat)))
  | `(tritonStmt| tl.static_range $i:ident in ascending $($start:term), $($_:term), $($_:term) { $_* })
  | `(tritonStmt| tl.static_range $i:ident in descending $($start:term), $($_:term), $($_:term) { $_* }) =>
      some <$> `(tritonExpr| $i:ident != $(($start : Int)))
  | _ => return none

/-- The environment `inner` at the start of a suite of `st`. An iteration of a kept
`tl.static_range` loop after the first starts with the indices that the loops in the body
left, and one of a `range` or `while` loop with the numbers from before the loop. -/
def enterSuite (env : Env) (st : Syntax) (inner : Env) : MacroM Env := do
  if !isStaticLoop st then
    if st.getNumArgs ≥ 1 && st[0].isAtom && ["if", "tl.if"].contains (st[0].getAtomVal.trimAscii.toString) then return inner
    else return restoreIndices env st inner
  let indices := (loopIndicesAfter env st).filter (·.1 != st[1].getId)
  let start ← match ← laterIteration? st with
    | some later => pure (leaveStaticLoop st later indices inner)
    | none => pure inner
  let start := leaveLoops st (indices.filter fun (index, _) => !undecidedVariable start index.toString) start
  -- No iteration needs the value that the one before gives such an index.
  return indices.foldl (init := start) fun start (index, constexpr) =>
    if constexpr && innerIndexOfOtherType st inner index then
      start.note index.toString .restartedIndex
    else start

/-- Triton 3.7.1 lets no path of a runtime `if`, and no `for` or `while` loop,
turn a constexpr into a tensor or a tensor into a constexpr
(`visit_then_else_blocks`, `visit_For`, `visit_While`), except that an `if` may
make a tensor a constexpr on both paths. The one constexpr that a statement can
assign again is the index of a `tl.static_range` loop, which keeps its last value
after the loop. -/
def rejectConstexprRedefinition (env : Env) (st : TSyntax `tritonStmt) : MacroM Unit := do
  let word := if st.raw.getNumArgs ≥ 1 && st.raw[0].isAtom then st.raw[0].getAtomVal.trimAscii.toString else ""
  let branch := word == "if" || word == "tl.if"
  if branch then
    if compileTimeConstant env ⟨st.raw[1]⟩ || staticConditionSyntax env ⟨st.raw[1]⟩ then return
  else unless ["for", "tl.for", "while", "tl.while"].contains word && (RangeForms.staticLoop? st.raw).isNone do return
  let suites := (List.range st.raw.getNumArgs).filterMap fun i =>
    if i > 0 && st.raw[i-1].isAtom && st.raw[i-1].getAtomVal.trimAscii.toString == "{" then
      some (st.raw[i].getArgs.toList) else none
  let own := if word == "for" || word == "tl.for" then some st.raw[1].getId else none
  let place := if branch then "a path of a runtime `if`" else "a `for` or `while` loop"
  for suite in suites do
    for (name, constexpr) in namesAfterSuite suite do
      if own == some name then continue
      let key := name.toString
      let some before := envLoopIndexKind? env key <|>
          (if env.any (·.1 == key) then some (nameIsPythonInteger env key) else none) | continue
      if before then
        unless constexpr do
          Macro.throwErrorAt st s!"`{name}` is the index of a `tl.static_range` loop, and {place} makes it a \
            tensor; Triton rejects this. Use another name"
      else if constexpr && !(branch && suites.length == 2 &&
          suites.all fun suite => (namesAfterSuite suite).lookup name == some Bool.true) then
        Macro.throwErrorAt st s!"`{name}` is a tensor before {place}, which makes it the index of a \
          `tl.static_range` loop; Triton rejects this. Use another name"

/-- The name of a variable that holds the value an atomic returned. -/
def atomicValuePrefix : String := "__atomic_held_"

/-- The name of a variable that holds the mask of a returning atomic. -/
def atomicMaskPrefix : String := "__atomic_mask_"

/-- The value of a keyword of a call, and the call with another value for it.
A keyword of a call inside an argument is not one of this call. -/
partial def keywordValue? (name : Name) (call : Syntax) : Option (Syntax × (Syntax → Syntax)) := do
  let args := call.getArgs
  (List.range args.size).findSome? fun index => do
    let arg := args[index]!
    if arg.isOfKind nullKind || arg.isOfKind groupKind then
      let (value, update) ← keywordValue? name arg
      some (value, fun new => call.setArg index (update new))
    else if arg.getNumArgs == 3 && arg[0].isIdent && arg[0].getId == name && arg[1].isAtom then
      some (arg[2], fun new => call.setArg index (arg.setArg 2 new))
    else none

/-! ### The mask of an atomic

`Types.atomicMask` says which masks Triton takes. A mask with a constexpr name may
be a tensor for some values of it and a Python value for others. -/

/-- The element type of a pointer, for the typing rules. An integer type without a
declared width counts as one of 64 bits. -/
def ruleElement? (type : ElementType) : Option (Types.Rule Types.Elem) :=
  let integer (signed : Bool) (width : Types.Width) : Option (Types.Rule Types.Elem) := some (.ok (.int signed width))
  match type.integer? with
  | some (signed, width) =>
      ([.w8, .w16, .w32, .w64].find? fun (w : Types.Width) => w.bits == width).bind (integer signed)
  | none => match type.carrier with
    | .real => some (.ok .fp64) | .fp32 => some (.ok .fp32) | .fp16 => some (.ok .fp16) | .bf16 => some (.ok .bf16)
    | .f8e4 => some (.ok .fp8e4nv) | .f8e5 => some (.ok .fp8e5) | .bool => some (.ok .int1)
    | .int8 => integer Bool.true .w8 | .int32 => integer Bool.true .w32
    | .int => integer Bool.true .w64 | .nat => integer Bool.false .w64
    | .floatVar name => some (Types.dtypeParameter name.toName)
    | .ptr | .blockPtr => none

/-- The Triton type of a mask with at most `depth` levels. Every tensor counts as
int1 here; the expansion of the mask rejects a tensor of another type. -/
def maskType (env : Env) (facts : StaticBoolFacts) (depth : Nat) (mask : TSyntax `tritonExpr) :
    Types.Rule Types.TTy := do
  let depth + 1 := depth
    | .error { kind := .unsupported, subject := "a mask", reason := "it has too many levels of operators" }
  let visit := maskType env facts depth
  let name (kind : ConstantKind) : PyExpr := .name (.mkSimple (ErrorText.shown mask)) kind
  if isNoneMask mask then return .none
  let compared : Bool := match mask with
    | `(tritonExpr| $_:tritonExpr < $_:tritonExpr) | `(tritonExpr| $_:tritonExpr <= $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr > $_:tritonExpr) | `(tritonExpr| $_:tritonExpr >= $_:tritonExpr)
    | `(tritonExpr| $_:tritonExpr == $_:tritonExpr) | `(tritonExpr| $_:tritonExpr != $_:tritonExpr) =>
        compileTimeConstant env mask
    | _ => Bool.false
  if pythonBoolean env mask || compared then
    return .py (.bool (match literalTruth? mask <|> knownStaticBool? env facts mask with
      | some value => .known value
      | none => .unknown (name .bool)))
  if certainPythonInteger env mask then
    return .py (.int (match pythonConstant? mask with
      | some (_, value, _) => .known value
      | none => .unknown (name .integer)))
  match mask with
  | `(tritonExpr| ($e:tritonExpr)) => visit e
  | `(tritonExpr| not $e:tritonExpr) => match ← Types.not_ (← visit e) with
      | .constant value => return .py value
      | _ => return .tensor .int1
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => joined visit Bool.true a b
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => joined visit Bool.false a b
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      match ← Types.conditional (m := Types.Rule) visit c a b with
      | .one _ chosen => return chosen
      | .both .. => return .tensor .int1
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => extremum visit Bool.false a b
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => extremum visit Bool.true a b
  | _ =>
      unless compileTimeConstant env mask do return .tensor .int1
      return .py (.float (match pythonConstant? mask with
        | some (_, value, part) => .known (PyFloat.ofRatio value part)
        | none => .unknown (name .float)))
where
  joined (visit : TSyntax `tritonExpr → Types.Rule Types.TTy) (isAnd : Bool) (a b : TSyntax `tritonExpr) :
      Types.Rule Types.TTy := do
    match ← Types.boolOp (m := Types.Rule) visit isAnd a [b] with
    | .operand value => return value
    | .combine _ => return .tensor .int1
  extremum (visit : TSyntax `tritonExpr → Types.Rule Types.TTy) (largest : Bool) (a b : TSyntax `tritonExpr) :
      Types.Rule Types.TTy := do
    match ← Types.pythonExtremum largest (← visit a) (← visit b) with
    | .constant value => return .py value
    | _ => return .tensor .int1

/-- Reject an atomic with a mask that Triton does not take. Where the types of the pointer and
the mask decide, the walk (`Typing/Walk.lean`) has seen it, and the kernel has no value for the
constexprs that Triton rejects. The walk does not know shapes: that only a pointer to one
number may have a constant as its mask is asked here. -/
def checkAtomicMask (env : Env) (fpSource : FPSourceContext) (facts : StaticBoolFacts) (call : Syntax) : MacroM Unit := do
  let head := if call[0].isAtom then call[0].getAtomVal.trimAscii.toString else ""
  let some op := [Types.AtomicOp.add, .max, .min, .and, .or, .xor, .xchg].find? fun op =>
    head == s!"tl.atomic_{op.name}(" | return
  let some (written, _) := keywordValue? `mask call | return
  let mask : TSyntax `tritonExpr := ⟨written⟩
  let type := maskType env facts 256 mask
  if type.used matches .ok (.tensor _) | .ok .none then return
  let pointer : TSyntax `tritonExpr := ⟨call[1]⟩
  -- A pointer without an element type is an error of its own.
  let some element := (Inference.pointerElementType? (Inference.pointersInForce env) pointer).bind ruleElement? | return
  let pointer ← annotateExpression env fpSource pointer
  let shape ← match ← expandStaticPtrExpr env pointer with
    | some place => pure place.shape
    | none => pure (← expandExpr env pointer).shape
  let .dims dims := shape
  let errors (scalar : Bool) : MacroM (List Types.Reject) := do
    let rule : Types.Rule Unit := do Types.atomicMask op (← element) scalar (← type)
    match rule.cases with
    | .error error => Macro.throwErrorAt mask error.message
    | .ok cases => return cases.filterMap fun c => match c.result with | .error e => some e | .ok _ => none
  if let error :: rest := ← errors dims.isEmpty then
      if rest.length + 1 > (← errors Bool.true).length then
        Macro.throwErrorAt mask (error.message ++ ". The DSL reads one kernel for every value of the constexprs. \
          Write `&` for `and` and `|` for `or`, or an `if` on the constexprs")

/-! ### Operations that only an assignment computes

`llrint` and a bitcast have no form in the exact expressions, and `tl.fma` and `%` of
floats are rounded once, which an operation inside another expression cannot say. So
inside another expression there is nothing to read. Such an operation is assigned to a variable
of its own before the statement, as a kernel may write it, and the variable is
read in its place. An atomic of the same statement is in a variable of its own by
then, so the order of the memory accesses is that of the statement. -/

/-- Whether `raw` is an operation that only an assignment computes. -/
def needsAssignment (env : Env) (raw : Syntax) : Bool :=
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| tl.fma($_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) => Bool.true
  | `(tritonExpr| $_:tritonExpr % $_:tritonExpr) => match env.oneTypeOf? ⟨raw⟩ with
      | some (.tensor type) => type.isFloat
      | _ => Bool.false
  | `(tritonExpr| libdevice.llrint($_:tritonExpr)) | `(tritonExpr| tl.bitcast($_:tritonExpr, $_:tritonDType)) => Bool.true
  | e => (methodBitcast? e).isSome

/-- Whether an expansion reads the stand-in of such an operation. -/
def readsStandIn (term : Syntax) : Bool :=
  (term.find? fun node => (node.isStrLit?).any fun name =>
    name.startsWith "__compute_" && name.endsWith "_unprojected__").isSome

/-- The first operation in `raw` that needs an assignment and holds no other
one, and `raw` with `value` in its place. Triton computes only one branch of a choice on
constexprs, so an operation in a branch stays there. -/
partial def innerOperation? (env : Env) (value : Syntax) (raw : Syntax) : Option (Syntax × Syntax) :=
  if Constants.isChoice ⟨raw⟩ then none else
  let args := raw.getArgs
  let inside := (List.range args.size).findSome? fun i =>
    (innerOperation? env value args[i]!).map fun (operation, new) => (operation, raw.setArg i new)
  inside <|> if needsAssignment env raw then some (raw, value) else none

/-- The place of the block of a statement, and the parts before it. -/
def headerEnd (raw : Syntax) : Option Nat :=
  raw.getArgs.findIdx? fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{"

private def isReturnStmt (st : TSyntax `tritonStmt) : MacroM Bool := do
  pure (st.raw.getKind == ``tritonReturn)

private def ifReturnCond? (st : TSyntax `tritonStmt) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  match st with
  | `(tritonStmt| if $cond:tritonExpr { $stmts:tritonStmt* }) => do
      match stmts.toList with
      | [st] =>
          if ← isReturnStmt st then
            pure (some cond)
          else
            pure none
      | _ => pure none
  | _ => pure none

private def ifParts? (st : TSyntax `tritonStmt) :
    Option (TSyntax `tritonExpr × List (TSyntax `tritonStmt) × List (TSyntax `tritonStmt)) :=
  match st with
    | `(tritonStmt| if $cond:tritonExpr { $ts:tritonStmt* } else { $es:tritonStmt* }) =>
        some (cond, ts.toList, es.toList)
    | `(tritonStmt| tl.if $cond:tritonExpr { $ts:tritonStmt* } else { $es:tritonStmt* }) =>
        some (cond, ts.toList, es.toList)
    | `(tritonStmt| if $cond:tritonExpr { $ts:tritonStmt* }) =>
        some (cond, ts.toList, [])
    | `(tritonStmt| tl.if $cond:tritonExpr { $ts:tritonStmt* }) =>
        some (cond, ts.toList, [])
    | _ => none

private def staticIfParts? (env : Env) (st : TSyntax `tritonStmt) :
    Option (TSyntax `tritonExpr × List (TSyntax `tritonStmt) × List (TSyntax `tritonStmt)) :=
  (ifParts? st).filter fun (cond, _, _) => staticBoolCond? env cond

/-! ### Statements whose types depend on a constexpr

Triton compiles one path of a condition on constexprs. A statement that has another
type on each path is written once for each, and the statements after it go on once: a
variable that it leaves with two types keeps both (`markUndecidedVariable`), and only a
statement that reads the variable is written twice again. -/

/-- A statement that has no execution: Triton rejects the kernel there. -/
def rejectedPath : MacroM (TSyntax `term) :=
  `(Stmt.ifThen (Op.lt ComparableDType.nat Broadcast.nil
    (Op.natRequire (Op.constBool Bool.false) (Op.constNat 1)) (Op.constNat 0)) [])

/-- `raw` where `condition` has the value `holds`: that branch of each choice and that
path of each `if` under it. -/
partial def pathUnder (condition : TSyntax `tritonExpr) (holds : Bool) (raw : Syntax) : MacroM Syntax := do
  let taken? (st : Syntax) : Option (Array Syntax) := do
    let (cond, yes, no) ← ifParts? ⟨st⟩
    let (test, negated) := Constants.testOf cond
    guard (test.raw == condition.raw)
    return ((if holds != negated then yes else no).map (·.raw)).toArray
  let rec visit (raw : Syntax) : MacroM Syntax := do
    let args := raw.getArgs.flatMap fun arg => (taken? arg).getD #[arg]
    return raw.setArgs (← args.mapM visit)
  visit (← Constants.chooseUnder condition holds raw)

/-- The place in `raw` of the innermost arithmetic operation on tensors that reads a
variable of `undecided` or a choice on constexprs whose values differ in type. What
stands in a branch of a choice is computed on one path only, and stays there. -/
partial def innerDecision? (env : Env) (undecided : List String) (raw : Syntax) : MacroM (Option Syntax) := do
  let e : TSyntax `tritonExpr := ⟨raw⟩
  if Constants.isChoice e then return none
  for arg in raw.getArgs do
    if let some inner ← innerDecision? env undecided arg then return some inner
  let operands := match e with
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr / $b:tritonExpr)
    | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr))
    | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr)) => [a, b]
    | `(tritonExpr| tl.where($_:tritonExpr, $a:tritonExpr, $b:tritonExpr)) => [a, b]
    | _ => []
  let isUndecided (e : TSyntax `tritonExpr) : Bool := match withoutParentheses e with
    | `(tritonExpr| $i:ident) => undecided.contains i.getId.toString
    | _ => Bool.false
  let differs (e : TSyntax `tritonExpr) : MacroM Bool := do
    let some values := staticValues? env (withoutSign e) | return Bool.false
    let types ← values.mapM fun value => do
      if isPythonNumber env value then return if (pythonConstant? value).any (!·.1) then 0 else 1
      return ((← floatingType? env value).map (·.1 + 3)).getD 2
    return types.eraseDups.length > 1
  let plainTensor (e : TSyntax `tritonExpr) : Bool :=
    !(Constants.isChoice (withoutSign e)) && !compileTimeConstant env e && !isPythonNumber env e
  -- A pointer keeps its element type only in its own expression.
  if operands.any fun e => !(pointerRootsIn env e).isEmpty then return none
  unless operands.any plainTensor do return none
  if ← operands.anyM fun e => do return isUndecided e || (← differs e) then return some raw
  return none

mutual

partial def expandStmt (env : Env) (pinned intPinned : List String)
    (fpSource : FPSourceContext)
    (facts : StaticBoolFacts) (stx : TSyntax `tritonStmt) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let pointers := Inference.pointersInForce env
  checkExplicitLoadDTypes pointers stx.raw
  let visit := env.visit stx PythonForms.writtenNames
  -- The arms of an `if` are different places (`expandIfBranches`), the body of a loop is one.
  let isLoop := (headerEnd stx.raw).isSome && (ifParts? stx).isNone
  let site : StatementSite := {
    env, pinned, intPinned, fpSource, facts, stx, pointers, visit
    expandStatement := expandStmt env pinned intPinned fpSource facts
    expandStatements := fun inner facts stmts => do
      let (alg, compute, after, hasCompute) ←
        expandStmts (← enterSuite env stx.raw (if isLoop then visit.suite Visited.loopBody inner else inner)) pinned intPinned fpSource facts stmts
      return (alg, compute, restoreIndices env stx.raw after, hasCompute) }
  site.expandTupleAssignment <| site.expandAtomicAssignment <| site.expandAssignmentStatement <|
    site.expandMemoryStatement <| site.expandCheckStatement <| site.expandLoop <| site.expandControlFlow

/-- The statement with an operation of `needsAssignment` inside another
expression assigned to a variable first. A statement that expands without the
stand-in of the operation is left as it is. -/
partial def assignOperation? (env : Env) (pinned intPinned : List String) (fpSource : FPSourceContext)
    (facts : StaticBoolFacts) (st : TSyntax `tritonStmt) : MacroM (Option (List (TSyntax `tritonStmt))) := do
  let earlier := env.countNames heldValuePrefix
  let held := mkIdentFrom st (Name.mkSimple (heldValuePrefix ++ toString earlier))
  let value := (← `(tritonExpr| $held:ident)).raw
  let assign (operation : Syntax) : MacroM (TSyntax `tritonStmt) :=
    let operation : TSyntax `tritonExpr := ⟨operation⟩
    withRef operation `(tritonStmt| $held:ident = $operation:tritonExpr)
  let args := st.raw.getArgs
  if let some brace := headerEnd st.raw then
    -- The parts before the block: a condition, or the bounds of a loop.
    let some (i, operation, new) := (List.range brace).findSome? fun i =>
        (innerOperation? env value args[i]!).map fun (operation, new) => (i, operation, new)
      | return none
    let first ← assign operation
    let st : TSyntax `tritonStmt := ⟨st.raw.setArg i new⟩
    -- The condition of a `while` is computed again after each iteration.
    if args[0]!.isAtom && ["while", "tl.while"].contains args[0]!.getAtomVal.trimAscii.toString then
      let body := st.raw[brace + 1]
      return some [first, ⟨st.raw.setArg (brace + 1) (body.setArgs (body.getArgs.push first))⟩]
    return some [first, st]
  -- The whole value of an assignment is computed there.
  let found? := match st with
    | `(tritonStmt| $_:ident = $whole:tritonExpr) =>
        if needsAssignment env whole.raw then
          (List.range whole.raw.getNumArgs).findSome? fun i =>
            (innerOperation? env value whole.raw[i]).map fun (operation, new) =>
              (operation, st.raw.setArg 2 (whole.raw.setArg i new))
        else innerOperation? env value st.raw
    | _ => innerOperation? env value st.raw
  let some (operation, new) := found? | return none
  let expands ← try
      let (_, compute, _, _) ← expandStmt env pinned intPinned fpSource facts st
      pure !(readsStandIn compute.raw)
    catch _ => pure Bool.false
  if expands then return none
  return some [← assign operation, ⟨new⟩]

/-- The statements `first` where `condition` holds and `second` where it does not. A path
that Triton rejects has no value; when it rejects both, `reason?` or the error of a path
is the error. -/
partial def expandPaths (env : Env) (pinned intPinned : List String) (fpSource : FPSourceContext)
    (facts : StaticBoolFacts) (condition : TSyntax `tritonExpr) (first second : List (TSyntax `tritonStmt))
    (reason? : Option Macro.Exception := none) :
    MacroM (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) := do
  if let some holds := knownStaticBool? env facts condition then
    return ← expandStmts ((resolvePath condition.raw holds env).under condition holds) pinned intPinned fpSource facts (if holds then first else second)
  let path (holds : Bool) (stmts : List (TSyntax `tritonStmt)) := do
    let start := ((resolvePath condition.raw holds env).under condition holds).note "" .pathStart
    try
      let (alg, compute, after, computes) ← expandStmts start pinned intPinned fpSource
        (withStaticBool env facts condition holds) stmts
      pure (Sum.inl (alg, compute, env.prepend (after.entries.takeWhile (·.1.note != .pathStart)), computes))
    catch failure => pure (Sum.inr failure)
  let test ← expandBoolCondition env condition
  let joined (algYes computeYes algNo computeNo : Array (TSyntax `term)) := do
    return (#[← `(Stmt.ifThenElse $test.term [$algYes,*] [$algNo,*])],
      #[← `(ComputeStmt.ifThenElse $test.term [$computeYes,*] [$computeNo,*])])
  let stuck ← rejectedPath
  let stuckCompute ← `(ComputeStmt.alg $stuck)
  match ← path Bool.true first, ← path Bool.false second with
  | .inl (algYes, computeYes, envYes, computesYes), .inl (algNo, computeNo, envNo, computesNo) =>
      let (alg, compute) ← joined algYes computeYes algNo computeNo
      let after ← if staticBoolCond? env condition then pure (mergeStaticBranchEnv condition env envYes envNo)
        else joinRuntimeBranchEnv "if" env envYes envNo (some condition)
      return (alg, compute, after, computesYes || computesNo)
  | .inl (algYes, computeYes, after, computes), .inr _ =>
      let (alg, compute) ← joined algYes computeYes #[stuck] #[stuckCompute]
      return (alg, compute, after, computes)
  | .inr _, .inl (algNo, computeNo, after, computes) =>
      let (alg, compute) ← joined #[stuck] #[stuckCompute] algNo computeNo
      return (alg, compute, after, computes)
  | .inr failure, .inr _ => throw (reason?.getD failure)

/-- `st :: rest` with `st` written for each value of `condition`, as `first` and `second`. `visit` is
what the walk finds in `st`.
After a `return` a path has no later statements, so these belong to the paths. -/
partial def expandPerPath (env : Env) (pinned intPinned : List String) (fpSource : FPSourceContext)
    (facts : StaticBoolFacts) (visit : Env.Visit) (condition : TSyntax `tritonExpr) (first second : TSyntax `tritonStmt)
    (rest : List (TSyntax `tritonStmt)) (reason? : Option Macro.Exception := none) :
    MacroM (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) := do
  let returns := Returns.ends first.raw || Returns.ends second.raw
  let own := if returns then rest else []
  let (alg, compute, after, computes) ←
    expandPaths env pinned intPinned fpSource facts condition (first :: own) (second :: own) reason?
  if returns then return (alg, compute, after, computes)
  let (algRest, computeRest, last, restComputes) ← expandStmts (visit.after after) pinned intPinned fpSource facts rest
  return (alg ++ algRest, compute ++ computeRest, last, computes || restComputes)

/-- The statement with the operation of `innerDecision?` assigned to a variable first, so
that the paths of many conditions are not written out together. -/
partial def assignDecision? (env : Env) (undecided : List String) (st : TSyntax `tritonStmt) :
    MacroM (Option (List (TSyntax `tritonStmt))) := do
  if (headerEnd st.raw).isSome then return none
  let whole := match st with
    | `(tritonStmt| $_:ident = $value:tritonExpr) => some value.raw
    | _ => none
  let some operation ← innerDecision? env undecided (whole.getD st.raw) | return none
  if whole == some operation then return none
  let earlier := env.countNames heldValuePrefix
  let held := mkIdentFrom st (Name.mkSimple (heldValuePrefix ++ toString earlier))
  let value := (← `(tritonExpr| $held:ident)).raw
  let new ← st.raw.replaceM fun node => return if node == operation then some value else none
  let operation : TSyntax `tritonExpr := ⟨operation⟩
  return some [← withRef operation `(tritonStmt| $held:ident = $operation:tritonExpr), ⟨new⟩]

partial def expandStmts (env : Env) (pinned intPinned : List String)
    (fpSource : FPSourceContext)
    (facts : StaticBoolFacts) (stmts : List (TSyntax `tritonStmt)) :
    MacroM (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) := do
  match stmts with
  | [] => pure (#[], #[], env, Bool.false)
  -- What is wrong with an assignment is mostly wrong with its value.
  | st :: rest => withRef (match st with
      | `(tritonStmt| $_:ident = $value:tritonExpr) => value.raw
      | _ => st.raw) do
      -- The register of a Python integer (`Typing/PythonNames.lean`).
      let register? := match st with
        | `(tritonStmt| tl.__python $register:ident = $value:tritonExpr) => some (register, value, DInfo.nat)
        | `(tritonStmt| tl.__python_signed $register:ident = $value:tritonExpr) => some (register, value, DInfo.int)
        | _ => none
      if let some (register, value, carrier) := register? then
        let term ← pythonRegisterValue env (carrier == .nat) value
        let name := register.getId.eraseMacroScopes.toString
        let (alg, compute, after, hasCompute) ← expandStmts (markPythonIndex (env.push (name, carrier, SInfo.scalar, none)))
          pinned intPinned fpSource facts rest
        let dtype ← if carrier == .nat then `(TileDType.nat) else `(TileDType.int)
        let register := Syntax.mkStrLit name
        return (#[← `(Stmt.assign $dtype [] $register $term)] ++ alg,
          #[← `(ComputeStmt.assign $dtype [] $register (ComputeExpr.alg $term))] ++ compute, after, hasCompute)
      let entryEnv := env
      let visit := env.visit st PythonForms.writtenNames
      -- A read of a variable whose type a compile-time condition decides. The statements
      -- of a block read it one by one.
      let undecided := undecidedVariables env
      unless undecided.isEmpty do
        let read := match st with
          | `(tritonStmt| $_:ident = $value:tritonExpr) => [value.raw]
          -- A loop gives its index a value.
          | _ => if st.raw[0].isAtom && ["for", "tl.for", "tl.static_range"].contains (st.raw[0].getAtomVal.trimAscii.toString)
              then (statementHead st.raw).eraseIdx 1 else statementHead st.raw
        if let some place := read.findSome? (readOf? undecided) then
          let some condition := undecidedCondition? env (readVariable place)
            | Macro.throwErrorAt place (variableShown (readVariable place) ++ " has one type on one path \
                through an `if` on a compile-time condition and another type on the other, and a name in that \
                condition is another variable here. Give one of them another name")
          let read := undecided.filter fun name => read.any fun raw => (readOf? [name] raw).isSome
          if ((read.flatMap (undecidedConditions env)).eraseDups).length > maxStatementConditions then
            if let some statements ← assignDecision? env read st then
              return ← expandStmts env pinned intPinned fpSource facts (statements ++ rest)
          let path (holds : Bool) : MacroM (TSyntax `tritonStmt) := do
            return ⟨← Constants.chooseUnder ⟨condition⟩ holds st.raw⟩
          return ← expandPerPath env pinned intPinned fpSource facts visit ⟨condition⟩ (← path Bool.true) (← path Bool.false) rest
      -- The index of an unrolled `tl.static_range` loop is a number here, and
      -- Python evaluates the arithmetic on it before Triton sees the statement.
      let st ← resolveLogic env (← resolveStatement env st)
      if Returns.isReturn st.raw then return (#[], #[], env, Bool.false)
      -- A statement that has no one typing for all values of its choices on
      -- constexprs is written once for each of them.
      unless env.choicesInPlace do
        unless (choiceConditions env st).isEmpty do
          -- Of an `if` or a `while` only the condition is tried.
          let suite := (statementHead st.raw).length < st.raw.getNumArgs
          let head := if st.raw[0].isAtom then st.raw[0].getAtomVal.trimAscii.toString else ""
          if !suite || ["if", "tl.if", "while"].contains head then
            let test : TSyntax `tritonExpr := ⟨st.raw[1]⟩
            let tried ← if suite then `(tritonStmt| if $test:tritonExpr { }) else pure st
            let failure? ← try
                discard <| expandStmts { env with choicesInPlace := Bool.true } pinned intPinned fpSource facts [tried]
                pure none
              catch failure => pure (some failure)
            if let some failure := failure? then
              -- The choice at fault, where the failure names it.
              let choice? := match failure with
                | .error place message => if message == choicePerPath then some place else none
                | _ => none
              let conditions := choiceConditions env st
              if choice?.isSome && conditions.length > maxStatementConditions then
                if let some statements ← assignDecision? env [] st then
                  return ← expandStmts env pinned intPinned fpSource facts (statements ++ rest)
              if choice?.isSome || choicePathCount env st ≤ maxTriedPaths then
                if let some (condition, first, second) ← choicePaths? env st choice? then
                  -- What is wrong on both paths is the reason, unless the choice is not at fault.
                  let atFault := match failure with
                    | .error _ message => message.startsWith "conditional expression: "
                    | _ => Bool.false
                  return ← expandPerPath env pinned intPinned fpSource facts visit condition first second rest
                    (if atFault then none else some failure)
      let st ← descriptorExtent env st
      if let some statements ← assignOperation? env pinned intPinned fpSource facts st then
        return ← expandStmts env pinned intPinned fpSource facts (statements ++ rest)
      -- `a, b = x.shape` names the dimensions.
      if let `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $source:ident) := st then
        if let some dims := shapeOf? env source.getId then
          let targets := #[a, b] ++ more
          unless targets.size == dims.length do
            Macro.throwErrorAt st s!"{targets.size} names for a shape of {dims.length} dimensions"
          let sizes ← (targets.zip dims.toArray).mapM fun (target, dim) => do
            let size ← dimensionExpr dim
            `(tritonStmt| $target:ident = $size:tritonExpr)
          return ← expandStmts env pinned intPinned fpSource facts (sizes.toList ++ rest)
      let pointers := Inference.pointersInForce env
      -- A test of a pointer's element type is decided here, and only the path
      -- it takes is a statement of the kernel.
      let written := st
      let st : TSyntax `tritonStmt := ⟨← decideElementTypes env st.raw⟩
      if let some (cond, thenStmts, elseStmts) := (ifParts? st).filter fun _ => st != written then
        if let some holds := decidedCondition? cond then
          return ← expandStmts env pinned intPinned fpSource facts
            ((if holds then thenStmts else elseStmts) ++ rest)
      -- A statement with a block is rewritten statement by statement, with
      -- the variables known there.
      let st ← if st.raw.getArgs.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{" then
          pure st
        else do
          checkBlockTargets env fpSource st.raw
          pure ⟨← annotateBoolOffsets env <| ← separateLoadCasts pointers <| ← annotateCastTargets env (← annotateConstructors env <| ← markPointerSubtraction env (← readSignedBytes fpSource pointers
          (← resolveShapes env st.raw)))⟩
      if Inference.isRegionDirective st || st.raw.getKind == ``tritonCallSignature then
        return ← expandStmts (visit.after env) pinned intPinned fpSource facts rest
      -- The program as written is expanded once more to be checked
      -- (`Returns.needsCheck`). There a `return` only ends its suite.
      let checking := env.checksReturns
      rejectFloatConditions env st.raw
      if Returns.ends st.raw && (← ifReturnCond? st).isNone then
        if !checking && (← Returns.paths (st :: rest) 1) > Returns.maxPaths then
          Macro.throwErrorAt st "`return`: the paths through this kernel that go on after an `if` with a \
            `return` are too many to write out"
        if let some iterations ← Returns.unroll? st then
          return ← expandStmts env pinned intPinned fpSource facts
            (iterations ++ rest)
      if checking && Returns.ends st.raw then
        if let some (cond, yes, no) ← Returns.ifParts? st then
          if let some chosen := literalTruth? cond then
            return ← expandStmts env pinned intPinned fpSource facts
              (Returns.untilReturn (if chosen then yes else no) ++ rest)
      -- Triton visits the path of an `if` that a known condition selects, and
      -- no other.
      if (← ifReturnCond? st).isNone then
        if let some (cond, yes, no) ← Returns.ifParts? st then
          if let some chosen := literalTruth? cond then
            return ← expandStmts env pinned intPinned fpSource facts
              ((if chosen then yes else no) ++ rest)
      let st : TSyntax `tritonStmt := ⟨← annotateUndefinedLanes pointers st.raw⟩
      unless st.raw.getArgs.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{" do
        -- A pointer that a compile-time condition chooses among pointers to
        -- different types has one type in each program: the choice is written
        -- as an `if`, whose paths are expanded on their own.
        if let some statements ← choosePointerPerProgram? env st then
          return ← expandStmts env pinned intPinned fpSource facts (statements ++ rest)
        if let some statements ← chooseWrittenInteger? env st then
          return ← expandStmts env pinned intPinned fpSource facts (statements ++ rest)
        if let some statements ← casOfOtherSign? env pointers st then
          return ← expandStmts env pinned intPinned fpSource facts (statements ++ rest)
        checkPointerTypes env st.raw
      rejectConstexprRedefinition env st
      withRef st <| checkRestored env st
      if let some (name, carrier, value, converted) ← convertedIndex? st.raw (loopIndicesAfter env st.raw) env then
        let dtype ← if carrier == .nat then `(TileDType.nat) else `(TileDType.int)
        let register := Syntax.mkStrLit name
        let (alg, compute, after, hasCompute) ← expandStmts converted pinned intPinned fpSource facts (st :: rest)
        return (#[← `(Stmt.assign $dtype [] $register $value)] ++ alg,
          #[← `(ComputeStmt.assign $dtype [] $register (ComputeExpr.alg $value))] ++ compute, after, hasCompute)
      -- `first` changes the register of `name` and is no statement of the
      -- kernel: the index of an unrolled loop stays a constexpr in Triton.
      let withRetyped (env : Env) (name : String) (first : TSyntax `tritonStmt) :
          MacroM (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) := do
        let (algFirst, computeFirst, firstEnv, firstHasCompute) ←
          expandStmts env pinned intPinned fpSource facts [first]
        let firstEnv := { firstEnv with types := env.types }
        let firstEnv := if nameIsPythonInteger env name then markLoopIndexKind firstEnv name Bool.true else firstEnv
        let (algRest, computeRest, restEnv, restHasCompute) ←
          expandStmts firstEnv pinned intPinned fpSource facts (st :: rest)
        return (algFirst ++ algRest, computeFirst ++ computeRest, restEnv, firstHasCompute || restHasCompute)
      -- The loop with the assignments converted that give a variable, which
      -- it carries as a signed integer, the register of a natural number.
      let withNaturalValue (message : String) : MacroM (TSyntax `tritonStmt) := do
        let name := (message.drop loopNaturalValuePrefix.length).toString
        match ← convertAssignmentsToInt32 env [name] [st] (once := Bool.true) with
        | [converted] => if converted != st then return converted
        | _ => pure ()
        Macro.throwErrorAt st s!"loop: {variableShown name} is an int32 variable before the loop, and the DSL does \
          not convert the value that the body assigns it; write `tl.cast(…, tl.int32)` there"
      -- A loop that assigns a signed value to a variable held as a natural
      -- number: the variable is converted before the loop. In Triton both
      -- are the same integer type.
      if st.raw.getNumArgs ≥ 1 && st.raw[0].isAtom &&
          ["for", "tl.for"].contains st.raw[0].getAtomVal.trimAscii.toString then
        let request : Option String × Option String ←
          try
            discard <| expandStmt env pinned intPinned fpSource facts st
            pure (none, none)
          catch
            | .error _ message =>
                if message.startsWith loopSignedCarryPrefix then
                  pure (some (message.drop loopSignedCarryPrefix.length).toString, none)
                else pure (none, if message.startsWith loopNaturalValuePrefix then some message else none)
            | _ => pure (none, none)
        let (carried, natural) := request
        if let some message := natural then
          return ← expandStmts env pinned intPinned fpSource facts ((← withNaturalValue message) :: rest)
        if let some name := carried then
          let x := mkIdent (Name.mkSimple name)
          let first ← if envSignedWidth? env name == some 64 then
              `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int64))
            else `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int32))
          return ← withRetyped env name first
      -- Triton unrolls `tl.static_range`: each iteration is the body with the
      -- index bound to a Python integer, so a variable may change type from
      -- one iteration to the next and is still defined after the loop. The
      -- DSL keeps the loop as a loop over typed registers when that is
      -- possible, and otherwise expands the iterations one after another.
      if let `(tritonStmt| for $i:ident in tl.static_range($n:num) { $body:tritonStmt* }) := st then
        let loop ← `(tritonStmt| tl.static_range $i:ident in $n:num { $body:tritonStmt* })
        let leavesType : Macro.Exception → Bool
          | .error _ message => message.startsWith indexRangePrefix
          | _ => Bool.false
        if n.getNat > RangeForms.maxIterations then
          try
            return ← expandStmts env pinned intPinned fpSource facts
              (loop :: rest)
          catch failure =>
            if let .error _ message := failure then
              if message.startsWith indexRangePrefix then
                let limit := (message.drop indexRangePrefix.length).toString
                Macro.throwErrorAt st (if limit.isEmpty then indexRangeMessage else limit)
            throw failure
        else
          let unrolled ← RangeForms.iterations i ((List.range n.getNat).map Int.ofNat) body
          -- A name the body assigns for the first time, and the index, are
          -- read after the loop only in the unrolled form.
          let rec assignedIn (raw : Syntax) : List String :=
            let here :=
              if raw.getNumArgs ≥ 2 && raw[0].isIdent && raw[1].isAtom &&
                  ["=", ":=", "+=", "-=", "*=", "/=", ">>="].contains raw[1].getAtomVal.trimAscii.toString then
                [raw[0].getId.toString]
              else []
            raw.getArgs.foldl (fun acc child => acc ++ assignedIn child) here
          let firstAssigned := i.getId.toString ::
            ((body.toList.flatMap fun st => assignedIn st.raw).filter fun name =>
              !env.any fun entry => entry.1 == name)
          let readAfter := rest.any fun st =>
            (st.raw.find? fun node => node.isIdent && firstAssigned.contains node.getId.toString).isSome
          -- An index of an outer loop that this body assigns is a variable
          -- from that iteration on.
          let reassigned := (assignedInLoop st.raw).any fun name => (envPythonInteger? env name).isSome
          if readAfter || reassigned then
            return ← expandStmts env pinned intPinned fpSource facts
              (unrolled.toList ++ rest)
          try
            return ← expandStmts env pinned intPinned fpSource facts
              (loop :: rest)
          catch asLoop =>
            try
              return ← expandStmts env pinned intPinned fpSource facts
                (unrolled.toList ++ rest)
            catch inIteration =>
              -- Triton unrolls the loop, so what is wrong in the unrolled
              -- statements is the error, and what it says of a number that
              -- leaves its type is said of the iteration in which it does.
              if leavesType asLoop || leavesType inIteration then throw inIteration
              match asLoop with
              | .error _ message =>
                  if message.startsWith loopSignedCarryPrefix || message.startsWith branchSignedCarryPrefix then
                    throw asLoop
                  else throw inIteration
              | _ => throw asLoop
      if let `(tritonStmt| tl.param $name:ident : $dt:tritonDType) := st then
        let key := name.getId.toString
        if env.any (fun binding => binding.1 == key) then
          Macro.throwError ("tl.param: register already bound: " ++ key)
        let binding ← match dt with
          | `(tritonDType| tl.int64) =>
              pure ((key : Key), DInfo.int, SInfo.scalar, none)
          | _ => do
              let precision ← expandDType dt
              unless precision == .fp32 || precision == .real do
                Macro.throwError "tl.param: only FP32, FP64 and Int64 scalar arguments are supported"
              pure ((key : Key), DInfo.real, SInfo.scalar, some precision)
        let nextEnv := if binding.2.1 == DInfo.int then markSigned 64 (env.push binding) else env.push binding
        return ← expandStmts (visit.after nextEnv) pinned intPinned fpSource facts rest
      if !checking && Returns.ends st.raw && (← ifReturnCond? st).isNone then
        if let some (cond, yes, no) ← Returns.ifParts? st then
          let known := match literalTruth? cond with
            | some value => some value
            | none => knownStaticBool? env facts cond
          if let some chosen := known then
            return ← expandStmts env pinned intPinned fpSource facts
              ((if chosen then yes else no) ++ rest)
          let test ← annotateExpression env fpSource cond
          let test' ← expandBoolCondition env test
          ensureDType .bool test'.dtype "if condition"
          ensureShape SInfo.scalar test'.shape "if condition"
          let path (taken : Bool) (suite : List (TSyntax `tritonStmt)) :=
            expandStmts (visit.suite (Visited.arm taken) env) pinned intPinned fpSource
              (withStaticBool env facts cond taken) (suite ++ rest)
          let (algYes, computeYes, _, computesYes) ← path Bool.true yes
          let (algNo, computeNo, exitEnv, computesNo) ← path Bool.false no
          let computes := test'.computeTerm.isSome || computesYes || computesNo
          if algNo.isEmpty then
            return (#[← `(Stmt.ifThen $test'.term [$algYes,*])],
              #[← `(ComputeStmt.ifThen $test'.term [$computeYes,*])], exitEnv, computes)
          if algYes.isEmpty then
            let negated ← `(Op.boolNot $test'.term)
            return (#[← `(Stmt.ifThen $negated [$algNo,*])],
              #[← `(ComputeStmt.ifThen $negated [$computeNo,*])], exitEnv, computes)
          return (#[← `(Stmt.ifThenElse $test'.term [$algYes,*] [$algNo,*])],
            #[← `(ComputeStmt.ifThenElse $test'.term [$computeYes,*] [$computeNo,*])], exitEnv, computes)
      match ← ifReturnCond? st with
      | some cond => do
          if let some value := knownStaticBool? env facts cond then
            if value then
              return (#[], #[], env, Bool.false)
            else
              return ← expandStmts (visit.after env) pinned intPinned fpSource facts rest
          let cond ← annotateExpression env fpSource cond
          let cond' ← expandBoolCondition env cond
          withRef cond <| ensureDType .bool cond'.dtype "return condition"
          withRef cond <| ensureShape SInfo.scalar cond'.shape "return condition"
          let (algRest, computeRest, restEnv, restHasCompute) ←
            expandStmts (visit.after env) pinned intPinned fpSource facts rest
          let negCond ← `(Op.boolNot $cond'.term)
          pure (#[
              ← `(Stmt.ifThen $negCond [$algRest,*])
            ], #[
              ← `(ComputeStmt.ifThen $negCond [$computeRest,*])
            ], restEnv, cond'.computeTerm.isSome || restHasCompute)
      | none => do
          -- A repeated constexpr test inside an already selected path has
          -- only one reachable arm. Expand that arm before dtype checking:
          -- the other arm may mention bindings that do not exist on this path.
          if let some (cond, thenStmts, elseStmts) := staticIfParts? env st then
            if let some value := knownStaticBool? env facts cond then
              return ← expandStmts env pinned intPinned fpSource facts ((if value then thenStmts else elseStmts) ++ rest)
          -- A constexpr cast may change the register carrier or arithmetic
          -- precision on just one path. Expand the remaining source under
          -- each path's bindings instead of reading the true-arm register on
          -- both paths. Keep the original condition and every source action.
          -- Nested branches retain their rebinding history for the same check.
          if !rest.isEmpty then
            if let some (cond, thenStmts, elseStmts) := staticIfParts? env st then
              let (_, _, thenEnv, _) ← expandStmts (visit.suite (Visited.arm Bool.true) env) pinned intPinned fpSource (withStaticBool env facts cond Bool.true) thenStmts
              let (_, _, elseEnv, _) ← expandStmts (visit.suite (Visited.arm Bool.false) env) pinned intPinned fpSource (withStaticBool env facts cond Bool.false) elseStmts
              -- Where one path leaves a loop index undefined, a statement that reads it is
              -- written for each path (`expandPerPath`), which one of them may not allow.
              if !finishedOnOnePath thenEnv elseEnv && staticBranchChangesType env
                  (staticBranchExitEnv env thenEnv thenStmts)
                  (staticBranchExitEnv env elseEnv elseStmts) then
                let thenTail := (thenStmts ++ rest).toArray
                let elseTail := (elseStmts ++ rest).toArray
                let branched ← `(tritonStmt| if $cond { $thenTail* } else { $elseTail* })
                let (alg, compute, nextEnv, hasCompute) ← expandStmt env pinned intPinned fpSource facts branched
                return (#[alg], #[compute], nextEnv, hasCompute)
            -- The same for any other compile-time condition, when its paths
            -- leave a pointer with different element types.
            else if let some (cond, thenStmts, elseStmts) := ifParts? st then
              let bindsPointer := (assignmentsIn st.raw).any fun (name, assigned) =>
                (pointerType? env name).isSome || (match assigned with
                  | .value e => (pointerRootsIn env e).any fun type => type != .undeclared
                  | _ => Bool.false)
              if bindsPointer && compileTimeConstant env cond then
                let arm (taken : Bool) : Env := visit.suite (Visited.arm taken) env
                let paths := do
                  let (_, _, thenEnv, _) ← expandStmts (arm Bool.true) pinned intPinned fpSource facts thenStmts
                  let (_, _, elseEnv, _) ← expandStmts (arm Bool.false) pinned intPinned fpSource facts elseStmts
                  return pointersThatDiffer env thenEnv elseEnv
                unless (← paths).isEmpty do
                  let cond' ← expandBoolCondition env cond
                  ensureDType .bool cond'.dtype "if condition"
                  ensureShape SInfo.scalar cond'.shape "if condition"
                  let (algThen, computeThen, thenEnv, thenCompute) ←
                    expandStmts (arm Bool.true) pinned intPinned fpSource facts (thenStmts ++ rest)
                  let (algElse, computeElse, elseEnv, elseCompute) ←
                    expandStmts (arm Bool.false) pinned intPinned fpSource facts (elseStmts ++ rest)
                  return (#[← `(Stmt.ifThenElse $cond'.term [$algThen,*] [$algElse,*])],
                    #[← `(ComputeStmt.ifThenElse $cond'.term [$computeThen,*] [$computeElse,*])],
                    mergeStaticBranchEnv cond env thenEnv elseEnv, thenCompute || elseCompute)
          -- A `tl.static_range` loop that stays a loop cannot assign the index
          -- of an unrolled one.
          if isStaticLoop st.raw then
            if let some name := (assignedInLoop st.raw).find? fun name =>
                (envPythonInteger? env name).isSome || envIsPythonIndex env name then
              Macro.throwErrorAt st s!"`{name}` is the index of a `tl.static_range` loop, and a loop inside it \
                assigns it; the DSL supports that only where the count of the inner loop is a number of at \
                most {RangeForms.maxIterations}"
          -- The register of a small integer literal: floating when the next
          -- statement that assigns the variable is a `tl.static_range` loop
          -- whose first iteration, read with the literal as Triton reads it,
          -- gives the variable a floating type. Small literals are exact in
          -- every floating type.
          let env ← match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) =>
                match pythonIntegerLiteralValue? e with
                | some value =>
                    let name := i.getId.toString
                    let rec assigns (raw : Syntax) : Bool :=
                      (raw.getNumArgs ≥ 2 && raw[0].isIdent && raw[0].getId.toString == name &&
                        raw[1].isAtom &&
                        ["=", ":=", "+=", "-=", "*=", "/=", ">>="].contains raw[1].getAtomVal.trimAscii.toString) ||
                      raw.getArgs.any assigns
                    match rest.findIdx? (fun later => assigns later.raw) with
                    | some index =>
                        let iteration : Option (Ident × Array (TSyntax `tritonStmt)) :=
                          match rest[index]! with
                          | `(tritonStmt| for $j:ident in tl.static_range($_:num) { $body:tritonStmt* }) =>
                              some (j, body)
                          | `(tritonStmt| for $j:ident in tl.static_range($($_:term)) { $body:tritonStmt* }) =>
                              some (j, body)
                          | _ => none
                        match iteration with
                        | some (j, body) =>
                            if value.natAbs ≤ 8 then
                              try
                                let zero := Syntax.mkNumLit "0" pythonIndexLiteralInfo
                                let first ← `(tritonStmt| $j:ident = $zero:num)
                                let (_, _, trial, _) ← expandStmts env pinned intPinned fpSource facts
                                  (st :: rest.take index ++ [first] ++ body.toList)
                                let floating : Bool := match trial.find? (fun entry => entry.1 == name) with
                                  | some (_, dtype, _, _) =>
                                      dtype == .real || dtype == .fp32 || dtype == .fp16 ||
                                        dtype == .bf16 || dtype == .f8e4 || dtype == .f8e5
                                  | none => Bool.false
                                if floating == Bool.true then
                                  pure (env.note name .floatingLiteralRegister)
                                else pure env
                              catch _ => pure env
                            else pure env
                        | none => pure env
                    | none => pure env
                | none => pure env
            | _ => pure env
          -- A negative literal added to a pointer is a subtraction.
          -- A pointer expression: a pointer name and offsets added to it,
          -- with no call in it.
          let namesPointer (node : Syntax) : Bool :=
            (node.find? fun n => n.isIdent &&
              (pointerType? env n.getId.toString).isSome).isSome &&
            (node.find? fun n => n.isAtom && n.getAtomVal.trimAscii.toString.endsWith "(" &&
              n.getAtomVal.trimAscii.toString != "(").isNone
          let st : TSyntax `tritonStmt := ⟨← st.raw.replaceM fun node => do
            match (⟨node⟩ : TSyntax `tritonExpr) with
            | `(tritonExpr| $p:tritonExpr + -$n:num) | `(tritonExpr| $p:tritonExpr + (-$n:num)) =>
                if namesPointer p.raw && n.getNat ≤ 2 ^ 63 then return some (← `(tritonExpr| $p - $n:num)).raw
                else return none
            | _ => return none⟩
          -- An operand of a returning atomic that is computed from a variable
          -- is assigned to a variable first, converted to the element type as
          -- Triton converts it (see `heldOperand`).
          let returningAtomics := ["tl.atomic_xchg(", "tl.atomic_max(", "tl.atomic_min(",
            "tl.atomic_and(", "tl.atomic_or(", "tl.atomic_xor(", "tl.atomic_cas("]
          let atomicCall? : Option Syntax := match st with
            | `(tritonStmt| $_:ident = $value:tritonExpr) => some value.raw
            | _ => some st.raw
          if let some call := atomicCall? then
            checkAtomicMask env fpSource facts call
            -- A tensor-descriptor atomic is the pointer atomic on its lanes;
            -- its operand is the fifth argument of the internal statement.
            let descriptorWrite := call.getNumArgs ≥ 10 && call[0].isAtom &&
              call[0].getAtomVal.trimAscii.toString == "tl.__descriptor_write("
            -- Below, a variable takes the address of an atomic; the offsets are in it before.
            if descriptorWrite && !(call[5].isIdent || (call[5].getNumArgs == 1 && call[5][0].isIdent)) then
              checkDescriptorOffsets expandExpr env
                ("tensor descriptor " ++ (call[1].isStrLit?).getD "") call[5]
            -- The statement with another argument at one place of the call. The
            -- other arguments keep their values, also where they are written
            -- like the replaced one.
            let withCall (call : Syntax) : TSyntax `tritonStmt := match st with
              | `(tritonStmt| $_:ident = $_:tritonExpr) => ⟨st.raw.setArg 2 call⟩
              | _ => ⟨call⟩
            let withArgument (place : Nat) (value : TSyntax `tritonExpr) : TSyntax `tritonStmt :=
              withCall (call.setArg place value.raw)
            if descriptorWrite || (call.getNumArgs ≥ 4 && call[0].isAtom &&
                returningAtomics.contains call[0].getAtomVal.trimAscii.toString) then
              let request : Option (Syntax × Nat) ←
                try
                  discard <| expandStmt env pinned intPinned fpSource facts st
                  pure none
                catch
                  | .error converted message =>
                      if message.startsWith atomicOperandPrefix then
                        pure (some (converted, (message.drop atomicOperandPrefix.length).toString.toNat!))
                      else pure none
                  | _ => pure none
              let pointerRequest ←
                try
                  discard <| expandStmt env pinned intPinned fpSource facts st
                  pure Bool.false
                catch
                  | .error _ message => pure (message == atomicPointerPrefix)
                  | _ => pure Bool.false
              if pointerRequest then
                let pointer := if descriptorWrite then call[5] else call[1]
                let earlier := env.countNames atomicPointerPrefix
                let held := mkIdent (Name.mkSimple (atomicPointerPrefix ++ toString earlier))
                let heldValue ← `(tritonExpr| $held:ident)
                let pointerSyntax : TSyntax `tritonExpr := ⟨pointer⟩
                let first ← `(tritonStmt| $held:ident = $pointerSyntax:tritonExpr)
                let second := withArgument (if descriptorWrite then 5 else 1) heldValue
                return ← expandStmts env pinned intPinned fpSource facts
                  (first :: second :: rest)
              if let some (converted, place) := request then
                let converted : TSyntax `tritonExpr := ⟨converted⟩
                let earlier := env.countNames atomicOperandPrefix
                let held := mkIdent (Name.mkSimple (atomicOperandPrefix ++ toString earlier))
                let heldValue ← `(tritonExpr| $held:ident)
                let first ← `(tritonStmt| $held:ident = $converted:tritonExpr)
                let second := withArgument (if descriptorWrite then 9 else place) heldValue
                return ← expandStmts env pinned intPinned fpSource facts
                  (first :: second :: rest)
              -- A computed `mask=` likewise.
              -- A descriptor's mask is the fourth argument of its statement; it
              -- is hoisted for the atomics that return a value.
              let descriptorReturning := descriptorWrite && call[1].isStrLit?.any fun method =>
                ["atomic_min", "atomic_max", "atomic_and", "atomic_or", "atomic_xor"].contains method
              if !descriptorWrite || descriptorReturning then
                let masked? : Option (Syntax × (TSyntax `tritonExpr → TSyntax `tritonStmt)) :=
                  if descriptorWrite then some (call[7], withArgument 7)
                  else (keywordValue? `mask call).map fun (mask, withMask) =>
                    (mask, fun value => withCall (withMask value.raw))
                if let some (maskExpr, withMask) := masked? then
                  let mut maskNames := 0
                  for node in maskExpr.topDown do
                    if node.isIdent then maskNames := maskNames + 1
                  if maskNames > 0 && !maskExpr[0].isIdent then
                    let earlier := env.countNames atomicMaskPrefix
                    let held := mkIdent (Name.mkSimple (atomicMaskPrefix ++ toString earlier))
                    let heldValue ← `(tritonExpr| $held:ident)
                    let maskSyntax : TSyntax `tritonExpr := ⟨maskExpr⟩
                    let first ← `(tritonStmt| $held:ident = $maskSyntax:tritonExpr)
                    let second := withMask heldValue
                    return ← expandStmts env pinned intPinned fpSource facts
                      (first :: second :: rest)
          -- `v = tl.atomic_add(P, x)`: the value is the one the cell held. The
          -- cell is read, then the sum is written, as two statements: one
          -- program runs alone in the model, so nothing comes between them.
          -- The sum keeps the integer wrap and float rounding of the
          -- statement `tl.atomic_add`.
          if let `(tritonStmt| $target:ident = tl.atomic_add($p:tritonExpr, $v:tritonExpr
              $[, $kwargs:tritonMemKwarg]*)) := st then
            let earlier := env.countNames atomicValuePrefix
            let held := mkIdent (Name.mkSimple (atomicValuePrefix ++ toString earlier))
            let maskKwarg? := kwargs.find? fun kwarg =>
              kwarg.raw.getNumArgs == 3 && kwarg.raw[0].isIdent && kwarg.raw[0].getId == `mask
            let first ← match maskKwarg? with
              | some maskKwarg => `(tritonStmt| $held:ident = tl.load($p:tritonExpr, $maskKwarg:tritonMemKwarg))
              | none => `(tritonStmt| $held:ident = tl.load($p:tritonExpr))
            let second ← `(tritonStmt| tl.atomic_add($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*))
            let third ← `(tritonStmt| $target:ident = $held:ident)
            return ← expandStmts env pinned intPinned fpSource facts
              (first :: second :: third :: rest)
          let st ← unsignedAssignment env st
          -- Triton 3.7.1 rejects a kernel with a `return` that it compiles
          -- inside a `for` or `while` loop. One under a constexpr condition
          -- that does not hold is not compiled there.
          let loopHead := st.raw.getNumArgs ≥ 1 && st.raw[0].isAtom &&
            ["for", "tl.for", "while", "tl.while"].contains st.raw[0].getAtomVal.trimAscii.toString
          if loopHead && (st.raw.find? (fun node =>
              node.isAtom && node.getAtomVal.trimAscii.toString == "return")).isSome then
            Macro.throwErrorAt st "`return` inside a `for` or `while` loop: Triton rejects this, unless a constexpr condition leaves the `return` out, which the DSL does not support"
          let st ← signedAssignment env st
          let st ← wrapUnsignedOther env st
          -- A float literal assigned to a variable is an fp32 tensor in
          -- Triton: the variable holds the literal's fp32 value.
          let st ← match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) => do
                -- Python evaluates arithmetic on literals first.
                let value := (← foldedPythonNumber? e).getD e
                if floatLiteralSyntax value then do
                  let value ← fp32AssignedLiteral value
                  `(tritonStmt| $i:ident = $value:tritonExpr)
                else if (pythonIntegerLiteralValue? value).isSome && value != e then
                  `(tritonStmt| $i:ident = $value:tritonExpr)
                else pure st
            | _ => pure st
          -- `a op= e` is `a = a op e` in Python.
          let st ← (do
            let raw := st.raw
            let operation? : Option String :=
              if raw.isOfKind ``tritonAugFloorDiv then some "//"
              else if raw.isOfKind ``tritonAugMod then some "%"
              else if raw.isOfKind ``tritonAugAnd then some "&"
              else if raw.isOfKind ``tritonAugOr then some "|"
              else if raw.isOfKind ``tritonAugXor then some "^"
              else if raw.isOfKind ``tritonAugShl then some "<<"
              else if raw.isOfKind ``tritonAugShr then some ">>"
              else none
            match operation? with
            | none => pure st
            | some operation =>
                let i : Ident := ⟨raw[0]⟩
                let e : TSyntax `tritonExpr := ⟨raw[raw.getNumArgs - 1]⟩
                -- A written integer stays one; any other operand is one
                -- operand whatever operators it holds.
                let e : TSyntax `tritonExpr ←
                  if (writtenIntegerValue? e).isSome then pure e else `(tritonExpr| ($e))
                match operation with
                | "//" => `(tritonStmt| $i:ident = $i:ident // $e)
                | "%" => `(tritonStmt| $i:ident = $i:ident % $e)
                | "&" => `(tritonStmt| $i:ident = $i:ident & $e)
                | "|" => `(tritonStmt| $i:ident = $i:ident | $e)
                | "^" => `(tritonStmt| $i:ident = $i:ident ^ $e)
                | "<<" => `(tritonStmt| $i:ident = $i:ident << $e)
                | _ => `(tritonStmt| $i:ident = $i:ident >> $e))
          -- A Python integer a statement assigns, stores or loops over is
          -- made a tensor.
          let pointer (name : String) : Bool := (pointerType? env name).isSome
          rejectNonrepresentableInteger env pointer st.raw
          checkIndexNumbers env pointer st.raw
          let loopBody? := loopSuite? st.raw
          if let some (whileLoop, body) := loopBody? then
            rejectCarriedPointer env whileLoop
              ((boundNames env.entries).filter (envIsLostBlockPointer env)) st.raw body rest
          -- A statement that only copies, moves or chooses a lost block
          -- pointer makes another lost one.
          let pointerCopy? : Option (String × TSyntax `tritonExpr) := match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) =>
                if BlockPointers.copies e then some (i.getId.toString, e) else none
            | _ => none
          let lostCopy := pointerCopy?.any fun (_, e) =>
            BlockPointers.lostValue (BlockPointers.pointerValue env) (fun name => envIsLostBlockPointer env name.toString)
              (staticConditionSyntax env) e
          let withLost (env : Env) (before after : Note) (copies : Bool) : Env :=
            { env with copiesLostPointer := copies, entries := env.entries.map fun entry =>
                if entry.1.note == before then ({ entry.1 with note := after }, entry.2) else entry }
          let env : Env := if !lostCopy then env else withLost env (.lostBlockPointer) (.lostBlockPointer Bool.true) Bool.true
          let readable (env : Env) : Env := if !lostCopy then env else
            withLost env (.lostBlockPointer Bool.true) (.lostBlockPointer) Bool.false
          -- A runtime `if` that assigns a signed int32 value to a variable
          -- held as a natural int32 value on one path only: the variable is
          -- converted before the `if`. In Triton both are the same type.
          let expanded ←
            try
              pure (Sum.inl (← expandStmt env pinned intPinned fpSource facts st))
            catch failure =>
              match failure with
              | .error place message =>
                  if message.startsWith failureOnPathPrefix then
                    -- What a value of the condition does not allow is decided for each value.
                    let condition : TSyntax `tritonExpr := ⟨place⟩
                    let written := PythonForms.writtenNames st.raw
                    let inside := (place.find? fun node => node.isIdent && written.contains node.getId.eraseMacroScopes).isSome
                    let key := Note.writtenPerPath (toString place)
                    -- Triton writes the iterations of `tl.static_range` out, so a variable may
                    -- change its type there: the failure is not Triton's on that path.
                    if inside || isStaticLoop st.raw || env.any (·.1.note == key) then
                      Macro.throwErrorAt st (message.drop failureOnPathPrefix.length).toString
                    return ← expandPerPath (entryEnv.note "" key) pinned intPinned fpSource facts visit condition
                      ⟨← pathUnder condition Bool.true st.raw⟩ ⟨← pathUnder condition Bool.false st.raw⟩ rest
                  else if message.startsWith branchSignedCarryPrefix then
                    pure (Sum.inr (message.drop branchSignedCarryPrefix.length).toString)
                  -- The same for a loop that reaches this point in another
                  -- spelling than `for` (a `while` loop, a lowered one).
                  else if message.startsWith loopSignedCarryPrefix then
                    pure (Sum.inr (message.drop loopSignedCarryPrefix.length).toString)
                  else if message.startsWith loopNaturalValuePrefix then
                    return ← expandStmts entryEnv pinned intPinned fpSource facts
                      ((← withNaturalValue message) :: rest)
                  -- A loop with a named count is not written out, and neither
                  -- is a loop around it.
                  else if message.startsWith indexRangePrefix && isStaticLoop st.raw && !isShortStaticLoop st &&
                      !env.any (·.1.note matches .pythonIndex ..) then
                    let limit := (message.drop indexRangePrefix.length).toString
                    Macro.throwErrorAt st (if limit.isEmpty then indexRangeMessage else limit)
                  -- No iteration can read the pointer that the loop carries.
                  else if message.startsWith loopLostPointerPrefix &&
                      !envIsLostBlockPointer entryEnv (message.drop loopLostPointerPrefix.length).toString then
                    if let some (_, body) := loopBody? then
                      rejectCarriedPointer env Bool.false [(message.drop loopLostPointerPrefix.length).toString]
                        st.raw body rest
                    return ← expandStmts (markLostBlockPointer entryEnv (message.drop loopLostPointerPrefix.length).toString)
                      pinned intPinned fpSource facts (st :: rest)
                  else throw failure
              | _ => throw failure
          let (algTerm, computeTerm, nextEnv, stmtHasCompute) ← match expanded with
            | .inl result => pure result
            | .inr name =>
                let x := mkIdent (Name.mkSimple name)
                let first ← if envSignedWidth? entryEnv name == some 64 then
                    `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int64))
                  else `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int32))
                return ← withRetyped entryEnv name first
          -- The uint32 record follows the value through arithmetic and through
          -- pointer variables.
          -- So does the width of a signed integer, which the carrier drops.
          -- An argument of the kernel has the type declared for it.
          let nextEnv := match boundRuntimeInteger? env st with
            | some (name, signed, width) =>
                insertNote (.integerValue signed width) name nextEnv
            | none => followSigned env (followUnsigned env nextEnv st) st
          -- A variable assigned a literal is a Python number in Triton.
          let nextEnv := match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) =>
                -- The index of an iteration has no tensor type.
                let nextEnv := if isPythonIndexLiteral e.raw then
                    { nextEnv with entries := nextEnv.entries.dropWhile (·.1.isAbout i.getId.toString) }
                  else nextEnv
                match nextEnv.entries with
                | entry :: _ =>
                    if entry.1 != i.getId.toString then nextEnv
                    else match pythonIntegerLiteralValue? e with
                      | some value =>
                          if entry.2.1 == .real || entry.2.1 == .nat || entry.2.1 == .int then
                            -- Triton makes an assigned integer literal an
                            -- int32 tensor: its uses read the register. Only
                            -- the index of an unrolled `tl.static_range` loop
                            -- is a Python integer whose uses are the literal.
                            if isPythonIndexLiteral e.raw then markPythonInteger value nextEnv
                            else markIntegerLiteralTensor value nextEnv
                          else nextEnv
                      | none =>
                          if floatLiteralSyntax e then
                            -- Triton makes the assigned float an fp32
                            -- tensor: arithmetic on the variable is fp32.
                            let typed : Env := match nextEnv.entries with
                              | (name, .real, shape, none) :: rest =>
                                  { nextEnv with entries := (name, .real, shape, some .fp32) :: rest }
                              | _ => nextEnv
                            markFloatLiteral typed
                          else nextEnv
                | [] => nextEnv
            | _ => nextEnv
          -- Every assigned integer variable has a Triton type.
          let nextEnv := recordAssignedIntegerTypes env nextEnv st
          let nextEnv := readable nextEnv
          let nextEnv := match pointerCopy? with
            | some (name, e) =>
                if (nextEnv.find? (·.1 == name)).any (·.2.1 == .blockPtr) then
                  if lostCopy then markLostBlockPointer nextEnv name
                  else match withoutParentheses e with
                    | `(tritonExpr| $source:ident) =>
                        BlockPointers.markCopy name (BlockPointers.pointerValue env source.getId) nextEnv
                    | _ => nextEnv
                else nextEnv
            | none => nextEnv
          -- An unrolled loop gives its index a number by a statement of its own.
          let indices := if st.raw.getNumArgs == 3 && isPythonIndexLiteral st.raw[2] then []
            else loopIndicesAfter env st.raw
          -- An `if` that Triton decides has them on its paths (`mergeStaticBranchEnv`).
          let indices := if (ifParts? st).any fun (cond, _, _) =>
              staticBoolCond? env cond || compileTimeConstant env cond then indices.filter (·.2) else indices
          let ran? ← if isStaticLoop st.raw then staticLoopRuns? st.raw else pure none
          let nextEnv := ran?.elim nextEnv fun ran => leaveStaticLoop st.raw ran indices nextEnv algTerm.raw
          let nextEnv := restoreIndices env st.raw (leaveLoops st.raw
            (if isStaticLoop st.raw then indices.filter fun (index, _) => !undecidedVariable nextEnv index.toString
              else indices) nextEnv)
          let nextEnv := (loopIndicesAfter env st.raw).foldr (init := nextEnv) fun (name, constexpr) nextEnv =>
            markLoopIndexKind nextEnv name.toString constexpr
          -- Every pointer binding has an element type.
          let nextEnv ← recordPointerTypes env nextEnv st
          let (algRest, computeRest, restEnv, restHasCompute) ←
            expandStmts (visit.after nextEnv) pinned intPinned fpSource facts rest
          pure (#[algTerm] ++ algRest, #[computeTerm] ++ computeRest,
            restEnv, stmtHasCompute || restHasCompute)

end

end VeriTile.Triton.DSL
