/-
VeriTile.Triton.DSL.Expansion.Statement.Sequence

The expansion of a list of statements, one after the other.
-/

import VeriTile.Triton.DSL.Expansion.Returns
import VeriTile.Triton.DSL.Expansion.Statement.Assignment
import VeriTile.Triton.DSL.Expansion.Statement.Memory
import VeriTile.Triton.DSL.Expansion.Statement.Check
import VeriTile.Triton.DSL.Expansion.Statement.ControlFlow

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

/-- Reject an atomic whose `mask` is a Python value: Triton makes no tensor of it. -/
def rejectKnownAtomicMask (env : Env) (call : Syntax) : MacroM Unit := do
  let name := if call[0].isAtom then call[0].getAtomVal.trimAscii.toString else ""
  unless name.startsWith "tl.atomic_" do return
  let rec masks (fuel : Nat) (raw : Syntax) : List Syntax := match fuel with
    | 0 => []
    | fuel + 1 =>
        if raw.isOfKind nullKind || raw.isOfKind groupKind then raw.getArgs.toList.flatMap (masks fuel)
        else if raw.getNumArgs == 3 && raw[0].isIdent && raw[0].getId.eraseMacroScopes == `mask then [raw[2]]
        else []
  for mask in call.getArgs.toList.flatMap (masks 4) do
    if !isNoneMask ⟨mask⟩ && compileTimeConstant env ⟨mask⟩ then
      Macro.throwErrorAt mask ((name.dropEnd 1).toString ++ ": the mask is known when the kernel is compiled; an \
        atomic takes a tensor, and Triton rejects this")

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
  (raw.getNumArgs ≥ 1 && raw[0].isAtom && raw[0].getAtomVal.trimAscii.toString == "tl.static_range") ||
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
      (index, static) :: (if static then ((suites st).flatMap afterSuite).filter (·.1 != index) else [])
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

/-- Whether `loop` is a loop over the index `name`. -/
def bindsIndex (loop : Syntax) (name : String) : Bool :=
  loop[1].isIdent && loop[1].getId.toString == name && loop[0].isAtom &&
    ["for", "tl.for", "tl.static_range"].contains loop[0].getAtomVal.trimAscii.toString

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

/-! ### Operations that only an assignment computes

`llrint` and a bitcast have no form in the exact expressions, so inside another
expression there is nothing to read. Such an operation is assigned to a variable
of its own before the statement, as a kernel may write it, and the variable is
read in its place. An atomic of the same statement is in a variable of its own by
then, so the order of the memory accesses is that of the statement. -/

/-- The name of a variable that holds the value of such an operation. -/
def heldValuePrefix : String := "__held_value_"

/-- Whether `raw` is an operation that only an assignment computes. -/
def needsAssignment (raw : Syntax) : Bool :=
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| libdevice.llrint($_:tritonExpr)) | `(tritonExpr| tl.bitcast($_:tritonExpr, $_:tritonDType)) => Bool.true
  | e => (methodBitcast? e).isSome

/-- Whether an expansion reads the stand-in of such an operation. -/
def readsStandIn (term : Syntax) : Bool :=
  (term.find? fun node => (node.isStrLit?).any fun name =>
    name.startsWith "__compute_" && name.endsWith "_unprojected__").isSome

/-- The first operation in `raw` that needs an assignment and holds no other
one, and `raw` with `value` in its place. -/
partial def innerOperation? (value : Syntax) (raw : Syntax) : Option (Syntax × Syntax) :=
  let args := raw.getArgs
  let inside := (List.range args.size).findSome? fun i =>
    (innerOperation? value args[i]!).map fun (operation, new) => (operation, raw.setArg i new)
  inside <|> if needsAssignment raw then some (raw, value) else none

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

mutual

partial def expandStmt (env : Env) (pinned intPinned : List String)
    (fpSource : FPSourceContext)
    (facts : StaticBoolFacts) (stx : TSyntax `tritonStmt) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let pointers := Inference.pointersInForce env
  checkExplicitLoadDTypes pointers stx.raw
  let site : StatementSite := {
    env, pinned, intPinned, fpSource, facts, stx, pointers
    expandStatement := expandStmt env pinned intPinned fpSource facts
    expandStatements := fun env facts stmts => expandStmts env pinned intPinned fpSource facts stmts }
  site.expandTupleAssignment <| site.expandAtomicAssignment <| site.expandAssignmentStatement <|
    site.expandMemoryStatement <| site.expandCheckStatement <| site.expandLoop <| site.expandControlFlow

/-- The statement with an operation of `needsAssignment` inside another
expression assigned to a variable first. A statement that expands without the
stand-in of the operation is left as it is. -/
partial def assignOperation? (env : Env) (pinned intPinned : List String) (fpSource : FPSourceContext)
    (facts : StaticBoolFacts) (st : TSyntax `tritonStmt) : MacroM (Option (List (TSyntax `tritonStmt))) := do
  let earlier := (env.filter fun entry => entry.1.startsWith heldValuePrefix).length
  let held := mkIdentFrom st (Name.mkSimple (heldValuePrefix ++ toString earlier))
  let value := (← `(tritonExpr| $held:ident)).raw
  let assign (operation : Syntax) : MacroM (TSyntax `tritonStmt) :=
    let operation : TSyntax `tritonExpr := ⟨operation⟩
    withRef operation `(tritonStmt| $held:ident = $operation:tritonExpr)
  let args := st.raw.getArgs
  if let some brace := headerEnd st.raw then
    -- The parts before the block: a condition, or the bounds of a loop.
    let some (i, operation, new) := (List.range brace).findSome? fun i =>
        (innerOperation? value args[i]!).map fun (operation, new) => (i, operation, new)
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
        if needsAssignment whole.raw then
          (List.range whole.raw.getNumArgs).findSome? fun i =>
            (innerOperation? value whole.raw[i]).map fun (operation, new) =>
              (operation, st.raw.setArg 2 (whole.raw.setArg i new))
        else innerOperation? value st.raw
    | _ => innerOperation? value st.raw
  let some (operation, new) := found? | return none
  let expands ← try
      let (_, compute, _, _) ← expandStmt env pinned intPinned fpSource facts st
      pure !(readsStandIn compute.raw)
    catch _ => pure Bool.false
  if expands then return none
  return some [← assign operation, ⟨new⟩]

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
      let entryEnv := env
      let undecided := undecidedVariables env
      unless undecided.isEmpty do
        let read := match st with
          | `(tritonStmt| $_:ident = $value:tritonExpr) => value.raw
          | _ => st.raw
        if let some place := readOf? undecided read then
          Macro.throwErrorAt place (variableShown (readVariable place) ++ " has one type on one path \
            through an `if` on a compile-time condition and another type on the other, and it is read where the \
            DSL needs one type. Convert them explicitly")
      -- The index of an unrolled `tl.static_range` loop is a number here, and
      -- Python evaluates the arithmetic on it before Triton sees the statement.
      let st ← resolveStatement env st
      if Returns.isReturn st.raw then return (#[], #[], env, Bool.false)
      -- A statement that has no one typing for all values of its choices on
      -- constexprs is written once for each of them.
      unless env.any (·.1 == choicesInPlaceKey) do
        if let some (condition, first, second) ← choicePaths? env st then
          -- Of an `if` or a `while` only the condition is tried.
          let suite := (statementHead st.raw).length < st.raw.getNumArgs
          let head := if st.raw[0].isAtom then st.raw[0].getAtomVal.trimAscii.toString else ""
          if !suite || ["if", "tl.if", "while"].contains head then
            let test : TSyntax `tritonExpr := ⟨st.raw[1]⟩
            let tried ← if suite then `(tritonStmt| if $test:tritonExpr { }) else pure st
            let inPlace := (choicesInPlaceKey, DInfo.nat, SInfo.scalar, none) :: env
            let failure? ← try
                discard <| expandStmts inPlace pinned intPinned fpSource facts [tried]
                pure none
              catch failure => pure (some failure)
            if let some failure := failure? then
              let paths ← match knownStaticBool? env facts condition with
                | some holds => pure (if holds then first else second)
                | none => `(tritonStmt| if $condition:tritonExpr { $first:tritonStmt } else { $second:tritonStmt })
              try return ← expandStmts env pinned intPinned fpSource facts (paths :: rest)
              catch inRest =>
                -- What is wrong on one path is the reason, unless the choice is not at fault.
                let atFault := match failure with
                  | .error _ message => message.startsWith "conditional expression: "
                  | _ => Bool.false
                for (holds, path) in [(Bool.true, first), (Bool.false, second)] do
                  if (knownStaticBool? env facts condition).any (· != holds) then continue
                  try discard <| expandStmts env pinned intPinned fpSource (withStaticBool env facts condition holds) [path]
                  catch reason => throw (if atFault then reason else failure)
                throw inRest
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
        else pure ⟨← annotateBoolOffsets env <| ← separateLoadCasts pointers <| ← annotateCastTargets env (← annotateConstructors env <| ← markPointerSubtraction env (← readSignedBytes fpSource pointers
          (← resolveShapes env st.raw)))⟩
      if Inference.isRegionDirective st || st.raw.getKind == ``tritonCallSignature then
        return ← expandStmts env pinned intPinned fpSource facts rest
      -- The program as written is expanded once more to be checked
      -- (`Returns.needsCheck`). There a `return` only ends its suite.
      let checking := env.any (·.1 == Returns.checkKey)
      rejectFloatConditions env st.raw
      -- Triton reads the condition before it chooses a path. In a path that it
      -- may not visit such a number has no value.
      let visited := !facts.any (·.1 == unvisitedPath)
      if st.raw.getNumArgs ≥ 2 && st.raw[0].isAtom &&
          ["if", "tl.if"].contains st.raw[0].getAtomVal.trimAscii.toString then
        if visited then rejectZeroDivision env st.raw[1]
        rejectDroppedDivision env st.raw[1]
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
      -- `first` changes the register of `name` and is no statement of the
      -- kernel: the index of an unrolled loop stays a constexpr in Triton.
      let withRetyped (env : Env) (name : String) (first : TSyntax `tritonStmt) :
          MacroM (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) := do
        let (algFirst, computeFirst, firstEnv, firstHasCompute) ←
          expandStmts env pinned intPinned fpSource facts [first]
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
          -- The index is no variable that the loop carries, also where an
          -- earlier variable has its name.
          unless env.any (fun e => e.1 == name) && !bindsIndex st.raw name do
            return ← expandStmts ((loopIndexRetypedPrefix ++ name, DInfo.nat, SInfo.scalar, none) :: env)
              pinned intPinned fpSource facts (st :: rest)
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
              pure (key, DInfo.int, SInfo.scalar, none)
          | _ => do
              let precision ← expandDType dt
              unless precision == .fp32 || precision == .real do
                Macro.throwError "tl.param: only FP32, FP64 and Int64 scalar arguments are supported"
              pure (key, DInfo.real, SInfo.scalar, some precision)
        let nextEnv := if binding.2.1 == DInfo.int then markSigned 64 (binding :: env) else binding :: env
        return ← expandStmts nextEnv pinned intPinned fpSource facts rest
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
            expandStmts env pinned intPinned fpSource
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
              return ← expandStmts env pinned intPinned fpSource facts rest
          let cond ← annotateExpression env fpSource cond
          let cond' ← expandBoolCondition env cond
          withRef cond <| ensureDType .bool cond'.dtype "return condition"
          withRef cond <| ensureShape SInfo.scalar cond'.shape "return condition"
          let (algRest, computeRest, restEnv, restHasCompute) ←
            expandStmts env pinned intPinned fpSource facts rest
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
              let (_, _, thenEnv, _) ← expandStmts env pinned intPinned fpSource (withStaticBool env facts cond Bool.true) thenStmts
              let (_, _, elseEnv, _) ← expandStmts env pinned intPinned fpSource (withStaticBool env facts cond Bool.false) elseStmts
              if staticBranchChangesType env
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
                let paths := do
                  let (_, _, thenEnv, _) ← expandStmts env pinned intPinned fpSource facts thenStmts
                  let (_, _, elseEnv, _) ← expandStmts env pinned intPinned fpSource facts elseStmts
                  return pointersThatDiffer env thenEnv elseEnv
                unless (← paths).isEmpty do
                  let cond' ← expandBoolCondition env cond
                  ensureDType .bool cond'.dtype "if condition"
                  ensureShape SInfo.scalar cond'.shape "if condition"
                  let (algThen, computeThen, thenEnv, thenCompute) ←
                    expandStmts env pinned intPinned fpSource facts (thenStmts ++ rest)
                  let (algElse, computeElse, elseEnv, elseCompute) ←
                    expandStmts env pinned intPinned fpSource facts (elseStmts ++ rest)
                  return (#[← `(Stmt.ifThenElse $cond'.term [$algThen,*] [$algElse,*])],
                    #[← `(ComputeStmt.ifThenElse $cond'.term [$computeThen,*] [$computeElse,*])],
                    mergeStaticBranchEnv env thenEnv elseEnv, thenCompute || elseCompute)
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
                                  pure ((floatingLiteralRegisterKey name, DInfo.real, SInfo.scalar, none) :: env)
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
            rejectKnownAtomicMask env call
            -- A tensor-descriptor atomic is the pointer atomic on its lanes;
            -- its operand is the fifth argument of the internal statement.
            let descriptorWrite := call.getNumArgs ≥ 10 && call[0].isAtom &&
              call[0].getAtomVal.trimAscii.toString == "tl.__descriptor_write("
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
                let earlier := (env.filter fun entry => entry.1.startsWith atomicPointerPrefix).length
                let held := mkIdent (Name.mkSimple (atomicPointerPrefix ++ toString earlier))
                let heldValue ← `(tritonExpr| $held:ident)
                let pointerSyntax : TSyntax `tritonExpr := ⟨pointer⟩
                let first ← `(tritonStmt| $held:ident = $pointerSyntax:tritonExpr)
                let second := withArgument (if descriptorWrite then 5 else 1) heldValue
                return ← expandStmts env pinned intPinned fpSource facts
                  (first :: second :: rest)
              if let some (converted, place) := request then
                let converted : TSyntax `tritonExpr := ⟨converted⟩
                let earlier := (env.filter fun entry => entry.1.startsWith atomicOperandPrefix).length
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
                    let earlier := (env.filter fun entry => entry.1.startsWith atomicMaskPrefix).length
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
            let earlier := (env.filter fun entry => entry.1.startsWith atomicValuePrefix).length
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
          if visited then rejectZeroDivision env st.raw
          rejectDroppedDivision env st.raw
          checkIndexNumbers env pointer st.raw
          let loopBody? := loopSuite? st.raw
          if let some (whileLoop, body) := loopBody? then
            rejectCarriedPointer env whileLoop
              ((env.map (·.1)).filter (envIsLostBlockPointer env)) st.raw body rest
          -- A statement that only copies, moves or chooses a lost block
          -- pointer makes another lost one.
          let pointerCopy? : Option (String × TSyntax `tritonExpr) := match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) =>
                if BlockPointers.copies e then some (i.getId.toString, e) else none
            | _ => none
          let lostCopy := pointerCopy?.any fun (_, e) =>
            BlockPointers.lostValue (BlockPointers.pointerValue env) (fun name => envIsLostBlockPointer env name.toString)
              (staticConditionSyntax env) e
          let lostMark := lostBlockPointerKey ""
          let heldMark := "held " ++ lostMark
          let env : Env := if !lostCopy then env else
            (lostPointerCopyKey, .nat, .dims [], none) :: env.map fun entry =>
              if entry.1.startsWith lostMark then ("held " ++ entry.1, entry.2) else entry
          let readable (env : Env) : Env := if !lostCopy then env else
            (env.filter (·.1 != lostPointerCopyKey)).map fun entry =>
              if entry.1.startsWith heldMark then ((entry.1.drop 5).toString, entry.2) else entry
          -- A runtime `if` that assigns a signed int32 value to a variable
          -- held as a natural int32 value on one path only: the variable is
          -- converted before the `if`. In Triton both are the same type.
          let expanded ←
            try
              pure (Sum.inl (← expandStmt env pinned intPinned fpSource facts st))
            catch failure =>
              match failure with
              | .error _ message =>
                  if message.startsWith branchSignedCarryPrefix then
                    pure (Sum.inr (Bool.false, (message.drop branchSignedCarryPrefix.length).toString))
                  -- The same for a loop that reaches this point in another
                  -- spelling than `for` (a `while` loop, a lowered one).
                  else if message.startsWith loopSignedCarryPrefix then
                    pure (Sum.inr (Bool.true, (message.drop loopSignedCarryPrefix.length).toString))
                  else if message.startsWith loopNaturalValuePrefix then
                    return ← expandStmts entryEnv pinned intPinned fpSource facts
                      ((← withNaturalValue message) :: rest)
                  -- A loop with a named count is not written out, and neither
                  -- is a loop around it.
                  else if message.startsWith indexRangePrefix && isStaticLoop st.raw && !isShortStaticLoop st &&
                      !env.any (·.1.startsWith (pythonIndexKey "")) then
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
            | .inr (loop, name) =>
                if loop && (!entryEnv.any (fun e => e.1 == name) || bindsIndex st.raw name) then
                  return ← expandStmts ((loopIndexRetypedPrefix ++ name, DInfo.nat, SInfo.scalar, none) :: entryEnv)
                    pinned intPinned fpSource facts (st :: rest)
                let x := mkIdent (Name.mkSimple name)
                let first ← if envSignedWidth? entryEnv name == some 64 then
                    `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int64))
                  else `(tritonStmt| $x:ident = tl.cast($x:ident, tl.int32))
                return ← withRetyped entryEnv name first
          -- Each path of a compile-time condition gives a variable its own
          -- type: the statements after the `if` are expanded on each.
          let undecided := undecidedVariables nextEnv
          if !undecided.isEmpty && rest.any fun st => (readOf? undecided st.raw).isSome then
            if let some (cond, thenStmts, elseStmts) := ifParts? st then
              if compileTimeConstant env cond || staticBoolCond? env cond then
                let cond' ← expandBoolCondition env cond
                let (algThen, computeThen, thenEnv, thenCompute) ← expandStmts env pinned intPinned fpSource
                  (withStaticBool env facts cond Bool.true) (thenStmts ++ rest)
                let (algElse, computeElse, elseEnv, elseCompute) ← expandStmts env pinned intPinned fpSource
                  (withStaticBool env facts cond Bool.false) (elseStmts ++ rest)
                return (#[← `(Stmt.ifThenElse $cond'.term [$algThen,*] [$algElse,*])],
                  #[← `(ComputeStmt.ifThenElse $cond'.term [$computeThen,*] [$computeElse,*])],
                  mergeStaticBranchEnv env thenEnv elseEnv, thenCompute || elseCompute)
          -- The uint32 record follows the value through arithmetic and through
          -- pointer variables.
          -- So does the width of a signed integer, which the carrier drops.
          -- An argument of the kernel has the type declared for it.
          let nextEnv := match boundRuntimeInteger? env st with
            | some (name, signed, width) =>
                if signed then insertRecord (signedValueKey width name, .int, .dims [], none) name nextEnv
                else insertRecord (unsignedValueKey width name, .nat, .dims [], none) name nextEnv
            | none => followSigned env (followUnsigned env nextEnv st) st
          -- A variable assigned a literal is a Python number in Triton.
          let nextEnv := match st with
            | `(tritonStmt| $i:ident = $e:tritonExpr) =>
                -- The index of an iteration has no tensor type.
                let nextEnv := if isPythonIndexLiteral e.raw then
                    nextEnv.dropWhile (·.1.endsWith (": " ++ i.getId.toString))
                  else nextEnv
                match nextEnv with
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
                            let typed : Env := match nextEnv with
                              | (name, .real, shape, none) :: rest =>
                                  (name, .real, shape, some .fp32) :: rest
                              | other => other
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
          let nextEnv := match st.raw[1] with
            | .ident _ _ index _ =>
                let index := index.toString
                if bindsIndex st.raw index && envIndexRetyped nextEnv index then
                  (loopIndexEndedPrefix ++ index, DInfo.nat, SInfo.scalar, none) :: nextEnv
                else nextEnv
            | _ => nextEnv
          -- After a `range` loop its index name is undefined in Triton.
          let nextEnv :=
            let raw := st.raw
            if raw.getNumArgs ≥ 2 && raw[0].isAtom &&
                ["for", "tl.for"].contains raw[0].getAtomVal.trimAscii.toString && raw[1].isIdent &&
                !(raw.find? (fun n => n.isAtom && n.getAtomVal.trimAscii.toString == "tl.static_range")).isSome then
              markFinishedLoopIndex nextEnv raw[1].getId.toString
            else nextEnv
          let nextEnv := (loopIndicesAfter env st.raw).foldr (init := nextEnv) fun (name, constexpr) nextEnv =>
            markLoopIndexKind nextEnv name.toString constexpr
          -- Every pointer binding has an element type.
          let nextEnv ← recordPointerTypes env nextEnv st
          let (algRest, computeRest, restEnv, restHasCompute) ←
            expandStmts nextEnv pinned intPinned fpSource facts rest
          pure (#[algTerm] ++ algRest, #[computeTerm] ++ computeRest,
            restEnv, stmtHasCompute || restHasCompute)

end

end VeriTile.Triton.DSL
