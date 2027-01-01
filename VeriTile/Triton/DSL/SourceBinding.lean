import VeriTile.Triton.DSL.Expansion.Constants
import VeriTile.Triton.DSL.ErrorText
import VeriTile.Triton.DSL.RangeForms

/-! The names of a kernel body. A value of the surrounding Lean context is a
constexpr argument of the kernel, and Python lets the body assign its name: the
expressions before that statement read the constexpr, those after it a variable
of the kernel. Here each read becomes one or the other. Handwritten and pasted
bodies share this pass. -/
namespace VeriTile.Triton.DSL.SourceBinding
open Constants (assignedNames suiteNames)
open Lean Elab Term

/-- The name an argument has in the internal form once the body assigns it: the
kernel's variable keeps the name, and a shape that reads it finds no
constant. -/
def argumentName (name : Name) : Name := name.appendAfter " (argument)"

/-- What the names mean at one place of the body. -/
structure Scope where
  /-- How a constexpr that the kernel has not assigned yet is read. -/
  constants : List (Name × TSyntax `tritonExpr)
  /-- The constexpr arguments that the body assigns further on, with the value
  that their variable starts with. -/
  arguments : List (Name × TSyntax `tritonExpr) := []
  /-- The pointer arguments that the kernel has not assigned yet. -/
  pointers : List Name := []
  /-- The variables of the kernel: what it has assigned, and the scalar
  arguments of the call. -/
  runtime : List Name := []
  /-- The indices of the `tl.static_range` loops around and before this place
  and the names annotated as constexprs, which are Python numbers until the
  kernel assigns them. -/
  indices : List Name := []
  /-- Those of them that a path of an `if` that Triton decides has assigned. -/
  mixed : List Name := []
  /-- The index names of a kernel in which a loop reuses one (`markReusedIndices`). The checks of what these
  names hold are those of `Typing/PythonNames.lean`. -/
  followed : List Name := []

private def Scope.assign (scope : Scope) (names : List Name) : Scope :=
  let keep (name : Name) := !names.contains name
  {constants := scope.constants.filter (keep ·.1), arguments := scope.arguments.filter (keep ·.1)
   pointers := scope.pointers.filter keep, runtime := names ++ scope.runtime
   indices := scope.indices.filter keep, mixed := scope.mixed.filter keep, followed := scope.followed}

def atomText (raw : Syntax) : String :=
  if raw.isAtom then raw.getAtomVal.trimAscii.toString else ""

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId] else raw.getArgs.toList.flatMap identifiers

private def mentions (name : Name) (raw : Syntax) : Bool :=
  (identifiers raw).any fun id => id == name || id.getRoot == name

/-- The binary operators of the augmented assignments. -/
private def augmented : List String := ["+", "-", "*", "/", "//", "%", "&", "|", "^", "<<", ">>"]

/-- The place of the `=` of an assignment and its binary operator, which is
empty for a plain one. `//=` is two tokens and `+=` is one. -/
def assignment? (args : Array Syntax) : Option (Nat × String) := Id.run do
  for i in [0:args.size] do
    let text := atomText args[i]!
    if text == "=" || text == ":=" then
      let before := if i > 0 then atomText args[i-1]! else ""
      return some (i, if augmented.contains before then before else "")
    if text.endsWith "=" && augmented.contains (text.dropEnd 1).toString then
      return some (i, (text.dropEnd 1).toString)
  return none

def isSuite (args : Array Syntax) (i : Nat) : Bool :=
  i > 0 && atomText args[i-1]! == "{"

def suites (raw : Syntax) : List (List Syntax) :=
  let args := raw.getArgs
  (List.range args.size).filterMap fun i => if isSuite args i then some args[i]!.getArgs.toList else none

def header (raw : Syntax) : List Syntax :=
  let args := raw.getArgs
  (List.range args.size).filterMap fun i => if isSuite args i then none else some args[i]!

/-- The index of a `for` statement. A call writes `range` with a known count as `tl.for`. -/
def loopIndex? (raw : Syntax) : Option Name :=
  if ["for", "tl.for"].contains (atomText (raw.getArg 0)) && (raw.getArg 1).isIdent then some (raw.getArg 1).getId else none

def isStaticRange (raw : Syntax) : Bool :=
  (loopIndex? raw).isSome && raw.getArgs.any fun arg => (atomText arg).startsWith "tl.static_range"

def hasElse (raw : Syntax) : Bool := raw.getArgs.any fun arg => atomText arg == "else"

/-- Whether the statements assign `name` on every path. -/
partial def alwaysAssigns (name : Name) (statements : List Syntax) : Bool :=
  statements.any fun st =>
    match suites st with
    | [] => (assignedNames st).contains name
    | inner => atomText (st.getArg 0) == "if" && hasElse st && inner.all (alwaysAssigns name)

/-- Whether only `tl.static_range` loops give `name` a value in the statement. It stays a number
then (`Typing/LastIndex.lean`). -/
private partial def onlyIndex (name : Name) (raw : Syntax) : Bool :=
  let isIndex := loopIndex? raw == some name && isStaticRange raw
  match suites raw with
  | [] => !(assignedNames raw).contains name
  | inner => (isIndex || loopIndex? raw != some name) && inner.all (·.all (onlyIndex name))

/-- A `tl.static_range` loop inside the statement whose range reads `name`. -/
private partial def rangeOf? (name : Name) (raw : Syntax) : Option Syntax :=
  if loopIndex? raw == some name then none else
    (suites raw).flatten.findSome? fun st =>
      if isStaticRange st && ((header st).drop 2).any (mentions name) then some st else rangeOf? name st

/-- Whether a path through the statements reads `name` before it assigns it. -/
private partial def readsFirst (name : Name) (statements : List Syntax) : Bool := Id.run do
  for st in statements do
    let args := st.getArgs
    match suites st with
    | [] =>
        match assignment? args with
        | some (equal, operator) =>
            if (args.extract (equal + 1) args.size).any (mentions name) then return Bool.true
            if (args.extract 0 equal).any (mentions name) then return operator != ""
        | none => if mentions name st then return Bool.true
    | inner =>
        let index := loopIndex? st == some name
        let head := if index then (header st).drop 2 else header st
        if head.any (mentions name) then return Bool.true
        if !index && inner.any (readsFirst name) then return Bool.true
        if alwaysAssigns name [st] then return Bool.false
  return Bool.false

/-- A direct assignment can overwrite an unread argument. An assignment
under control flow still needs to check the type coming into the branch. -/
private def needsArgument (name : Name) (statements : List Syntax) : Bool :=
  readsFirst name statements ||
    (statements.find? fun st => (assignedNames st).contains name).any fun st => !(suites st).isEmpty

/-- Give a term the place of the source text it stands for. -/
partial def placeAt (ref value : Syntax) : Syntax :=
  let info := SourceInfo.fromRef ref (canonical := Bool.true)
  match value with
  | .node _ kind args => .node info kind (args.map (placeAt ref))
  | .atom _ text => .atom info text
  | .ident _ text name resolved => .ident info text name resolved
  | .missing => .missing

/-- A condition that is one `Bool` constant or its negation selects a path when
the kernel is compiled, and is recognised by that constant's own name. -/
private partial def staticFlag? (scope : Scope) (raw : Syntax) : MacroM (Option Syntax) := withRef raw do
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| ($e:tritonExpr)) => staticFlag? scope e
  | `(tritonExpr| not $e:tritonExpr) =>
      let some e ← staticFlag? scope e | return none
      let e : TSyntax `tritonExpr := ⟨e⟩
      return some (← withRef raw `(tritonExpr| not $e:tritonExpr)).raw
  | `(tritonExpr| $id:ident) => match scope.constants.lookup id.getId with
    | some value => match value with
      | `(tritonExpr| $(($flag:ident : Bool))) => return some (placeAt raw (← `(tritonExpr| $flag:ident)))
      | _ => return none
    | none => return none
  | _ => return none

/-- Put each constexpr that `raw` reads into the internal form. The name of a
keyword argument reads nothing. -/
private partial def bindConstants (scope : Scope) (raw : Syntax) : MacroM Syntax := withRef raw do
  if ["num_stages", "loop_unroll_factor"].contains (atomText raw[0]) && raw[2].isIdent &&
      scope.runtime.contains raw[2].getId then
    Macro.throwErrorAt raw[2] s!"tl.range: `{atomText raw[0]}` is a number that Triton knows when it compiles the \
      kernel, and `{raw[2].getId}` is a tensor; Triton rejects this"
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $id:ident) =>
      return ((scope.constants.lookup id.getId).map fun value => placeAt raw value).getD raw
  | _ => match raw with
    | .node info kind args =>
        let mut out := #[]
        for i in [0:args.size] do
          let arg := args[i]!
          if Constants.isLabel args i || isLeanTerm args i then
            out := out.push arg
            continue
          let condition := i > 0 && ["if", "elif"].contains (atomText args[i-1]!)
          let known? ← if condition then staticFlag? scope arg else pure none
          out := out.push (← match known? with
            | some known => pure known
            | none => bindConstants scope arg)
        return .node info kind out
    | other => return other

/-- `p = X` for a pointer argument `X` starts a pointer variable at the first
element, which the internal form writes `p = X + 0`; so does each part of a
tuple and each branch of a conditional expression or a `tl.where`. -/
private partial def startPointers (pointers : List Name) (raw : Syntax) : MacroM Syntax := withRef raw do
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $id:ident) =>
      if pointers.contains id.getId then return (← withRef raw `(tritonExpr| $id:ident + 0)).raw
      return raw
  | `(tritonExpr| ($e:tritonExpr)) =>
      let e : TSyntax `tritonExpr := ⟨← startPointers pointers e⟩
      return (← withRef raw `(tritonExpr| ($e:tritonExpr))).raw
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      let a : TSyntax `tritonExpr := ⟨← startPointers pointers a⟩
      let b : TSyntax `tritonExpr := ⟨← startPointers pointers b⟩
      return (← withRef raw `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr))).raw
  | `(tritonExpr| tl.where($c:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
      let a : TSyntax `tritonExpr := ⟨← startPointers pointers a⟩
      let b : TSyntax `tritonExpr := ⟨← startPointers pointers b⟩
      return (← withRef raw `(tritonExpr| tl.where($c:tritonExpr, $a:tritonExpr, $b:tritonExpr))).raw
  | _ =>
      -- The parts of a tuple after the first stand in groups of their own.
      if raw.getKind == nullKind || raw.getKind == groupKind then return raw.setArgs (← raw.getArgs.mapM (startPointers pointers))
      return raw

/-- The same for a conditional expression or a `tl.where` that is the pointer of
a memory operation: `tl.load(X if c else Y)`. -/
private partial def startChosenPointers (pointers : List Name) (raw : Syntax) : MacroM Syntax := do
  let args ← raw.getArgs.mapM (startChosenPointers pointers)
  let raw := raw.setArgs args
  let head := (args[0]?.map atomText).getD ""
  unless ["tl.load(", "tl.store("].contains head || head.startsWith "tl.atomic_" do return raw
  let rec chosen (e : TSyntax `tritonExpr) : Bool := match e with
    | `(tritonExpr| ($e:tritonExpr)) => chosen e
    | `(tritonExpr| ($_:tritonExpr if $_:tritonExpr else $_:tritonExpr))
    | `(tritonExpr| tl.where($_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) => Bool.true
    | _ => Bool.false
  let some pointer := args[1]? | return raw
  unless chosen ⟨pointer⟩ do return raw
  return raw.setArgs (args.set! 1 (← startPointers pointers pointer))

/-- `n op e` for `n op= e`. -/
private def augmentedValue (operator : String) (target : Ident) (value : TSyntax `tritonExpr) :
    MacroM (TSyntax `tritonExpr) := do
  let value ← match value with
    | `(tritonExpr| $_:ident) | `(tritonExpr| $_:num) | `(tritonExpr| $_:scientific) => pure value
    | _ => `(tritonExpr| ($value:tritonExpr))
  match operator with
  | "+" => `(tritonExpr| $target:ident + $value:tritonExpr)
  | "-" => `(tritonExpr| $target:ident - $value:tritonExpr)
  | "*" => `(tritonExpr| $target:ident * $value:tritonExpr)
  | "/" => `(tritonExpr| $target:ident / $value:tritonExpr)
  | "//" => `(tritonExpr| $target:ident // $value:tritonExpr)
  | "%" => `(tritonExpr| $target:ident % $value:tritonExpr)
  | "&" => `(tritonExpr| $target:ident & $value:tritonExpr)
  | "|" => `(tritonExpr| $target:ident | $value:tritonExpr)
  | "^" => `(tritonExpr| $target:ident ^ $value:tritonExpr)
  | "<<" => `(tritonExpr| $target:ident << $value:tritonExpr)
  | _ => `(tritonExpr| $target:ident >> $value:tritonExpr)

/-- Whether Triton knows the condition when it compiles the kernel: it reads
constexpr names and numbers only. -/
private partial def isStatic (scope : Scope) (raw : Syntax) : Bool :=
  if raw.isIdent then
    !scope.runtime.contains raw.getId && !scope.runtime.contains raw.getId.getRoot
  else if raw.isAtom then
    let text := atomText raw
    !text.startsWith "tl." || text.startsWith "tl.cdiv"
  else raw.getArgs.all (isStatic scope)

/-- The conditions of an `if` statement with their suites, and its `else`. -/
def branches (raw : Syntax) : List (Syntax × List Syntax) × List Syntax := Id.run do
  let args := raw.getArgs
  let mut conditions := []
  for i in [0:args.size] do
    if ["if", "elif"].contains (atomText args[i]!) then conditions := conditions ++ [args[i+1]!]
  let inner := suites raw
  return (conditions.zip inner, (inner.drop conditions.length).flatten)

def isConstexprAnnotation (raw : Syntax) : Bool :=
  raw.getKind == ``tritonAnnAssign &&
    ["tl.constexpr", "triton.language.constexpr"].contains ((raw[2].reprint.getD "").trimAscii.toString)

private partial def annotates (raw : Syntax) : Bool := isConstexprAnnotation raw || raw.getArgs.any annotates

/-- The suite that Triton visits of an `if` whose conditions it knows, when they
are written with numbers only. A Python float selects none, also one that is a float for
some constexprs only: Triton rejects it as a condition, and so does the reader of the statement. -/
def knownSuite? (raw : Syntax) : MacroM (Option (List Syntax)) := do
  unless atomText (raw.getArg 0) == "if" do return none
  let (conditions, last) := branches raw
  for (condition, suite) in conditions do
    let condition : TSyntax `tritonExpr := ⟨← foldPythonLiterals condition⟩
    unless floatCondition? {} condition == some Bool.false do return none
    match literalTruth? condition with
    | some Bool.true => return some suite
    | some Bool.false => continue
    | none => return none
  return some last

/-- Write out a static loop before resolving names. A condition on its index
must still be a Python condition when we bind the statements of an iteration. -/
private def writeIterations (index : Ident) (values : List Int) (body : Array (TSyntax `tritonStmt)) :
    MacroM (List Syntax) := do
  let mut out := []
  for value in values do
    let mut iteration := []
    let mut known := Bool.true
    for st in body do
      let assigned := (assignedNames st).contains index.getId
      if known && !(assigned && !(suites st).isEmpty) then
        iteration := iteration ++ [← RangeForms.replaceIndex index.getId value st]
      else iteration := iteration ++ [st.raw]
      known := known && !assigned
    let written ← RangeForms.iterations index [value] (iteration.toArray.map (⟨·⟩))
    out := out ++ written.toList.map (·.raw)
  return out

/-- Write out each `tl.static_range` loop with a constexpr annotation in it.
Triton visits every iteration, with the paths that the index selects there, so
the annotated value and the earlier definitions are those of the iteration. -/
partial def unrollAnnotated (statements : List Syntax) : MacroM (List Syntax) := do
  let mut out := []
  for st in statements do
    unless annotates st do out := out ++ [st]; continue
    if let some suite ← knownSuite? st then out := out ++ (← unrollAnnotated suite); continue
    unless isStaticRange st do
      let args := st.getArgs
      let mut inner := args
      for i in [0:args.size] do
        if isSuite args i then
          inner := inner.set! i (args[i]!.setArgs (← unrollAnnotated args[i]!.getArgs.toList).toArray)
      out := out ++ [st.setArgs inner]
      continue
    let limit {α : Type} : MacroM α := Macro.throwErrorAt st s!"a constexpr annotation inside a \
      `tl.static_range` loop: the loop is written out when the kernel is read, so its count must be a number \
      of at most {RangeForms.maxIterations}; the DSL does not support another one"
    let some (index, bounds, body) := RangeForms.staticLoop? st | limit
    let some values ← RangeForms.staticValues? bounds | limit
    if values.length > RangeForms.maxIterations then limit
    out := out ++ (← unrollAnnotated (← writeIterations index values body))
  return out

private partial def assigning? (name : Name) (statements : List Syntax) : Option Syntax := Id.run do
  for st in statements do
    if (assignedNames st).contains name then
      return (suites st).findSome? (assigning? name) |>.getD st
  return none

/-- An unresolved first assignment needs a copy of the continuation for each
extra path. Count the unrolled iterations in those copies by their marked
index assignments. Literal tests have already selected a single path. -/
private def countCopies (st : Syntax) (rest : List Syntax) (extra : Nat) :
    StateRefT Nat TermElabM Unit := do
  let iterations := rest.countP fun s => s.getNumArgs == 3 && s[0].isIdent && isPythonIndexLiteral s[2]
  let total := (← get) + iterations * extra
  if total > RangeForms.maxIterations then
    throwErrorAt st "tl.static_range: conditional assignment to a constexpr argument would copy more than \
      {RangeForms.maxIterations} unrolled iterations. Use a condition decided by the index and literals, \
      or assign the argument before the loop"
  set total

mutual
/-- The statements of one suite with every name resolved. -/
private partial def bindSuite (scope : Scope) (statements : List Syntax) :
    StateRefT Nat TermElabM (Array Syntax) := do
  let st :: rest := statements | return #[]
  let st ← if (suites st).isEmpty then liftMacroM (startChosenPointers scope.pointers st) else pure st
  let assigned := (assignedNames st).eraseDups
  let after := scope.assign assigned
  -- `s: tl.constexpr = 3` names a number.
  let after := if isConstexprAnnotation st then {after with indices := assigned ++ after.indices} else after
  let inner := suites st
  if inner.isEmpty then
    let args := st.getArgs
    let some (equal, operator) := assignment? args
      | return #[← liftMacroM (bindConstants scope st)] ++ (← bindSuite after rest)
    let mut st := st
    -- `X -= 1` for a pointer argument `X`, which `+=` reads itself.
    if !["", "+"].contains operator && args[0]!.isIdent && scope.pointers.contains args[0]!.getId then
      let target : Ident := ⟨args[0]!⟩
      let value ← liftMacroM <| withRef st (augmentedValue operator target ⟨args[equal+1]!⟩)
      st := (← withRef st `(tritonStmt| $target:ident = $value:tritonExpr)).raw
    -- `n += 1` for a constexpr `n` reads the constexpr and binds a variable.
    if operator != "" && args[0]!.isIdent && (scope.arguments.lookup args[0]!.getId).isSome then
      let target : Ident := ⟨args[0]!⟩
      let value ← liftMacroM <| withRef st (augmentedValue operator target ⟨args[equal+1]!⟩)
      st := (← withRef st `(tritonStmt| $target:ident = $value:tritonExpr)).raw
    let args := st.getArgs
    let equal := ((assignment? args).map (·.1)).getD equal
    let mut out := args.extract 0 (equal + 1)
    for value in args.extract (equal + 1) args.size do
      out := out.push (← liftMacroM do bindConstants scope (← startPointers scope.pointers value))
    return #[st.setArgs out] ++ (← bindSuite after rest)
  let index := loopIndex? st
  let first := (scope.arguments.map (·.1)).filter fun name => assigned.contains name && index != some name
  -- For such a name each check and each copy of the constexpr is left to `Typing/PythonNames.lean`.
  let own := first
  let first := first.filter (!scope.followed.contains ·)
  let isIf := atomText (st.getArg 0) == "if"
  -- An unrolled index can decide this branch. Select it before copying the
  -- rest of the iteration and all later iterations onto both paths.
  if isIf && !first.isEmpty then
    if let some suite ← liftMacroM (knownSuite? st) then
      return ← bindSuite scope (suite ++ rest)
  let static := if isIf then (branches st).1.all (isStatic scope ·.1) else isStaticRange st
  if !static then
    -- Triton carries a name through run-time control flow with one type.
    if let name :: _ := first then
      let place := (inner.findSome? (assigning? name)).getD st
      throwErrorAt place "`{name}` is a constexpr argument, and Triton does not let an `if`, `for` or `while` \
        that it decides at run time change it into a variable; assign it before the statement (`{name} = {name} + 0`), \
        or declare it in the header as an argument of the call"
  -- A path on which the kernel does not assign the argument still has the
  -- constexpr, so what follows is written once for each path.
  if isIf && first.any fun name => !alwaysAssigns name [st] && needsArgument name rest then
    let (conditions, last) := branches st
    countCopies st rest conditions.length
    let scopeOf (suite : List Syntax) := suite ++ rest
    let mut result ← bindSuite scope (scopeOf last)
    for (condition, suite) in conditions.reverse do
      let suite ← bindSuite scope (scopeOf suite)
      result := #[(← liftMacroM <| withRef st <| ifStatement scope condition suite result).raw]
    return result
  -- Initializing a loop register turns a constexpr into a tensor. An empty
  -- static range must skip that assignment as well as the body of the loop.
  let mut enters? := none
  let rebound := if !isIf && static then first.filter (!onlyIndex · st) else []
  let used := rebound.filter fun name => needsArgument name rest || inner.any (readsFirst name)
  unless rebound.isEmpty do
    let some (i, bounds, body) := RangeForms.staticLoop? st | throwUnsupportedSyntax
    let values? ← liftMacroM (RangeForms.staticValues? bounds)
    if let some [] := values? then return ← bindSuite scope rest
    -- A later statement that assigns on every path says nothing about the
    -- first assignment. Resolve the index before checking a guarded write,
    -- even when a later runtime branch overwrites it or no read follows.
    if let some values := values? then
      if values.length ≤ RangeForms.maxIterations && rebound.any fun name => inner.any (needsArgument name) then
        let written ← liftMacroM (writeIterations i values body)
        return ← bindSuite scope (written ++ rest)
    if let some name := used.find? fun name =>
        inner.any fun suite => readsFirst name suite || !alwaysAssigns name suite then
      throwErrorAt st
        "`{name}` is a constexpr argument that this loop may read before assigning it or leave unchanged. \
        Use a literal range of at most {RangeForms.maxIterations} iterations or assign `{name}` before the loop"
    if values?.isNone && !used.isEmpty then
      enters? := some (← liftMacroM (RangeForms.enters st bounds))
      countCopies st rest 1
  let decided := static || isIf &&
    (branches st).1.all (isStatic {scope with runtime := scope.runtime.filter (!scope.indices.contains ·)} ·.1)
  if !decided then
    if let name :: _ := (scope.mixed.filter assigned.contains).filter fun name => index != some name && !scope.followed.contains name then
      throwErrorAt ((inner.findSome? (assigning? name)).getD st) "`{name}` is the index of a `tl.static_range` loop, \
        which an earlier `if` assigns on some of its paths only, and an `if`, `for` or `while` that the kernel \
        decides at run time assigns it here; Triton rejects this where it is still the index. Use another name"
  let mut out := #[]
  -- A pointer that a suite assigns is a variable from before the statement on,
  -- and so is an argument that an unrolled loop assigns.
  for name in scope.pointers do
    if assigned.contains name && index != some name && readsFirst name (st :: rest) then
      let id := mkIdent name
      out := out.push (← withRef st `(tritonStmt| $id:ident = $id:ident + 0)).raw
  let mut scopeInside := scope.assign (scope.pointers.filter assigned.contains)
  if !isIf then
    for name in first do
      if static && onlyIndex name st then
        if let some loop := rangeOf? name st then
          throwErrorAt loop m!"the range of this `tl.static_range` loop reads `{name}`, and a loop around it gives \
            the name another number for the next iteration; the DSL does not support this. Use another name for the index"
      else if readsFirst name (st :: rest) then
        let id := mkIdent name
        let value := (scope.arguments.lookup name).get!
        out := out.push (← withRef st `(tritonStmt| $id:ident = $value:tritonExpr)).raw
    -- The register above is for carrying a value out of the loop. At the
    -- first source assignment the argument is still a constexpr, even when
    -- every path through a runtime branch assigns it.
    scopeInside := scopeInside.assign (own.filter (!rebound.contains ·) ++ index.toList)
    if static then
      scopeInside := {scopeInside with
        indices := index.toList ++ scopeInside.indices
        runtime := scopeInside.runtime.filter (some · != index)}
  -- What the loop, and an `if` that Triton decides, can leave a number.
  let stays := if !decided then []
    else if isIf then scope.indices.filter fun name => assigned.contains name && !alwaysAssigns name [st]
    else index.toList.filter fun name => !(inner.any fun suite => suite.any fun st => (assignedNames st).contains name)
  let after := {after with indices := stays ++ after.indices, mixed := (if isIf then stays else []) ++ after.mixed}
  out := out.push (← bindCompound scope scopeInside st)
  out := out ++ (← bindSuite after rest)
  if let some condition := enters? then
    let empty ← bindSuite scope rest
    return #[(← liftMacroM <| withRef st <| ifStatement scope condition.raw out empty).raw]
  return out

private partial def ifStatement (scope : Scope) (condition : Syntax) (yes no : Array Syntax) :
    MacroM (TSyntax `tritonStmt) := do
  let condition : TSyntax `tritonExpr := ⟨← match ← staticFlag? scope condition with
    | some flag => pure flag
    | none => bindConstants scope condition⟩
  let yes : Array (TSyntax `tritonStmt) := yes.map (⟨·⟩)
  let no : Array (TSyntax `tritonStmt) := no.map (⟨·⟩)
  if no.isEmpty then `(tritonStmt| if $condition:tritonExpr { $yes* })
  else `(tritonStmt| if $condition:tritonExpr { $yes* } else { $no* })

/-- A statement with suites: its header reads the names of `outside`. -/
private partial def bindCompound (outside inside : Scope) (raw : Syntax) :
    StateRefT Nat TermElabM Syntax := withRef raw do
  let args := raw.getArgs
  let mut out := #[]
  for i in [0:args.size] do
    if isSuite args i then
      out := out.push (args[i]!.setArgs (← bindSuite inside args[i]!.getArgs.toList))
    else if i == 1 && (loopIndex? raw).isSome then out := out.push args[i]!
    else
      let condition := i > 0 && ["if", "elif"].contains (atomText args[i-1]!)
      let known? ← if condition then liftMacroM (staticFlag? outside args[i]!) else pure none
      out := out.push (← match known? with
        | some known => pure known
        | none => liftMacroM (bindConstants outside args[i]!))
  return raw.setArgs out
end

/-- Resolve a kernel body with a fresh count of copied iterations. -/
def bindStatements (scope : Scope) (statements : List Syntax) : TermElabM (Array Syntax) :=
  (bindSuite scope statements).run' 0

/-- Whether a loop has the index name of a loop around it, and one of the two is a `tl.static_range`
loop. For Triton the name is then the number of the inner loop for the rest of the iteration, and
after it too. `around` are the indices of the loops around the statements, and whether each is one of
a `tl.static_range` loop. -/
partial def reusesIndex (statements : List Syntax) (around : List (Name × Bool) := []) : Bool :=
  statements.any fun st =>
    let head := atomText (st.getArg 0)
    let isStatic := head == "tl.static_range" || isStaticRange st
    let index := (if head == "tl.static_range" && (st.getArg 1).isIdent then [(st.getArg 1).getId] else (loopIndex? st).toList)
    (index.any fun name => around.any fun (outer, static) => outer == name && (static || isStatic)) ||
      (suites st).any (reusesIndex · (index.map (·, isStatic) ++ around))

/-- The statements with the mark `tl.__python_indices` if a loop reuses an index name. This is the only
place that decides about it: no other kernel gets the registers of `Typing/PythonNames.lean`. -/
def markReusedIndices (statements : Array (TSyntax `tritonStmt)) : MacroM (Array (TSyntax `tritonStmt)) := do
  if statements.any (RangeForms.isMark ·.raw) || !reusesIndex (statements.toList.map (·.raw)) then return statements
  return #[← `(tritonStmt| tl.__python_indices)] ++ statements

/-- The mark in a kernel that is written in the internal form. It stands before any loop is written out. -/
@[macro tritonBlock]
def markBlock : Macro := fun source => do
  let `(lowered_triton { $statements:tritonStmt* }) := source | Macro.throwUnsupported
  let marked ← markReusedIndices statements
  if marked.size == statements.size then Macro.throwUnsupported
  `(lowered_triton { $marked* })

/-- The names that end the statements as the index of a finished loop: one of a
`range` loop, or with `static` one of a `tl.static_range` loop. -/
private partial def finishedIndices (static : Bool) (statements : List Syntax) : List Name :=
  statements.foldl (init := []) fun finished st =>
    match suites st with
    | [] => finished.filter (!(assignedNames st).contains ·)
    | inner =>
        let index := (loopIndex? st).toList
        let paths := inner.map (finishedIndices static)
        let inside := if static && atomText (st.getArg 0) == "if" then
            (paths.headD []).filter fun name => hasElse st && paths.all (·.contains name)
          else paths.flatten
        let kept := finished.filter fun name => !index.contains name && !alwaysAssigns name [st]
        (if isStaticRange st == static then index else []) ++ inside.filter (!index.contains ·) ++ kept

/-- Reject a read of a variable that Triton leaves with another value than its
last one. The index of a `range` loop has no value after it (`visit_For`), so a
loop around it leaves none, and gives none to its own next iteration. A run-time
`if` with a `tl.static_range` loop over a variable on both paths leaves the
variable as it was (`visit_then_else_blocks` joins no numbers). `runtime` are the
variables so far. -/
partial def checkFinishedIndices (runtime : List Name) (statements : List Syntax) : TermElabM Unit := do
  let mut runtime := runtime
  let mut rest := statements
  for st in statements do
    rest := rest.drop 1
    let inner := suites st
    if inner.isEmpty then
      runtime := assignedNames st ++ runtime
      continue
    let index := (loopIndex? st).toList
    let isIf := atomText (st.getArg 0) == "if"
    if !isIf && !isStaticRange st then
      for name in (inner.flatMap (finishedIndices Bool.false)).eraseDups do
        if runtime.contains name && !index.contains name &&
            (inner.any (readsFirst name) || readsFirst name rest) then
          throwErrorAt st "`{name}` is the index of a `range` loop inside this loop; Triton leaves it undefined \
            after that loop, so it has no value in the next iteration and after this loop. Use another name"
    if isIf && hasElse st && !(branches st).1.all (isStatic {constants := [], runtime} ·.1) then
      for name in finishedIndices Bool.true [st] do
        if runtime.contains name && readsFirst name rest then
          throwErrorAt st "`{name}` is a variable before this `if` and the index of a `tl.static_range` loop on \
            both of its paths; Triton gives `{name}` its earlier value after the `if`. Use another name"
    let inside := if isStaticRange st then runtime.filter (!index.contains ·) else index ++ runtime
    for suite in inner do checkFinishedIndices inside suite
    runtime := (assignedNames st).filter (fun name => !(isStaticRange st && index.contains name)) ++ inside

def isPointer (type : Expr) : Bool :=
  type.isConstOf ``RegionName || type.getAppFn.isConstOf ``Region

/-- The name that an expression is, with or without parentheses. -/
private partial def bareName? (raw : Syntax) : Option Name :=
  if raw.isIdent then some raw.getId.eraseMacroScopes
  else if raw.getNumArgs == 1 then bareName? raw[0]
  else if raw.getNumArgs == 3 && atomText raw[0] == "(" && atomText raw[2] == ")" then bareName? raw[1]
  else none

/-- The operands of `raw` that a pointer cannot be: of a sign, of `*`, `/`, `//`
and `%`, and of a function of one value. -/
private def valueOperands (raw : Syntax) : List Syntax :=
  let args := raw.getArgs.toList
  match args with
  | [sign, operand] => if ["not", "-", "~"].contains (atomText sign) then [operand] else []
  | [left, middle, right] =>
      if ["*", "/", "//", "%"].contains (atomText middle) then [left, right]
      else if (atomText left).startsWith "tl." && atomText right == ")" then [middle]
      else []
  | _ => []

/-- The arguments of a load or a store beside its address. -/
private def memoryValues (raw : Syntax) : List Syntax := Id.run do
  unless ["tl.load(", "tl.store("].contains (atomText raw[0]) do return []
  let mut out := []
  let mut pending := raw.getArgs.toList.drop 2
  while !pending.isEmpty do
    let part :: rest := pending | break
    if part.isAtom then pending := rest
    else if part.getKind == nullKind || part.getKind == groupKind then pending := part.getArgs.toList ++ rest
    else
      out := (if atomText part[1] == "=" then part[2] else part) :: out
      pending := rest
  return out

/-- Whether an expression is a pointer argument, or one with an offset. -/
private partial def address (pointer? : Syntax → TermElabM (Option Name)) (raw : Syntax) : TermElabM Bool := do
  if (← pointer? raw).isSome then return Bool.true
  if atomText raw[0] == "(" && raw.getNumArgs == 3 then return ← address pointer? raw[1]
  if ["+", "-"].contains (atomText raw[1]) && raw.getNumArgs == 3 then return ← address pointer? raw[0]
  return Bool.false

/-- The expression that a cast changes. -/
private def castOperand? (raw : Syntax) : Option Syntax :=
  if atomText raw[0] == "tl.cast(" then some raw[1]
  else if raw[0].isIdent && atomText raw[1] == "(" then
    match raw[0].getId.eraseMacroScopes with
    | .str receiver "to" => some (mkIdentFrom raw[0] receiver)
    | _ => none
  else if atomText raw[1] == "." && atomText raw[2] == "to" then some raw[0]
  else none

/-- Report a pointer argument that stands where Triton takes a value, or in a
cast. The lowering reads a bare name as a number, so it does not see this. A
name that the body assigns need not be the pointer there. -/
partial def checkPointers (statements : Array Syntax) : TermElabM Unit := do
  let context ← getLCtx
  let assigned := statements.toList.flatMap assignedNames
  let pointer? (raw : Syntax) : TermElabM (Option Name) := do
    let some name := bareName? raw | return none
    if assigned.contains name then return none
    let some decl := context.findFromUserName? name | return none
    return if isPointer (← Meta.whnfR (← instantiateMVars decl.type)) then some name else none
  let rec check (raw : Syntax) : TermElabM Unit := do
    if atomText raw[0] == "tl.where(" && (← address pointer? raw[3]) && (← address pointer? raw[5]) then
      throwErrorAt raw "tl.where: the DSL does not choose between pointers; choose the offset, `p + tl.where(c, a, b)`"
    if atomText raw[0] == "tl.to_tensor(" then
      if let some name ← pointer? raw[1] then
        throwErrorAt raw "tl.to_tensor: the DSL does not read this call with a pointer; write `{name}`"
    for operand in valueOperands raw ++ memoryValues raw do
      if let some name ← pointer? operand then throwErrorAt operand (ErrorText.pointerValue s!"{name}")
    if let some operand := castOperand? raw then
      if let some name ← pointer? operand then
        throwErrorAt raw "the DSL does not support a cast of the pointer `{name}`"
    raw.getArgs.forM check
  statements.forM check

/-- The splice with which a value of the surrounding Lean context enters the
internal form, by its type. -/
private def splice? (type : Expr) (id : Ident) : TermElabM (Option (TSyntax `tritonExpr)) := do
  if type.isConstOf ``Int then some <$> `(tritonExpr| $(($id:ident : Int)))
  else if type.isConstOf ``Real then some <$> `(tritonExpr| $(($id:ident : ℝ)))
  else if type.isConstOf ``Bool then some <$> `(tritonExpr| $(($id:ident : Bool)))
  else return none

/-- The scope at the start of a body. `own` are the arguments that the call
declares, which are not the Lean values of their names; `read` are the names
that the body reads and `assigned` those that it assigns. -/
def initial (own assigned read : List Name) : TermElabM Scope := do
  let mut scope : Scope := {constants := [], runtime := own}
  for name in (read ++ assigned).eraseDups do
    if own.contains name then continue
    let some decl := (← getLCtx).findFromUserName? name
      | if let [(constant, [])] ← resolveGlobalName name then
          let id := mkIdent name
          let type ← Meta.whnfR (← getConstInfo constant).type
          let value? ← if type.isConstOf ``Nat then some <$> `(tritonExpr| $($id:ident)) else splice? type id
          if let some value := value? then scope := {scope with constants := (name, value) :: scope.constants}
        continue
    if decl.isImplementationDetail then continue
    let type ← Meta.whnfR (← instantiateMVars decl.type)
    if isPointer type then
      scope := {scope with pointers := name :: scope.pointers}
      continue
    let hidden := assigned.contains name
    let id := mkIdent (if hidden then argumentName name else name)
    -- A `Nat` is what a bare name means in the internal form.
    let natural := type.isConstOf ``Nat
    let value? ← if natural then (if hidden then some <$> `(tritonExpr| $id:ident) else pure none)
      else splice? type id
    if let some value := value? then
      scope := {scope with constants := (name, value) :: scope.constants}
      if hidden then
        let start ← if natural then `(tritonExpr| $(($id:ident : Int))) else pure value
        scope := {scope with arguments := (name, start) :: scope.arguments}
  return scope

/-- Run `act` where the values of the context that the kernel assigns have the
name `argumentName` gives them, and so those that share a name with an argument
of the call. -/
def withHidden {α : Type} (own assigned : List Name) (act : TermElabM α) : TermElabM α := do
  let mut context ← getLCtx
  for decl in context do
    let name := decl.userName
    if !decl.isImplementationDetail && (own.contains name || assigned.contains name) then
      unless isPointer (← Meta.whnfR (← instantiateMVars decl.type)) do
        context := context.setUserName decl.fvarId (argumentName name)
  Meta.withLCtx context (← Meta.getLocalInstances) act

/-- A term of the surrounding context as it reads under `withHidden`. -/
partial def renameHidden (assigned : List Name) (term : Syntax) : Syntax :=
  if term.isIdent then
    let root := term.getId.getRoot
    if assigned.contains root then mkIdentFrom term (term.getId.replacePrefix root (argumentName root)) else term
  else match term with
    | .node info kind args => .node info kind (args.map (renameHidden assigned))
    | other => other

end VeriTile.Triton.DSL.SourceBinding
