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

private def Scope.assign (scope : Scope) (names : List Name) : Scope :=
  let keep (name : Name) := !names.contains name
  {constants := scope.constants.filter (keep ·.1), arguments := scope.arguments.filter (keep ·.1)
   pointers := scope.pointers.filter keep, runtime := names ++ scope.runtime
   indices := scope.indices.filter keep, mixed := scope.mixed.filter keep}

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

/-- The index of a `for` statement. -/
def loopIndex? (raw : Syntax) : Option Name :=
  if atomText (raw.getArg 0) == "for" && (raw.getArg 1).isIdent then some (raw.getArg 1).getId else none

def isStaticRange (raw : Syntax) : Bool :=
  (loopIndex? raw).isSome && raw.getArgs.any fun arg => (atomText arg).startsWith "tl.static_range"

def hasElse (raw : Syntax) : Bool := raw.getArgs.any fun arg => atomText arg == "else"

/-- Whether the statements assign `name` on every path. -/
private partial def alwaysAssigns (name : Name) (statements : List Syntax) : Bool :=
  statements.any fun st =>
    match suites st with
    | [] => (assignedNames st).contains name
    | inner => atomText (st.getArg 0) == "if" && hasElse st && inner.all (alwaysAssigns name)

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

/-- Give a term the place of the source text it stands for. -/
private partial def placeAt (ref value : Syntax) : Syntax :=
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

/-- Whether the text is a Python number: numbers and constexpr names under the
operators and functions of Python. A call of anything else gives a tensor. -/
private partial def isPythonNumber (scope : Scope) (raw : Syntax) : Bool := Id.run do
  if raw.isIdent then
    let name := raw.getId
    return name.isAtomic &&
      (scope.indices.contains name || !scope.runtime.contains name && !scope.pointers.contains name)
  if raw.isAtom then
    let text := atomText raw
    return ["(", ")", ",", "+", "-", "*", "/", "//", "%", "**", "&", "|", "^", "~", "<<", ">>",
        "if", "else", "<", "<=", ">", ">=", "==", "!=", "and", "or", "not",
        "True", "False", "min(", "max(", "tl.cdiv(", "triton.cdiv(", "float("].contains text ||
      (text.front.isDigit || text.front == '"')
  let args := raw.getArgs
  if raw.getKind == choiceKind then return isPythonNumber scope args[0]!
  for i in [1:args.size] do
    if args[i-1]!.isIdent && atomText args[i]! == "(" then return Bool.false
  return args.all (isPythonNumber scope)

private partial def withoutParentheses (e : TSyntax `tritonExpr) : TSyntax `tritonExpr := match e with
  | `(tritonExpr| ($e:tritonExpr)) => withoutParentheses e
  | _ => e

/-- The value whose method `to` an expression calls. -/
private def conversionReceiver? (raw : Syntax) : Option Syntax :=
  if raw[0].isIdent && atomText raw[1] == "(" then
    match raw[0].getId.eraseMacroScopes with
    | .str receiver "to" => if receiver.isAnonymous then none else some (mkIdentFrom raw[0] receiver)
    | _ => none
  else if atomText raw[1] == "." && atomText raw[2] == "to" then some raw[0]
  else none

/-- `(2 * K).to(tl.float32)` of constexpr numbers, and `i.to(tl.float32)` of the
index of a `tl.static_range` loop: Triton 3.7.1 has a Python number there, which
has no members. -/
private def rejectNumberMember (scope : Scope) (raw : Syntax) : MacroM Unit := do
  if let some receiver := conversionReceiver? raw then
    if isPythonNumber scope receiver then
      let shown := (PythonSyntaxText.render (withoutParentheses ⟨receiver⟩)).trimAscii.toString
      Macro.throwErrorAt raw s!"`{shown}` is a Python number in Triton, which has no members; write tl.cast({shown}, dtype)"

/-- Put each constexpr that `raw` reads into the internal form. The name of a
keyword argument reads nothing. -/
private partial def bindConstants (scope : Scope) (raw : Syntax) : MacroM Syntax := withRef raw do
  rejectNumberMember scope raw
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
are written with numbers only. -/
def knownSuite? (raw : Syntax) : MacroM (Option (List Syntax)) := do
  unless atomText (raw.getArg 0) == "if" do return none
  let (conditions, last) := branches raw
  for (condition, suite) in conditions do
    match literalTruth? ⟨← foldPythonLiterals condition⟩ with
    | some Bool.true => return some suite
    | some Bool.false => continue
    | none => return none
  return some last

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
      out := out ++ (← unrollAnnotated (written.toList.map (·.raw)))
  return out

/-- The names that Triton has bound at one place of the body. -/
structure Bound where
  names : List Name
  /-- Those among them that are variables of the kernel. -/
  runtime : List Name

private def Bound.add (bound : Bound) (names : List Name) : Bound :=
  {names := names ++ bound.names, runtime := names ++ bound.runtime}

/-- Triton rejects `s: tl.constexpr = v` where `s` is bound already. A
`tl.static_range` loop with such an annotation is written out before
(`unrollAnnotated`), so its second iteration finds the names of the first. A path of a runtime `if`, and the body of a `for` or `while`, binds its
names for itself; after an `if` only a variable that every path assigns remains. -/
partial def checkConstexprs (bound : Bound) (statements : List Syntax) : MacroM Bound := do
  let mut bound := bound
  for st in statements do
    if st.getKind == ``tritonReturn then break
    let inner := suites st
    let index := (loopIndex? st).toList
    if isConstexprAnnotation st then
      let name := st[0].getId
      if bound.names.contains name then
        Macro.throwErrorAt st s!"`{name}` is already defined here, by an earlier statement or iteration or as \
          an argument; Triton rejects a constexpr annotation there"
      bound := {bound with names := name :: bound.names}
    else if inner.isEmpty then bound := bound.add (assignedNames st)
    else if isStaticRange st then
      let start : Bound := {names := index ++ bound.names, runtime := bound.runtime.filter (!index.contains ·)}
      bound ← checkConstexprs start inner.flatten
    else if atomText (st.getArg 0) == "if" then
      let (conditions, last) := branches st
      let paths ← (conditions.map (·.2) ++ [last]).mapM (checkConstexprs bound)
      let scope : Scope := {constants := [], runtime := bound.runtime}
      if conditions.all (isStatic scope ·.1) then
        bound := {names := paths.flatMap (·.names), runtime := paths.flatMap (·.runtime)}
      else
        let common := (paths.flatMap (·.runtime)).eraseDups.filter fun name =>
          paths.all (·.runtime.contains name)
        bound := bound.add (common.filter (!bound.names.contains ·))
    else
      bound := bound.add index
      discard <| checkConstexprs bound inner.flatten
  return bound

private partial def assigning? (name : Name) (statements : List Syntax) : Option Syntax := Id.run do
  for st in statements do
    if (assignedNames st).contains name then
      return (suites st).findSome? (assigning? name) |>.getD st
  return none

mutual
/-- The statements of one suite with every name resolved. -/
partial def bindStatements (scope : Scope) (statements : List Syntax) :
    TermElabM (Array Syntax) := do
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
      | return #[← liftMacroM (bindConstants scope st)] ++ (← bindStatements after rest)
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
    return #[st.setArgs out] ++ (← bindStatements after rest)
  let index := loopIndex? st
  let first := (scope.arguments.map (·.1)).filter fun name => assigned.contains name && index != some name
  let isIf := atomText (st.getArg 0) == "if"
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
  if isIf && first.any fun name => !alwaysAssigns name [st] && readsFirst name rest then
    let (conditions, last) := branches st
    let scopeOf (suite : List Syntax) := suite ++ rest
    let mut result ← bindStatements scope (scopeOf last)
    for (condition, suite) in conditions.reverse do
      let suite ← bindStatements scope (scopeOf suite)
      result := #[(← liftMacroM <| withRef st <| ifStatement scope condition suite result).raw]
    return result
  let decided := static || isIf &&
    (branches st).1.all (isStatic {scope with runtime := scope.runtime.filter (!scope.indices.contains ·)} ·.1)
  if !decided then
    if let name :: _ := (scope.mixed.filter assigned.contains).filter (index != some ·) then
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
      if readsFirst name (st :: rest) then
        let id := mkIdent name
        let value := (scope.arguments.lookup name).get!
        out := out.push (← withRef st `(tritonStmt| $id:ident = $value:tritonExpr)).raw
    scopeInside := scopeInside.assign (first ++ index.toList)
    if static then scopeInside := {scopeInside with indices := index.toList ++ scopeInside.indices}
  -- What the loop, and an `if` that Triton decides, can leave a number.
  let stays := if !decided then []
    else if isIf then scope.indices.filter fun name => assigned.contains name && !alwaysAssigns name [st]
    else index.toList.filter fun name => !(inner.any fun suite => suite.any fun st => (assignedNames st).contains name)
  let after := {after with indices := stays ++ after.indices, mixed := (if isIf then stays else []) ++ after.mixed}
  out := out.push (← bindCompound scope scopeInside st)
  return out ++ (← bindStatements after rest)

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
private partial def bindCompound (outside inside : Scope) (raw : Syntax) : TermElabM Syntax := withRef raw do
  let args := raw.getArgs
  let mut out := #[]
  for i in [0:args.size] do
    if isSuite args i then
      out := out.push (args[i]!.setArgs (← bindStatements inside args[i]!.getArgs.toList))
    else if i == 1 && (loopIndex? raw).isSome then out := out.push args[i]!
    else
      let condition := i > 0 && ["if", "elif"].contains (atomText args[i-1]!)
      let known? ← if condition then liftMacroM (staticFlag? outside args[i]!) else pure none
      out := out.push (← match known? with
        | some known => pure known
        | none => liftMacroM (bindConstants outside args[i]!))
  return raw.setArgs out
end

/-- A place that reads a name without a value. -/
structure UndefinedRead where
  place : Syntax
  /-- Whether some path to the place assigns the name. -/
  onSomePath : Bool
  /-- The name is assigned inside a compile-time `if` or an unrolled loop, which
  can leave it without a value. -/
  staticOnly : Bool := Bool.false

/-- The names that an expression reads: a keyword, a function that is called and
the names of types and operations are not among them. -/
private partial def readsOf (raw : Syntax) : List Syntax :=
  if raw.isIdent then [raw] else
    let kind := raw.getKind.toString
    if ["ScanOp", "DType", "Lean."].any (fun part => (kind.splitOn part).length > 1) then [] else
      let args := raw.getArgs
      if raw.getKind == choiceKind then readsOf args[0]! else
        (List.range args.size).flatMap fun i =>
          let called := args[i]!.isIdent && args[i]!.getId.isAtomic &&
            (args[i+1]?.any fun next => atomText next == "(")
          if called || Constants.isLabel args i then [] else readsOf args[i]!

/-- The reads of names that have no value there, in the order of the text.
`known name` holds for the names that the kernel gets from outside, and `runtime`
are those among them that have no value when the kernel is compiled. -/
partial def undefinedReads (known : Name → Bool) (runtime : List Name) (statements : List Syntax) :
    List UndefinedRead :=
  (go [] [] [] statements).1
where
  go (always static some' : List Name) (statements : List Syntax) :
      List UndefinedRead × List Name × List Name × List Name := Id.run do
    let mut always := always
    let mut static := static
    let mut some' := some'
    let mut out := []
    for st in statements do
      let have' := always
      let fixed := static
      let maybe := some'
      let missing (raw : Syntax) : List UndefinedRead := (readsOf raw).filterMap fun id =>
        let name := id.getId.getRoot
        if have'.contains name || ["tl", "triton", "libdevice"].contains name.toString || known name then none
        else some {place := id, onSomePath := maybe.contains name, staticOnly := fixed.contains name}
      let args := st.getArgs
      let assigned := assignedNames st
      match suites st with
      | [] =>
          match assignment? args with
          | some (equal, operator) =>
              let targets := args.extract 0 equal
              if operator != "" then out := out ++ targets.toList.flatMap missing
              out := out ++ (args.extract (equal + 1) args.size).toList.flatMap missing
          | none => out := out ++ missing st
          always := assigned ++ always
      | inner =>
          let index := (loopIndex? st).toList
          let head := if index.isEmpty then header st else (header st).drop 2
          out := out ++ head.flatMap missing
          let results := inner.map fun suite => go (index ++ have') fixed maybe suite
          out := out ++ results.flatMap (·.1)
          let isIf := atomText (st.getArg 0) == "if"
          let decided := if isIf then
              (branches st).1.all (isStatic {constants := [], runtime := runtime ++ have' ++ fixed ++ maybe} ·.1)
            else isStaticRange st
          if isIf && hasElse st then
            always := (assigned.filter fun name => results.all fun result => result.2.1.contains name) ++ always
          -- A compile-time `if` or loop gives a name a value on every path
          -- through the suite that gives it one there.
          let fixedInside := assigned.filter fun name => results.any fun (_, always, static, _) =>
            always.contains name || static.contains name
          if decided then
            static := fixedInside ++ static
            some' := (assigned.filter (!fixedInside.contains ·)) ++ some'
          else some' := assigned ++ some'
    return (out, always, static, some')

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

/-- Whether `name` has a meaning in the surrounding Lean context. -/
def isLeanName (context : LocalContext) (globals : List Name) (name : Name) : Bool :=
  (context.findFromUserName? name).isSome || globals.contains name

/-- The undefined reads of a body whose own arguments are `own`, of which
`runtime` have no value when the kernel is compiled. -/
def undefined (own runtime : List Name) (statements : List Syntax) : TermElabM (List UndefinedRead) := do
  let context ← getLCtx
  let mut globals := []
  for name in ((statements.flatMap identifiers).map Name.getRoot).eraseDups do
    unless (← resolveGlobalName name).isEmpty do globals := name :: globals
  let found := globals
  return undefinedReads (fun name => own.contains name || isLeanName context found name) runtime statements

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
