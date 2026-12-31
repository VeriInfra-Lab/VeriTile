import VeriTile.Triton.DSL.Expansion.PythonForms
import VeriTile.Triton.DSL.SourceBinding

/-! The parameters of a helper function that a call gives a number. Triton 3.7.1
passes a number to the function as a constexpr (`call_JitFunction`): the body
reads the number itself, which takes the type of the tensor beside it, until an
assignment makes the name a tensor.

A call is written out with one fresh name for each parameter. `place` puts the
numbers where these names are read. -/
namespace VeriTile.Triton.DSL.JitArguments
open Lean

private def word (raw : Syntax) : String := if raw.isAtom then raw.getAtomVal.trimAscii.toString else ""

/-- Whether Triton knows the value when it compiles the call: numbers, `True`,
`False` and the constexprs of the caller, under the operators of Python. -/
partial def isConstant (constants : List Name) (raw : Syntax) : Bool :=
  if raw.isIdent then (constants ++ [`True, `False]).contains raw.getId.eraseMacroScopes
  else if raw.isAtom then
    let text := word raw
    ["(", ")", "+", "-", "*", "/", "//", "%", "&", "|", "^", "<<", ">>", "~", "<", "<=", ">", ">=", "==", "!=", "and", "or", "not",
      "True", "False", "true", "false", "if", "else"].contains text || text.front.isDigit
  else if raw.getKind == choiceKind then isConstant constants raw[0]
  else !raw.isMissing && raw.getArgs.all (isConstant constants)

/-- Whether `raw` reads a tensor outside its choices on constexprs: it is no number then. -/
private partial def readsTensor (constants : List Name) (raw : Syntax) : Bool :=
  match Constants.choiceParts? ⟨raw⟩ with
  | some (_, c, _) => !isConstant constants c.raw
  | none =>
      if raw.getNumArgs == 0 then !isConstant constants raw
      else raw.getArgs.any (readsTensor constants)

/-- The first condition on constexprs of a choice in `raw`. -/
private partial def condition? (constants : List Name) (raw : Syntax) : Option (TSyntax `tritonExpr) :=
  match Constants.choiceParts? ⟨raw⟩ with
  | some (_, c, _) => if isConstant constants c.raw then some (Constants.testOf c).1 else none
  | none => raw.getArgs.findSome? (condition? constants)

/-- The variable for the value of the parameter `name` on the paths where it is a tensor. -/
def heldName (name : Name) : Name := name.appendAfter "_held"

/-- The value of a parameter that a call gives a number, for all values of the constexprs
or for some: `x if c else 0.1` is the number itself where `c` does not hold, and Python
computes `(x if c else 0.1) * 3` there. The result is a choice of the values on the paths.
It is written where the body reads the parameter. The body may write memory first, so a
tensor that reads memory is read from the variable `held` there. The first part of the
result says whether the call needs the assignment `held = value` before its statements. -/
partial def number? (constants : List Name) (held : Ident) (value : TSyntax `tritonExpr) :
    MacroM (Option (Bool × TSyntax `tritonExpr)) := do
  if isConstant constants value.raw then return some (Bool.false, value)
  let choice (c a b : TSyntax `tritonExpr) : MacroM (Option (Bool × TSyntax `tritonExpr)) := do
    let first? ← number? constants held a
    let second? ← number? constants held b
    if first?.isNone && second?.isNone then return none
    let (readsA, a) ← first?.getDM (tensor a)
    let (readsB, b) ← second?.getDM (tensor b)
    return some (readsA || readsB, ← `(tritonExpr| ($a if $c else $b)))
  if let some (a, c, b) := Constants.choiceParts? value then
    if isConstant constants c.raw then return ← choice c a b
  if readsTensor constants value.raw then return none
  let some condition := condition? constants value.raw | return none
  choice condition ⟨← Constants.chooseUnder condition Bool.true value.raw⟩ ⟨← Constants.chooseUnder condition Bool.false value.raw⟩
where
  tensor (e : TSyntax `tritonExpr) : MacroM (Bool × TSyntax `tritonExpr) := do
    if (e.raw.find? fun node => ["load", "atomic", "rand"].any fun part =>
        ((word node).splitOn part).length > 1).isSome then
      return (Bool.true, ← `(tritonExpr| $held:ident))
    return (Bool.false, e)

/-- The condition under which such a value is a tensor: `none` for a number, and
`some none` for a tensor on every path. -/
private partial def tensorWhere? (constants : List Name) (value : TSyntax `tritonExpr) :
    MacroM (Option (Option (TSyntax `tritonExpr))) := do
  let some (a, c, b) := Constants.choiceParts? value
    | return if isConstant constants value.raw then none else some none
  match ← tensorWhere? constants a, ← tensorWhere? constants b with
  | none, none => return none
  | some none, some none => return some none
  | some none, none => return some (some c)
  | none, some none => return some (some (← `(tritonExpr| (not ($c)))))
  | some (some a), none => return some (some (← `(tritonExpr| (($c) and ($a)))))
  | none, some (some b) => return some (some (← `(tritonExpr| ((not ($c)) and ($b)))))
  | some (some a), some none => return some (some (← `(tritonExpr| ((not ($c)) or ($a)))))
  | some none, some (some b) => return some (some (← `(tritonExpr| (($c) or ($b)))))
  | some (some a), some (some b) => return some (some (← `(tritonExpr| ((($c) and ($a)) or ((not ($c)) and ($b))))))

private partial def read (name : Name) (value : TSyntax `tritonExpr) (raw : Syntax) : MacroM Syntax := do
  if raw.isIdent then
    let found := raw.getId.eraseMacroScopes
    if found == name then return value.raw
    if name.isPrefixOf found then
      Macro.throwErrorAt raw "the call gives a number for a parameter of this helper function whose member the \
        function reads; Triton has a Python number there, which has no members"
    return raw
  if let `(tritonExpr| $id:ident) := (⟨raw⟩ : TSyntax `tritonExpr) then
    if id.getId.eraseMacroScopes == name then return value.raw
  match raw with
  | .node info kind args => return .node info kind (← args.mapM (read name value))
  | other => return other

/-- The binary operation of an augmented assignment. -/
private def operation? : String → Option String
  | "+=" => some "+" | "-=" => some "-" | "*=" => some "*" | "/=" => some "/" | ">>=" => some ">>"
  | _ => none

/-- The names that the caller annotates as constexprs: `s: tl.constexpr = 3`, and the indices of
its `tl.static_range` loops. Triton passes such a name to a helper function as the number it is.
If an index has another value too, the function reads the name itself, and the caller says there
what it is (`Typing/LastIndex.lean`). -/
partial def annotated (statements : List Syntax) : List Name := statements.flatMap fun st =>
  if SourceBinding.isConstexprAnnotation st then [st[0].getId.eraseMacroScopes]
  else
    let body := SourceBinding.suites st
    -- An index that its loop always assigns is a tensor after it.
    let index := (SourceBinding.loopIndex? st).toList.filter fun name =>
      SourceBinding.isStaticRange st && !body.any (SourceBinding.alwaysAssigns name)
    index.map (·.eraseMacroScopes) ++ body.flatMap annotated

private def assignPlace? (args : Array Syntax) : Option Nat :=
  args.findIdx? fun arg => ["=", ":="].contains (word arg) || (operation? (word arg)).isSome

mutual
/-- The statements of the call with `value` for the parameter `name`.
`constants` are the names that Triton knows when it compiles the call. -/
private partial def placeOne (constants : List Name) (name : Name) (value : TSyntax `tritonExpr)
    (statements : List Syntax) : MacroM (List Syntax) := do
  let st :: rest := statements | return []
  unless (PythonForms.writtenNames st).contains name do
    return (← read name value st) :: (← placeOne constants name value rest)
  let args := st.getArgs
  if !(SourceBinding.suites st).isEmpty then return ← placeInBlock constants name value st rest
  let some equal := assignPlace? args
    | Macro.throwErrorAt st "the call gives a number for a parameter of this helper function, and the DSL does \
        not read this statement, which writes the parameter"
  match operation? (word args[equal]!) with
  | none =>
      let values ← (args.extract (equal + 1) args.size).mapM (read name value)
      return st.setArgs (args.extract 0 (equal + 1) ++ values) :: rest
  | some operator =>
      let id := mkIdent name
      let change : TSyntax `tritonExpr := ⟨← read name value args[equal + 1]!⟩
      let result ← match operator with
        | "+" => `(tritonExpr| $value:tritonExpr + ($change:tritonExpr))
        | "-" => `(tritonExpr| $value:tritonExpr - ($change:tritonExpr))
        | "*" => `(tritonExpr| $value:tritonExpr * ($change:tritonExpr))
        | "/" => `(tritonExpr| $value:tritonExpr / ($change:tritonExpr))
        | _ => `(tritonExpr| $value:tritonExpr >> ($change:tritonExpr))
      return (← `(tritonStmt| $id:ident = $result:tritonExpr)).raw :: rest

/-- `placeOne` for a statement with suites that writes the parameter. -/
private partial def placeInBlock (constants : List Name) (name : Name) (value : TSyntax `tritonExpr)
    (st : Syntax) (rest : List Syntax) : MacroM (List Syntax) := do
  -- A loop over the parameter itself: only its bounds read the number.
  if SourceBinding.loopIndex? st == some name then
    let args := st.getArgs
    let mut out := args
    for i in [2:args.size] do
      unless SourceBinding.isSuite args i do out := out.set! i (← read name value args[i]!)
    return st.setArgs out :: rest
  -- Triton visits the suite that the conditions select, with the statements
  -- after it: one path reads the number there and another the variable.
  if word (st.getArg 0) == "if" then
    let (conditions, last) := SourceBinding.branches st
    if conditions.all (isConstant constants ·.1) then
      let mut paths := []
      let mut otherwise := last
      for (condition, suite) in conditions do
        let condition ← read name value condition
        match literalTruth? ⟨← foldPythonLiterals condition⟩ with
        | some Bool.false => continue
        | some Bool.true => otherwise := suite; break
        | none => paths := (condition, suite) :: paths
      let mut result ← placeOne constants name value (otherwise ++ rest)
      for (condition, suite) in paths do
        let yes : Array (TSyntax `tritonStmt) := ((← placeOne constants name value (suite ++ rest)).map (⟨·⟩)).toArray
        let no : Array (TSyntax `tritonStmt) := (result.map (⟨·⟩)).toArray
        let condition : TSyntax `tritonExpr := ⟨condition⟩
        result := [(← if no.isEmpty then `(tritonStmt| if $condition:tritonExpr { $yes* })
          else `(tritonStmt| if $condition:tritonExpr { $yes* } else { $no* })).raw]
      return result
  Macro.throwErrorAt st "the call gives a number for a parameter of this helper function, and the function \
    assigns the parameter inside an `if` or a loop that the kernel decides at run time; Triton rejects this. \
    Assign the parameter to another name first"
end

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes] else raw.getArgs.toList.flatMap identifiers

/-- A number that the function does not read is a constexpr with a name that begins
like this. -/
def unreadPrefix : String := "__veritile_unread_"

/-- The statements of the call with each number at the reads of its parameter.
`constants` are the names that Triton knows in the caller. Triton computes also a
number that nothing reads, so one stands before the statements. -/
def place (constants : List Name) (numbers : List (Name × TSyntax `tritonExpr))
    (statements : Array (TSyntax `tritonStmt)) : MacroM (Array (TSyntax `tritonStmt)) := do
  let known := numbers.map (·.1) ++ constants
  let placed ← numbers.foldlM (init := statements.toList.map (·.raw)) fun statements (name, value) => do
    let value ← match value with
      | `(tritonExpr| $_:ident) | `(tritonExpr| $_:num) | `(tritonExpr| $_:scientific)
      | `(tritonExpr| ($_:tritonExpr)) => pure value
      | _ => `(tritonExpr| ($value:tritonExpr))
    try placeOne known name value statements
    catch failure =>
      -- Triton rejects the call where the value is a number. Where it is a tensor, the
      -- parameter is a variable.
      let some (some tensor) ← tensorWhere? known value | throw failure
      let id := mkIdent name
      let only ← `(tritonStmt| tl.static_assert($tensor:tritonExpr))
      -- After the assignment of the variable that `number?` reads in `value`.
      let held := heldName name
      let (before, after) := match statements.findIdx? fun st => (PythonForms.writtenNames st).contains held with
        | some i => statements.splitAt (i + 1)
        | none => ([], statements)
      return before ++ only.raw :: (← `(tritonStmt| $id:ident = $value:tritonExpr)).raw :: after
  let read := statements.toList.flatMap (identifiers ·.raw)
  let unread ← (numbers.filter fun (name, value) => !read.contains name && isConstant constants value.raw).mapM
    fun (name, value) => do
      let id := mkIdent (.mkSimple (unreadPrefix ++ name.toString))
      `(tritonStmt| $id:ident : tl.constexpr = $value:tritonExpr)
  return unread.toArray ++ (placed.map (⟨·⟩)).toArray

end VeriTile.Triton.DSL.JitArguments
