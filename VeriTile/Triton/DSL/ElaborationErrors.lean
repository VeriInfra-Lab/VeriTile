import VeriTile.Triton.DSL.SourceBinding
import VeriTile.Triton.DSL.ErrorText
import VeriTile.Triton.DSL.PythonReader

/-! Lean checks the types of the lowered kernel. Its messages speak of the terms
the DSL makes; here they are said of the text the author wrote. -/
namespace VeriTile.Triton.DSL.ElaborationErrors
open Lean Elab Term

/-- A type of the lowered kernel in the words of its author. -/
private def typeShown? (type : String) : Option String := do
  let words := (type.replace "(" " ").replace ")" " " |>.splitToList Char.isWhitespace |>.filter (!·.isEmpty)
  match words with
  | ["ℕ"] | ["Nat"] => some "a nonnegative integer"
  | ["ℤ"] | ["Int"] => some "an integer"
  | ["ℝ"] | ["Real"] => some "a float"
  | ["Bool"] | ["Prop"] => some "a Bool"
  | ["String"] => some "a string"
  | "RegionName" :: _ | "Region" :: _ => some "a pointer"
  | head :: dtype :: _ =>
      unless ["Op", "ComputeExpr"].contains head do none
      let kind ← [("nat", "a nonnegative integer"), ("int", "an integer"), ("bool", "a Bool"), ("ptr", "a pointer"),
        ("blockPtr", "a block pointer"), ("real", "a float"), ("fp32", "a tl.float32 value"),
        ("fp16", "a tl.float16 value"), ("bf16", "a tl.bfloat16 value")].lookup
          (((dtype.splitOn ".").drop 1).head?.getD "")
      some kind
  | _ => none

private def after? (text mark : String) : Option String :=
  match text.splitOn mark with
  | _ :: rest@(_ :: _) => some (mark.intercalate rest)
  | _ => none

private def between? (text start stop : String) : Option String := do
  let rest ← after? text start
  return ((rest.splitOn stop).head!).trimAscii.toString

/-- Whether a message speaks of terms that the DSL made. -/
private def isInternal (text : String) : Bool :=
  ["ype mismatch", "failed to synthesize", "Invalid field", "Invalid projection", "Op.", "TileDType", "ComputeStmt",
    "ComputeExpr", "Broadcast", "don't know how to synthesize", "FloatDType", "⊢", "Unknown constant",
    "Function expected"].any fun mark => (text.splitOn mark).length > 1

private def readAfter (name : Name) : String :=
  s!"`{name}` gets its value inside a compile-time `if` or loop, and the DSL does not support reading it \
    after that; assign it before the `if` or loop too"

/-- The statements that end before the place `pos`, and the one that holds it with its
suite there. A pass may have made a statement again, so only its beginning is known. -/
private def splitAt (pos : String.Pos.Raw) (statements : List Syntax) : List Syntax × Option (Syntax × List Syntax) :=
  let begun (st : Syntax) : Bool := st.getPos?.any (· ≤ pos)
  match (statements.takeWhile begun).reverse with
  | [] => ([], none)
  | last :: before =>
      let suite := ((SourceBinding.suites last).filter (·.head?.any begun)).getLast?
      (before.reverse, some (last, suite.getD []))

/-- What stands before the place `pos` gives `name` a value on every path to it. -/
private partial def hasValue (name : Name) (pos : String.Pos.Raw) (statements : List Syntax) : Bool :=
  let (before, last?) := splitAt pos statements
  SourceBinding.alwaysAssigns name before || last?.any fun (st, suite) =>
    !suite.isEmpty && (SourceBinding.loopIndex? st == some name || hasValue name pos suite)

/-- The place `pos` is in a loop over `tl.static_range` with this index. -/
private partial def isStaticIndex (name : Name) (pos : String.Pos.Raw) (statements : List Syntax) : Bool :=
  (splitAt pos statements).2.any fun (st, suite) =>
    !suite.isEmpty && ((SourceBinding.loopIndex? st == some name && SourceBinding.isStaticRange st) || isStaticIndex name pos suite)

/-- The message for `text`, which Lean reports at `written` in the body. `onSomePath` are the
names that have a value on some paths through the kernel only, and `unread` those of them
that may have none at this place. -/
private def explanation? (assigned onSomePath unread arguments : List Name) (isIndex : Name → Bool) (written text : String) : Option String := do
  if let some spelled := between? text "Unknown identifier `" "`" then
    if let some component := ErrorText.tupleComponent? spelled then
      return s!"`{component}` is not defined on every path to this place"
    let name := spelled.toName
    if unread.contains name then
      return if arguments.contains name then s!"`{name}` is an argument of the kernel, and a compile-time `if` or loop gives the name \
          another value; the DSL does not support reading it after that. Use another name there" else readAfter name
    if isIndex name then return s!"the DSL does not support the index `{name}` of a `tl.static_range` loop at this place"
    if assigned.contains name then
      return s!"`{name}` is a variable of the kernel, and a length, a shape or a count needs a constexpr"
    -- The register of a load inside a larger expression.
    if spelled.startsWith "__veritile_load_" then
      return "a loaded value stands here, and a length, a shape or a count needs a constexpr"
    if let some index := ErrorText.reusedIndex? spelled then
      return s!"`{index}` is the index of a loop inside another loop with the same index name, and the DSL needs its number here when it \
        reads the kernel, which is not one number for all constants and iterations; use another name for one of the indices"
    -- Any other value that a pass gave a name.
    if (name.getRoot.toString.startsWith "__") && name.isAtomic then
      return "a value that is known only when the kernel runs stands here, and a length, a shape or a count needs a constexpr"
    if name.getRoot == `tl then return ErrorText.languageName spelled
    let .str receiver member := name | return s!"`{name}` is not defined"
    if receiver.isAnonymous then return s!"`{name}` is not defined"
    -- A value that a pass gave a name, such as a call.
    if receiver.toString.startsWith "__" then
      return if Signatures.isTensorMember member then s!"the DSL does not support `.{member}` of this value; assign the value to a variable first"
        else s!"a tensor of Triton 3.7.1 has no member `{member}`"
    if assigned.contains receiver then
      return if Signatures.isTensorMember member then s!"the DSL does not support `{name}`"
        else s!"a tensor of Triton 3.7.1 has no member `{member}`"
    return s!"`{name}` is not defined"
  -- The lowering takes a name that has no value there for that of a pointer.
  if (text.splitOn "is a pointer; Triton converts one only to int64").length > 1 then
    let words := written.splitToList fun c => !(c.isAlphanum || c == '_')
    if let some name := onSomePath.find? fun name => words.contains name.toString then return readAfter name
  unless isInternal text do none
  let here := if written.isEmpty then "this kernel" else s!"`{written}`"
  if let some member := between? text "Invalid field `" "`" then
    return s!"the DSL does not support the member `{member}` here"
  let given := between? text "has type\n" "\nbut is expected"
  let actual := given.bind typeShown?
  let expected := ((between? text "expected to have type\n" "\nin the application").bind typeShown?)
  match actual, expected with
  | some "a pointer", some expected =>
      -- A name stands here for a number, also in the terms that the DSL makes.
      if expected != "a pointer" && written.all (fun c => c.isAlphanum || c == '_') then
        return ErrorText.pointerValue written
      return s!"{here} is a pointer, which the DSL does not support at this place"
  -- `x + 1` with a plain name `x` reads as an address.
  | some actual, some "a pointer" => some s!"{here} is {actual}, which the DSL does not support at this place"
  | some actual, some expected =>
      if actual == expected then some s!"the DSL does not support {here} at this place"
      else some s!"{here} is {actual}, and {expected} is needed here"
  | some actual, none => some s!"{here} is {actual}, which the DSL does not support at this place"
  | none, _ =>
      if let some type := given then
        if type.all fun c => c.isAlphanum || c == '_' || c.val > 127 then
          return s!"{here} has the Lean type `{type}`; a constexpr has the type `Nat`, `Int`, `ℝ` or `Bool`"
      return s!"the DSL does not support {here} at this place"

/-- The names of the calls that are open where the text `before` ends, from the
inside out. -/
private def openCalls (before : String) : List String := Id.run do
  let tokens := PythonReader.tokens before
  let mut depth := 0
  let mut out := []
  for k in [0:tokens.size] do
    let i := tokens.size - 1 - k
    let mark := tokens[i]!.text
    if [")", "]"].contains mark then depth := depth + 1
    else if ["(", "["].contains mark then
      if depth > 0 then depth := depth - 1
      else if mark == "(" then
        let mut name := ""
        let mut j := i
        while j > 0 && (tokens[j-1]!.kind == .word || tokens[j-1]!.text == ".") do
          j := j - 1
          name := tokens[j]!.name ++ name
        unless name.isEmpty do out := out ++ [name]
  return out

/-- The message with a function named as the author wrote it: `tl.math.exp` for
`tl.exp`. It is the call at the place of the error or one around that place. -/
private def asWritten (before written text : String) : String := Id.run do
  let name := (written.takeWhile fun c => c.isAlphanum || c == '_' || c == '.').toString
  for name in name :: openCalls before do
    if let .function head _ := Signatures.meaning (name.splitOn ".") then
      let rest := (text.drop head.length).toString
      if text.startsWith head && !rest.toList.head?.any (fun c => c.isAlphanum || c == '_') then
        return name ++ rest
  return text

/-- Run `act`, which lowers and elaborates the statements of the body `raw` of
`stx`. An error of Lean in the body is said of the author's text, once for each
place; a term in the header keeps Lean's words. -/
def explained (assigned : List Name) (statements : List Syntax) (stx raw : Syntax) (act : TermElabM Expr) : TermElabM Expr := do
  let onSomePath := (statements.flatMap Constants.assignedNames).filter (!SourceBinding.alwaysAssigns · statements)
  let context ← getLCtx
  let arguments := onSomePath.filter fun name =>
    (context.findFromUserName? name).isSome || (context.findFromUserName? (SourceBinding.argumentName name)).isSome
  let source := (← getFileMap).source
  let lines ← getFileMap
  let start := stx.getPos?
  let body := raw.getPos?
  let written (pos stop : String.Pos.Raw) : String :=
    let text := String.Pos.Raw.extract source pos stop
    let text := " ".intercalate ((text.splitToList Char.isWhitespace).filter (!·.isEmpty))
    if some pos == start || text.startsWith "{" then "" else
      if text.length ≤ 70 then text else (text.take 67).toString ++ "..."
  let explain? (pos stop : String.Pos.Raw) (text : String) : Option String :=
    let whole := some pos == start
    if whole || body.any (·.byteIdx ≤ pos.byteIdx) then
      let here := written pos stop
      let before := String.Pos.Raw.extract source (body.getD pos) pos
      let said := asWritten before here ((explanation? assigned onSomePath (onSomePath.filter (!hasValue · pos statements)) arguments
        (isStaticIndex · pos statements) here text).getD text)
      if said == text then none else some said
    else none
  let before ← Core.getAndEmptyMessageLog
  try act
  catch error =>
    let .error ref message := error | throw error
    let pos := (ref.getPos?.orElse fun _ => start).getD ⟨0⟩
    match explain? pos (ref.getTailPos?.getD pos) (← message.toString) with
    | some text => throw (.error ref m!"{text}")
    | none => throw error
  finally
    let mut out : MessageLog := {}
    let mut seen := []
    for message in (← Core.getMessageLog).toList do
      let pos := lines.ofPosition message.pos
      let stop := (message.endPos.map lines.ofPosition).getD pos
      let text ← message.data.toString
      match if message.severity == .error then explain? pos stop text else none with
      | none => out := out.add message
      | some text =>
          unless seen.contains (text, pos) do
            seen := (text, pos) :: seen
            out := out.add {message with data := m!"{text}"}
    Core.setMessageLog (before ++ out)

end VeriTile.Triton.DSL.ElaborationErrors
