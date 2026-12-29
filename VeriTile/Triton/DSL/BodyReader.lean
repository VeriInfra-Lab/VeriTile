import Lean.Util.Diff
import VeriTile.Triton.DSL.ErrorText
import VeriTile.Triton.DSL.RawSourceText
import VeriTile.Triton.DSL.CallProfile

/-! The reader of every kernel body: a handwritten `triton { … }`, the body of a
call and the text that a pass has written anew. A body becomes the internal form
`lowered_triton { … }`, whose parts have their places in the file, so an error
stands where its cause is written. -/
namespace VeriTile.Triton.DSL.BodyReader
open Lean Elab Term

/-- Where a body stands in the file. -/
structure Place where
  /-- The body, braces included. -/
  raw : Syntax
  /-- The text between the ends of `raw` in the file; none when `raw` has no
  place there. -/
  text? : Option (String × String.Pos.Raw)

def place (raw : Syntax) : TermElabM Place := do
  let some start := raw.getPos? (canonicalOnly := Bool.true) | return {raw, text? := none}
  let some stop := raw.getTailPos? (canonicalOnly := Bool.true) | return {raw, text? := none}
  let text := String.Pos.Raw.extract (← getFileMap).source start stop
  return {raw, text? := if text.startsWith "{" && text.endsWith "}" then some (text, start) else none}

/-- The place of the text from `pos` to `stop`, counted from the start of the
body. -/
def Place.at (place : Place) (pos : String.Pos.Raw) (stop : String.Pos.Raw := pos) : Syntax :=
  match place.text? with
  | none => place.raw
  | some (text, start) =>
      let file (p : String.Pos.Raw) : String.Pos.Raw := ⟨start.byteIdx + min p.byteIdx text.utf8ByteSize⟩
      .atom (.synthetic (file pos) (file (max pos stop)) Bool.true) ""
where max (a b : String.Pos.Raw) : String.Pos.Raw := if a.byteIdx < b.byteIdx then b else a

private def isWordChar (c : Char) : Bool := c.isAlphanum || c == '_' || c.val > 127

/-- The words and marks of a text with the places where they start. Comments
are left out. -/
private def pieces (text : String) : Array (String × Nat) := Id.run do
  let mut out := #[]
  let mut word := ""
  let mut start := 0
  let mut pos := 0
  let mut comment := Bool.false
  for c in text.toList do
    if comment then
      if c == '\n' then comment := Bool.false
    else if isWordChar c then
      if word.isEmpty then start := pos
      word := word.push c
    else
      if !word.isEmpty then
        out := out.push (word, start)
        word := ""
      if c == '#' then comment := Bool.true
      else if !c.isWhitespace then out := out.push (String.singleton (if c == '\'' then '"' else c), pos)
    pos := pos + c.utf8Size
  if !word.isEmpty then out := out.push (word, start)
  return out

/-- For each byte of `written`, a text that a pass made from `text`, the place
in `text` it comes from. The words and marks that both have, in order, stay at
their places; one that the pass wrote stands where the text it replaces does. -/
private def follow (text written : String) : Array Nat := Id.run do
  let old := pieces text
  let new := pieces written
  let mut out := #[]
  let mut i := 0
  let mut j := 0
  -- The place of what the pass writes between two kept words.
  let mut gap : Option Nat := none
  let mut last := 0
  for (action, _) in Diff.diff (old.map (·.1)) (new.map (·.1)) do
    match action with
    | .delete =>
        gap := gap <|> some old[i]!.2
        i := i + 1
    | .insert =>
        while out.size < new[j]!.2 do out := out.push last
        let here := gap.getD last
        for _ in [0:new[j]!.1.utf8ByteSize] do out := out.push here
        j := j + 1
    | .skip =>
        while out.size < new[j]!.2 do out := out.push last
        for k in [0:new[j]!.1.utf8ByteSize] do out := out.push (old[i]!.2 + k)
        last := old[i]!.2 + new[j]!.1.utf8ByteSize - 1
        gap := none
        i := i + 1
        j := j + 1
  while out.size < written.utf8ByteSize do out := out.push last
  return out

/-- Move the positions of a syntax tree read from generated text: `move` gives
the place of a byte, and `size` the length of the character there. -/
private partial def relocate (move : String.Pos.Raw → String.Pos.Raw) (size : String.Pos.Raw → Nat)
    (raw : Syntax) : Syntax :=
  let info : SourceInfo → SourceInfo
    | .original leading pos trailing stop =>
        let start := move pos
        let last := move ⟨stop.byteIdx - 1⟩
        let stop : String.Pos.Raw := ⟨last.byteIdx + size last⟩
        .original leading start trailing (if stop.byteIdx < start.byteIdx then start else stop)
    | other => other
  match raw with
  | .node i kind args => .node (info i) kind (args.map (relocate move size))
  | .atom i value => .atom (info i) value
  | .ident i text name resolved => .ident (info i) text name resolved
  | .missing => .missing

private def comparisons : List String := ["<", ">", "<=", ">=", "==", "!="]

/-- The function whose arguments the end of `before` stands in. -/
private def openCall? (before : String) : Option String := Id.run do
  let mut depth := 0
  let mut rest := before.toList.reverse
  while !rest.isEmpty do
    let c :: tail := rest | break
    rest := tail
    if c == ')' || c == ']' then depth := depth + 1
    else if c == '(' || c == '[' then
      if depth > 0 then depth := depth - 1
      else
        let name := String.ofList (tail.takeWhile fun c => isWordChar c || c == '.').reverse
        return if c == '(' && !name.isEmpty && !["if", "in", "and", "or", "not", "while"].contains name then some name else none
  return none

/-- The text from the start of `after` to the end of the argument it is in. -/
private def argumentText (after : String) : String := Id.run do
  let mut depth := 0
  let mut out := ""
  for c in after.toList do
    if c == '\n' || c == '{' then break
    if c == '(' || c == '[' then depth := depth + 1
    if c == ')' || c == ']' || c == ',' then
      if depth == 0 then
        if out.isEmpty then out := String.singleton c
        break
      if c != ',' then depth := depth - 1
    out := out.push c
  return out.trimAscii.toString

private def shorten (text : String) : String :=
  if text.length ≤ 70 then text else (text.take 67).toString ++ "..."

/-- What is wrong at `pos` of the internal text, where the grammar stops. -/
private def grammarError (error : Parser.Error) (written : String) (pos : String.Pos.Raw) : String := Id.run do
  let standard := error.unexpected.isEmpty || error.unexpected.startsWith "unexpected "
  if error.expected.isEmpty && !standard then return error.unexpected
  let before := String.Pos.Raw.extract written ⟨0⟩ pos
  let after := String.Pos.Raw.extract written pos ⟨written.utf8ByteSize⟩
  let head := ((before.splitOn "\n").getLast!).trimAsciiStart.toString
  let rest := (after.takeWhile (· != '\n')).toString
  let line := (ErrorText.authorText (head ++ rest)).trimAscii.toString
  let line := if line.endsWith "{" then (line.dropEnd 1).trimAscii.toString ++ ":" else line
  let statement := shorten line
  if head.isEmpty then
    return RawSourceText.statementError statement
  let token := argumentText (ErrorText.authorText rest)
  if token.isEmpty then
    return s!"the DSL expects more at the end of `{statement}`"
  let mark := String.ofList (token.toList.takeWhile ("<>=!".toList.contains ·))
  if comparisons.contains mark && (pieces head).any (fun p => ["<", ">", "!"].contains p.1) then
    return "Triton 3.7.1 has no chained comparison; write `a < b and b < c`"
  if let some callee := openCall? head then
    if callee.startsWith "tl." && !Signatures.exported (callee.drop 3).toString then
      return ErrorText.languageName callee
    if token == ")" || token == "," then
      return s!"the DSL expects an argument before `{token}` in this call of `{callee}`"
    return s!"the DSL does not read `{shorten token}` in this call of `{callee}`"
  return s!"the DSL does not read `{shorten token}` here, in the statement `{statement}`"

/-- Parse `source`, the statements of a body in the internal form `form { … }`.
The places in the result and in the error count from the start of `source`. -/
private def parse (source : String) (form : String := "lowered_triton")
    (environment? : Option Environment := none) :
    TermElabM (Except (String.Pos.Raw × String) Syntax) := do
  let environment := environment?.getD (← getEnv)
  let opening := form ++ " {\n"
  let generated := opening ++ source ++ "\n}"
  let context := Parser.mkInputContext generated "<triton>"
  let position (pos : String.Pos.Raw) : String.Pos.Raw := ⟨pos.byteIdx - opening.utf8ByteSize⟩
  let state := (Parser.andthenFn Parser.whitespace (Parser.categoryParserFnImpl `term)).run context
    {env := environment, options := ← getOptions} (Parser.getTokenTable environment)
    (Parser.mkParserState generated)
  if let some (pos, _, error) := state.allErrors[0]? then
    -- The parser may stop before blanks.
    let mut pos := pos
    while pos.byteIdx < generated.utf8ByteSize && (pos.get generated == ' ') do pos := pos.next generated
    -- A statement that may not start here leaves the one above unfinished.
    let before := String.Pos.Raw.extract generated ⟨0⟩ pos
    let above := before.trimAsciiEnd.toString
    if before.endsWith "\n" && !error.expected.any (·.contains '}') && !above.endsWith "{" then
      let stop : String.Pos.Raw := ⟨above.utf8ByteSize⟩
      return .error (position ⟨stop.byteIdx - 1⟩, grammarError error generated stop)
    return .error (position pos, grammarError error generated pos)
  unless context.atEnd state.pos do
    return .error (position state.pos, "unexpected text in a Triton body")
  return .ok (relocate position (fun _ => 1) state.stxStack.back)

/-- Two statements of one suite stand on lines of their own or are separated
by `;`; the reader has put each on a line of its own. This is the second of two
that share a line. -/
private partial def unseparated? (lines : FileMap) (raw : Syntax) : Option Syntax := Id.run do
  let line (st : Syntax) := (st.getPos?.map fun pos => (lines.toPosition pos).line).getD 0
  let args := raw.getArgs
  for i in [0:args.size] do
    if args[i]!.isAtom && args[i]!.getAtomVal.trimAscii.toString == "{" then
      let statements := (args[i+1]?.map Syntax.getArgs).getD #[]
      for k in [1:statements.size] do
        if line statements[k-1]! == line statements[k]! then return some statements[k]!
  return args.findSome? (unseparated? lines)

/-- Give the parts of `parsed`, read from generated text, their places in the
file. `move` gives for a byte of that text the place in the body. -/
private def Place.move (place : Place) (move : String.Pos.Raw → String.Pos.Raw) (parsed : Syntax) : Syntax :=
  match place.text? with
  | none => parsed
  | some (text, start) =>
      relocate (fun pos => ⟨start.byteIdx + (move pos).byteIdx⟩)
        (fun pos => (String.Pos.Raw.get text ⟨pos.byteIdx - start.byteIdx⟩).utf8Size) parsed

/-- The form in `tree` whose last part is the body `raw`. -/
private partial def form? (raw tree : Syntax) : Option Syntax :=
  let isBody := tree.getArgs.back?.any fun last => last.isAtom && last.getAtomVal.startsWith "{" &&
    (last.getPos? == raw.getPos? && raw.getPos?.isSome)
  if isBody then some tree else tree.getArgs.findSome? (form? raw)

/-- The names that a form gives to its body: the parameters of a helper
function, and the functions and values of a binding `name := term`. -/
private partial def givenNames (raw : Syntax) : List String × List String :=
  if raw.isIdent then ([raw.getId.eraseMacroScopes.toString (escape := Bool.false)], [])
  else if raw.getNumArgs == 3 && raw[0].isIdent && raw[1].isAtom && raw[1].getAtomVal.trimAscii.toString == ":=" then
    ([], (givenNames raw[0]).1)
  else
    let parts := raw.getArgs.toList.map givenNames
    (parts.flatMap (·.1), parts.flatMap (·.2))

/-- The names that Lean knows here. -/
def definedNames : TermElabM (String → Bool) := do
  let (scope, environment, options) := (← getLCtx, ← getEnv, ← getOptions)
  let (space, opened) := (← getCurrNamespace, ← getOpenDecls)
  return fun name => (scope.findFromUserName? name.toName).isSome ||
    !(ResolveName.resolveGlobalName environment options space opened name.toName).isEmpty

/-- What the names of the body `raw` of a call are, from the form that is being
elaborated. A form `with_triton_call profile …` has a signature with the names
of the arguments; the form of a helper function lists its parameters. -/
private def outside (raw : Syntax) : TermElabM PythonReader.Names := do
  let some form := form? raw (← getRef) | return {complete := Bool.false, helper := Bool.true}
  let head := if form[0].isAtom then form[0].getAtomVal.trimAscii.toString else ""
  let isCall := ["with_triton_call", "with_triton_signature", "with_control_call"].contains head
  let parts := form.getArgs.toList.dropLast.drop (if isCall then 2 else 1)
  let (names, functions) := givenNames (mkNullNode parts.toArray)
  unless isCall do return {locals := names, functions, helper := Bool.true}
  try
    let (runtime, others) ← withoutModifyingState <| withoutErrToSorry do
      let profile ← elabTermEnsuringType form[1] (mkConst ``Triton.CallSignature)
      CallProfile.argumentNames (← instantiateMVars profile)
    return {locals := runtime, functions := functions ++ others, defined := ← definedNames}
  catch _ => return {functions, complete := Bool.false}

/-- The statements of the author's text `text` in the internal form, and the
place in `text` of each byte. -/
private def normalize (place : Place) (text : String) (names : PythonReader.Names) :
    TermElabM (String × (String.Pos.Raw → String.Pos.Raw)) := do
  let (source, places) ← match RawSourceText.normalizeWithPositions (← getEnv) names text with
    | .ok result => pure result
    | .error (message, pos, stop) => throwErrorAt (place.at pos stop) "{message}"
  let mut bytes : Array String.Pos.Raw := #[]
  for line in places do
    bytes := (bytes ++ line).push ((line.back?.map fun last => ⟨last.byteIdx + 1⟩).getD ⟨0⟩)
  let known := bytes
  return (source, fun pos => known[pos.byteIdx]?.getD ⟨text.utf8ByteSize - 1⟩)

/-- The text inside the braces of a body in the internal form. -/
def inside (text : String) : String :=
  ((text.trimAscii.toString.drop 1).dropEnd 1).toString

/-- The statements of a body that a pass has put in the internal form. -/
def statements (raw : Syntax) : String := inside raw.getAtomVal

/-- Read `source`, text in the internal form that a pass made from the body
`raw`; `raw` is `.missing` for the text of a function that is no part of the
body. `environment?` has the syntax of the pass where it is not in scope. -/
def readWritten (raw : Syntax) (source : String) (form : String := "lowered_triton")
    (environment? : Option Environment := none) : TermElabM Syntax := do
  let place ← place raw
  let places := (place.text?.map fun (text, _) => follow text source).getD #[]
  let move (pos : String.Pos.Raw) : String.Pos.Raw := ⟨places[pos.byteIdx]?.getD (places.back?.getD 0)⟩
  match ← parse source form environment? with
  | .ok parsed => return place.move move parsed
  | .error (pos, message) => throwErrorAt (place.at (move pos)) "{message}"

/-- The statements of the body `raw` in the internal form. -/
def normalized (raw : Syntax) : TermElabM String := do
  let place ← place raw
  let text := raw.getAtomVal
  if place.text?.any (·.1 == text) then return (← normalize place text (← outside raw)).1
  match RawSourceText.normalize text with
  | .ok source => return source
  | .error message => throwErrorAt raw "{message}"

/-- The body `raw` in the internal form, with its braces: the text that a
function keeps. A later reader has it without its place in the file. -/
def written (raw : Syntax) : TermElabM String :=
  return "{\n" ++ (← normalized raw) ++ "\n}"

/-- The modules that the present file is built on. -/
elab "own_modules%" : term => do
  return toExpr ((← getEnv).header.moduleNames.toList.filter (`VeriTile).isPrefixOf)

/-- A module that reads pasted bodies declares forms of its own beside those of
the grammar, and where both read a text the parser returns both. Of these stay
the forms of `modules`, whatever else is imported. -/
partial def ownForms (modules : List Name) (environment : Environment) (raw : Syntax) : Syntax :=
  let known (kind : SyntaxNodeKind) : Bool := match environment.getModuleIdxFor? kind with
    | some index => modules.contains environment.header.moduleNames[index.toNat]!
    | none => Bool.true
  let rec own (raw : Syntax) : Bool := match raw with
    | .node _ kind args =>
        if kind == choiceKind then args.any own else known kind && args.all own
    | _ => Bool.true
  match raw with
  | .node info kind args =>
      if kind == choiceKind then
        let kept := args.filter own
        if kept.isEmpty then .node info kind (args.map (ownForms modules environment))
        else if kept.size == 1 then ownForms modules environment kept[0]!
        else .node info kind (kept.map (ownForms modules environment))
      else .node info kind (args.map (ownForms modules environment))
  | other => other

/-- Read the body `raw` as its author wrote it, or as a pass left it.
`handwritten?` has the names of a body `triton { … }`. -/
def read (raw : Syntax) (handwritten? : Option PythonReader.Names := none) : TermElabM Syntax := do
  let place ← place raw
  let text := raw.getAtomVal
  let author := (place.text?.map (·.1)).getD text
  let missing (source : String) (move : String.Pos.Raw → String.Pos.Raw) (parsed : Syntax) : TermElabM Unit := do
    if let some statement := unseparated? source.toFileMap parsed then
      throwErrorAt (place.at (move (statement.getPos?.getD ⟨0⟩)))
        "a new line or `;` is missing before this statement"
  let names ← match handwritten? with
    | some names => pure {names with handwritten := Bool.true}
    | none => outside raw
  if author != text then
    -- A pass may write several statements on a line; its author may not.
    if let .ok (source, _) := RawSourceText.normalizeWithPositions (← getEnv) names author then
      if let .ok parsed ← parse source then
        missing source (← normalize place author names).2 parsed
    return ← readWritten raw (← normalized raw)
  -- A body of a call that has no place in the file is the text of a pass.
  if place.text?.isNone && handwritten?.isNone then return ← readWritten raw (← normalized raw)
  if let some (message, pos) := RawSourceText.firstAbsent? (← getEnv) text then
    throwErrorAt (place.at pos) "{message}"
  let (source, move) ← normalize place text names
  match ← parse source with
  | .error (pos, message) => throwErrorAt (place.at (move pos)) "{message}"
  | .ok parsed =>
      missing source move parsed
      return place.move move parsed

end VeriTile.Triton.DSL.BodyReader
