import Lean
namespace VeriTile.Triton.DSL.RawSourceText
open Lean Parser

private partial def scanTriple (delimiter : Char) (escaped : Bool) : ParserFn := fun context state =>
  if context.atEnd state.pos then state.mkUnexpectedError "unterminated Python triple-quoted string"
  else
    let ch := context.get state.pos
    let next := context.next state.pos
    let after := context.next next
    if !escaped && ch==delimiter && context.get next==delimiter && context.get after==delimiter then
      state.setPos (context.next after)
    else scanTriple delimiter (!escaped && ch=='\\') context (state.setPos next)

/-- Statements and expressions that only the lowerings write, with what a
kernel writes instead. Names that start with `tl.__` are internal as well. -/
private def internalNames : List (String × String) :=
  [("tl.source_integer", "state the type of the argument in the header, `triton (seed : i32 := value) { … }`, or in the call signature"),
   ("tl.source_alias", "give the imported function to the call, `with_triton_imports […]`"),
   ("tl.source_helper", "give the helper function to the call, `with_triton_call … pure_functions […]`"),
   ("tl.call_signature", "use `with_triton_call`"),
   ("tl.lowered_while", "write the `while` loop"),
   ("tl.implicit_store_cast", "`tl.store` converts to the element type of the pointer"),
   ("tl.natural_view", "write an integer type"),
   ("tl.asm_word32_operand", "write the `tl.inline_asm_elementwise` call"),
   ("tree=", "give the reduction tree to the call, `… tree t in triton { … }`"),
   ("storage_dtype", "write the pointer's element type")]

/-- The message for a token that is an internal name. -/
def internalName? (token : String) : Option String :=
  let name := ((token.trimAscii.toString.splitOn "(").headD "").trimAscii.toString
  if name.startsWith "tl.__" then some s!"{name} is internal to the DSL; Triton has no such name"
  else (internalNames.lookup name).map fun instead =>
    s!"{name} is internal to the DSL; Triton has no such name: {instead}"

/-- Names the DSL uses between its own passes and Triton 3.7.1 does not have.
The passes rewrite pasted text and never parse it here, so this parser only
sees what the author wrote. -/
private def absentNames : List (String × String) :=
  let absent (name : String) (instead : String) :=
    ("tl." ++ name ++ "(", "tl." ++ name ++ ": Triton 3.7.1 has no such function; " ++ instead)
  let outside (name : String) :=
    ("tl." ++ name ++ " ", "tl." ++ name ++ " is not Triton source; it belongs in the call signature, outside the pasted body")
  [absent "toReal" "write x.to(tl.float32)",
   absent "logical_and" "write a.logical_and(b), or a & b on Bool tensors",
   absent "logical_or" "write a.logical_or(b), or a | b on Bool tensors",
   absent "logical_not" "write `not a`",
   ("true", "Triton source writes `True`, not `true`"),
   ("false", "Triton source writes `False`, not `false`"),
   absent "bitcast" "write tl.cast(x, dtype, bitcast=True) or x.to(dtype, bitcast=True)",
   outside "region", outside "param", outside "ports"]

/-- The message for a name of `absentNames` that starts at `pos`. -/
private def absentName? (context : ParserContext) (pos : String.Pos.Raw) : Option String :=
  let before := context.get (pos.prev context.inputString)
  if pos.byteIdx != 0 && (before.isAlphanum || before == '_' || before == '.') then none
  else
    let here (name : String) :=
      let stop : String.Pos.Raw := ⟨pos.byteIdx + name.utf8ByteSize⟩
      let after := context.get stop
      String.Pos.Raw.extract context.inputString pos stop == name &&
        (name.endsWith "(" || name.endsWith " " || name.endsWith "_" ||
          !(after.isAlphanum || after == '_'))
    ((absentNames.find? (here ·.1)).map Prod.snd).orElse fun _ =>
      if here "tl.__" then some "a name that starts with `tl.__` is internal to the DSL; Triton has no such name"
      else (internalNames.find? (here ·.1)).bind (internalName? ·.1)

private partial def scan (depth : Nat) (quote : Option Char) (escaped lineComment : Bool)
    (blockComment : Nat) : ParserFn := fun context state => Id.run do
  let pos := state.pos
  if context.atEnd pos then return state.mkUnexpectedError "unterminated Triton source body"
  let ch := context.get pos
  let nextPos := context.next pos
  let next := context.get nextPos
  let advance := state.setPos nextPos
  if lineComment then return scan depth none false (ch != '\n') 0 context advance
  if 0<blockComment then
    if ch=='/' && next=='-' then
      return scan depth none false false (blockComment+1) context (state.setPos (context.next nextPos))
    if ch=='-' && next=='/' then
      return scan depth none false false (blockComment-1) context (state.setPos (context.next nextPos))
    return scan depth none false false blockComment context advance
  if let some delimiter := quote then
    if escaped then return scan depth quote false false 0 context advance
    if ch=='\\' then return scan depth quote true false 0 context advance
    return scan depth (if ch==delimiter then none else quote) false false 0 context advance
  if ch=='#' || (ch=='-' && next=='-') then return scan depth none false true 0 context advance
  if ch=='/' && next=='-' then return scan depth none false false 1 context (state.setPos (context.next nextPos))
  if ch=='"' || ch=='\'' then
    let third := context.next nextPos
    if next==ch && context.get third==ch then
      let after := scanTriple ch false context (state.setPos (context.next third))
      if after.hasError then return after
      return scan depth none false false 0 context after
    return scan depth (some ch) false false 0 context advance
  if ch=='t' || ch=='s' || ch=='f' then
    if let some message := absentName? context pos then return state.mkUnexpectedErrorAt message pos
  if ch=='{' then return scan (depth+1) none false false 0 context advance
  if ch=='}' then
    if depth==1 then return advance
    else return scan (depth-1) none false false 0 context advance
  return scan depth none false false 0 context advance

def body : Parser := {fn:=rawFn (fun context state =>
  if context.get state.pos != '{' then state.mkUnexpectedError "expected '{' before Triton body"
  else scan 1 none false false 0 context (state.next context state.pos)) (trailingWs:=true)}

@[combinator_formatter body] def bodyFormatter : PrettyPrinter.Formatter :=
  PrettyPrinter.Formatter.visitAtom Name.anonymous
@[combinator_parenthesizer body] def bodyParenthesizer : PrettyPrinter.Parenthesizer :=
  PrettyPrinter.Parenthesizer.visitToken
attribute [run_parser_attribute_hooks] body

structure Line where
  indent : Nat
  text : String
  deriving Inhabited

/-- These valid Python names are reserved tokens in Lean. Escaping changes
only parser spelling; the resulting identifier still has its original name. -/
private def cleanWord (word : String) : String :=
  if word == "True" then "true" else if word == "False" then "false"
  else if word == "_" || word == "do" then "«" ++ word ++ "»" else word

/-- Token spelling only: Python comments and booleans, single-quoted strings,
and trailing decimal points. No arithmetic or instruction is simplified. -/
private def cleanLine (line : String) : Except String (String × Int) := do
  let chars := line.toList.toArray
  let mut out := ""
  let mut word := ""
  let mut quote : Option Char := none
  let mut nesting : Int := 0
  let mut i := 0
  while i<chars.size do
    let ch := chars[i]!
    let next := chars[i+1]?
    if let some delimiter := quote then
      if ch=='\\' then
        let some escaped := next | throw "unfinished Python string escape"
        unless ['n','r','t','\\','\'','"','0'].contains escaped do throw "unsupported Python string escape"
        if escaped=='\'' then out:=out.push '\''
        else out:=out.push '\\' |>.push escaped
        i:=i+2
      else if ch==delimiter then
        out:=out.push '"'
        quote:=none
        i:=i+1
      else
        if ch=='"' then out:=out++"\\\"" else out:=out.push ch
        i:=i+1
    else if ch.isAlphanum || ch=='_' then
      word:=word.push ch
      i:=i+1
    else
      -- `bitcast=True` is one token of the DSL and keeps Python's spelling;
      -- `bitcast=False` is the default of `.to` and `tl.cast` and is dropped
      -- with its comma.
      let keyword := out.trimAsciiEnd.toString
      let bitcast := (word == "True" || word == "False") && keyword.endsWith "=" &&
        (keyword.dropEnd 1).toString.trimAsciiEnd.toString.endsWith "bitcast"
      if bitcast then
        let before := ((keyword.dropEnd 1).toString.trimAsciiEnd.toString.dropEnd 7).toString
        if word == "True" then out := before ++ "bitcast=True"
        else
          let before := before.trimAsciiEnd.toString
          unless before.endsWith "," do throw "bitcast=False must follow the type it converts to"
          out := (before.dropEnd 1).toString
      else
        out:=out++cleanWord word
      let numeric := !word.isEmpty && word.toList.all Char.isDigit
      word:=""
      if ch=='#' then break
      if ch=='"' || ch=='\'' then
        quote:=some ch
        out:=out.push '"'
      else
        out:=out.push ch
        if ch=='-' && next==some '-' then out:=out.push ' '
        if ch=='.' && numeric && !(next.any Char.isDigit) then out:=out.push '0'
        if ['(','[','{'].contains ch then nesting:=nesting+1
        if [')',']','}'].contains ch then nesting:=nesting-1
      i:=i+1
  if quote.isSome then throw "multiline strings are unsupported in Triton bodies"
  let token := cleanWord word
  return (out++token,nesting)

private partial def quoted (q : Char) (triple : Bool) (input : List Char)
    (raw value : List Char := []) : Except String (List Char × List Char × String) := do
  match input with
  | [] => throw "unterminated Python string"
  | a :: b :: c :: tail =>
      if triple && a == q && b == q && c == q then
        return ((c :: b :: a :: raw).reverse, tail, String.ofList value.reverse)
      else consume a (b :: c :: tail) raw value
  | a :: tail =>
      if !triple && a == q then return ((a :: raw).reverse, tail, String.ofList value.reverse)
      else consume a tail raw value
where
  consume (a : Char) (tail raw value : List Char) : Except String (List Char × List Char × String) := do
    if !triple && a == q then return ((a :: raw).reverse, tail, String.ofList value.reverse)
    if a == '\\' then
      match tail with
      | [] => throw "unterminated Python escape"
      | b :: rest =>
          if b == '\n' then return ← quoted q triple rest (b :: a :: raw) value
          let decoded ← match b with
            | 'n' => pure '\n' | 'r' => pure '\r' | 't' => pure '\t'
            | '\\' => pure '\\' | '\'' => pure '\'' | '"' => pure '"'
            | _ => throw "unsupported Python string escape"
          quoted q triple rest (b :: a :: raw) (decoded :: value)
    else quoted q triple tail (a :: raw) (a :: value)

private def stringToken (q : Char) (tail : List Char) : Except String (List Char × List Char × String) :=
  match tail with
  | a :: b :: rest =>
      if a == q && b == q then quoted q Bool.true rest [q,q,q] []
      else quoted q Bool.false tail [q] []
  | _ => quoted q Bool.false tail [q] []

private def emit (lines : Array Line) (indent : Nat) (text : String) : Array Line :=
  let text := text.trimAscii.toString
  if text.isEmpty then lines else lines.push ⟨indent,text⟩

private partial def pythonLogicalLines (input : List Char) (lines : Array Line := #[])
    (indent : Nat := 0) (text : String := "") (delimiters : List (Char × Bool) := [])
    (atStart : Bool := Bool.true) : Except String (Array Line) := do
  match input with
  | [] =>
      unless delimiters.isEmpty do throw "unclosed delimiter in Python body"
      return emit lines indent text
  | c :: tail =>
      if c == '\t' && atStart then throw "tabs in Python indentation are unsupported"
      if atStart && c == ' ' then pythonLogicalLines tail lines (indent+1) text delimiters Bool.true
      else if c == '#' then
        pythonLogicalLines (tail.dropWhile (· != '\n')) lines indent text delimiters Bool.false
      else if c == '"' || c == '\'' then
        let (_, rest, value) ← stringToken c tail
        pythonLogicalLines rest lines indent (text ++ (Json.str value).compress) delimiters Bool.false
      else if c == '\n' || c == '\r' then
        if delimiters.isEmpty then pythonLogicalLines tail (emit lines indent text)
        else pythonLogicalLines tail lines indent (text ++ " ") delimiters Bool.false
      else if c == '\\' then
        match tail with
        | '\n' :: rest => pythonLogicalLines rest lines indent (text ++ " ") delimiters Bool.false
        | _ => throw "unsupported backslash outside Python string"
      else if c == '-' && tail.head? == some '-' then
        -- Prevent Lean's line-comment lexer from swallowing Python x--y.
        pythonLogicalLines tail.tail! lines indent (text ++ "- -") delimiters Bool.false
      else if ['(','[','{'].contains c then
        let preceding := text.trimAscii.toString
        let call := c == '(' && preceding.back?.any (fun ch => ch.isAlphanum || ['_',')',']'].contains ch)
        pythonLogicalLines tail lines indent (text.push c) ((c,call) :: delimiters) Bool.false
      else if [')',']','}'].contains c then
        let expected := if c == ')' then '(' else if c == ']' then '[' else '{'
        unless delimiters.head?.map Prod.fst == some expected do throw "unbalanced Python delimiter"
        let preceding := text.trimAscii.toString
        let text := if c == ')' && delimiters.head!.2 && preceding.endsWith "," then
            String.ofList preceding.toList.dropLast
          else text
        pythonLogicalLines tail lines indent (text.push c) delimiters.tail! Bool.false
      else if c == ';' && delimiters.isEmpty then
        pythonLogicalLines tail (emit lines indent text) indent "" [] Bool.false
      else pythonLogicalLines tail lines indent (text.push c) delimiters Bool.false

private def docstring (text : String) : Bool :=
  match Json.parse text with
  | .ok (.str _) => Bool.true
  | _ => Bool.false

/-- What `groupConditionals` has read of one operand: the text before it, the
operand itself, and whether an `if` and then an `else` stand in it outside
any bracket. -/
private structure Operand where
  done : String := ""
  text : String := ""
  word : String := ""
  hasIf : Bool := Bool.false
  hasElse : Bool := Bool.false

private def Operand.endWord (o : Operand) : Operand :=
  let o := if o.word == "if" then {o with hasIf := Bool.true}
    else if o.word == "else" && o.hasIf then {o with hasElse := Bool.true} else o
  {o with word := ""}

/-- Close the operand, in parentheses when it is a conditional expression and
`group` allows it, and start the next one after `separator`. -/
private def Operand.close (o : Operand) (group : Bool) (separator : String) : Operand :=
  let o := o.endWord
  let text := if group && o.hasIf && o.hasElse then
      let lead := String.ofList (o.text.toList.takeWhile (· == ' '))
      lead ++ "(" ++ o.text.trimAscii.toString ++ ")"
    else o.text
  {done := o.done ++ text ++ separator}

/-- Python's conditional expression `a if c else b` binds weaker than every
operator, so it extends over a whole assigned value, a whole argument and a
whole keyword value. The DSL reads it in parentheses, where it cannot be
taken for the end of one statement and an `if` statement after it; this
writes the parentheses Python leaves out. It reads from `i` to the bracket
that closes the current one (`closing`), and returns the text and the
position after it. No operand is changed, only grouped. -/
private partial def groupConditionals (chars : Array Char) (i : Nat) (closing : Option Char)
    (grouping : Bool) : String × Nat := Id.run do
  let mut o : Operand := {}
  let mut i := i
  -- At the top of a statement only an assigned or returned value is an
  -- operand: `if c:` and `else:` are statements, not expressions.
  let mut value := closing.isSome
  let mut operands := 0
  while i < chars.size do
    let ch := chars[i]!
    if ch.isAlphanum || ch == '_' then
      o := {o with text := o.text.push ch, word := o.word.push ch}
      i := i + 1
      continue
    if closing.isNone && o.word == "return" && o.text.trimAscii.toString == "return" then
      o := {done := o.done ++ o.text}
      value := Bool.true
      continue
    o := o.endWord
    if ch == '"' then
      let mut j := i + 1
      while j < chars.size && chars[j]! != '"' do
        j := if chars[j]! == '\\' then j + 2 else j + 1
      o := {o with text := o.text ++ String.ofList (chars.extract i (j + 1)).toList}
      i := j + 1
    else if ch == '(' || ch == '[' || ch == '{' then
      let before := o.text.trimAscii.toString
      let call := before.back?.any (fun c => c.isAlphanum || c == '_' || c == ')' || c == ']')
      let close := if ch == '(' then ')' else if ch == '[' then ']' else '}'
      let (inner, next) := groupConditionals chars (i + 1) (some close) (ch == '(' && !call)
      o := {o with text := (o.text.push ch) ++ inner}
      i := next
    else if some ch == closing then
      -- `(a if c else b)` is already grouped.
      o := o.close (value && !(grouping && operands == 0)) ""
      return (o.done.push ch, i + 1)
    else if ch == ',' && (closing.isSome || value) then
      o := o.close value ","
      operands := operands + 1
      i := i + 1
    else if ch == '=' && chars[i+1]? != some '=' &&
        (match o.text.back? with
          | some '=' | some '!' => Bool.false
          | some '<' | some '>' =>
              (o.text.dropEnd 1).toString.back? == o.text.back?
          | _ => Bool.true) then
      -- An assignment or a keyword: what follows is the value.
      o := {done := o.done ++ o.text ++ "="}
      value := Bool.true
      i := i + 1
    else
      o := {o with text := o.text.push ch}
      i := i + 1
  o := o.close value ""
  return (o.done, i)

private def logicalLines (source : String) : Except String (Array Line) := do
  let lines ← pythonLogicalLines source.toList
  let mut normalized := #[]
  for line in lines do
    if docstring line.text then continue
    let (text,_) ← cleanLine line.text
    let (text,_) := groupConditionals text.toList.toArray 0 none Bool.false
    normalized := normalized.push {line with text := text}
  return normalized

/-- `tl.condition(c, disable_licm)` around the condition of a `while`
(Triton 3.7.1 `visit_While`): the loop tests `c`, and the second argument,
whatever is written there, only sets a compiler attribute. `none` when the
text is not that wrapper. -/
private def unwrapCondition (condition : String) : Except String (Option String) := do
  let text := condition.trimAscii.toString
  unless text.startsWith "tl.condition" do return none
  let rest := (text.drop 12).toString.trimAsciiStart.toString
  unless rest.startsWith "(" && rest.endsWith ")" do return none
  let inner := ((rest.drop 1).dropEnd 1).toString
  -- Split at the commas that stand in no bracket.
  let mut parts : Array String := #[]
  let mut current := ""
  let mut depth : Int := 0
  for ch in inner.toList do
    if ch == '(' || ch == '[' || ch == '{' then depth := depth + 1
    if ch == ')' || ch == ']' || ch == '}' then depth := depth - 1
    -- The wrapper's own bracket closed before the end: another expression.
    if depth < 0 then return none
    if ch == ',' && depth == 0 then
      parts := parts.push current
      current := ""
    else current := current.push ch
  parts := parts.push current
  let keyword (name part : String) : Option String :=
    let part := part.trimAscii.toString
    if part.startsWith name then
      let value := (part.drop name.length).toString.trimAsciiStart.toString
      if value.startsWith "=" && !value.startsWith "==" then
        some (value.drop 1).toString.trimAscii.toString
      else none
    else none
  let first := parts[0]!
  let tested := (keyword "arg1" first).getD first.trimAscii.toString
  if tested.isEmpty then throw "tl.condition: the condition is missing"
  if parts.size > 2 then throw "tl.condition takes a condition and disable_licm"
  if let some second := parts[1]? then
    if (keyword "arg1" second).isSome then throw "tl.condition: the condition is given twice"
    if second.trimAscii.toString.isEmpty then throw "tl.condition: disable_licm is missing"
  return some tested

mutual
  private partial def suite (lines : Array Line) (start indent : Nat) : Except String (String × Nat) := do
    let mut out := ""
    let mut index := start
    while index<lines.size do
      let line := lines[index]!
      if line.indent<indent then break
      if line.indent>indent then throw "unexpected indentation in Triton body"
      if line.text=="else:" || line.text.startsWith "elif " then break
      let (text,next) ← statement lines index false
      out:=out++text++"\n"
      index:=next
    return (out,index)

  private partial def statement (lines : Array Line) (index : Nat) (elifAllowed : Bool) : Except String (String × Nat) := do
    let line := lines[index]!
    let text := if elifAllowed && line.text.startsWith "elif " then "if "++(line.text.drop 5).toString else line.text
    if !text.endsWith ":" then return (text,index+1)
    unless text.startsWith "if " || text.startsWith "for " || text.startsWith "while " do
      throw "unsupported compound statement in Triton body"
    let some child := lines[index+1]? | throw "missing Triton suite"
    unless line.indent<child.indent do throw "expected an indented Triton suite"
    let (inner,next) ← suite lines (index+1) child.indent
    let header := (text.dropEnd 1).toString
    let header ← if text.startsWith "while " then
        match ← unwrapCondition (header.drop 6).toString with
        | some tested => pure ("while " ++ tested)
        | none => pure header
      else pure header
    let mut out := header++" {\n"++inner++"}"
    let mut next := next
    if text.startsWith "if " then
      if let some branch := lines[next]? then
        if branch.indent==line.indent then
          if branch.text.startsWith "elif " then
            let (branch,after) ← statement lines next true
            out:=out++" else {\n"++branch++"\n}"
            next:=after
          else if branch.text=="else:" then
            let some child := lines[next+1]? | throw "missing else suite"
            unless branch.indent<child.indent do throw "expected an indented else suite"
            let (branch,after) ← suite lines (next+1) child.indent
            out:=out++" else {\n"++branch++"}"
            next:=after
    return (out,next)
end

/-- Preserve the source statements and use braces solely as the internal DSL's
suite delimiter. Existing brace syntax remains accepted for compatibility. -/
def normalize (raw : String) : Except String String := do
  let source := ((raw.drop 1).dropEnd 1).toString
  let startsSuite := fun (line : String) =>
    ["if ","for ","while ","elif ","else:"].any (fun introducer => line.startsWith introducer)
  let physical := (source.splitOn "\n").map (fun line => line.trimAscii.toString)
  let python := physical.any (fun line => startsSuite line && line.endsWith ":")
  if !python && physical.any (fun line => startsSuite line && line.contains '{') then return source
  let lines ← logicalLines source
  if lines.isEmpty then return ""
  if !lines.any (fun line => line.text.endsWith ":") then
    return String.intercalate "\n" (lines.toList.map (·.text))
  let (body,after) ← suite lines 0 lines[0]!.indent
  unless after==lines.size do throw "unmatched else/elif or inconsistent source indentation"
  return body
end VeriTile.Triton.DSL.RawSourceText
