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
  let outside (name : String) (instead : String) :=
    ("tl." ++ name ++ " ", "tl." ++ name ++ " is not Triton source; " ++ instead)
  [("tl.async_copy(", "tl.async_copy: Triton 3.7.1 has no function tl.async_copy"),
   ("tl.async_wait(", "tl.async_wait: Triton 3.7.1 has no function tl.async_wait"),
   absent "toReal" "write x.to(tl.float32)",
   absent "logical_and" "write a.logical_and(b), or a & b on Bool tensors",
   absent "logical_or" "write a.logical_or(b), or a | b on Bool tensors",
   absent "logical_not" "write `not a`",
   ("true", "Triton source writes `True`, not `true`"),
   ("false", "Triton source writes `False`, not `false`"),
   absent "bitcast" "write tl.cast(x, dtype, bitcast=True) or x.to(dtype, bitcast=True)",
   ("tl.for ", "`tl.for` is not Triton source; write `for`"),
   ("tl.if ", "`tl.if` is not Triton source; write `if`"),
   ("tl.static_range ", "Triton source writes `for i in tl.static_range(n):`"),
   outside "region" "a pointer's element type comes from the call: write `triton (X : *fp32) { … }`, or state it in the call signature",
   outside "param" "the type of a scalar argument comes from the call: write `triton (n : i64) { … }`, or state it in the call signature",
   outside "ports" "state the ports outside the body, `ComputeKernel.withPorts [X] [Y] <| triton (…) { … }`, or in the call signature"]

/-- The message for a name of `absentNames` that starts at `pos`. -/
private def absentName? (context : ParserContext) (pos : String.Pos.Raw) : Option String :=
  let before := context.get (pos.prev context.inputString)
  let lead := (String.Pos.Raw.extract context.inputString
    (context.fileMap.lineStart (context.fileMap.toPosition pos).line) pos).trimAsciiEnd.toString
  let argument := ["(", ","].any (lead.endsWith ·)
  if pos.byteIdx != 0 && (before.isAlphanum || before == '_' || before == '.') then none
  else
    let here (name : String) :=
      let stop : String.Pos.Raw := ⟨pos.byteIdx + name.utf8ByteSize⟩
      let after := context.get stop
      String.Pos.Raw.extract context.inputString pos stop == name &&
        (name.endsWith "(" || name.endsWith " " || name.endsWith "_" ||
          (if name.endsWith "=" then argument && after != '=' else !(after.isAlphanum || after == '_')))
    ((absentNames.find? (here ·.1)).map Prod.snd).orElse fun _ =>
      if here "tl.__" then
        let name := (String.Pos.Raw.extract context.inputString pos ⟨pos.byteIdx + 80⟩).takeWhile fun c =>
          c.isAlphanum || c == '_' || c == '.'
        internalName? name.toString
      else (internalNames.find? (here ·.1)).bind (internalName? ·.1)

/-- The message for a mark of Lean or of the internal form that starts at
`pos` and that Python does not have. -/
private def absentMark? (context : ParserContext) (pos : String.Pos.Raw) : Option String := Id.run do
  let ch := context.get pos
  let next := context.get (context.next pos)
  if ch == '$' then return some "`$` is not Triton source; write the name, the number or the expression itself"
  if ch == ':' && next == '=' then return some "Triton source assigns with `=`, not `:=`"
  if ch == '{' then return some "Triton source writes `:` and an indented suite, not braces"
  let here (text : String) :=
    String.Pos.Raw.extract context.inputString pos ⟨pos.byteIdx + text.utf8ByteSize⟩ == text
  if ch == ':' && (here ": List " || here ":List ") then
    return some "a Lean type is not Triton source; write `boundary_check=(0,)`"
  if ch == 't' && here "tl.make_block_ptr(" then
    -- `tl.make_block_ptr(X, base=5, …)` gives `base` twice.
    let arguments := (String.Pos.Raw.extract context.inputString
      ⟨pos.byteIdx + "tl.make_block_ptr(".utf8ByteSize⟩ ⟨pos.byteIdx + 200⟩).toList
    let second := (arguments.dropWhile fun c => c.isAlphanum || c == '_' || c.isWhitespace)
    if second.head? == some ',' &&
        (String.ofList (second.tail.filter (!·.isWhitespace))).startsWith "base=" then
      return some "tl.make_block_ptr: the first argument is `base`; Triton takes tl.make_block_ptr(base, shape, strides, offsets, block_shape, order)"
  if ch == '«' then return some "Triton source writes the name without `«»`"
  if ch == '-' && next == '-' then
    let lineStart := context.fileMap.lineStart (context.fileMap.toPosition pos).line
    let before := String.Pos.Raw.extract context.inputString lineStart pos
    if before.toList.all Char.isWhitespace && pos.byteIdx != 0 && !(context.get ⟨pos.byteIdx + 2⟩).isAlphanum then
      return some "a comment in Triton source starts with `#`"
  if "+-*/%&|^<>".toList.contains ch && next.isWhitespace then
    let rest := (String.Pos.Raw.extract context.inputString (context.next pos) ⟨pos.byteIdx + 80⟩).trimAsciiStart
    if rest.startsWith "=" && !rest.startsWith "==" then
      return some s!"`{ch}=` is one operator in Python, without a space"
  if ch == '?' || (ch == '!' && next != '=') || ('₀'.val ≤ ch.val && ch.val ≤ '₉'.val) then
    return some s!"`{ch}` does not occur in a Python name or operator"
  return none

/-- Read a body up to its closing brace. With `checked`, text that Triton
source does not have is an error at its position. -/
private partial def scan (checked : Bool) (depth : Nat) (quote : Option Char)
    (escaped lineComment : Bool) : ParserFn := fun context state => Id.run do
  let pos := state.pos
  if context.atEnd pos then return state.mkUnexpectedError "unterminated Triton source body"
  let ch := context.get pos
  let nextPos := context.next pos
  let next := context.get nextPos
  let advance := state.setPos nextPos
  if lineComment then return scan checked depth none false (ch != '\n') context advance
  if let some delimiter := quote then
    if escaped then return scan checked depth quote false false context advance
    if ch=='\\' then return scan checked depth quote true false context advance
    return scan checked depth (if ch==delimiter then none else quote) false false context advance
  if ch=='#' then return scan checked depth none false true context advance
  if ch=='"' || ch=='\'' then
    let third := context.next nextPos
    if next==ch && context.get third==ch then
      let after := scanTriple ch false context (state.setPos (context.next third))
      if after.hasError then return after
      return scan checked depth none false false context after
    return scan checked depth (some ch) false false context advance
  if checked then
    if let some message := absentMark? context pos then return state.mkUnexpectedErrorAt message pos
    if ch=='t' || ch=='s' || ch=='f' then
      if let some message := absentName? context pos then return state.mkUnexpectedErrorAt message pos
  if ch=='{' then return scan checked (depth+1) none false false context advance
  if ch=='}' then
    if depth==1 then return advance
    else return scan checked (depth-1) none false false context advance
  return scan checked depth none false false context advance

structure Line where
  indent : Nat
  /-- The characters of the indentation; a tab is one, and up to 8 in `indent`. -/
  characters : Nat := 0
  text : String
  /-- The characters of the source from the first one of this statement on. -/
  left : Nat := 0
  /-- The statement follows a `;` on the line of the one before it. -/
  joined : Bool := Bool.false
  deriving Inhabited

/-- Python names that Lean reserves. -/
private def leanWords : List String :=
  ["_", "abbrev", "alias", "at", "attribute", "axiom", "bif", "by", "calc", "catch", "coinductive",
   "deriving", "do", "elab", "elab_rules", "example", "exists", "export", "extends", "forall", "fun",
   "generalizing", "have", "haveI", "hiding", "include", "include_str", "inductive", "infix", "infixl",
   "infixr", "initialize", "instance", "irreducible_def", "lemma", "let", "letI", "local", "macro",
   "macro_rules", "match", "matches", "meta", "mut", "mutual", "namespace", "nat_lit", "nofun",
   "nomatch", "noncomputable", "nonrec", "notation", "omit", "opaque", "open", "partial", "postfix",
   "prefix", "private", "protected", "public", "renaming", "repeat", "says", "scoped", "seal",
   "section", "set_option", "show", "simproc", "sorry", "structure", "sudo", "suffices", "syntax",
   "then", "theorem", "universe", "unless", "unsafe", "unseal", "until", "using", "variable",
   "variables", "where", "Prop", "Sort", "Type"]

/-- Words of the DSL's own grammar that are ordinary Python names elsewhere. -/
private def grammarWords : List String :=
  ["axis", "decreasing_by", "denotation", "deprecate", "end", "float", "keep_dims", "notation3", "reprove",
   "run_cmd", "specification", "stacks", "termination_by", "to", "triton"]

private def pythonKeywords : List String :=
  ["and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else",
   "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "None", "nonlocal",
   "not", "or", "pass", "raise", "return", "try", "while", "with", "yield", "True", "False"]

/-- How a body is read. -/
structure Reading where
  /-- `True` and `False` keep Python's spelling. -/
  python : Bool := Bool.false
  /-- The words that Lean, with the imports of the file, reads as a token. -/
  token : String → Bool := grammarWords.contains

/-- Escaping a reserved word changes only parser spelling; the resulting
identifier still has its original name. A member name after a dot stays, and so
does a word of the grammar at the place where the grammar has it: the name of a
keyword argument, or of a function that is called. -/
private def cleanWord (reading : Reading) (before word after : String) (nesting : Int) : String :=
  -- These keywords take a name in the grammar.
  let text := String.ofList (before.toList.filter (· != ' '))
  let flag := text.endsWith "can_reorder=" || text.endsWith "hex="
  let keyword := after.startsWith "(" || (nesting > 0 && after.startsWith "=" && !after.startsWith "==")
  -- A pass has escaped this name.
  if before.endsWith "«" then word
  else if !reading.python && !flag && word == "True" then "true"
  else if !reading.python && !flag && word == "False" then "false"
  else if before.endsWith "." || pythonKeywords.contains word || (word == "triton" && after.startsWith ".") then word
  else if leanWords.contains word || (reading.token word && !keyword && !word.toLower.endsWith "dtype") then "«" ++ word ++ "»" else word

/-- Digits with single `_` between them. -/
private def digits (digit : Char → Bool) (text : List Char) : Bool :=
  text.head?.any digit && text.getLast?.any digit && text.all (fun c => digit c || c == '_') &&
    (text.zip text.tail).all fun (a, b) => !(a == '_' && b == '_')

/-- The sign at the end of `before` belongs to an exponent, as in `1e-05`. -/
private def exponentSign (before : String) : Bool :=
  let run := (before.toList.reverse.drop 1).takeWhile fun c => c.isAlphanum || c == '_'
  let sign := before.back? == some '-' || before.back? == some '+'
  sign && (run.head? == some 'e' || run.head? == some 'E') && digits Char.isDigit (run.drop 1).reverse

/-- The word between `before` and `next` is a number of Python, if it starts
with a digit. Lean reads more words as numbers, such as `010` and `1__0`. -/
private def checkNumber (before word : String) (next : Option Char) : Except String Unit := do
  let characters := word.toList
  unless characters.head?.any Char.isDigit do return
  -- A letter outside ASCII before the digits: this is the end of a name.
  if before.toList.getLast?.any (·.val > 127) then return
  let fraction := before.endsWith "."
  let invalid := s!"`{word}` is not a number in Python"
  let radix := match characters with
    | '0' :: mark :: rest =>
        let rest := if rest.head? == some '_' then rest.tail else rest
        if mark == 'x' || mark == 'X' then some (rest, fun (c : Char) => c.isDigit || ('a' ≤ c.toLower && c.toLower ≤ 'f'))
        else if mark == 'o' || mark == 'O' then some (rest, fun (c : Char) => '0' ≤ c && c ≤ '7')
        else if mark == 'b' || mark == 'B' then some (rest, fun (c : Char) => c == '0' || c == '1')
        else none
    | _ => none
  if let some (rest, digit) := radix then
    unless !fraction && digits digit rest do throw invalid
    return
  let mantissa := characters.takeWhile fun c => c != 'e' && c != 'E'
  let exponent := characters.drop mantissa.length
  unless digits Char.isDigit mantissa do throw invalid
  unless exponent.isEmpty || digits Char.isDigit exponent.tail ||
      (exponent.length == 1 && (next == some '-' || next == some '+')) do throw invalid
  if exponent.isEmpty && !fraction && next != some '.' && !exponentSign before &&
      characters.head? == some '0' && characters.any (fun c => c != '0' && c != '_') then
    throw "Python has no decimal integer with leading zeros"

/-- Token spelling only: Python comments and booleans, single-quoted strings,
and decimal points without a digit on one side. No arithmetic or instruction is
simplified. -/
private def cleanLine (line : String) (reading : Reading) : Except String (String × Int) := do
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
      let whole := out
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
        let after := String.ofList (((chars.extract i chars.size).toList.dropWhile (· == ' ')).take 2)
        checkNumber out word (some ch)
        out:=out++cleanWord reading out word after nesting
      let numeric := digits Char.isDigit word.toList && !whole.endsWith "."
      if ch == '.' && numeric then
        let run := (chars.extract (i+1) chars.size).toList.takeWhile fun c => c.isAlphanum || c == '_'
        let sign := chars[i+1+run.length]?
        let exponent := (run.head? == some 'e' || run.head? == some 'E') &&
          (digits Char.isDigit run.tail || (run.length == 1 && (sign == some '-' || sign == some '+')))
        unless run.isEmpty || run.head!.isDigit || exponent do
          throw s!"`{word}.{String.ofList run}` is not a number in Python"
      -- `.5` is `0.5`.
      if ch=='.' && word.isEmpty && next.any Char.isDigit && !numeric &&
          !(out.toList.getLast?.any (fun c => c.isAlphanum || ['_',')',']','»','"'].contains c)) then
        out:=out.push '0'
      word:=""
      if ch=='#' then break
      if ch=='"' || ch=='\'' then
        quote:=some ch
        out:=out.push '"'
      else
        out:=out.push ch
        if (ch=='-' || ch=='/') && next==some '-' then out:=out.push ' '
        if ch=='.' && numeric && !(next.any Char.isDigit) then out:=out.push '0'
        if ['(','[','{'].contains ch then nesting:=nesting+1
        if [')',']','}'].contains ch then nesting:=nesting-1
      i:=i+1
  if quote.isSome then throw "multiline strings are unsupported in Triton bodies"
  checkNumber out word none
  let token := cleanWord reading out word "" nesting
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
    if !triple && a == '\n' then throw "a Python string in single quotes ends on its own line"
    if a == '\\' then
      match tail with
      | [] => throw "unterminated Python escape"
      | b :: rest =>
          if b == '\n' then return ← quoted q triple rest (b :: a :: raw) value
          let decoded ← match b with
            | 'n' => pure ['\n'] | 'r' => pure ['\r'] | 't' => pure ['\t']
            | '\\' => pure ['\\'] | '\'' => pure ['\''] | '"' => pure ['"']
            -- Any other backslash stands for itself, except in these codes.
            | _ => if b.isDigit || ['x','u','U','N','a','b','f','v'].contains b
                then throw "unsupported Python string escape" else pure [b, '\\']
          quoted q triple rest (b :: a :: raw) (decoded ++ value)
    else quoted q triple tail (a :: raw) (a :: value)

private def stringToken (q : Char) (tail : List Char) : Except String (List Char × List Char × String) :=
  match tail with
  | a :: b :: rest =>
      if a == q && b == q then quoted q Bool.true rest [q,q,q] []
      else quoted q Bool.false tail [q] []
  | _ => quoted q Bool.false tail [q] []

/-- A message and the place it is about, as `Line.left`. -/
private abbrev Located := Except (String × Nat)

private def emit (lines : Array Line) (indent : Nat × Nat) (text : String) (left : Nat)
    (joined : Bool) : Array Line :=
  let text := text.trimAscii.toString
  if text.isEmpty then lines
  else lines.push {indent := indent.1, characters := indent.2, text, left, joined}

/-- The text ends with an operand that `.name`, `(…)` or `[…]` can follow: a
name, a call, a subscript or a bracket. A keyword or a number is none. -/
private def endsOperand (text : String) : Bool :=
  let tail := text.toList.reverse
  let word := (tail.takeWhile fun c => c.isAlphanum || c == '_' || c.val > 127).reverse
  match tail.head? with
  | some ')' | some ']' => Bool.true
  | _ => word.head?.any (!·.isDigit) && !pythonKeywords.contains (String.ofList word)

/-- The next token is a name, after spaces, comments and continued lines. -/
private partial def nameFollows (inBrackets : Bool) (input : List Char) : Bool :=
  match input with
  | '\\' :: '\n' :: rest => nameFollows inBrackets rest
  | '#' :: rest => inBrackets && nameFollows inBrackets (rest.dropWhile (· != '\n'))
  | c :: rest =>
      if c == '\n' || c == '\r' then inBrackets && nameFollows inBrackets rest
      else if c.isWhitespace then nameFollows inBrackets rest
      else c.isAlpha || c == '_' || c.val > 127
  | [] => Bool.false

/-- An open bracket. -/
private structure Bracket where
  opening : Char
  /-- It follows an operand: a call or a subscript. -/
  trailer : Bool
  /-- It is in a Lean term `$(…)` that a pass wrote; its text stays as it is. -/
  lean : Bool
  commas : Nat := 0
  deriving Inhabited

/-- The text inside a bracket, without a trailing comma that has no meaning.
The one of `(n,)` makes the tuple and stays, as does the one of `x[n,]`. -/
private def closeBracket (bracket : Bracket) (text : String) : String := Id.run do
  let inner := text.trimAsciiEnd.toString
  if bracket.lean || bracket.opening == '{' || !inner.endsWith "," then return text
  let elements := (inner.dropEnd 1).toString
  -- `(,)` and `(a,,)` are errors, so nothing is dropped.
  if elements.trimAsciiEnd.toString.back?.any (['(','[',','].contains ·) then return text
  let plain := bracket.opening == (if bracket.trailer then '(' else '[')
  return if plain || bracket.commas > 1 then elements else inner

/-- The logical lines of a body. `indent` is the indentation of the line, once
with a tab up to the next multiple of 8 and once with a tab as one character. -/
private partial def pythonLogicalLines (input : List Char) (lines : Array Line := #[])
    (indent : Nat × Nat := (0, 0)) (text : String := "") (brackets : List Bracket := [])
    (atStart : Bool := Bool.true)
    (left : Nat := 0) (joined : Bool := Bool.false) : Located (Array Line) := do
  let fail {α : Type} (message : String) : Located α := throw (message, input.length)
  match input with
  | [] =>
      unless brackets.isEmpty do fail "unclosed delimiter in Python body"
      return emit lines indent text left joined
  | c :: tail =>
      let left := if text.trimAscii.isEmpty && !c.isWhitespace then input.length else left
      let lean := brackets.head?.any (·.lean)
      let inBrackets := !brackets.isEmpty
      -- Two characters that Lean would read as one token, or as a part of the
      -- name before them.
      let spaced (first second : String) :=
        pythonLogicalLines tail.tail! lines indent (text ++ first ++ second) brackets Bool.false left joined
      -- Python allows space around the `.` of a member and before the bracket of
      -- a call or a subscript; the grammar of the DSL has none there.
      let space (rest : List Char) :=
        let member := !lean && text.endsWith "." && endsOperand (text.dropEnd 1).toString && nameFollows inBrackets rest
        pythonLogicalLines rest lines indent (if member then text else text.push ' ') brackets Bool.false left joined
      let operand := text.trimAsciiEnd.toString
      if atStart && c == ' ' then
        pythonLogicalLines tail lines (indent.1 + 1, indent.2 + 1) text brackets Bool.true left joined
      else if atStart && c == '\t' then
        pythonLogicalLines tail lines ((indent.1 / 8 + 1) * 8, indent.2 + 1) text brackets Bool.true left joined
      else if c == ' ' || c == '\t' then space tail
      else if c == '#' then
        pythonLogicalLines (tail.dropWhile (· != '\n')) lines indent text brackets Bool.false left joined
      else if c == '"' || c == '\'' then
        let (_, rest, value) ← (stringToken c tail).mapError (·, input.length)
        pythonLogicalLines rest lines indent (text ++ (Json.str value).compress) brackets Bool.false left joined
      else if c == '\n' || c == '\r' then
        if brackets.isEmpty then pythonLogicalLines tail (emit lines indent text left joined)
        else space tail
      else if c == '\\' then
        match tail with
        | '\n' :: rest => space rest
        | _ => fail "unsupported backslash outside Python string"
      else if c == '-' && tail.head? == some '-' then
        -- Prevent Lean's line-comment lexer from swallowing Python x--y.
        spaced "- " "-"
      else if c == '!' && tail.head? == some '=' then spaced " !" "= "
      else if c == '<' && tail.head? == some '-' then spaced "< " "-"
      else if c == '.' && !lean && operand.length < text.length && endsOperand operand && nameFollows inBrackets tail then
        pythonLogicalLines tail lines indent (operand.push c) brackets Bool.false left joined
      else if ['(','[','{'].contains c then
        let trailer := c != '{' && endsOperand operand
        let text := if trailer && !lean then operand else text
        let bracket := {opening := c, trailer, lean := lean || operand.endsWith "$"}
        pythonLogicalLines tail lines indent (text.push c) (bracket :: brackets) Bool.false left joined
      else if [')',']','}'].contains c then
        let expected := if c == ')' then '(' else if c == ']' then '[' else '{'
        let some bracket := brackets.head? | fail "unbalanced Python delimiter"
        unless bracket.opening == expected do fail "unbalanced Python delimiter"
        pythonLogicalLines tail lines indent ((closeBracket bracket text).push c) brackets.tail! Bool.false left joined
      else if c == ',' && inBrackets then
        let bracket := brackets.head!
        pythonLogicalLines tail lines indent (text.push c) ({bracket with commas := bracket.commas + 1} :: brackets.tail!)
          Bool.false left joined
      else if c == '=' && [some 'o', some 'O'].contains tail.head? && (tail.drop 1).head? == some '[' then
        -- `=o[` and `=O[` are symbols of Mathlib.
        pythonLogicalLines tail lines indent (text ++ "= ") brackets Bool.false left joined
      else if c == '=' && brackets.isEmpty && tail.head? != some '=' &&
          text.back?.any (fun ch => ch.isAlphanum || ch == '_') then
        -- `mask=` is one token of the DSL; at this place `mask` is a name.
        pythonLogicalLines tail lines indent (text ++ " = ") brackets Bool.false left joined
      else if c == ';' && brackets.isEmpty then
        if text.trimAscii.isEmpty then fail "a statement is missing before `;`"
        pythonLogicalLines tail (emit lines indent text left joined) indent "" [] Bool.false left Bool.true
      else pythonLogicalLines tail lines indent (text.push c) brackets Bool.false left joined

/-- Python's rule for tabs: the order of the indentations is the same when a
tab counts up to the next multiple of 8 and when it counts as one character. -/
private def checkTabs (lines : Array Line) : Located Unit := do
  let mut outer : List Line := []
  for line in lines do
    if line.joined then continue
    outer := outer.dropWhile (·.indent > line.indent)
    if let some top := outer.head? then
      unless (if top.indent == line.indent then top.characters == line.characters
          else top.characters < line.characters) do
        throw ("inconsistent use of tabs and spaces in the indentation", line.left)
    if outer.head?.all (·.indent < line.indent) then outer := line :: outer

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

/-- The colon that ends the header of a compound statement: outside every
bracket and string. -/
private def headerColon? (text : String) : Option Nat := Id.run do
  let mut quoted := Bool.false
  let mut escaped := Bool.false
  let mut depth := 0
  let mut i := 0
  for ch in text.toList do
    if quoted then
      if escaped then escaped := Bool.false
      else if ch == '\\' then escaped := Bool.true
      else if ch == '"' then quoted := Bool.false
    else if ch == '"' then quoted := Bool.true
    else if ch == '(' || ch == '[' || ch == '{' then depth := depth + 1
    else if ch == ')' || ch == ']' || ch == '}' then depth := depth - 1
    else if ch == ':' && depth == 0 then return some i
    i := i + 1
  return none

/-- `if c: a = 1; b = 2` is a header with the suite `a = 1`, `b = 2`. -/
private def splitInlineSuites (lines : Array Line) : Array Line := Id.run do
  let mut out := #[]
  let mut suiteIndent : Option Nat := none
  for line in lines do
    if line.joined then
      out := out.push {line with indent := suiteIndent.getD line.indent}
      continue
    suiteIndent := none
    let compound := ["if ", "elif ", "else:", "else ", "for ", "while "].any (line.text.startsWith ·)
    let some colon := if compound then headerColon? line.text else none
      | out := out.push line
    let characters := line.text.toList
    let rest := String.ofList (characters.drop (colon + 1))
    let inner := rest.trimAscii.toString
    if inner.isEmpty then
      out := out.push line
      continue
    out := out.push {line with text := (String.ofList (characters.take colon)).trimAsciiEnd.toString ++ ":"}
    suiteIndent := some (line.indent + 1)
    out := out.push {line with indent := line.indent + 1, text := inner, left := line.left - (characters.length - inner.length)}
  return out

/-- The first word of a statement. -/
private def firstWord (text : String) : String :=
  String.ofList (text.toList.takeWhile fun c => c.isAlphanum || c == '_')

/-- `if(c):` and `else :` as `if (c):` and `else:`. -/
private def spaceHeader (text : String) : String :=
  let word := firstWord text
  let rest := (text.drop word.length).toString.trimAsciiStart.toString
  if ["if", "elif", "for", "while"].contains word then word ++ " " ++ rest
  else if word == "else" && rest.startsWith ":" then "else" ++ rest
  else text

/-- `(a, b) = …` or `[a, b] = …`: a bracket that closes just before the `=`. -/
private def bracketTarget (text : String) : Bool := Id.run do
  let mut depth := 0
  let mut closed := Bool.false
  let characters := text.toList
  for (ch, next) in characters.zip (characters.tail ++ [' ']) do
    if closed && !ch.isWhitespace then return ch == '=' && next != '='
    if ch == '(' || ch == '[' then depth := depth + 1
    else if ch == ')' || ch == ']' then
      depth := depth - 1
      closed := depth == 0
    else if depth == 0 && !closed then return Bool.false
  return Bool.false

/-- The statements of a body, inline suites not yet split. A string that is the
only statement of a suite is `pass`; any other string statement is dropped. -/
private def statementLines (source : String) (reading : Reading) : Located (Array Line) := do
  let lines ← pythonLogicalLines source.toList
  let mut normalized := #[]
  for i in [0:lines.size] do
    let line := lines[i]!
    if docstring line.text then
      let beside (other : Option Line) := other.any fun other => other.joined || other.indent == line.indent
      let alone := i > 0 && !beside lines[i-1]? && !beside lines[i+1]? && lines[i-1]!.text.endsWith ":"
      if alone then normalized := normalized.push {line with text := "pass"}
      continue
    let (text,_) ← (cleanLine line.text reading).mapError (·, line.left)
    let (text,_) := groupConditionals (spaceHeader text).toList.toArray 0 none Bool.false
    normalized := normalized.push {line with text}
  -- The indentation of a statement on the line of the opening brace is that of
  -- the next line.
  let onBraceLine := source.toList.takeWhile (· != '\n') |>.any (!·.isWhitespace)
  if onBraceLine then
    if let some first := normalized[0]? then
      if source.length - first.left < (source.toList.takeWhile (· != '\n')).length && !first.text.endsWith ":" then
        if let some next := normalized.find? (fun line => !line.joined && line.left < first.left) then
          normalized := normalized.map fun line =>
            if line.left == first.left || (line.joined && line.left > next.left) then {line with indent := next.indent, characters := next.characters} else line
  checkTabs normalized
  return normalized

private def logicalLines (source : String) (reading : Reading) : Located (Array Line) :=
  return splitInlineSuites (← statementLines source reading)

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

/-- A line of the normalized text and the statement it comes from (`Line.left`). -/
private abbrev Output := Array (String × Nat)

mutual
  private partial def suite (lines : Array Line) (start indent : Nat) : Located (Output × Nat) := do
    let mut out := #[]
    let mut index := start
    while index<lines.size do
      let line := lines[index]!
      if line.indent<indent then break
      if line.indent>indent then throw ("unexpected indentation in Triton body", line.left)
      if line.text=="else:" || line.text.startsWith "elif " then break
      let (text,next) ← statement lines index false
      out:=out++text
      index:=next
    return (out,index)

  private partial def statement (lines : Array Line) (index : Nat) (elifAllowed : Bool) : Located (Output × Nat) := do
    let line := lines[index]!
    let text := if elifAllowed && line.text.startsWith "elif " then "if "++(line.text.drop 5).toString else line.text
    if !text.endsWith ":" then return (#[(text,line.left)],index+1)
    unless text.startsWith "if " || text.startsWith "for " || text.startsWith "while " do
      throw ("unsupported compound statement in Triton body", line.left)
    let some child := lines[index+1]? | throw ("missing Triton suite", line.left)
    unless line.indent<child.indent do throw ("expected an indented Triton suite", child.left)
    let (inner,next) ← suite lines (index+1) child.indent
    let header := (text.dropEnd 1).toString
    let header ← if text.startsWith "while " then
        match ← (unwrapCondition (header.drop 6).toString).mapError (·, line.left) with
        | some tested => pure ("while " ++ tested)
        | none => pure header
      else pure header
    let mut out := #[(header++" {",line.left)]++inner
    let mut next := next
    let mut closing := "}"
    if text.startsWith "if " then
      if let some branch := lines[next]? then
        if branch.indent==line.indent then
          if branch.text.startsWith "elif " then
            let (body,after) ← statement lines next true
            out:=out.push ("} else {",branch.left)++body
            next:=after
          else if branch.text=="else:" then
            let some child := lines[next+1]? | throw ("missing else suite", branch.left)
            unless branch.indent<child.indent do throw ("expected an indented else suite", child.left)
            let (body,after) ← suite lines (next+1) child.indent
            out:=out.push ("} else {",branch.left)++body
            next:=after
    return (out.push (closing,line.left),next)
end

/-- The lines of a body with braces as the internal delimiter of a suite, each
with the statement it comes from. -/
private def normalizeLines (raw : String) (reading : Reading) : Located Output := do
  let lines ← logicalLines ((raw.drop 1).dropEnd 1).toString reading
  if lines.isEmpty then return #[]
  if !lines.any (fun line => line.text.endsWith ":") then
    return lines.map fun line => (line.text,line.left)
  let (body,after) ← suite lines 0 lines[0]!.indent
  unless after==lines.size do
    throw ("unmatched else/elif or inconsistent source indentation", lines[after]!.left)
  return body

private def compoundWords : List String := ["if", "elif", "else", "for", "while"]

/-- What is wrong with a statement that the DSL does not read, by its first
word. -/
def statementError (text : String) : String :=
  let text := String.ofList (text.toList.filter fun c => c != '«' && c != '»')
  let word := (text.takeWhile fun c => c.isAlphanum || c == '_').toString
  if ["break", "continue", "try", "raise", "match", "class", "def", "import", "from", "global", "nonlocal",
      "del", "async"].contains word then s!"Triton 3.7.1 does not support the `{word}` statement"
  else s!"the DSL does not support the statement `{text}`"

/-- The characters of `source` that the characters of the line `text`, made from
the statement at `start`, come from. The reader changes spaces, quotes and a few
marks of a statement; the rest stays in order. -/
private def align (text : String) (source : Array Char) (start : Nat) : Array Nat := Id.run do
  let mut out := #[]
  let mut at' := start
  let mut before := ' '
  for ch in text.toList do
    let here := fun (i : Nat) => source[i]? == some ch ||
      (ch == '"' && source[i]? == some '\'')
    if !ch.isWhitespace then
      let mut searching := !here at'
      while searching do
        match source[at']? with
        | some '#' =>
            while (source[at']?.any (· != '\n')) do at' := at' + 1
        | some c =>
            if c.isWhitespace || (c == '\\' && source[at'+1]? == some '\n') then at' := at' + 1
            else searching := Bool.false
        | none => searching := Bool.false
        if here at' then searching := Bool.false
      -- A trailing comma that the reader left out.
      if !here at' && source[at']? == some ',' then
        let mut after := at' + 1
        while source[after]?.any (fun c => c.isWhitespace || c == '#') do
          if source[after]? == some '#' then
            while source[after]?.any (· != '\n') do after := after + 1
          else after := after + 1
        if here after then at' := after
      -- The `0` of `.5` and of `1.`, which the reader wrote.
      let zero := ch == '0' && (source[at']? == some '.' || before == '.')
      unless here at' || zero || "«»(){}".toList.contains ch do
        -- `el` of `elif`.
        if let some skip := [1,2,3].find? fun k => here (at' + k) then at' := at' + skip
    -- A character the reader added stands where the next one is.
    for _ in [0:ch.utf8Size] do out := out.push at'
    if !ch.isWhitespace && here at' then at' := at' + 1
    before := ch
  return out

/-- A token of a line, and the byte of the line it starts at. -/
private structure Token where
  text : String
  start : Nat
  deriving Inhabited

private def Token.isWord (t : Token) : Bool :=
  t.text.front.isAlphanum || t.text.front == '_' || t.text.front == '«' || t.text.front.val > 127

/-- The words, the strings and the single marks of a line. -/
private def tokens (text : String) : Array Token := Id.run do
  let characters := text.toList.toArray
  let word (c : Char) := c.isAlphanum || c == '_' || c.val > 127
  let mut out := #[]
  let mut i := 0
  let mut start := 0
  while i < characters.size do
    let ch := characters[i]!
    let mut j := i + 1
    if word ch then
      while characters[j]?.any word do j := j + 1
    else if ch == '"' then
      while characters[j]?.any (· != '"') do
        j := if characters[j]! == '\\' then j + 2 else j + 1
      j := j + 1
    let token := String.ofList (characters.extract i j).toList
    unless ch.isWhitespace do out := out.push ⟨token, start⟩
    start := start + token.utf8ByteSize
    i := j
  return out

/-- The number of tokens of the target, for an assignment and for the header of
a `for` loop; 0 for another statement. -/
private def targetTokens (line : Array Token) : Nat := Id.run do
  let loop := line[0]?.any (·.text == "for")
  if !loop && line[0]?.any (fun t => ["if", "elif", "else", "while"].contains t.text) then return 0
  let mut depth := 0
  let mut annotation : Option Nat := none
  let mut target := 0
  for i in [0:line.size] do
    let mark (k : Nat) := (line[k]?.map Token.text).getD ""
    let adjacent (k : Nat) := line[k]!.start + 1 == (line[k+1]?.map Token.start).getD 0
    let text := mark i
    if ["(", "[", "{"].contains text then depth := depth + 1
    else if [")", "]", "}"].contains text then depth := depth - 1
    else if depth == 0 then
      if loop then
        if text == "in" then return i
      else if text == ":" && annotation.isNone then annotation := some i
      else if text == "=" && !(mark (i+1) == "=" && adjacent i) then
        let before := if i > 0 && adjacent (i-1) then mark (i-1) else ""
        let shift := i > 1 && adjacent (i-2) && mark (i-2) == before
        unless before == "=" || before == "!" || ((before == "<" || before == ">") && !shift) do
          target := annotation.getD i
          if annotation.isSome then return target
  return target

/-- What is wrong with the words and the target of a line, and the token it is
about. Lean's grammar reads a keyword of Python that Lean does not have as a
name. -/
private def lineError? (line : Array Token) : Option (String × Nat) := Id.run do
  let text (i : Nat) := (line[i]?.map Token.text).getD ""
  let keyword (i : Nat) := pythonKeywords.contains (text i)
  let constant (i : Nat) := ["None", "True", "False"].contains (text i)
  let operandEnd (i : Nat) := constant i || [")", "]", "}", "."].contains (text i) ||
    (line[i]?.any (fun t => t.isWord || t.text.front == '"') && !keyword i)
  let name (i : Nat) := some (s!"`{text i}` is a keyword of Python, not a name", i)
  let target := targetTokens line
  let first := if text 0 == "for" then 1 else 0
  for i in [first:target] do
    if keyword i then return name i
    if text i == "[" && (i == first || !operandEnd (i-1)) then
      return some ("Triton 3.7.1 assigns to no list of names; write `a, b = …`", i)
  for i in [0:line.size] do
    unless keyword i do continue
    let word := text i
    let equals := text (i+1) == "=" &&
      !(text (i+2) == "=" && line[i+2]!.start == line[i+1]!.start + 1)
    if equals || (i > 0 && text (i-1) == ".") then return name i
    if constant i || word == "not" then continue
    if ["lambda", "yield", "await"].contains word then
      return some (s!"`{word}` is a keyword of Python, not a name, and Triton 3.7.1 has no such expression", i)
    if i == 0 then
      if ["del", "global", "nonlocal", "import", "from", "raise", "try", "class", "async"].contains word then
        return some (s!"Triton 3.7.1 has no `{word}` statement", i)
      if ["as", "except", "finally"].contains word then return name i
    else
      let joins := ["and", "or", "in", "is", "if", "else", "for"].contains word
      unless (joins && operandEnd (i-1)) || (word == "in" && text (i-1) == "not") do return name i
  return none

/-- What Python's grammar asks of the lines of a body and the statement parser
of the DSL does not: Lean reads a line end as a space. -/
private def checkLayout (raw : String) : Located Unit := do
  let source := ((raw.drop 1).dropEnd 1).toString
  let lines ← statementLines source {python := Bool.true}
  let complete (text : String) (left : Nat) : Located Unit := do
    if let some first := text.toList.head? then
      unless first.isAlpha || first == '_' || first == '«' || first.val > 127 || bracketTarget text do
        throw ("a statement starts with a name; continue an expression inside brackets or after a backslash", left)
    if ["and", "or", "not", "in", "is"].contains (firstWord text) then
      throw ("a statement starts with a name; continue an expression inside brackets or after a backslash", left)
    if let some last := text.toList.getLast? then
      if "+-*/%|&^<>=.,~@!".toList.contains last ||
          [" and", " or", " not", " in", " is", " if", " else"].any (text.endsWith ·) then
        if last == ',' then throw ("a trailing comma ends this statement; write the tuple in parentheses", left)
        throw ("this statement is not complete; continue an expression inside brackets or after a backslash", left)
  for i in [0:lines.size] do
    let line := lines[i]!
    let compound := compoundWords.contains (firstWord line.text)
    let mut inline := !compound
    if compound then
      if line.joined then throw ("a compound statement starts on its own line", line.left)
      let some colon := headerColon? line.text | throw ("`:` is missing after this header", line.left)
      let rest := (line.text.drop (colon + 1)).toString.trimAscii.toString
      unless rest.isEmpty do
        inline := Bool.true
        if compoundWords.contains (firstWord rest) then
          throw ("a compound statement starts on its own line", line.left)
        complete rest line.left
    else complete line.text line.left
    if inline then
      if let some next := lines[i+1]? then
        if !next.joined && next.indent > line.indent then
          if line.text.endsWith ":" then throw (statementError line.text, line.left)
          throw ("unexpected indentation in Triton body", next.left)
  let lines := splitInlineSuites lines
  for line in lines do
    let words := tokens line.text
    if let some (message, i) := lineError? words then
      let characters := source.toList.toArray
      let places := align line.text characters (characters.size - line.left)
      throw (message, characters.size - places[words[i]!.start]?.getD (characters.size - line.left))
  if lines.isEmpty then return
  let (_,after) ← suite lines 0 lines[0]!.indent
  if let some line := lines[after]? then
    throw ("unmatched else/elif or inconsistent source indentation", line.left)

/-- Preserve the source statements and use braces solely as the internal DSL's
suite delimiter. -/
def normalize (raw : String) : Except String String := do
  let source := ((raw.drop 1).dropEnd 1).toString
  let startsSuite := fun (line : String) =>
    ["if ","for ","while ","elif ","else:"].any (fun introducer => line.startsWith introducer)
  let physical := (source.splitOn "\n").map (fun line => line.trimAscii.toString)
  let python := physical.any (fun line => startsSuite line && line.endsWith ":")
  -- A pass gives text that is already normalized, with ` {` at the end of a
  -- header; an author cannot write braces.
  if !python && physical.any (fun line => startsSuite line && line.contains '{' && !line.contains '#' &&
      (headerColon? line).isNone) then return source
  let lines ← (normalizeLines raw {}).mapError Prod.fst
  return String.intercalate "\n" (lines.toList.map Prod.fst)

/-- A body in the internal form, and for each line of it the place in `raw`
that each of its bytes comes from. `python` reads the words of a handwritten
body as Python does. -/
def normalizeWithPositions (environment : Environment) (raw : String) (python : Bool := Bool.true) :
    Except (String × String.Pos.Raw) (String × Array (Array String.Pos.Raw)) := do
  let characters := raw.toList.toArray
  let mut offsets : Array String.Pos.Raw := #[]
  let mut offset : String.Pos.Raw := ⟨0⟩
  for ch in characters do
    offsets := offsets.push offset
    offset := offset + ch
  -- `left` counts from a statement to the end of the text inside the braces.
  let index (left : Nat) := characters.size - 1 - left
  let place (i : Nat) := offsets[i]?.getD (offsets.back?.getD ⟨0⟩)
  let table := getTokenTable environment
  let token (word : String) := grammarWords.contains word || (table.find? word).isSome
  let lines ← (normalizeLines raw (if python then {python := Bool.true, token} else {})).mapError fun (message, left) =>
    (message, place (index left))
  let positions := lines.map fun (text,left) => (align text characters (index left)).map place
  return (String.intercalate "\n" (lines.toList.map Prod.fst), positions)

private def bodyFn (checked : Bool) : ParserFn := fun context state => Id.run do
  let start := state.pos
  if context.get start != '{' then return state.mkUnexpectedError "expected '{' before Triton body"
  let after := scan checked 1 none false false context (state.next context start)
  if after.hasError || !checked then return after
  let raw := String.Pos.Raw.extract context.inputString start after.pos
  match checkLayout raw with
  | .ok _ => return after
  | .error (message, left) =>
      let before := raw.toList.take (raw.length - 1 - left)
      let pos : String.Pos.Raw := ⟨before.foldl (fun n c => n + c.utf8Size) start.byteIdx⟩
      return after.mkUnexpectedErrorAt message pos

/-- A pasted body: a spelling Triton does not have is a parse error. -/
def body : Parser := {fn:=rawFn (bodyFn true) (trailingWs:=true)}

/-- The body of `triton { … }`, taken as it stands. Its elaborator reports a
spelling Triton does not have (`firstAbsent?`), so that the rest of the file
is still read. -/
def block : Parser := {fn:=rawFn (bodyFn false) (trailingWs:=true)}

/-- The first spelling in a body, braces included, that Triton source does not
have, with its message and its position in the text. -/
def firstAbsent? (environment : Environment) (text : String) : Option (String × String.Pos.Raw) :=
  let context := mkInputContext text "<body>"
  let state := (bodyFn true).run context {env := environment, options := {}} (getTokenTable environment)
    (mkParserState text)
  state.errorMsg.map fun error =>
    (if error.unexpected.isEmpty then toString error else error.unexpected, state.pos)

@[combinator_formatter body] def bodyFormatter : PrettyPrinter.Formatter :=
  PrettyPrinter.Formatter.visitAtom Name.anonymous
@[combinator_parenthesizer body] def bodyParenthesizer : PrettyPrinter.Parenthesizer :=
  PrettyPrinter.Parenthesizer.visitToken
attribute [run_parser_attribute_hooks] body
@[combinator_formatter block] def blockFormatter : PrettyPrinter.Formatter :=
  PrettyPrinter.Formatter.visitAtom Name.anonymous
@[combinator_parenthesizer block] def blockParenthesizer : PrettyPrinter.Parenthesizer :=
  PrettyPrinter.Parenthesizer.visitToken
attribute [run_parser_attribute_hooks] block

end VeriTile.Triton.DSL.RawSourceText
