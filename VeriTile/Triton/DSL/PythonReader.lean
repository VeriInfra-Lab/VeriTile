import VeriTile.Triton.DSL.Signatures

/-! One statement of a kernel body, read as Python.

`check` finds the text that is not a statement of Python or that Triton 3.7.1
has no meaning for, and says so at its place. `rewrite` writes the calls of a
statement in the one form that the grammar of the DSL has (`Signatures`):
arguments by position or by keyword, defaults, methods, `x.T` and the other
names of a function become one spelling. The rest of the text stays as it is
written.

A statement is one logical line (`RawSourceText`). A place is the number of a
character of that line. -/

namespace VeriTile.Triton.DSL.PythonReader
open Signatures (Function Meaning Piece Argument)

/-! ## Tokens -/

inductive TokenKind where
  | word | number | string | mark
  deriving BEq, Inhabited

structure Token where
  text : String
  kind : TokenKind
  start : Nat
  stop : Nat
  deriving Inhabited

/-- The name without the marks of a word that Lean reserves. -/
def Token.name (t : Token) : String := String.ofList (t.text.toList.filter fun c => c != '«' && c != '»')

/-- The operators of more than one character, longest first. -/
private def longMarks : List String :=
  ["**=", "//=", ">>=", "<<=", "...", "**", "//", "<<", ">>", "<=", ">=", "==", "!=", ":=", "->",
   "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "@="]

def tokens (text : String) : Array Token := Id.run do
  let chars := text.toList.toArray
  let inWord (c : Char) := c.isAlphanum || c == '_' || (c.val > 127 && c != '«' && c != '»')
  let mut out := #[]
  let mut i := 0
  while i < chars.size do
    let c := chars[i]!
    let mut j := i + 1
    let mut kind := TokenKind.mark
    if c.isWhitespace then
      i := j
      continue
    if c == '$' && chars[j]? == some '(' then
      -- A Lean term that a pass wrote.
      kind := .number
      let mut depth := 1
      j := j + 1
      while depth > 0 && j < chars.size do
        if chars[j]! == '(' then depth := depth + 1
        if chars[j]! == ')' then depth := depth - 1
        j := j + 1
    else if c.isDigit then
      kind := .number
      while chars[j]?.any inWord do j := j + 1
      let radix := c == '0' && chars[i+1]?.any fun mark => "xXoObB".toList.contains mark
      if !radix && chars[j]? == some '.' && !(chars[j+1]?.any fun c => c.isAlpha || c == '_' || c == '.') then
        j := j + 1
        while chars[j]?.any inWord do j := j + 1
      let last := chars[j-1]!
      if !radix && (last == 'e' || last == 'E') && (chars[j]? == some '-' || chars[j]? == some '+') then
        j := j + 1
        while chars[j]?.any inWord do j := j + 1
    else if inWord c then
      kind := .word
      while chars[j]?.any inWord do j := j + 1
    else if c == '«' then
      kind := .word
      while chars[j]?.any (· != '»') do j := j + 1
      j := j + 1
    else if c == '"' then
      kind := .string
      while chars[j]?.any (· != '"') do j := if chars[j]! == '\\' then j + 2 else j + 1
      j := j + 1
    else if let some mark := longMarks.find? fun mark =>
        String.ofList (chars.extract i (i + mark.length)).toList == mark then
      j := i + mark.length
    out := out.push {text := String.ofList (chars.extract i j).toList, kind, start := i, stop := min j chars.size}
    i := j
  return out

/-! ## Expressions -/

inductive Kind where
  /-- A name, a number, a string or a constant. -/
  | atom
  /-- A string with a prefix, `f"…"`. -/
  | prefixed
  /-- `(e)`. -/
  | group
  /-- `(a, b)`. -/
  | tuple
  /-- `[a, b]`. -/
  | list
  | unary (operator : String)
  | binary (operator : String)
  /-- `a if c else b`: the parts are `a`, `c`, `b`. -/
  | conditional
  /-- The parts are the function and the arguments. -/
  | call
  /-- `name=e` of a call. -/
  | keyword (name : String)
  /-- `*e` or `**e` of a call. -/
  | starred
  /-- `e[…]`: the parts are `e` and the entries of the index. -/
  | index
  /-- `:` or `a:b` of an index. -/
  | slice
  /-- `e.name`. -/
  | member (name : String)
  deriving BEq, Inhabited

/-- A part of a statement: its tokens are those from `first` up to `last`. -/
inductive Node where
  | mk (kind : Kind) (first last : Nat) (parts : Array Node)
  deriving Inhabited

def Node.kind : Node → Kind | .mk k .. => k
def Node.first : Node → Nat | .mk _ f .. => f
def Node.last : Node → Nat | .mk _ _ l _ => l
def Node.parts : Node → Array Node | .mk _ _ _ p => p

/-- A message and the text it is about: from the character `start` up to `stop`,
or from there on. -/
structure Failure where
  message : String
  start : Nat
  stop : Nat := start
  deriving Inhabited

private structure Line where
  tokens : Array Token
  /-- The number of characters. -/
  size : Nat

private abbrev P := ReaderT Line (StateT Nat (Except Failure))

private def token? (ahead : Nat := 0) : P (Option Token) := do
  return (← read).tokens[(← get) + ahead]?

private def peek (ahead : Nat := 0) : P String := do
  match ← token? ahead with
  | some t => return if t.kind == .string then "" else t.text
  | none => return ""

private def advance : P Unit := modify (· + 1)

/-- An error at the next token, or at the last one when none is left. -/
private def fail {α : Type} (message : String) : P α := do
  let line ← read
  let place := ((← token?).map (·.start)).getD ((line.tokens.back?.map (·.start)).getD 0)
  throw {message := message, start := place}

private def isKeyword (word : String) : Bool :=
  ["and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else",
   "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or",
   "pass", "raise", "return", "try", "while", "with", "yield"].contains word

private def isConstant (word : String) : Bool := ["None", "True", "False"].contains word

private def notName (word : String) : String := s!"`{word}` is a keyword of Python, not a name"

private def missing {α : Type} : P α := do
  match ← token? with
  | some t =>
      if t.kind == .word && ["lambda", "yield", "await"].contains t.text then
        fail s!"`{t.text}` is a keyword of Python, not a name, and Triton 3.7.1 has no such expression"
      if t.kind == .word && isKeyword t.text then fail (notName t.text)
      fail s!"an expression is missing before `{t.text}`"
  | none => fail "this statement is not complete: an expression is missing at its end"

private def expect (mark : String) (message : String) : P Unit := do
  unless (← peek) == mark do fail message
  advance

/-- The binary operators by how strongly they bind. -/
private def operators : Nat → List String
  | 1 => ["or"]
  | 2 => ["and"]
  | 5 => ["|"]
  | 6 => ["^"]
  | 7 => ["&"]
  | 8 => ["<<", ">>"]
  | 9 => ["+", "-"]
  | 10 => ["*", "/", "//", "%", "@"]
  | _ => []

private def comparisons : List String := ["<", "<=", ">", ">=", "==", "!=", "is", "in"]

mutual

private partial def expression : P Node := do
  let first ← get
  let value ← level 1
  unless (← peek) == "if" do return value
  advance
  let condition ← level 1
  expect "else" "a conditional expression needs `else`: `a if c else b`"
  let other ← expression
  return .mk .conditional first (← get) #[value, condition, other]

private partial def level (n : Nat) : P Node := do
  let first ← get
  if n == 3 then
    unless (← peek) == "not" do return ← level 4
    advance
    let value ← level 3
    return .mk (.unary "not") first (← get) #[value]
  if n == 4 then return ← comparison
  if n == 11 then
    let sign ← peek
    unless ["-", "+", "~"].contains sign do return ← power
    advance
    let value ← level 11
    return .mk (.unary sign) first (← get) #[value]
  let mut value ← level (n + 1)
  repeat
    let operator ← peek
    unless (operators n).contains operator do break
    if operator == "@" then fail "Triton 3.7.1 has no operator `@`; write `tl.dot(a, b)`"
    advance
    let other ← level (n + 1)
    value := .mk (.binary operator) first (← get) #[value, other]
  return value

private partial def comparison : P Node := do
  let first ← get
  let value ← level 5
  let operator? : P (Option (String × Nat)) := do
    let word ← peek
    if word == "not" && (← peek 1) == "in" then return some ("in", 2)
    if word == "is" && (← peek 1) == "not" then return some ("is not", 2)
    return if comparisons.contains word then some (word, 1) else none
  let some (operator, size) ← operator? | return value
  if operator == "in" then fail "Triton 3.7.1 has no operator `in`"
  for _ in [0:size] do advance
  let other ← level 5
  if (← operator?).isSome then
    fail "Triton 3.7.1 compares two values at a time; join the comparisons with `and`"
  return .mk (.binary operator) first (← get) #[value, other]

private partial def power : P Node := do
  let first ← get
  let value ← operand
  unless (← peek) == "**" do return value
  advance
  let exponent ← level 11
  return .mk (.binary "**") first (← get) #[value, exponent]

private partial def operand : P Node := do
  let first ← get
  let mut value ← atom
  repeat
    let mark ← peek
    if mark == "(" then
      advance
      let arguments ← sequence argument ")"
      value := .mk .call first (← get) (#[value] ++ arguments.1)
    else if mark == "[" then
      advance
      if (← peek) == "]" then missing
      let entries ← sequence entry "]"
      value := .mk .index first (← get) (#[value] ++ entries.1)
    else if mark == "." then
      advance
      let some name ← token? | fail "a name is missing after `.`"
      unless name.kind == .word do fail "a name is missing after `.`"
      if isKeyword name.text || isConstant name.text then fail (notName name.text)
      advance
      value := .mk (.member name.name) first (← get) #[value]
    else break
  return value

/-- The parts up to the closing bracket, and whether a comma stands last. -/
private partial def sequence (part : P Node) (closing : String) : P (Array Node × Bool) := do
  let mut out := #[]
  let mut comma := Bool.false
  repeat
    if (← peek) == closing then
      advance
      return (out, comma)
    if (← peek) == "for" then
      fail (if closing == "]" then "the DSL does not read a list written with `for`; write the elements"
        else "Triton 3.7.1 has no value written with `for` in parentheses; write the elements")
    out := out.push (← part)
    comma := (← peek) == ","
    if comma then advance
    else unless (← peek) == closing || (← peek) == "for" do
      match ← token? with
      | some t => fail s!"`,` or `{closing}` is missing before `{t.text}`"
      | none => fail s!"`{closing}` is missing"
  return (out, comma)

private partial def argument : P Node := do
  let first ← get
  if (← peek) == "*" || (← peek) == "**" then
    advance
    let value ← expression
    return .mk .starred first (← get) #[value]
  if let some name ← token? then
    if name.kind == .word && (← peek 1) == "=" then
      if isKeyword name.text || isConstant name.text then fail (notName name.text)
      advance
      advance
      let value ← expression
      return .mk (.keyword name.name) first (← get) #[value]
  expression

private partial def entry : P Node := do
  let first ← get
  let bound : P (Array Node) := do
    if [":", ",", "]"].contains (← peek) then return #[] else return #[← expression]
  let start ← bound
  unless (← peek) == ":" do
    let some value := start[0]? | missing
    return value
  advance
  let stop ← bound
  let mut parts := start ++ stop
  if (← peek) == ":" then
    advance
    parts := parts ++ (← bound)
  return .mk .slice first (← get) parts

private partial def atom : P Node := do
  let first ← get
  let some t ← token? | missing
  if t.kind == .mark then
    if t.text == "(" then
      advance
      let (parts, comma) ← sequence expression ")"
      let kind := if parts.size == 1 && !comma then Kind.group else .tuple
      return .mk kind first (← get) parts
    if t.text == "[" then
      advance
      let (parts, _) ← sequence expression "]"
      return .mk .list first (← get) parts
    if t.text == "{" then fail "Triton 3.7.1 has no dictionaries and no sets"
    if t.text == "*" then fail "`*` before a value stands only in the arguments of a call"
    unless t.text == "..." do missing
  if t.kind == .word && isKeyword t.text then missing
  advance
  let mut kind := Kind.atom
  if let some next ← token? then
    if next.kind == .string then
      if t.kind == .string then fail "Python joins two strings that stand side by side; write one string"
      if t.kind == .word && t.stop == next.start then
        if t.text != "f" && t.text != "F" then
          throw {message := s!"a string with the prefix `{t.text}` has no use in a kernel; write the string without it", start := t.start}
        advance
        kind := .prefixed
  return .mk kind first (← get) #[]

end

/-- Expressions with commas between them, and whether a comma stands last. -/
private partial def expressions (stops : List String) : P (Array Node × Bool) := do
  let mut out := #[← expression]
  repeat
    unless (← peek) == "," do return (out, Bool.false)
    advance
    if (← token?).isNone || stops.contains (← peek) then return (out, Bool.true)
    out := out.push (← expression)
  return (out, Bool.false)

/-! ## Statements -/

inductive StatementKind where
  | branch (word : String)
  | loop
  | word (word : String)
  | assertion
  | returned
  | assignment (operator : String)
  | annotation
  | expression
  deriving BEq, Inhabited

structure Statement where
  kind : StatementKind
  /-- What is assigned, or the index of a loop. -/
  targets : Array Node := #[]
  /-- The values: the condition, the iterator, the assigned values. -/
  values : Array Node := #[]
  deriving Inhabited

private def augmented : List String := ["+=", "-=", "*=", "/=", "//=", "%=", "&=", "|=", "^=", "<<=", ">>=", "**=", "@="]

/-- Two marks side by side that Python never has, and what is meant. -/
private def foreign : List (String × String × String) :=
  [("&", "&", "and"), ("|", "|", "or"), ("=", "<", "<="), ("=", ">", ">="), ("<", ">", "!="), ("==", "=", "==")]

private partial def target (node : Node) : P Unit := do
  let first := (← read).tokens[node.first]!
  let place := first.start
  match node.kind with
  | .atom =>
      if isConstant first.text then throw {message := notName first.text, start := place}
      unless first.kind == .word do throw {message := "an assignment needs a name before `=`", start := place}
  | .group | .tuple => node.parts.forM target
  | .index => throw {message := "Triton 3.7.1 assigns to no element of a tensor; write `tl.store(p, x)`", start := place}
  | .member _ => throw {message := "Triton 3.7.1 assigns to a name only", start := place}
  | .list => throw {message := "Triton 3.7.1 assigns to no list of names; write `a, b = …`", start := place}
  | _ => throw {message := "an assignment needs a name before `=`", start := place}

/-- One statement; `terminator` closes the header of a compound one. -/
private def statement (terminator : String) : P Statement := do
  let line ← read
  for (a, b) in line.tokens.toList.zip (line.tokens.toList.drop 1) do
    if a.kind == .mark && b.kind == .mark && a.stop == b.start then
      if let some (_, _, meant) := foreign.find? fun (x, y, _) => x == a.text && y == b.text then
        throw {message := s!"Python has no operator `{a.text}{b.text}`; write `{meant}`", start := a.start}
  let finish (s : Statement) : P Statement := do
    let some t ← token? | return s
    match t.text with
    | "=" => fail (match s.kind with
        | .assignment _ => "Triton 3.7.1 assigns to one target in a statement; write one assignment for each"
        | _ => "`=` is an assignment; write `==` to compare")
    | ")" | "]" | "}" => fail s!"`{t.text}` closes no bracket"
    | ":=" => fail "Triton source assigns with `=`, not `:=`"
    | text => fail s!"an operator or the end of the statement is missing before `{text}`"
  let close (s : Statement) : P Statement := do
    if (← peek) == terminator then advance
    finish s
  let word := ((← token?).map fun t => if t.kind == .word then t.text else "").getD ""
  if ["if", "elif", "while"].contains word then
    advance
    let condition ← expression
    return ← close {kind := .branch word, values := #[condition]}
  if word == "else" then
    advance
    if (← peek) == "if" then fail "Python writes `elif`, not `else if`"
    return ← close {kind := .branch word}
  if word == "for" then
    advance
    let (targets, _) ← expressionsBeforeIn
    for item in targets do target item
    expect "in" "`in` is missing in the header of this loop"
    let iterator ← expression
    return ← close {kind := .loop, targets, values := #[iterator]}
  if word == "pass" then
    advance
    return ← finish {kind := .word word}
  if word == "return" then
    advance
    if (← token?).isNone then return {kind := .returned}
    let (values, _) ← expressions []
    return ← finish {kind := .returned, values}
  if word == "assert" && (← peek 1) != "=" then
    advance
    let (values, _) ← expressions []
    return ← finish {kind := .assertion, values}
  let (items, _) ← expressions ["="]
  let next ← peek
  if next == ":" then
    advance
    let annotation ← expression
    unless (← peek) == "=" do
      if (← token?).isNone then fail "an annotation without a value has no meaning in a kernel; write `name: type = value`"
      return ← finish {kind := .annotation}
    advance
    let (values, _) ← expressions []
    return ← finish {kind := .annotation, targets := items, values := #[annotation] ++ values}
  if next == "=" || augmented.contains next then
    for item in items do target item
    if next == "@=" then fail "Triton 3.7.1 has no operator `@`; write `tl.dot(a, b)`"
    advance
    let (values, _) ← expressions ["="]
    return ← finish {kind := .assignment next, targets := items, values}
  finish {kind := .expression, values := items}
where
  /-- The index of a loop. `in` would be read as an operator after it. -/
  expressionsBeforeIn : P (Array Node × Bool) := do
    let mut out := #[← operand]
    repeat
      unless (← peek) == "," do break
      advance
      out := out.push (← operand)
    return (out, Bool.false)

private def readStatement (text terminator : String) : Except Failure (Array Token × Statement) := do
  let tokens := tokens text
  let (s, _) ← (statement terminator).run ⟨tokens, text.length⟩ |>.run 0
  return (tokens, s)

/-- The message for a line that starts a statement a kernel cannot have. -/
def unsupported? (text : String) : Option String := do
  let tokens := tokens text
  let first ← tokens[0]?
  let word := first.name
  if first.kind == .word then
    if isKeyword word && tokens[1]?.any (·.text == "=") then return notName word
    if ["def", "del", "global", "nonlocal", "import", "from", "raise", "try", "class", "async", "break",
        "continue"].contains word then
      return s!"Triton 3.7.1 has no `{word}` statement"
    if word == "with" then return "a kernel has no `with` statement"
    if ["as", "except", "finally"].contains word then return notName word
  let last ← tokens.back?
  guard (last.text == ":" && !["if", "elif", "else", "for", "while"].contains word)
  if word == "match" then "Triton 3.7.1 has no `match` statement"
  else if word == "elsif" || word == "elseif" then "Python writes `elif`"
  else s!"`{word}` starts no statement with a suite; a kernel has `if`, `for` and `while`"

/-- What is wrong with a statement, for every kernel and whatever its names
mean. A header ends with `:`. -/
def check (text : String) : Except Failure Unit := do
  let (tokens, s) ← readStatement text ":"
  if s.kind == .loop then
    let iterator := s.values[0]!
    let name := if iterator.kind == .call then
        let function := iterator.parts[0]!
        String.join ((tokens.extract function.first function.last).toList.map (·.name))
      else ""
    unless ["range", "tl.range", "tl.static_range", "triton.language.range", "triton.language.static_range"].contains name do
      throw {message := "Triton 3.7.1 loops over `range`, `tl.range` and `tl.static_range` only", start := tokens[iterator.first]!.start}
  return

/-! ## One spelling for each call -/

/-- Characters, each with the place it comes from. -/
abbrev Text := Array (Char × Nat)

def Text.toString (text : Text) : String := String.ofList (text.toList.map (·.1))

/-- What the names of a body are. -/
structure Names where
  /-- The names that the body assigns, and its run-time arguments. -/
  locals : List String := []
  /-- The names bound by `tl.make_tensor_descriptor`. -/
  descriptors : List String := []
  /-- The functions and constants that the call gives to the body. -/
  functions : List String := []
  /-- Whether `locals` has every argument. -/
  complete : Bool := Bool.true
  /-- The body is that of a `triton { … }`. A call has forms of its own. -/
  handwritten : Bool := Bool.false
  /-- The body is that of a helper function, which returns values. -/
  helper : Bool := Bool.false
  /-- A form of the call computes the powers `a ** b` of constexpr values. -/
  powers : Bool := Bool.false

private structure Context where
  names : Names
  chars : Text
  tokens : Array Token
  /-- A part that Python may skip: a branch of a conditional expression or the
  right side of `and` and `or`. -/
  guarded : Bool := Bool.false
  /-- No statement can stand before this one. -/
  repeated : Bool := Bool.false

/-- The statements to write before this one, and the number of new names. -/
private structure Progress where
  before : Array Text := #[]
  fresh : Nat := 0

private abbrev R := ReaderT Context (StateT Progress (Except Failure))

private def modules : List String := ["tl", "triton", "libdevice", "triton_helpers", "math"]

/-- `a.b.c` as its components. -/
private partial def path? (tokens : Array Token) (node : Node) : Option (List String) :=
  match node.kind with
  | .atom => match tokens[node.first]? with
      | some t => if t.kind == .word then some [t.name] else none
      | none => none
  | .member name => (path? tokens node.parts[0]!).map (· ++ [name])
  | _ => none

private def place (node : Node) : R Nat := return ((← read).tokens[node.first]?.map (·.start)).getD 0

private def reject {α : Type} (node : Node) (message : String) : R α := do
  let start ← place node
  throw {message, start, stop := ((← read).tokens[node.last - 1]?.map (·.stop)).getD start}

private def written (text : String) (place : Nat) : Text := (text.toList.map (·, place)).toArray

/-- The text of the tokens of `node`. -/
private def sourceText (node : Node) : R String := do
  let context ← read
  let some start := (context.tokens[node.first]?).map (·.start) | return ""
  let stop := ((context.tokens[node.last - 1]?).map (·.stop)).getD start
  return Text.toString (context.chars.extract start stop)

/-- The text of `node` with its places. -/
private def verbatim (node : Node) : R Text := do
  let context ← read
  let some start := (context.tokens[node.first]?).map (·.start) | return #[]
  return context.chars.extract start (((context.tokens[node.last - 1]?).map (·.stop)).getD start)

/-- The names that a part reads. -/
private partial def readNames (tokens : Array Token) (node : Node) : List String :=
  if node.kind == .atom then
    match tokens[node.first]? with
    | some t => if t.kind == .word then [t.name] else []
    | none => []
  else node.parts.toList.flatMap (readNames tokens)

private partial def hasCall (node : Node) : Bool := node.kind == .call || node.parts.any hasCall

/-- The calls in a part that read or update memory, in the order of the text,
with whether they update it. A tensor and a descriptor have such methods too. -/
partial def accesses (tokens : Array Token) (node : Node) : List (Node × Bool) :=
  let inside := node.parts.toList.flatMap (accesses tokens)
  let name? := if node.kind != .call then none else match node.parts[0]!.kind with
    | .member name => some name
    | _ => none
  match name? with
  | some name =>
      if name.startsWith "atomic_" || ["store", "scatter", "store_tensor_descriptor"].contains name then
        inside ++ [(node, Bool.true)]
      else if name == "load" || name == "load_tensor_descriptor" ||
          (name == "gather" && !["tl", "triton"].contains (((path? tokens node.parts[0]!).getD []).headD "")) then
        inside ++ [(node, Bool.false)]
      else inside
  | none => inside

/-- The value of arithmetic on integer literals. -/
private partial def integer? (tokens : Array Token) (node : Node) : Option Int := do
  match node.kind with
  | .atom =>
      let t ← tokens[node.first]?
      guard (t.kind == .number)
      return (← t.text.toNat? : Nat)
  | .group => integer? tokens (← node.parts[0]?)
  | .unary "-" => return -(← integer? tokens (← node.parts[0]?))
  | .unary "+" => integer? tokens (← node.parts[0]?)
  | .binary operator =>
      let a ← integer? tokens (← node.parts[0]?)
      let b ← integer? tokens (← node.parts[1]?)
      match operator with
      | "+" => return a + b
      | "-" => return a - b
      | "*" => return a * b
      | "//" => if b == 0 then none else return a.fdiv b
      | "%" => if b == 0 then none else return a.fmod b
      | _ => none
  | _ => none

/-- What a call gives, beside its text. -/
private structure Written where
  text : Text
  result : Signatures.Result := .value
  /-- The function is one of `Signatures`, so `result` is known. -/
  known : Bool := Bool.false
  /-- It has the argument `keep_dims`. -/
  keepsDims : Bool := Bool.false

/-- A message is an f-string only when it reads constants of the kernel: the
text of a message has no effect, and a variable has no value then. -/
private def message (node : Node) : R Text := do
  let context ← read
  let start := context.tokens[node.last - 1]!
  let text := context.chars.extract start.start start.stop
  if node.kind == .prefixed then
    let mut inside := Bool.false
    let mut word := ""
    for (c, _) in text.push ('"', 0) do
      if inside && (c.isAlphanum || c == '_') then word := word.push c
      else
        if context.names.locals.contains word then
          reject node s!"an f-string reads constants of the kernel only, and `{word}` is a variable"
        word := ""
        if c == '{' then inside := Bool.true
        if c == '}' then inside := Bool.false
  return text

private def isMessage (tokens : Array Token) (node : Node) : Bool :=
  node.kind == .prefixed || (node.kind == .atom && tokens[node.first]?.any (·.kind == .string))

/-- A name for the tuple that `call` gives, from a statement before this one.
The grammar has `keep_dims` where the two results get names of their own. -/
private def hold (place : Nat) (call : Written) : R Text := do
  let fresh := (← get).fresh
  let name (i : Nat) := written s!"__component_{fresh + i}" place
  let assign (target value : Text) : R Unit :=
    modify fun p => {p with fresh := p.fresh + 1, before := p.before.push (target ++ written " = " place ++ value)}
  unless call.keepsDims do
    assign (name 0) call.text
    return name 0
  let pair := name 1 ++ written ", " place ++ name 2
  assign pair call.text
  modify fun p => {p with fresh := p.fresh + 1}
  assign (name 0) pair
  return name 0

mutual

/-- The text of a part, with each part in it written by `render`. -/
private partial def inner (node : Node) (guarded : Nat → Bool := fun _ => Bool.false) : R Text := do
  let context ← read
  let mut out : Text := #[]
  let mut position := (context.tokens[node.first]?.map (·.start)).getD 0
  for i in [0:node.parts.size] do
    let part := node.parts[i]!
    let start := context.tokens[part.first]!.start
    out := out ++ context.chars.extract position start
    let text ← withReader (fun c => {c with guarded := c.guarded || guarded i}) (render part)
    out := out ++ text
    position := context.tokens[part.last - 1]!.stop
  return out ++ context.chars.extract position ((context.tokens[node.last - 1]?.map (·.stop)).getD position)

/-- A value in the form of the grammar. -/
private partial def render (node : Node) : R Text := do
  let context ← read
  match node.kind with
  | .call =>
      let call ← renderCall node
      match call.result with
      | .value => return call.text
      | .none => reject node s!"`{← sourceText node.parts[0]!}(…)` has no value"
      | .tuple _ => reject node s!"`{← sourceText node.parts[0]!}(…)` gives a tuple; choose a component, `(…)[0]`, or unpack it in an assignment"
  | .index =>
      let value := node.parts[0]!
      if let some part := node.parts[1]? then
        if node.parts.size == 2 && part.kind matches .binary _ && (path? context.tokens value).isSome then
          reject part "the DSL reads an index as a number or the name of a constexpr"
      unless value.kind == .call do return ← inner node
      let call ← renderCall value
      unless call.result matches .tuple _ do
        if call.known then
          if let some part := (node.parts.toList.drop 1).find? (integer? context.tokens · |>.isSome) then
            reject part "Triton 3.7.1 reads no element of a tensor by its number; an index is `:` or `None`"
        return ← inner node
      -- A component of a tuple: the tuple gets a name before the statement.
      let accesses := accesses context.tokens value
      if context.repeated || accesses.any (·.2) || (!accesses.isEmpty && context.guarded) then
        reject node "assign this tuple to a variable first and read its component there"
      let name ← hold (← place node) call
      let start := context.tokens[value.last - 1]!.stop
      let mut out := name
      let mut position := start
      for part in node.parts.toList.drop 1 do
        out := out ++ context.chars.extract position context.tokens[part.first]!.start ++ (← render part)
        position := context.tokens[part.last - 1]!.stop
      return out ++ context.chars.extract position context.tokens[node.last - 1]!.stop
  | .member "T" =>
      let value := node.parts[0]!
      if let some path := path? context.tokens value then
        unless context.names.locals.contains (path.headD "") do return ← verbatim node
      let place ← place node
      return written "tl.trans(" place ++ (← render value) ++ written ")" place
  | .member name =>
      if let some path := path? context.tokens node then
        if let .absent message := Signatures.meaning path "name" then
          unless path.length == 1 do reject node message
        -- `triton.language` is what a kernel calls `tl`.
        if let "triton" :: "language" :: rest := path then
          return written ("tl." ++ String.intercalate "." rest) (← place node)
        if path.length == 2 && path.head? == some "tl" && Signatures.absentConstants.contains name then
          reject node s!"tl.{name}: the DSL does not support this name"
        if path.length == 2 && path.head? == some "math" && !context.names.locals.contains "math" then
          reject node s!"the DSL does not read Python's `math.{name}` here; write the number, or a `let` with it before the block"
        if path.length == 2 && context.names.locals.contains (path.headD "") && Signatures.tensorMethods.contains name then
          reject node s!"`{← sourceText node}` is a method; call it"
        return ← verbatim node
      if node.parts[0]!.kind matches .call | .group | .index then
        if Signatures.tensorMethods.contains name then reject node s!"`.{name}` is a method; call it"
        unless Signatures.isTensorMember name do reject node s!"a tensor of Triton 3.7.1 has no `{name}`"
      inner node
  | .unary "+" =>
      -- Python leaves out the sign of a number; a tensor has no such operator.
      let value := node.parts[0]!
      if hasCall value || (readNames context.tokens value).any (context.names.locals.contains ·) then
        reject node "a tensor of Triton 3.7.1 has no unary `+`"
      render value
  | .conditional => inner node fun i => i != 1
  | .binary "**" =>
      if (readNames context.tokens node).any (context.names.locals.contains ·) then
        reject node "a tensor of Triton 3.7.1 has no operator `**`; write the product"
      if context.names.handwritten || !context.names.powers then
        reject node "the DSL does not read `**`; write the number, or a `let` with the power before the block"
      inner node
  | .binary "is" | .binary "is not" =>
      let other := node.parts[1]!
      unless other.kind == .atom && context.tokens[other.first]?.any (·.text == "None") do
        reject other "the DSL reads `is` before `None` only; write `==`"
      inner node
  | .binary "and" | .binary "or" => inner node fun i => i == 1
  | .atom =>
      let word := ((path? context.tokens node).getD []).headD ""
      if !context.names.locals.contains word && !context.names.functions.contains word then
        if word == "tl" || word == "triton" then reject node s!"`{word}` is a module, and a value is needed here"
        if Signatures.typeNames.contains word then reject node s!"`{word}` is not defined; write `tl.{word}`"
      inner node
  | .prefixed => reject node "a string is read as the message of a call only"
  | .starred => reject node "the DSL does not read `*` before an argument; write the arguments"
  | _ => inner node

/-- The arguments of a call for `Signatures.bind`. -/
private partial def callArguments (nodes : Array Node) : R (List (Argument Text)) :=
  nodes.toList.mapM fun node => do
    let context ← read
    let (keyword, value) := match node.kind with
      | .keyword name => (some name, node.parts[0]!)
      | _ => (none, node)
    if isMessage context.tokens value then
      let text ← message value
      return {keyword, value := text, text := text.toString}
    let text ← render value
    let elements ← if value.kind == .tuple || value.kind == .list then some <$> value.parts.toList.mapM render
      else pure none
    let grouped ← if value.kind == .group then some <$> render value.parts[0]! else pure none
    let accesses := accesses context.tokens value
    return {keyword, value := text, text := text.toString.trimAscii.toString, elements, grouped
            loads := accesses.any (!·.2), updates := accesses.any (·.2), integer := integer? context.tokens value}

/-- `tl.expand_dims(x, (a, b))` as one call for each axis, in Triton's order.
The axes count in the result, so a negative axis moves by the axes that are
still to come. `none` when the
axis is not a list. -/
private partial def expandedAxes? (node : Node) (arguments : List (Argument Text)) :
    R (Option (List (Argument Text) × List Int)) := do
  let context ← read
  let isAxis (i : Nat) (argument : Argument Text) : Bool :=
    argument.keyword == some "axis" || (argument.keyword.isNone && i == 1)
  let some (axis, _) := arguments.zipIdx.find? fun (argument, i) => isAxis i argument | return none
  let axisNode := (node.parts.toList.drop 1).find? fun part =>
    let part := match part.kind with
      | .keyword _ => part.parts[0]!
      | _ => part
    (part.kind == .tuple || part.kind == .list) && part.parts.size == (axis.elements.getD []).length
  let some part := axisNode | return none
  let part := match part.kind with
    | .keyword _ => part.parts[0]!
    | _ => part
  if part.parts.isEmpty then return none
  let some axes := part.parts.toList.mapM (integer? context.tokens) |
    reject part "tl.expand_dims: the DSL reads several axes as numbers; write a call for each axis"
  let axes := axes.toArray.qsort (· < ·) |>.toList
  if axes.eraseDups.length != axes.length then reject part "tl.expand_dims: an axis stands here twice"
  if axes.any (· < 0) && axes.any (· ≥ 0) then
    reject part "tl.expand_dims: the DSL reads several axes that are all negative or all nonnegative; write a call for each axis"
  let axes := axes.zipIdx.map fun (axis, i) => if axis < 0 then axis + axes.length - i - 1 else axis
  let first :: more := axes | return none
  let place ← place part
  let changed := arguments.zipIdx.map fun (argument, i) =>
    if isAxis i argument then
      {argument with value := written (toString first) place, text := toString first, elements := none, integer := some first}
    else argument
  return some (changed, more)

/-- `head(…)` with the arguments in the form of the grammar. -/
private partial def written? (node : Node) (shown : String) (head : Text) (function : Function)
    (arguments : List (Argument Text)) (receiver : Bool := Bool.false) : R Written := do
  let start ← place node
  if function.name == "expand_dims" then
    if let some (arguments, more) ← expandedAxes? node arguments then
      let first ← written? node shown head function arguments receiver
      return more.foldl (init := first) fun out axis =>
        {out with text := head ++ written "(" start ++ out.text ++ written s!", {axis})" start}
  match Signatures.bind shown function arguments receiver with
  | .error (message, index?) =>
      -- The first argument of a method call is not one of the arguments written.
      let nodes := if receiver then #[node] ++ node.parts.toList.drop 1 else (node.parts.toList.drop 1).toArray
      reject ((index?.bind (nodes[·]?)).getD node) message
  | .ok pieces =>
      let mut out := head ++ written "(" start
      for piece in pieces do
        let last := (out.back?.map (·.2)).getD start
        out := out ++ (match piece with
          | .text value => written value last
          -- `=~` would be one token.
          | .argument value =>
              if out.back?.any (·.1 == '=') && value[0]?.any (·.1 == '~') then written " " last ++ value else value)
      let has (option : String) := pieces.any fun
        | .text value => value == option
        | _ => Bool.false
      let stop := (← read).tokens[node.last - 1]!.start
      return {text := out ++ written ")" stop, result := if has "return_indices=" then .tuple 2 else function.result
              known := Bool.true, keepsDims := has "keep_dims="}

private partial def renderCall (node : Node) : R Written := do
  let context ← read
  let function := node.parts[0]!
  let nodes := node.parts.extract 1 node.parts.size
  let start ← place node
  let shown := (← sourceText function)
  let path := (path? context.tokens function).getD []
  if context.names.functions.contains (String.intercalate "." path) then return {text := ← inner node}
  if modules.contains (path.headD "") || path.length == 1 then
    match Signatures.meaning path with
    | .function head f => return ← written? node shown (written head start) f (← callArguments nodes)
    | .absent message => reject function message
    | .other =>
        if path.getLast? == some "inline_asm_elementwise" && !context.names.handwritten then return {text := ← inner node}
        if ["static_assert", "static_print", "device_print"].contains (path.getLast?.getD "") then
          return ← printed node (path.getLast?.getD "")
        reject function (if path.getLast? == some "inline_asm_elementwise" then
          s!"{shown}: the DSL reads this function only for `add.u32`, in the body of `with_triton_signature` or `with_triton_call`"
          else s!"{shown}: the DSL does not support this function")
    | .unknown => pure ()
    if path == ["print"] then return ← printed node "device_print"
    if path == ["min"] || path == ["max"] then
      if nodes.any fun node => node.kind matches .keyword _ then
        reject node s!"`{shown}` is read without keyword arguments; write `tl.{shown}imum`"
      let values ← nodes.toList.mapM render
      let first :: second :: more := values | reject node s!"`{shown}` takes two values or more"
      let join (a b : Text) := written (shown ++ "(") start ++ a ++ written ", " ((a.back?.map (·.2)).getD start) ++ b ++
        written ")" ((b.back?.map (·.2)).getD start)
      return {text := more.foldl join (join first second)}
    if [["isinstance"], ["getattr"], ["hasattr"]].contains path then reject function s!"the DSL does not support `{shown}`"
    if path == ["len"] then
      let some value := nodes[0]? | reject node "`len` takes one argument"
      if nodes.size == 1 then
        if value.kind == .tuple || value.kind == .list then return {text := written (toString value.parts.size) start}
        if let some (name :: rest) := (path? context.tokens value).map List.reverse then
          if name == "shape" && !rest.isEmpty then
            return {text := written "tl.__rank(" start ++ (← render value.parts[0]!) ++ written ")" start}
      reject node "`len` is read for the shape of a variable, `len(x.shape)`, and for a tuple"
    return {text := ← inner node}
  let .member name := function.kind | return {text := ← inner node}
  let value := function.parts[0]!
  -- `X.dtype.element_ty.is_int()` asks for the type of an element, no tensor.
  if value.kind == .member "dtype" || value.kind == .member "element_ty" then return {text := ← inner node}
  let owner := path.dropLast
  let owned := owner.isEmpty || context.names.locals.contains (owner.headD "")
  if owner == ["math"] && !owned then
    reject function s!"the DSL does not read Python's `{shown}` here; write the number, or a `let` with it before the block"
  if owner.length == 1 && context.names.descriptors.contains (owner.headD "") then
    let some method := Signatures.descriptorMethods.find? (·.name == name) |
      reject function s!"{shown}: a tensor descriptor has no method `{name}`; it has `load` and `gather` as values, \
        and `store`, `scatter` and `atomic_add`, `atomic_min`, `atomic_max`, `atomic_and`, `atomic_or`, `atomic_xor` \
        as statements"
    return ← written? node shown (written shown start) method (← callArguments nodes)
  if name == "to" then
    let receiver ← render value
    let stop := context.tokens[function.last - 1]!.start
    return ← written? node "x.to" (receiver ++ written ".to" stop) Signatures.conversion (← callArguments nodes)
  unless owned do
    if context.names.complete then
      reject function s!"{shown}: `{owner.headD ""}` is no variable of this kernel; a kernel calls the functions of `tl` \
        and of `libdevice`, and the methods of its variables"
    return {text := ← inner node}
  match Signatures.method name with
  | .error message => reject function message
  | .ok f =>
      let receiver ← render value
      let arguments := {value := receiver, text := receiver.toString} :: (← callArguments nodes)
      written? node s!"tensor method .{name}" (written s!"tl.{name}" start) f arguments (receiver := Bool.true)

/-- `tl.device_print`, `print`, `tl.static_print` and `tl.static_assert`. -/
private partial def printed (node : Node) (name : String) : R Written := do
  let context ← read
  let start ← place node
  let nodes := node.parts.extract 1 node.parts.size
  let head := written s!"tl.{name}(" start
  let close (text : Text) : Written := {text := head ++ text ++ written ")" start, result := .none}
  let keyword (node : Node) : Option String := match node.kind with
    | .keyword name => some name
    | _ => none
  if name == "static_print" then
    -- It prints while the kernel is compiled.
    for node in nodes do
      unless isMessage context.tokens node || (keyword node).isSome do discard <| render node
    return close (written "\"\"" start)
  if name == "static_assert" then
    if nodes.isEmpty || nodes.size > 2 || nodes.any fun node => (keyword node).isSome then
      reject node "tl.static_assert takes a condition and a message, by position"
    let condition ← render nodes[0]!
    let some text := nodes[1]? | return close condition
    unless isMessage context.tokens text do reject text "tl.static_assert: the message is a string"
    return close (condition ++ written ", " start ++ (← message text))
  -- The first argument is the message, `hex` a keyword argument.
  let some first := nodes.find? fun node => keyword node == some "prefix" || (keyword node).isNone |
    reject node s!"tl.{name}: missing a required argument: 'prefix'"
  let text := if (keyword first).isSome then first.parts[0]! else first
  unless isMessage context.tokens text do reject first s!"tl.{name}: the first argument is a string"
  let mut out ← message text
  for node in nodes do
    if node.first == first.first then continue
    match keyword node with
    | none => out := out ++ written ", " start ++ (← render node)
    | some "hex" => out := out ++ written ", hex=" start ++ (← render node.parts[0]!)
    | some other => reject node s!"tl.{name}: got an unexpected keyword argument '{other}'"
  return close out

end

/-- Whether a part is a number, a string or `None`. -/
private partial def literal (tokens : Array Token) (node : Node) : Bool :=
  match node.kind with
  | .atom => tokens[node.first]?.any fun t => t.kind != .word || ["None", "True", "False"].contains t.text
  | _ => !hasCall node && !node.parts.isEmpty && node.parts.all (literal tokens)

/-- The range of a loop, with a start when it has a step. -/
private def renderIterator (node : Node) : R Text := do
  let context ← read
  let some path := path? context.tokens node.parts[0]! | inner node
  let nodes := node.parts.extract 1 node.parts.size
  let start ← place node
  if path == ["range"] then
    if let some extra := nodes.find? fun node => node.kind matches .keyword _ then
      reject extra "`range` takes its arguments by position; Triton 3.7.1 ignores a keyword argument here"
    if nodes.isEmpty || nodes.size > 3 then reject node "`range` takes one, two or three arguments"
    return ← inner node
  let name := "tl." ++ path.getLast?.getD ""
  let some function := Signatures.iterators.find? (·.name == name) | inner node
  let arguments ← callArguments nodes
  let steps := arguments.any (·.keyword == some "step") && !arguments.any (·.keyword == some "arg2") &&
    (arguments.filter (·.keyword.isNone)).length < 2
  let arguments := if steps then
      -- One bound and a step: the bound is the end.
      ({keyword := some "arg1", value := written "0" start, text := "0"} : Argument Text) ::
        arguments.map fun a => if a.keyword.isNone || a.keyword == some "arg1" then {a with keyword := some "arg2"} else a
    else arguments
  return (← written? node name (written name start) function arguments).text

/-- The condition that a `while` tests. Of `tl.condition(c, disable_licm)` it is
`c`: the second argument only sets a compiler attribute (`visit_While`). -/
private partial def whileCondition (node : Node) : R Node := do
  let context ← read
  if node.kind == .group then
    let inside ← whileCondition node.parts[0]!
    return if inside.first == node.parts[0]!.first then node else inside
  unless node.kind == .call do return node
  let path := (path? context.tokens node.parts[0]!).getD []
  unless path == ["tl", "condition"] || path == ["triton", "language", "condition"] do return node
  let mut tested : Option Node := none
  let mut second := Bool.false
  for argument in node.parts.toList.drop 1 do
    match argument.kind with
    | .keyword "arg1" =>
        if tested.isSome then reject argument "tl.condition: the condition is given twice"
        tested := argument.parts[0]!
    | .keyword "disable_licm" =>
        if second then reject argument "tl.condition takes a condition and disable_licm"
        second := Bool.true
    | .keyword name => reject argument s!"tl.condition: got an unexpected keyword argument '{name}'"
    | _ =>
        if tested.isNone then tested := argument
        else if second then reject argument "tl.condition takes a condition and disable_licm"
        else second := Bool.true
  let some condition := tested | reject node "tl.condition: the condition is missing"
  return condition

private def renderStatement (s : Statement) : R Text := do
  let context ← read
  let whole : Node := .mk .atom 0 context.tokens.size (s.targets ++ s.values)
  match s.kind with
  | .loop =>
      let some target := s.targets[0]? | inner whole
      let index := if s.targets.size == 1 && target.kind == .group then target.parts[0]! else target
      let iterator := s.values[0]!
      let header := context.chars.extract 0 context.tokens[target.first]!.start
      let targets ← if s.targets.size == 1 then inner index else inner (.mk .atom target.first s.targets.back!.last s.targets)
      let between := context.chars.extract context.tokens[s.targets.back!.last - 1]!.stop context.tokens[iterator.first]!.start
      return header ++ targets ++ between ++ (← renderIterator iterator) ++
        context.chars.extract context.tokens[iterator.last - 1]!.stop context.chars.size
  | .returned =>
      if context.names.helper then return ← inner whole
      let some value := s.values[0]? | inner whole
      unless s.values.all (literal context.tokens) do reject value "a kernel returns no value"
      return written "return" 0
  | .assertion =>
      let some text := s.values[1]? | inner whole
      unless s.values.size == 2 && isMessage context.tokens text do reject text "the message of `assert` is a string"
      let condition := s.values[0]!
      return context.chars.extract 0 context.tokens[condition.first]!.start ++ (← render condition) ++
        written ", " context.tokens[condition.last - 1]!.start ++ (← message text)
  | .expression =>
      let some value := s.values[0]? | inner whole
      unless s.values.size == 1 && value.kind == .call do return ← inner whole
      let call ← renderCall value
      if call.result matches .tuple _ then
        return written s!"__unused_tuple = " 0 ++ call.text
      return call.text
  | .assignment "=" =>
      let some value := s.values[0]? | inner whole
      unless s.values.size == 1 do return ← inner whole
      let start := context.chars.extract 0 context.tokens[value.first]!.start
      if value.kind == .call then
        let call ← renderCall value
        if call.result == .none then
          -- The call gives `None`, and the kernel has no use of such a name.
          unless s.targets.size == 1 do reject value s!"`{← sourceText value.parts[0]!}(…)` has no value to unpack"
          return call.text
        if call.keepsDims && call.result matches .tuple _ then
          if s.targets.size == 1 && s.targets[0]!.kind matches .atom | .group then
            return start ++ (← hold (← place value) call)
        return start ++ call.text
      if s.targets.size == 1 && s.targets[0]!.kind matches .atom | .group then
        if let some (name :: rest) := (path? context.tokens value).map List.reverse then
          if !rest.isEmpty && context.names.locals.contains (String.intercalate "." rest.reverse) then
            let text ← sourceText value
            if name == "shape" then
              reject value s!"the DSL reads a shape one dimension at a time, `{text}[0]`, or unpacked, `a, b = {text}`"
            if name == "dtype" then
              reject value s!"the DSL reads `{text}` as the type of a conversion, `x.to({text})`, not as a value"
      if value.kind matches .tuple | .list then
        if value.parts.isEmpty then reject value "the DSL has no empty tuple"
        if let some part := value.parts.find? (·.kind matches .tuple | .list) then
          reject part "the DSL has no tuple in a tuple; assign the inner values to variables"
      if value.kind == .list && s.targets.size == 1 then
        -- A list of values is a tuple.
        let parts ← value.parts.toList.mapM render
        let place ← place value
        let comma := if parts.length == 1 then written "," place else #[]
        return start ++ written "(" place ++ (parts.intersperse (written ", " place)).toArray.flatten ++ comma ++ written ")" place
      inner whole
  | .branch "while" =>
      let tested ← whileCondition s.values[0]!
      let start := context.tokens[s.values[0]!.first]!.start
      let stop := context.tokens[s.values[0]!.last - 1]!.stop
      return context.chars.extract 0 start ++ (← render tested) ++ context.chars.extract stop context.chars.size
  | .word _ | .branch _ | .assignment _ | .annotation => inner whole

/-- Whether a line is a call, whose text may start with a bracket. -/
def isCall (text : String) : Bool :=
  match readStatement text ":" with
  | .ok (_, s) => s.kind == .expression && s.values.size == 1 && s.values[0]!.kind == .call
  | .error _ => Bool.false

/-- The names that a line assigns, and those that it binds to a tensor
descriptor. A header ends with `{`. -/
def assigned (text : String) : Names := Id.run do
  let .ok (tokens, s) := readStatement text "{" | return {}
  let names := s.targets.toList.flatMap fun node =>
    if node.kind matches .atom | .group | .tuple then readNames tokens node else []
  let descriptor := s.values[0]?.any fun value => value.kind == .call &&
    ((path? tokens value.parts[0]!).bind List.getLast?) == some "make_tensor_descriptor"
  return {locals := names, descriptors := if descriptor then names else []}

/-- A line of the normalized text in the form of the grammar: the statements to
write before it, and the line. `fresh` counts the names made so far. -/
def rewrite (names : Names) (fresh : Nat) (text : String) : Except Failure (Array Text × Nat) := do
  if text.startsWith "}" then return (#[(text.toList.zip (List.range text.length)).toArray], fresh)
  let (tokens, s) ← readStatement text "{"
  let chars : Text := (text.toList.zip (List.range text.length)).toArray
  let context : Context := {names, chars, tokens, repeated := s.kind == .branch "while"}
  let (out, progress) ← ((renderStatement s).run context).run {fresh}
  return (progress.before.push out, progress.fresh)

end VeriTile.Triton.DSL.PythonReader
