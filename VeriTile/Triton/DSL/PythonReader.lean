import VeriTile.Triton.DSL.Signatures

/-! One statement of a kernel body, read as Python.

`check` finds the text that is not a statement of Python or that Triton 3.7.1
has no meaning for, and says so at its place. `rewrite` writes the calls of a
statement in the one form that the grammar of the DSL has (`Signatures`):
arguments by position or by keyword, defaults, methods, `x.T` and the other
names of a function become one spelling. The rest of the text stays as it is
written.

A statement of the grammar updates memory once, and its arguments stand in the
order of the grammar. Before `rewrite` moves an argument, it takes the memory
calls out of a statement for which this order matters (`inOrder?`).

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
  /-- The names of `locals` that stand for a value which is known when the kernel
  is compiled: `n: tl.constexpr = …` and the index of `tl.static_range`. -/
  constants : List String := []
  /-- The names of `locals` that may be either: the parameters of a helper. -/
  undecided : List String := []
  /-- The names bound by `tl.make_tensor_descriptor`. -/
  descriptors : List String := []
  /-- The functions and constants that the call gives to the body. -/
  functions : List String := []
  /-- Whether `locals` has every argument. -/
  complete : Bool := Bool.true
  /-- Whether Lean knows a name that is not in `locals`. -/
  defined : String → Bool := fun _ => Bool.true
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
  /-- The branches that the statement stands in: a conditional expression, by
  its first token, and the value of its condition. -/
  chosen : List (Nat × Bool) := []

/-- The numbers of the new names of a body. -/
structure Fresh where
  /-- The names of the parts of a tuple. -/
  components : Nat := 0
  /-- The names of the results of memory calls. -/
  values : Nat := 0

/-- The statements to write before this one, and the numbers of new names. -/
private structure Progress where
  before : Array Text := #[]
  fresh : Fresh := {}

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

/-- The functions of `triton.language` that only print or test. -/
private def printing : List String := ["static_assert", "static_print", "device_print", "device_assert"]

private partial def hasCall (node : Node) : Bool := node.kind == .call || node.parts.any hasCall

/-- The calls that write memory and give no value. -/
private def stores : List String := ["store", "scatter", "store_tensor_descriptor"]

/-- Whether `node` is a call that updates memory (`true`) or reads it
(`false`). A pointer, a tensor and a descriptor have such methods too. -/
private def access? (tokens : Array Token) (node : Node) : Option Bool := do
  guard (node.kind == .call)
  let function ← node.parts[0]?
  let .member name := function.kind | none
  if name.startsWith "atomic_" || stores.contains name then return Bool.true
  guard (name == "load" || name == "load_tensor_descriptor" ||
    (name == "gather" && !["tl", "triton"].contains (((path? tokens function).getD []).headD "")))
  return Bool.false

/-- Whether a part has a call for which `property` holds. -/
private partial def contains (property : Node → Bool) (node : Node) : Bool :=
  property node || node.parts.any (contains property)

private def reads (tokens : Array Token) : Node → Bool := contains fun node => (access? tokens node).isSome

private def updates (tokens : Array Token) : Node → Bool := contains fun node => access? tokens node == some Bool.true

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

/-- The functions that update memory in place: the mask of one is used as it
stands (`atom_red_typechecking_impl`). -/
private def atomics : List String :=
  ["add", "max", "min", "and", "or", "xor", "xchg"].map ("atomic_" ++ ·)

/-- What a call gives, beside its text. -/
private structure Written where
  text : Text
  result : Signatures.Result := .value
  /-- The function is one of `Signatures`, so `result` is known. -/
  known : Bool := Bool.false
  /-- It has the argument `keep_dims`. -/
  keepsDims : Bool := Bool.false

/-- Whether a value is known when the kernel is compiled (`constexpr`); `none`
when the call of a helper decides it. -/
private partial def isConstant? (node : Node) : R (Option Bool) := do
  let context ← read
  let all (nodes : Array Node) : R (Option Bool) := do
    let parts ← nodes.mapM isConstant?
    return if parts.contains (some Bool.false) then some Bool.false
      else if parts.contains none then none else some Bool.true
  match node.kind with
  | .atom =>
      let some t := context.tokens[node.first]? | return some Bool.true
      if t.kind != .word || isConstant t.text || context.names.constants.contains t.name then return some Bool.true
      if context.names.undecided.contains t.name then return none
      if context.names.locals.contains t.name then return some Bool.false
      return if context.names.complete && context.names.defined t.name then some Bool.true else none
  | .binary "is" | .binary "is not" => return some Bool.true
  | .member name =>
      if ["shape", "dtype", "element_ty", "numel"].contains name then return some Bool.true
      isConstant? node.parts[0]!
  | .call =>
      let function := node.parts[0]!
      if let .member _ := function.kind then
        if function.parts[0]!.kind matches .member "dtype" | .member "element_ty" then return some Bool.true
      let name := String.intercalate "." ((path? context.tokens function).getD [])
      if name == "len" then return some Bool.true
      if ["min", "max", "int", "float", "bool", "abs", "tl.cdiv", "triton.cdiv", "tl.constexpr"].contains name then
        return ← all (node.parts.extract 1 node.parts.size)
      return some Bool.false
  | .starred => return some Bool.false
  | _ => all node.parts

/-- The first name in a value that nothing defines. -/
private partial def undefined? (node : Node) : R (Option Node) := do
  let context ← read
  if node.kind == .atom then
    let some t := context.tokens[node.first]? | return none
    let names := context.names
    return if t.kind == .word && names.complete && !isConstant t.text && !names.constants.contains t.name &&
      !names.locals.contains t.name && !names.defined t.name then some node else none
  for part in node.parts do
    if let some name ← undefined? part then return some name
  return none

/-- What a value of `and`, `or`, `not` and conditional expressions can be, over
all values of the constexprs: a tensor, or the constant `True` or `False`. -/
private structure Outcomes where
  tensor : Bool := Bool.false
  yes : Bool := Bool.false
  no : Bool := Bool.false

/-- The outcomes of a value. `visit_BoolOp` returns a constant that decides the
result as it stands. A parameter of a helper counts as a tensor: the call
decides it, and the expansion of the call reads it. -/
private partial def outcomes (node : Node) : R Outcomes := do
  let context ← read
  let word := (context.tokens[node.first]?.map (·.text)).getD ""
  if node.kind == .group then return ← outcomes node.parts[0]!
  match ← isConstant? node with
  | none => return {tensor := Bool.true}
  | some Bool.true =>
      -- A comparison of numbers.
      if let .binary operator := node.kind then
        if let (some a, some b) := (integer? context.tokens node.parts[0]!, integer? context.tokens node.parts[1]!) then
          let truth? : Option Bool := match operator with
            | "<" => some (a < b)
            | "<=" => some (a ≤ b)
            | ">" => some (a > b)
            | ">=" => some (a ≥ b)
            | "==" => some (a == b)
            | "!=" => some (a != b)
            | _ => none
          if let some truth := truth? then return {yes := truth, no := !truth}
      if node.kind == .atom && word == "True" then return {yes := Bool.true}
      if node.kind == .atom && word == "False" then return {no := Bool.true}
      return {yes := Bool.true, no := Bool.true}
  | some Bool.false => match node.kind with
    | .unary "not" =>
        let value ← outcomes node.parts[0]!
        return {value with yes := value.no, no := value.yes}
    | .binary "and" =>
        let (a, b) := (← outcomes node.parts[0]!, ← outcomes node.parts[1]!)
        return {yes := a.yes && b.yes, no := a.no || ((a.yes || a.tensor) && b.no)
                tensor := (a.tensor && (b.yes || b.tensor)) || (a.yes && b.tensor)}
    | .binary "or" =>
        let (a, b) := (← outcomes node.parts[0]!, ← outcomes node.parts[1]!)
        return {no := a.no && b.no, yes := a.yes || ((a.no || a.tensor) && b.yes)
                tensor := (a.tensor && (b.no || b.tensor)) || (a.no && b.tensor)}
    | .conditional =>
        let condition ← outcomes node.parts[1]!
        if condition.tensor then return {tensor := Bool.true}
        let (a, b) := (← outcomes node.parts[0]!, ← outcomes node.parts[2]!)
        return {yes := (condition.yes && a.yes) || (condition.no && b.yes)
                no := (condition.yes && a.no) || (condition.no && b.no)
                tensor := (condition.yes && a.tensor) || (condition.no && b.tensor)}
    | _ => return {tensor := Bool.true}

/-- `-0.0` as the source writes it. The integer `-0` is `0`. -/
private partial def negativeZero (tokens : Array Token) (node : Node) : Bool :=
  if node.kind == .group then negativeZero tokens node.parts[0]! else
  let digits := (tokens[node.last - 1]!.text.toLower.splitOn "e").headD ""
  node.kind == .unary "-" && node.last == node.first + 2 && tokens[node.last - 1]!.kind == .number &&
    tokens[node.last - 1]!.text.any (fun c => c == '.' || c == 'e' || c == 'E') &&
    digits.all (fun c => c == '0' || c == '.' || c == '_')

/-- An index of a tensor is no number. -/
private def rejectElement (node : Node) : R Unit := do
  let tokens := (← read).tokens
  if let some part := (node.parts.toList.drop 1).find? (integer? tokens · |>.isSome) then
    reject part "Triton 3.7.1 reads no element of a tensor by its number; an index is `:` or `None`"

/-- What a string of a call says, and the names that Python reads for it. An
f-string has a value when the kernel is compiled, so it reads constants only. -/
private structure Message where
  text : Text
  reads : List String := []

private def message (node : Node) : R Message := do
  let context ← read
  let string := context.tokens[node.last - 1]!
  let text := context.chars.extract string.start string.stop
  unless node.kind == .prefixed do return {text}
  let mut names := []
  let mut i := string.start + 1
  let stop := string.stop - 1
  let at' (i : Nat) : Char := (context.chars[i]?.map (·.1)).getD ' '
  while i < stop do
    if at' i != '{' then
      i := i + 1
      continue
    if at' (i + 1) == '{' then
      i := i + 2
      continue
    -- `{e}`, `{e!r}`, `{e:format}` or `{e=}`.
    let start := i + 1
    let mut depth := 0
    i := start
    while i < stop && !(depth == 0 && (['}', ':'].contains (at' i) || (at' i == '!' && at' (i + 1) != '=') ||
        (at' i == '=' && ['}', ':', '!'].contains (at' (i + 1))))) do
      if ['(', '['].contains (at' i) then depth := depth + 1
      if [')', ']'].contains (at' i) then depth := depth - 1
      i := i + 1
    let tokens := (tokens (Text.toString (context.chars.extract start i))).map fun t =>
      {t with start := t.start + start, stop := t.stop + start}
    while i < stop && at' i != '}' do i := i + 1
    i := i + 1
    let (value, last) ← (expression.run ⟨tokens, context.chars.size⟩).run 0
    if let some extra := tokens[last]? then
      throw {message := s!"an operator is missing before `{extra.text}`", start := extra.start}
    let shown := Text.toString (context.chars.extract tokens[0]!.start (tokens.back?.map (·.stop)).get!)
    withReader ({· with tokens}) do
      if (← isConstant? value) == some Bool.false then
        let variable? := (readNames tokens value).find? context.names.locals.contains
        reject node s!"an f-string reads constants of the kernel only, and `{variable?.getD shown}` is a variable"
      let path := (path? tokens value).getD []
      if ["dtype", "element_ty"].contains (path.getLast?.getD "") || (path.length > 1 && path.headD "" == "tl") then
        reject node s!"Triton 3.7.1 writes no type in an f-string, and `{shown}` is one"
    names := names ++ readNames tokens value
  return {text, reads := (names.filter (!["tl", "triton", "libdevice"].contains ·)).eraseDups}

/-- Reject a condition that Triton 3.7.1 needs as a tensor and that is, or for
some constexprs is, a constant. -/
private def requireTensor (what : String) (node : Node) : R Unit := do
  let value ← outcomes node
  unless value.yes || value.no do return
  unless value.tensor do reject node s!"{what} is known when the kernel is compiled; Triton rejects this"
  reject node s!"{what} is a constant for some values of the constexprs, and Triton rejects those kernels; \
    the DSL reads one kernel for every value. Write `|` for `or` and `&` for `and`, or an `if` on the constexprs"

private def isMessage (tokens : Array Token) (node : Node) : Bool :=
  node.kind == .prefixed || (node.kind == .atom && tokens[node.first]?.any (·.kind == .string))

/-- A name for the tuple that `call` gives, from a statement before this one.
The grammar has `keep_dims` where the two results get names of their own. -/
private def hold (place : Nat) (call : Written) : R Text := do
  let locals := (← read).names.locals
  let mut free := (← get).fresh.components
  while (List.range 3).any fun i => locals.contains s!"__component_{free + i}" do free := free + 1
  let fresh := free
  modify fun p => {p with fresh.components := fresh}
  let name (i : Nat) := written s!"__component_{fresh + i}" place
  let assign (target value : Text) : R Unit :=
    modify fun p => {p with fresh.components := p.fresh.components + 1, before := p.before.push (target ++ written " = " place ++ value)}
  unless call.keepsDims do
    assign (name 0) call.text
    return name 0
  let pair := name 1 ++ written ", " place ++ name 2
  assign pair call.text
  modify fun p => {p with fresh.components := p.fresh.components + 1}
  assign (name 0) pair
  return name 0

mutual

/-- The text of a part, with each part in it written by `render`. -/
private partial def inner (node : Node) : R Text := do
  let context ← read
  let mut out : Text := #[]
  let mut position := (context.tokens[node.first]?.map (·.start)).getD 0
  for i in [0:node.parts.size] do
    let part := node.parts[i]!
    let start := context.tokens[part.first]!.start
    out := out ++ context.chars.extract position start
    out := out ++ (← render part)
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
      if value.kind == .tuple || value.kind == .list then return ← writtenComponent node
      if let some part := node.parts[1]? then
        if node.parts.size == 2 && part.kind matches .binary _ && (path? context.tokens value).isSome then
          reject part "the DSL reads an index as a number or the name of a constexpr"
      let mut called := value
      while called.kind == .group do called := called.parts[0]!
      unless called.kind == .call do return ← inner node
      let call ← renderCall called
      unless call.result matches .tuple _ do
        if call.known then rejectElement node
        return ← inner node
      -- A component of a tuple: the tuple gets a name before the statement.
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
  | .atom =>
      let word := ((path? context.tokens node).getD []).headD ""
      if !context.names.locals.contains word && !context.names.functions.contains word then
        if word == "tl" || word == "triton" then reject node s!"`{word}` is a module, and a value is needed here"
        if Signatures.typeNames.contains word then reject node s!"`{word}` is not defined; write `tl.{word}`"
      inner node
  | .prefixed => reject node "a string is read as the message of a call only"
  | .starred => reject node "the DSL does not read `*` before an argument; write the arguments"
  | _ => inner node

/-- `(a, b)[i]`. Python computes every component and takes one, which stays as it
is written: a number has no type yet. The others get a name before the
statement. -/
private partial def writtenComponent (node : Node) : R Text := do
  let context ← read
  let value := node.parts[0]!
  let some part := node.parts[1]? | inner node
  let some i := if node.parts.size == 2 then integer? context.tokens part else none |
    reject part "the DSL reads the index of a tuple as one number"
  let size : Int := value.parts.size
  unless -size ≤ i && i < size do reject part s!"this tuple has {size} components"
  let chosen := (if i < 0 then i + size else i).toNat
  if let some inside := value.parts.find? (·.kind matches .tuple | .list) then
    reject inside "the DSL has no tuple in a tuple; assign the inner values to variables"
  let mut out := #[]
  for k in [0:value.parts.size] do
    let part := value.parts[k]!
    let place ← place part
    let text ← render part
    if k == chosen then out := written "(" place ++ text ++ written ")" place
    else unless part.kind == .atom && context.tokens[part.first]?.any (fun t => t.kind != .word || isConstant t.text) do
      discard <| hold place {text}
  return out

/-- The arguments of a call for `Signatures.bind`. -/
private partial def callArguments (nodes : Array Node) : R (List (Argument Text)) :=
  nodes.toList.mapM fun node => do
    let context ← read
    let (keyword, value) := match node.kind with
      | .keyword name => (some name, node.parts[0]!)
      | _ => (none, node)
    if isMessage context.tokens value then
      let text := (← message value).text
      return {keyword, value := text, text := text.toString}
    let text ← render value
    let elements ← if value.kind == .tuple || value.kind == .list then some <$> value.parts.toList.mapM render
      else pure none
    let grouped ← if value.kind == .group then some <$> render value.parts[0]! else pure none
    return {keyword, value := text, text := text.toString.trimAscii.toString, elements, grouped
            integer := integer? context.tokens value}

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
  if function.name == "cast" then
    -- The grammar reads a type that a name gives in the method:
    -- `tl.cast(x, y.dtype)` is `x.to(y.dtype)`.
    let argument (i : Nat) (name : String) := arguments.zipIdx.find? fun (argument, j) =>
      argument.keyword == some name || (argument.keyword.isNone && i == j)
    if let (some (value, i), some (type, j)) := (argument 0 "input", argument 1 "dtype") then
      let isName := type.text.all fun c => c.isAlphanum || c == '_' || c == '.'
      if isName && !type.text.startsWith "tl." && !["DTYPE", "OUT_DTYPE"].contains type.text then
        let others := arguments.zipIdx.filterMap fun (argument, k) => if k == i || k == j then none else some argument
        -- A number has no method `to`, and `tl.cast` converts it.
        let number ← match node.parts[i+1]? with
          | some part =>
              let part := if part.kind matches .keyword _ then part.parts[0]! else part
              pure ((← isConstant? part) != some Bool.false)
          | none => pure Bool.false
        let value := if number then written "tl.__number(" start ++ value.value ++ written ")" start else value.value
        return ← written? node shown (written "(" start ++ value ++ written ").to" start) Signatures.conversion
          ({type with keyword := none} :: others)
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
  let name := match function.kind with
    | .member name => name
    | _ => ""
  if atomics.contains name && !context.names.descriptors.contains (path.headD "") then
    let position := if modules.contains (path.headD "") then 2 else 1
    let mask? := (nodes.find? (·.kind == .keyword "mask")).map (·.parts[0]!) <|>
      nodes[position]?.filter fun node => !(node.kind matches .keyword _)
    if let some mask := mask? then
      unless (← sourceText mask) == "None" do requireTensor s!"tl.{name}: the mask" mask
  if modules.contains (path.headD "") || path.length == 1 then
    if path.getLast? == some "device_assert" && path.length > 1 then return ← printed node "device_assert"
    match Signatures.meaning path with
    | .function head f => return ← written? node shown (written head start) f (← callArguments nodes)
    | .absent message => reject function message
    | .other =>
        if path.getLast? == some "inline_asm_elementwise" && !context.names.handwritten then return {text := ← inner node}
        if printing.contains (path.getLast?.getD "") then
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
      if (← nodes.allM fun node => return (← isConstant? node) == some Bool.true) then
        if let some zero := nodes.find? (negativeZero context.tokens) then
          reject zero s!"Triton rejects `-0.0` in a `{shown}` of constants"
      -- Beside one tensor, every value of three or more is a tensor.
      let tensors ← nodes.anyM fun node => return (← isConstant? node) == some Bool.false
      let head := if tensors && !more.isEmpty then s!"tl.{shown}imum(" else shown ++ "("
      let join (a b : Text) := written head start ++ a ++ written ", " ((a.back?.map (·.2)).getD start) ++ b ++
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
    if (← isConstant? value) == some Bool.false then requireTensor "the value before `.to`" value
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
      if (← isConstant? value) == some Bool.true then
        let mut shown := value
        while shown.kind == .group do shown := shown.parts[0]!
        reject node s!"`{← sourceText shown}` is a constexpr number, which has no members in Triton; \
          give it to a function of `tl`"
      let arguments := {value := receiver, text := receiver.toString} :: (← callArguments nodes)
      written? node s!"tensor method .{name}" (written s!"tl.{name}" start) f arguments (receiver := Bool.true)

/-- `tl.device_print`, `print`, `tl.static_print`, `tl.device_assert` and
`tl.static_assert`. Triton evaluates the arguments of each like those of any
other call. What has no place in the statement of the grammar stands in its
`reads`. -/
private partial def printed (node : Node) (name : String) : R Written := do
  let context ← read
  let start ← place node
  let shown ← sourceText node.parts[0]!
  let nodes := node.parts.extract 1 node.parts.size
  let close (arguments : List Text) (reads : List Text := []) : Written :=
    let comma := written ", " start
    let arguments := if reads.isEmpty then arguments
      else arguments ++ [written "reads=[" start ++ (reads.intersperse comma).toArray.flatten ++ written "]" start]
    {text := written s!"tl.{name}(" start ++ (arguments.intersperse comma).toArray.flatten ++ written ")" start
     result := .none, known := Bool.true}
  let keyword (node : Node) : Option String := match node.kind with
    | .keyword name => some name
    | _ => none
  let value (node : Node) : Node := if (keyword node).isSome then node.parts[0]! else node
  let named (message : Message) : List Text := message.reads.map (written · start)
  if name == "static_print" then
    -- It prints while the kernel is compiled, whatever the values are.
    if let some extra := nodes.find? fun node => (keyword node).any (!["sep", "end", "file", "flush"].contains ·) then
      reject extra s!"{shown}: got an unexpected keyword argument '{(keyword extra).getD ""}'"
    return close [written "\"\"" start] (← nodes.toList.mapM (evaluated ∘ value)).flatten
  if name == "static_assert" then
    if nodes.isEmpty || nodes.size > 2 || nodes.any fun node => (keyword node).isSome then
      reject node s!"{shown} takes a condition and a message, by position"
    let condition ← render nodes[0]!
    let some text := nodes[1]? | return close [condition]
    unless isMessage context.tokens text do reject text s!"{shown}: the message is a string"
    return close [condition, (← message text).text]
  if name == "device_assert" then
    let names := ["cond", "msg", "mask"]
    if let some extra := nodes.find? fun node => (keyword node).any (!names.contains ·) then
      reject extra s!"{shown}: got an unexpected keyword argument '{(keyword extra).getD ""}'"
    let positional := nodes.filter fun node => (keyword node).isNone
    if let some extra := positional[3]? then reject extra s!"{shown}: too many positional arguments"
    let argument (i : Nat) : R (Option Node) := do
      let byName := nodes.find? fun node => keyword node == names[i]?
      if let (some _, some again) := (positional[i]?, byName) then
        reject again s!"{shown}: multiple values for argument '{names[i]!}'"
      return positional[i]? <|> byName.map value
    let some condition ← argument 0 | reject node s!"{shown}: missing a required argument: 'cond'"
    return ← asserted (← argument 1) (← argument 2) condition fun arguments reads => close arguments reads
  -- The first argument is the message, `hex` a keyword argument.
  let some first := nodes.find? fun node => keyword node == some "prefix" || (keyword node).isNone |
    reject node s!"{shown}: missing a required argument: 'prefix'"
  unless isMessage context.tokens (value first) do reject first s!"{shown}: the first argument is a string"
  let text ← message (value first)
  if text.text.any (·.1.val > 126) then reject first s!"{shown}: Triton 3.7.1 takes ASCII characters only here"
  let mut arguments := [text.text]
  let mut last := []
  for node in nodes do
    if node.first == first.first then continue
    match keyword node with
    | none =>
        if isMessage context.tokens node then reject node s!"{shown}: a string stands only in the first argument"
        arguments := arguments ++ [← render node]
    | some "hex" =>
        if (← isConstant? node.parts[0]!) == some Bool.false then
          reject node s!"{shown}: `hex` is known when the kernel is compiled"
        last := [written "hex=" start ++ (← render node.parts[0]!)]
    | some other => reject node s!"{shown}: got an unexpected keyword argument '{other}'"
  return close (arguments ++ last) (named text)

/-- `tl.device_assert(condition, message, mask)`. -/
private partial def asserted (text? mask? : Option Node) (condition : Node) (close : List Text → List Text → Written) :
    R Written := do
  let context ← read
  let start ← place condition
  let shown ← render condition
  let message ← match text? with
    | none => pure {text := written "\"\"" start}
    | some text =>
        unless isMessage context.tokens text do reject text "the DSL reads the message of an assertion as a string"
        message text
  let mask ← match mask? with
    | none => pure []
    | some mask => if (← sourceText mask) == "None" then pure [] else pure [written "mask=" start ++ (← render mask)]
  return close ([shown, message.text] ++ mask) (message.reads.map (written · start))

/-- The parts of a value that Python looks up or computes, for a value that no
tensor takes part in and that may be a string, a type or a tuple. -/
private partial def evaluated (node : Node) : R (List Text) := do
  let context ← read
  if isMessage context.tokens node then
    let place ← place node
    return (← message node).reads.map (written · place)
  if node.kind matches .tuple | .list then return (← node.parts.toList.mapM evaluated).flatten
  if node.kind == .call then
    let call ← renderCall node
    if call.result matches .tuple _ then
      discard <| hold (← place node) call
      return []
  if (← isConstant? node) == some Bool.false && !(path? context.tokens node).isSome then return [← render node]
  let place ← place node
  -- The names of Triton in it are checked; the rest of the names is read.
  discard <| render node
  let names := (readNames context.tokens node).filter fun name =>
    !isConstant name && !["tl", "triton", "libdevice"].contains name
  return names.eraseDups.map (written · place)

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
      -- `visit_Assert` calls `tl.device_assert`.
      if let some extra := s.values[2]? then reject extra "`assert` takes a condition and a message"
      if s.values[0]!.kind == .tuple then
        reject s.values[0]! "assert: the condition is a tuple; Triton rejects this. Write `assert condition, message`"
      let place := (← place s.values[0]!)
      return (← asserted s.values[1]? none s.values[0]! fun arguments reads =>
        let comma := written ", " place
        let arguments := if reads.isEmpty then arguments
          else arguments ++ [written "reads=[" place ++ (reads.intersperse comma).toArray.flatten ++ written "]" place]
        {text := written "tl.device_assert(" 0 ++ (arguments.intersperse comma).toArray.flatten ++ written ")" place}).text
  | .expression =>
      let some value := s.values[0]? | inner whole
      unless s.values.size == 1 && value.kind == .call do return ← inner whole
      let call ← renderCall value
      if call.result matches .tuple _ then
        return written s!"__unused_tuple = " 0 ++ call.text
      return call.text
  | .assignment "=" =>
      let some value := s.values[0]? | inner whole
      -- `(a, b) = e` and `a, b = (e, f)` are `a, b = …`.
      let unpacked := s.targets.size == 1 && s.targets[0]!.kind == .tuple
      let targets := if unpacked then s.targets[0]!.parts else s.targets
      let written? := s.values.size == 1 && value.kind == .tuple
      if targets.size ≥ 2 && (unpacked || written?) && targets.all (·.kind == .atom) then
        let values := if written? then value.parts else s.values
        if let some part := values.find? (·.kind matches .tuple | .list) then
          reject part "the DSL has no tuple in a tuple; assign the inner values to variables"
        let join (parts : List Text) : R Text := return (parts.intersperse (written ", " (← place value))).toArray.flatten
        let left ← join (← targets.toList.mapM inner)
        let right ← if values.size == 1 && value.kind == .call then
            let call ← renderCall value
            if call.result == .none then reject value s!"`{← sourceText value.parts[0]!}(…)` has no value to unpack"
            pure call.text
          else join (← values.toList.mapM render)
        return left ++ written " = " (← place value) ++ right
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
      requireTensor "while: the condition" tested
      let start := context.tokens[s.values[0]!.first]!.start
      let stop := context.tokens[s.values[0]!.last - 1]!.stop
      return context.chars.extract 0 start ++ (← render tested) ++ context.chars.extract stop context.chars.size
  | .word _ | .branch _ | .assignment _ | .annotation => inner whole

/-! ## The order of evaluation

Triton 3.7.1 visits the parts of a statement in Python's order: operands from
left to right, the function of a call before its arguments, and the keyword
arguments before the positional ones (`visit_Call`), each in the order they are
written. An atomic among them changes what a later memory call reads. The
memory calls of such a statement become statements of their own, in that order,
and the statement reads their results. A part that Python runs under a condition
stands in an `if`. -/

/-- The names that hold the results of memory calls. -/
def valuePrefix : String := "__atomic_value_"

private def emit (line : Text) : R Unit := modify fun p => {p with before := p.before.push line}

private def freshName (start : String) (place : Nat) : R Text := do
  let locals := (← read).names.locals
  let mut n := (← get).fresh.values
  while locals.contains s!"{start}{n}" do n := n + 1
  modify fun p => {p with fresh.values := n + 1}
  return written s!"{start}{n}" place

/-- The operands of a chain of `and` or of `or`, in the order they are written. -/
private partial def operands (operator : String) (node : Node) : List Node :=
  if node.kind == .binary operator then operands operator node.parts[0]! ++ [node.parts[1]!] else [node]

/-- The memory calls, and the calls of helper functions, whose bodies may have
some. -/
private def isHeld (node : Node) : R Bool := do
  let context ← read
  return (access? context.tokens node).isSome || (node.kind == .call &&
    context.names.functions.contains (String.intercalate "." ((path? context.tokens node.parts[0]!).getD [])))

private def hasHeld (node : Node) : R Bool := do
  let context ← read
  return contains (fun node => (access? context.tokens node).isSome || (node.kind == .call &&
    context.names.functions.contains (String.intercalate "." ((path? context.tokens node.parts[0]!).getD [])))) node

/-- The condition, known when the kernel is compiled, under which `visit_BoolOp`
returns the constant `value` for `node`; `none` when `node` is a tensor for
every constant. -/
private partial def constantWhen (value : Bool) (node : Node) : R (Option Text) := do
  let place ← place node
  let join (a b : Text) (operator : String) : Text :=
    written "(" place ++ a ++ written s!") {operator} (" place ++ b ++ written ")" place
  let any : Option Text → Option Text → Option Text
    | some a, some b => some (join a b "or")
    | a, b => a <|> b
  let all : Option Text → Option Text → Option Text
    | some a, some b => some (join a b "and")
    | _, _ => none
  match ← isConstant? node with
  | some Bool.true =>
      let text ← verbatim node
      return some (if value then text else written "not (" place ++ text ++ written ")" place)
  | none =>
    if let some name ← undefined? node then reject name s!"`{← sourceText name}` is not defined"
    reject node "an atomic stands after this value in an `and` or an `or`, and the DSL does not know whether the \
      call gives a constant here; write an `if` statement"
  | some Bool.false => match node.kind with
    | .group => constantWhen value node.parts[0]!
    | .unary "not" => constantWhen (!value) node.parts[0]!
    | .binary "and" | .binary "or" =>
        let a ← constantWhen value node.parts[0]!
        let b ← constantWhen value node.parts[1]!
        return if (node.kind == .binary "and") == value then all a b else any a b
    | .conditional =>
        let a ← constantWhen value node.parts[0]!
        let yes ← constantWhen Bool.true node.parts[1]!
        let no ← constantWhen Bool.false node.parts[1]!
        return any (all yes a) (all no (← constantWhen value node.parts[2]!))
    | _ => return none

/-- A conditional expression of `node` with a memory call in a branch and a
condition that Triton knows when it compiles the kernel: it visits one branch
only, and the value keeps its type. The statement around it is written once for
each branch. -/
private partial def choice? (node : Node) : R (Option Node) := do
  if node.kind == .conditional then
    if (← hasHeld node.parts[0]!) || (← hasHeld node.parts[2]!) then
      unless (← isConstant? node.parts[1]!) == some Bool.true do return ← choice? node.parts[1]!
      match (← read).chosen.lookup node.first with
      | none => return some node
      | some chosen => return ← choice? (if chosen then node.parts[0]! else node.parts[2]!)
  for part in node.parts do
    if let some found ← choice? part then return some found
  return none

mutual

/-- Run `act`, which writes a statement with the parts `nodes`. -/
private partial def withChoices (nodes : List Node) (act : R Unit) : R Unit := do
  for node in nodes do
    let some found ← choice? node | continue
    let place ← place found
    let under (chosen : Bool) := withReader (fun c => {c with chosen := (found.first, chosen) :: c.chosen}) (withChoices nodes act)
    emit (written "if " place ++ (← verbatim found.parts[1]!) ++ written " {" place)
    under Bool.true
    emit (written "} else {" place)
    under Bool.false
    emit (written "}" place)
    return
  act

/-- The text of `node`, whose parts are visited in the order `order`. -/
private partial def visited (node : Node) (order : List Nat) : R Text := do
  let context ← read
  let mut texts : Array (Option Text) := node.parts.map fun _ => none
  for i in order do texts := texts.set! i (some (← ordered node.parts[i]!))
  let mut out : Text := #[]
  let mut position := (context.tokens[node.first]?.map (·.start)).getD 0
  for i in [0:node.parts.size] do
    let some text := texts[i]! | continue
    let part := node.parts[i]!
    out := out ++ context.chars.extract position context.tokens[part.first]!.start ++ text
    position := context.tokens[part.last - 1]!.stop
  return out ++ context.chars.extract position ((context.tokens[node.last - 1]?.map (·.stop)).getD position)

/-- A call over the results of its arguments. -/
private partial def visitedCall (node : Node) : R Text :=
  let isKeyword (i : Nat) : Bool := node.parts[i]!.kind matches .keyword _
  let arguments := (List.range node.parts.size).drop 1
  visited node (0 :: arguments.filter isKeyword ++ arguments.filter (!isKeyword ·))

/-- The text of `node` over the results of its memory calls, which are written
as statements. -/
private partial def ordered (node : Node) : R Text := do
  let context ← read
  if isMessage context.tokens node then return ← verbatim node
  unless ← hasHeld node do return ← verbatim node
  let place ← place node
  match node.kind with
  | .call =>
      if (path? context.tokens node.parts[0]!).any fun path => stores.contains (path.getLast?.getD "") then
        reject node s!"`{← sourceText node.parts[0]!}(…)` has no value"
      let call ← visitedCall node
      unless ← isHeld node do return call
      let name ← freshName valuePrefix place
      emit (name ++ written " = " place ++ call)
      return name
  | .conditional =>
      if let some chosen := context.chosen.lookup node.first then
        let text ← ordered (if chosen then node.parts[0]! else node.parts[2]!)
        return written "(" place ++ text ++ written ")" place
      let condition ← ordered node.parts[1]!
      unless (← hasHeld node.parts[0]!) || (← hasHeld node.parts[2]!) do
        return written "(" place ++ (← verbatim node.parts[0]!) ++ written " if " place ++ condition ++ written " else " place ++
          (← verbatim node.parts[2]!) ++ written ")" place
      let name ← freshName valuePrefix place
      emit (written "if " place ++ condition ++ written " {" place)
      assign name node.parts[0]!
      emit (written "} else {" place)
      assign name node.parts[2]!
      emit (written "}" place)
      return name
  | .index =>
      if (access? context.tokens node.parts[0]!).isSome then rejectElement node
      visited node (List.range node.parts.size)
  | .binary "and" => logical "and" (operands "and" node)
  | .binary "or" => logical "or" (operands "or" node)
  | _ => visited node (List.range node.parts.size)

/-- The statement `target = node`. -/
private partial def assign (target : Text) (node : Node) : R Unit :=
  withChoices [node] do
    let place ← place node
    let value ← if ← isHeld node then visitedCall node else ordered node
    let value := if node.kind == .conditional then written "(" place ++ value ++ written ")" place else value
    emit (target ++ written " = " place ++ value)

/-- `and` or `or` of the operands. Triton visits none after a constant that
decides the result. -/
private partial def logical (operator : String) (values : List Node) : R Text := do
  let first :: rest := values | return #[]
  let some last := rest.getLast? | ordered first
  let place ← place first
  let others : Node := (rest.drop 1).foldl (init := rest.headD first) fun a b =>
    .mk (.binary operator) a.first last.last #[a, b]
  let decided ← if ← hasHeld others then constantWhen (operator == "or") first else pure none
  let text ← ordered first
  let join (rest : Text) := written "(" place ++ text ++ written s!") {operator} (" place ++ rest ++ written ")" place
  let some decided := decided | return join (← logical operator rest)
  let name ← freshName valuePrefix place
  emit (written "if " place ++ decided ++ written " {" place)
  emit (name ++ written (if operator == "or" then " = True" else " = False") place)
  emit (written "} else {" place)
  assign name others
  emit (written "}" place)
  return join name

end

/-- A part of a header over the results of its memory calls. -/
private def orderedHeader (node : Node) : R Text := do
  unless (← choice? node).isSome do return ← ordered node
  let name ← freshName valuePrefix (← place node)
  assign name node
  return name

/-- A component of a tuple that a call gives. -/
private def isComponent (tokens : Array Token) (node : Node) : Bool :=
  node.kind == .index && node.parts[0]!.kind == .call && (node.parts[1]?.bind (integer? tokens)).isSome

/-- A component of a tuple, computed from memory, in a part that Python may
skip. -/
private partial def skippedComponent (tokens : Array Token) (node : Node) (guarded : Bool := Bool.false) : Bool :=
  (guarded && isComponent tokens node && reads tokens node) ||
    (List.range node.parts.size).any fun i =>
      let skipped := match node.kind with
        | .conditional => i != 1
        | .binary "and" | .binary "or" => i == 1
        | _ => Bool.false
      skippedComponent tokens node.parts[i]! (guarded || skipped)

/-- The functions whose statement has no value and uses its arguments for a
message or a test. -/
private def isPrint (tokens : Array Token) (node : Node) : Bool := node.kind == .call &&
  match path? tokens node.parts[0]! with
  | some ["print"] => Bool.true
  | some path => path.length > 1 && ["device_print", "static_print", "device_assert"].contains (path.getLast?.getD "")
  | none => Bool.false

/-- The statement, when the order of its memory calls matters, over their
results; `none` when the grammar keeps the order. The statements that compute
the results come before it. For a `while` they also stand at the end of the
body, before the next test. -/
private def inOrder? (s : Statement) : R (Option Text) := do
  let context ← read
  let tokens := context.tokens
  let whole : Node := .mk .atom 0 tokens.size (s.targets ++ s.values)
  let value := s.values[0]?.getD default
  let single := s.values.size == 1 && (s.kind == .expression ||
    (s.kind == .assignment "=" && s.targets.size == 1 && s.targets[0]!.kind matches .atom | .group))
  if single && (path? tokens (value.parts[0]?.getD default)).any (·.getLast? == some "static_assert") then return none
  -- The memory call of the statement itself runs after its arguments.
  let itself := single && (access? tokens value).isSome
  let parts := if itself then value.parts else s.values
  let printed := s.kind == .assertion || (single && isPrint tokens value)
  let isLoop := s.kind == .branch "while"
  unless parts.any (updates tokens) || (printed && parts.any (reads tokens)) ||
      (isLoop && contains (isComponent tokens) value) || s.values.any (skippedComponent tokens ·) do return none
  let line (node : Node) (text : Text) : Text := context.chars.extract 0 tokens[node.first]!.start ++ text ++
    context.chars.extract tokens[node.last - 1]!.stop context.chars.size
  match s.kind with
  | .branch "while" =>
      let tested ← whileCondition value
      requireTensor "while: the condition" tested
      let name ← freshName "__while_condition_" (← place value)
      assign name tested
      return some (line value name)
  | .branch _ => return some (line value (← orderedHeader value))
  | .loop =>
      -- `visit_For` visits the positional arguments first, and the bound of
      -- `range(e)` twice.
      let isKeyword (node : Node) : Bool := node.kind matches .keyword _
      let arguments := (value.parts.extract 1 value.parts.size).toList
      if arguments.length == 1 && path? tokens value.parts[0]! == some ["range"] then
        discard <| orderedHeader arguments[0]!
      let mut texts := []
      for node in arguments.filter (!isKeyword ·) ++ arguments.filter isKeyword do
        let text ← match node.kind with
          | .keyword name => do pure (written s!"{name}=" (← place node) ++ (← orderedHeader node.parts[0]!))
          | _ => orderedHeader node
        texts := texts ++ [text]
      let place ← place value
      return some (line value ((← verbatim value.parts[0]!) ++ written "(" place ++
        (texts.intersperse (written ", " place)).toArray.flatten ++ written ")" place))
  | _ =>
      let count := (← get).before.size
      -- `visit_AnnAssign` visits the value of `x: type = value` twice, unless the
      -- type is `tl.constexpr`.
      let again := if s.kind == .annotation && (path? tokens value).bind List.getLast? != some "constexpr"
        then s.values.toList.drop 1 else []
      withChoices s.values.toList do
        for node in again do discard <| ordered node
        emit (← if itself || (single && printed) then do pure (line value (← visitedCall value))
          else visited whole (List.range whole.parts.size))
      -- The statement is the last line, unless it stands in the branches of
      -- an `if`.
      let lines := (← get).before
      if lines.size > count && lines.back?.any (·.toString == "}") then return some #[]
      modify fun p => {p with before := lines.pop}
      return lines.back?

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
  let function (node : Node) : Option String := (path? tokens (node.parts[0]?.getD default)).bind List.getLast?
  let value := s.values[0]?.getD default
  let descriptor := value.kind == .call && function value == some "make_tensor_descriptor"
  let constant := match s.kind with
    | .loop => function value == some "static_range"
    | .annotation => (path? tokens value).bind List.getLast? == some "constexpr"
    | _ => Bool.false
  return {locals := names, descriptors := if descriptor then names else [], constants := if constant then names else []}

/-- A line of the normalized text in the form of the grammar. -/
structure Rewritten where
  /-- The line, after the statements to write before it. -/
  lines : Array Text
  /-- The statements to write at the end of the suite that the line opens. -/
  atEnd : Array Text := #[]
  fresh : Fresh

/-- The form of the grammar for `text`, whose memory calls are in order. -/
private def rewriteLine (names : Names) (fresh : Fresh) (text : Text) : Except Failure (Array Text × Fresh) := do
  if text.toString.startsWith "}" then return (#[text], fresh)
  let place (i : Nat) : Nat := ((text[i]? <|> text.back?).map (·.2)).getD 0
  let result := do
    let line := text.toString
    let (tokens, s) ← readStatement line "{"
    let chars : Text := (line.toList.zip (List.range line.length)).toArray
    (renderStatement s).run {names, chars, tokens} |>.run {fresh}
  match result with
  | .error failure =>
      throw {failure with start := place failure.start
                          stop := if failure.stop > failure.start then place (failure.stop - 1) + 1 else place failure.start}
  | .ok (out, progress) =>
      return ((progress.before.push out).map (·.map fun (c, i) => (c, place i)), progress.fresh)

/-- A line of the normalized text in the form of the grammar. `fresh` numbers the
names made so far. -/
def rewrite (names : Names) (fresh : Fresh) (text : String) : Except Failure Rewritten := do
  let chars : Text := (text.toList.zip (List.range text.length)).toArray
  if text.startsWith "}" then return {lines := #[chars], fresh}
  let (tokens, s) ← readStatement text "{"
  let (inOrder, progress) ← (inOrder? s).run {names, chars, tokens} |>.run {fresh}
  let some last := inOrder |
    let (lines, fresh) ← rewriteLine names fresh chars
    return {lines, fresh}
  -- The names of the results are variables of the kernel.
  let made := progress.before.toList.flatMap fun line => (assigned line.toString).locals
  let names := {names with locals := names.locals ++ made}
  let mut fresh := progress.fresh
  let mut before := #[]
  for line in progress.before do
    let (lines, next) ← rewriteLine names fresh line
    before := before ++ lines
    fresh := next
  let (lines, next) ← if last.isEmpty then pure (#[], fresh) else rewriteLine names fresh last
  return {lines := before ++ lines, atEnd := if s.kind == .branch "while" then before else #[], fresh := next}

end VeriTile.Triton.DSL.PythonReader
