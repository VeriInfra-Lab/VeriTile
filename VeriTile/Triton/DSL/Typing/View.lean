import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.Types

/-
What an expression or a statement of a kernel means, without its spelling.

The grammar has several hundred forms: a function has one for each way to pass its
arguments, a method call may be read as a cast, and the passes in front of the
expansion write forms of their own. `viewExpr` and `viewStmt` give each of them one of the
constructors below, which a rule of `Types` can take. They read one layer: the parts
are syntax again.

They do not look at the kind of the syntax. They read its tokens as Python would,
so a new way to write a call needs no change here. A new function needs a line in
`functions`. A form that they do not know is a defect of this file (`isMissing`), and
`tests/lean/TypingView.lean` goes over all parsers to find one.
-/

open Lean

namespace VeriTile.Triton.DSL.View
open Types

abbrev Node := TSyntax `tritonExpr
abbrev Body := Array (TSyntax `tritonStmt)

/-! ## Expressions -/

/-- A dtype as it is written. -/
inductive TypeRef where
  | elem (type : Elem)
  /-- A name that stands for a dtype, such as a dtype parameter. -/
  | named (name : Name)
  /-- `x.dtype`: the type of what the name holds. -/
  | ofName (name : Name)
  /-- `x.dtype.element_ty` and `storage_dtype(x)`. -/
  | elementOf (name : Name)
  /-- `x.type.element_ty`, which a tensor with dimensions has as well. -/
  | elementOfType (name : Name)
  /-- `x.type` of a name. -/
  | typeOf (name : Name)
  /-- `(x + 1).dtype`, of an expression that is no name. -/
  | ofValue (value : Node)
  /-- `(p + 1).dtype.element_ty`, or the same with `.type`. -/
  | elementOfValue (value : Node)
  /-- An expression that must be a dtype itself. -/
  | value (value : Node)
  /-- The type of the storage, read as natural numbers. A pass writes it. -/
  | naturalView
  deriving BEq, Repr

inductive RandomFunction where
  | rand | randn | randint | rand4x | randn4x | randint4x | philox | philoxImpl | pairUniformToNormal
  /-- One word of a `tl.philox` call. -/
  | philoxWord
  /-- A uint32 word as an fp32 number between 0 and 1. -/
  | uniform
  deriving BEq, DecidableEq, Repr

/-- `bindings` name the arguments; the others are in order. -/
structure CallArgs where
  positional : List Node := []
  named : List (String × Node) := []

/-- What an expression means. -/
inductive ExprView where
  /-- The number of the literal, which Triton holds as a Python number. -/
  | number (value : PyNum)
  | string (text : String)
  | none
  | dtype (type : TypeRef)
  | name (name : Name)
  /-- `x.shape` and any other name with a point that is no dtype. -/
  | member (name : Name) (member : String)
  /-- A Lean term. The passes write it for a named constant, a runtime argument or a
  number that they have computed; `leanValue` reads which. -/
  | lean (term : Syntax)
  /-- `float(x)` of a Lean term, or `-float(x)`. -/
  | pythonFloat (negated : Bool) (value : Syntax)
  /-- The same value: parentheses and notes to the compiler. -/
  | same (value : Node)
  /-- `value`, a call with arguments that Triton needs while it compiles, such as an
  axis or a shape. Only those are here that read a name. -/
  | compileTime (parts : List Node) (value : ExprView)
  | tuple (parts : List Node)
  /-- `t[K]` of a tuple. The index is a Python integer. -/
  | component (tuple : Node) (index : Node)
  -- Operators
  | binary (op : BinaryOp) (a b : Node)
  | compare (op : CompareOp) (a b : Node)
  /-- `x == tl.float32` on a name. -/
  | sameDType (name : Name) (equal : Bool) (type : TypeRef)
  | boolOp (isAnd : Bool) (first : Node) (rest : List Node)
  | not (x : Node)
  | neg (x : Node)
  | invert (x : Node)
  | conditional (test ifTrue ifFalse : Node)
  /-- `x is None`, and `x is not None` if not `equal`. -/
  | isNone (value : Node) (equal : Bool)
  -- Functions of several operands
  /-- `tl.add`, `tl.sub`, `tl.mul`: two Python numbers become tensors first. -/
  | tensorBinary (op : BinaryOp) (a b : Node)
  /-- Python's `max` and `min`. -/
  | pythonExtremum (largest : Bool) (a b : Node)
  | extremum (largest : Bool) (a b : Node)
  | fdiv (a b : Node)
  | divRn (a b : Node)
  | umulhi (a b : Node)
  | cdiv (a b : Node)
  /-- `triton.cdiv` of the host package, on Python integers. -/
  | hostCdiv (a b : Node)
  | clamp (x low high : Node)
  | fma (x y z : Node)
  | where_ (condition a b : Node)
  | libdevicePow (base exponent : Node)
  /-- The model of an inline assembly `add.u32`, with the dtype of the result. -/
  | wordAdd (a b : Node) (type : TypeRef)
  -- Functions of one operand
  | math (function : MathFunction) (x : Node)
  | libdevice (function : String) (x : Node)
  | sigmoid (x : Node)
  | abs (x : Node)
  | toTensor (x : Node)
  /-- An operand of the inline assembly: a 32-bit integer. -/
  | wordOperand (x : Node)
  -- Conversions
  | cast (x : Node) (type : TypeRef) (rounding : Option Rounding)
  /-- `x.to(...)`, which a Python number does not have. -/
  | castMethod (x : Node) (type : TypeRef) (rounding : Option Rounding)
  | bitcast (x : Node) (type : TypeRef)
  /-- The conversion that a store does itself. -/
  | storeCast (x : Node) (type : TypeRef)
  /-- A Python integer as a tensor of the type. -/
  | integerAs (x : Node) (type : TypeRef)
  -- New blocks
  /-- `tl.program_id` and `tl.num_programs`: int32. -/
  | launchIndex
  | arange (start stop : Node)
  /-- `tl.full` and `tl.zeros`. Without a type, the DSL takes that of the context. -/
  | full (value : Node) (type : Option TypeRef)
  | zerosLike (x : Node)
  -- Blocks with other shapes
  /-- A function that moves the elements of a tensor and keeps their type. -/
  | moved (function : String) (x : Node)
  /-- `tl.join`, `tl.cat` and `tl.interleave`. -/
  | joined (function : String) (a b : Node)
  | split (x : Node)
  /-- One result of `tl.split`. -/
  | splitPart (x : Node)
  | broadcast (a b : Node)
  | gather (x index : Node)
  | swizzle2d (i j sizeI sizeJ sizeG : Node)
  /-- `len(x.shape)`. -/
  | rank (name : Name)
  -- Reductions
  | reduce (kind : Reduction) (x : Node) (type : Option TypeRef)
  | topk (x : Node) (count : Node)
  | histogram (x : Node) (mask : Option Node)
  /-- `function` is the name of a helper of two arguments. -/
  | associativeScan (x : Node) (function : Name)
  | dot (a b : Node) (acc : Option Node) (outDType : Option TypeRef)
  /-- The running mean, square sum and weight of the Welford helper. -/
  | welford (args : List Node)
  -- Memory
  /-- `elem` is the element type of the pointer where a pass has written it. A
  `volatile` load stays in the program although nothing uses its result. -/
  | load (pointer : Node) (mask other : Option Node) (elem : Option TypeRef) (volatile : Bool)
  | atomic (op : AtomicOp) (pointer value : Node) (mask : Option Node)
  | atomicCas (pointer cmp value : Node)
  | blockPtr (base : Node) (shape strides offsets : List Node)
  | advance (pointer : Node) (offsets : List Node)
  | descriptor (base : Node) (shape strides : List Node)
  /-- `d.load(...)` and `d.gather(...)` on a descriptor, with the value that a pass
  computes for them. -/
  | descriptorRead (value : Node) (rows : Option Node)
  /-- A method of a descriptor. -/
  | descriptorCall (descriptor : Name) (method : String) (args : List Node)
  -- Other functions
  | random (function : RandomFunction) (args : List Node)
  /-- A function that the kernel defines, or one that does not exist. -/
  | call (function : Name) (args : CallArgs)
  /-- `x.dtype.is_fp64()` in a helper of the kernel. -/
  | isFp64 (name : Name)
  /-- A classifier of finite numbers, by its operand. -/
  | finiteHelper (x : Node)

/-! ## Statements -/

inductive Target where
  | name (name : Name)
  | tuple (names : List Name)
  deriving BEq, Repr

/-- What a statement means. -/
inductive StmtView where
  /-- Triton visits no expression in it, or only text. -/
  | nothing
  /-- As in `ExprView`. -/
  | compileTime (parts : List Node) (statement : StmtView)
  | assign (target : Target) (value : Node)
  /-- `x: tl.constexpr = value`: the name keeps the Python number. -/
  | assignConstexpr (name : Name) (value : Node)
  | update (name : Name) (op : BinaryOp) (value : Node)
  /-- An expression whose value is dropped. -/
  | evaluate (value : Node)
  | store (pointer value : Node) (mask : Option Node)
  /-- A write through a descriptor, with the address that a pass computes for it. -/
  | descriptorWrite (method : String) (pointer mask value : Node) (rows : Option Node)
  /-- `if`, `elif`, ..., `else`. The last body is empty if there is no `else`. -/
  | branch (arms : List (Node × Body)) (otherwise : Body)
  | while_ (test : Node) (body : Body)
  | for_ (index : Name) (start stop step : Option Node) (body : Body)
  | staticFor (index : Name) (start stop step : Option Node) (body : Body)
  | staticAssert (test : Node)
  | deviceAssert (test : Node) (mask : Option Node)
  | assume (test : Node)
  /-- `tl.static_print`, or `tl.device_print`, which the program does when it runs. -/
  | print (device : Bool) (values : List Node)
  | return_ (values : List Node)
  -- What the passes in front of the expansion say of the arguments
  /-- The element types of pointer arguments. -/
  | pointers (types : List (Name × TypeRef))
  /-- The type of an argument that is not a pointer. -/
  | argument (name : Name) (type : TypeRef)
  /-- `name(parameter)` returns `value`. -/
  | helper (name parameter : Name) (value : Node)
  | helperAlias (name function : Name)

/-! ## Errors -/

/-- The reason of `missing`. -/
private def missingReason : String := "the typing rules have no view of this form"

/-- The form has no meaning here. This is a defect of the DSL. -/
private def missing {α} (what : String) : Except Reject α :=
  .error { kind := .unsupported, subject := what, reason := missingReason }

/-- The error says that this file does not know the form. -/
def isMissing (r : Reject) : Bool := r.reason == missingReason

private def rejects {α} (subject reason : String) : Except Reject α :=
  .error { kind := .tritonRejects, subject, reason }

/-! ## Tokens -/

/-- A piece of the text of a form. -/
inductive Token where
  /-- A keyword, an operator or a bracket. -/
  | word (text : String) (stx : Syntax)
  | name (name : Name) (stx : Syntax)
  /-- An expression, a dtype, a literal or a Lean term. -/
  | node (stx : Syntax)
  | body (stmts : Body)

namespace Token

def syntax_ : Token → Syntax
  | .word _ stx | .name _ stx | .node stx => stx
  | .body stmts => mkNullNode (stmts.map (·.raw))

def is (text : String) : Token → Bool
  | .word t _ => t == text
  | _ => Bool.false

/-- The text of a keyword or a name. -/
def text? : Token → Option String
  | .word t _ => some t
  | .name n _ => some (n.toString (escape := Bool.false))
  | _ => none

def describe : Token → String
  | .word t _ => t
  | .name n _ => n.toString (escape := Bool.false)
  | .node _ => "…"
  | .body _ => "{…}"

end Token

private def isNameChar (c : Char) : Bool := c.isAlphanum || c == '_' || c == '.'

/-- The pieces of an atom such as `boundary_check=(`. -/
private def pieces (text : String) : List String :=
  go text.toList [] []
where
  close (word : List Char) (found : List String) : List String :=
    if word.isEmpty then found else String.ofList word.reverse :: found
  /-- `word` holds the last characters of a piece, `found` the pieces before it. -/
  go : List Char → List Char → List String → List String
    | [], word, found => (close word found).reverse
    | c :: rest, word, found =>
        let inName := word.getLast?.any fun first => isNameChar first && first != '.'
        if c.isWhitespace then go rest [] (close word found)
        else if isNameChar c && (inName || (word.isEmpty && c != '.')) then go rest (c :: word) found
        else if c == '(' && word == ['$'] then go rest [] ("$(" :: found)
        else if "()[]{},.\"".contains c then go rest [] (c.toString :: close word found)
        else if inName || isNameChar c then go rest [c] (close word found)
        else go rest (c :: word) found

/-- The last part of the name of a parser. Parsers without a name of their own
begin with their category. -/
private def kindText (kind : SyntaxNodeKind) : String := match kind with
  | .str _ s => s
  | _ => ""

/-- An argument of an access to the memory. -/
def isMemoryArgument (stx : Syntax) : Bool := (kindText stx.getKind).startsWith "tritonMemKwarg"

/-- Forms that are a part of another form: arguments, the calls of a tuple
assignment, and a word that is one of several. -/
private def isPart (kind : SyntaxNodeKind) : Bool :=
  kind == nullKind || kind == groupKind || kind.getRoot == `token || kind == ``Lean.Parser.Term.hygienicLParen ||
    ["tritonMemKwarg", "tritonReduceKwarg", "tritonMethodArg", "tritonRangeKwarg",
    "tritonRoundsArg", "tritonSanitizeArg", "tritonKwarg", "tritonReads", "tritonScanOp", "tritonIndex",
    "tritonTupleCall", "tritonNestedTuple", "tritonPairCall", "tritonComputedAxis", "statementJitArgument",
    "rankOneBoundary"].any fun name => (kindText kind).startsWith name

private def isDType (stx : Syntax) : Bool :=
  let kind := kindText stx.getKind
  kind.startsWith "tritonDType" || kind == "namedFloatDType"

private def isLiteral (stx : Syntax) : Bool :=
  stx.isOfKind numLitKind || stx.isOfKind scientificLitKind || stx.isOfKind strLitKind

/-- The tokens of the arguments of a node. A list of statements is one token.
Where the grammar has two readings, the first one counts. -/
private partial def tokensOf (args : List Syntax) : List Token :=
  match args with
  | [] => []
  | .atom info "{" :: stmts :: rest =>
      if stmts.isOfKind nullKind then .body (stmts.getArgs.map (⟨·⟩)) :: tokensOf (rest.drop 1)
      else .word "{" (.atom info "{") :: tokensOf (stmts :: rest)
  | .atom info text :: rest =>
      (if text.trimAscii.toString == "{" && text != "{" then tokensOf (.atom info "{" :: rest)
       else (pieces text).map (fun piece => .word piece (.atom info piece)) ++ tokensOf rest)
  | stx@(.ident ..) :: rest => .name stx.getId.eraseMacroScopes stx :: tokensOf rest
  | .missing :: rest => tokensOf rest
  | .node _ `hygieneInfo _ :: rest => tokensOf rest
  | stx@(.node _ kind args) :: rest =>
      let first := if kind == choiceKind then args[0]?.getD stx else stx
      (if isPart first.getKind then tokensOf first.getArgs.toList else [.node first]) ++ tokensOf rest

/-- The kind of an expression that `viewExpr` cut out of a larger form. The
arguments are its tokens. -/
def cutKind : SyntaxNodeKind := `VeriTile.Triton.DSL.View.cut

/-- The tokens as an expression. -/
private def cut (tokens : List Token) : Node :=
  match tokens with
  | [.node stx] => if isLiteral stx || isDType stx then ⟨mkNode cutKind #[stx]⟩ else ⟨stx⟩
  | _ => ⟨mkNode cutKind (tokens.map Token.syntax_).toArray⟩

private def openTokens (stx : Syntax) : List Token :=
  let stx := if stx.getKind == choiceKind then stx[0] else stx
  if isLiteral stx || stx.isIdent then tokensOf [stx] else tokensOf stx.getArgs.toList

private def shown (tokens : List Token) : String := " ".intercalate (tokens.map Token.describe)

/-! ### Brackets and commas -/

private def depth (level : Int) (token : Token) : Int :=
  match token with
  | .word t _ => if ["(", "[", "$("].contains t then level + 1 else if [")", "]"].contains t then level - 1 else level
  | _ => level

/-- The parts between the commas that stand in no bracket. A comma at the end
opens no part. -/
private def commaParts (tokens : List Token) : List (List Token) :=
  let (parts, last, _) := tokens.foldl (init := (([] : List (List Token)), ([] : List Token), (0 : Int)))
    fun (parts, part, level) token =>
      if level == 0 && token.is "," then (parts ++ [part], [], 0) else (parts, part ++ [token], depth level token)
  if last.isEmpty then parts else parts ++ [last]

private def hasComma (tokens : List Token) : Bool :=
  (tokens.foldl (fun (found, level) token => (found || (level == 0 && token.is ","), depth level token)) (Bool.false, (0 : Int))).1

/-- Splits `f ( … )` at the bracket that the last token closes. -/
private def lastBracket? (tokens : List Token) : Option (List Token × List Token) := do
  let inner := tokens.dropLast
  let (place, _) := inner.zipIdx.foldr (init := ((none : Option Nat), (1 : Int))) fun (token, i) (place, level) =>
    if place.isSome then (place, level)
    else
      let level := level - (depth 0 token)
      (if level == 0 then some i else none, level)
  let i ← place
  return (inner.take i, inner.drop (i + 1))

/-- Splits at the first token outside brackets for which `test` holds. -/
private def splitAt? (test : Token → Bool) (tokens : List Token) : Option (List Token × Token × List Token) := do
  let (place, _) := tokens.zipIdx.foldl (init := ((none : Option Nat), (0 : Int))) fun (place, level) (token, i) =>
    (place <|> (if level == 0 && test token then some i else none), depth level token)
  let i ← place
  return (tokens.take i, ← tokens[i]?, tokens.drop (i + 1))

/-! ## Dtypes and literals -/

private def elemNames : List (String × Elem) :=
  [("tl.float64", .fp64), ("tl.float32", .fp32), ("tl.float16", .fp16), ("tl.bfloat16", .bf16), ("tl.float8e4nv", .fp8e4nv),
   ("tl.float8e5", .fp8e5), ("tl.int1", .int1), ("tl.int8", .int8), ("tl.int16", .int Bool.true .w16), ("tl.int32", .int32),
   ("tl.int64", .int64), ("tl.uint8", .int Bool.false .w8), ("tl.uint16", .int Bool.false .w16), ("tl.uint32", .uint32),
   ("tl.uint64", .uint64)]

/-- The dtype that a name with points asks for. -/
private def dtypeOfName? (name : Name) : Option TypeRef :=
  match name with
  | .str (.str base "dtype") "element_ty" => some (.elementOf base)
  | .str (.str base "type") "element_ty" => some (.elementOfType base)
  | .str base "dtype" => if base == .anonymous then none else some (.ofName base)
  | _ => (elemNames.lookup (name.toString (escape := Bool.false))).map .elem

/-- An expression without the last members of it: `((x)).dtype.element_ty` is `x` with the
names `dtype` and `element_ty`. Brackets around a name or a member mean nothing. -/
private partial def members (tokens : List Token) : List Token × List String :=
  let inside? : Option (List Token) := match tokens with
    | [.node stx] => if isLiteral stx then none else some (openTokens stx)
    | .word "(" _ :: _ => (lastBracket? tokens).bind fun (front, inner) => if front.isEmpty then some inner else none
    | _ => none
  match inside?, tokens.reverse with
  | some inside, _ =>
      let (value, path) := members inside
      if path.isEmpty && !(value matches [.name ..]) then (tokens, []) else (value, path)
  | none, last :: .word "." _ :: rest => match last.text? with
      | some name => let (value, path) := members rest.reverse; (value, path ++ name.splitOn ".")
      | none => (tokens, [])
  | none, _ => (tokens, [])

/- Lean asks for a value of the type of a function that calls itself. -/
local instance : Inhabited (Except Reject TypeRef) := ⟨missing "a dtype"⟩

/-- A dtype. A name alone stands for a dtype only where one is expected. -/
private partial def typeOf (tokens : List Token) : Except Reject TypeRef :=
  match tokens with
  | [.word text _] => match elemNames.lookup text with
      | some elem => .ok (.elem elem)
      | none =>
          if text == "tl.natural_view" then .ok .naturalView
          else if (pieces text).length == 1 && text.toList.head?.any Char.isAlpha then .ok (.named (.mkSimple text))
          else missing s!"the dtype `{text}`"
  | [.word "storage_dtype" _, .word "(" _, .name n _, .word ")" _] => .ok (.elementOf n)
  | [.node stx] =>
      if isDType stx || kindText stx.getKind == "cut" then typeOf (openTokens stx) else ofMembers
  | _ => ofMembers
where
  ofMembers : Except Reject TypeRef :=
    match members tokens with
    | ([.name n _], path) =>
        let whole := path.foldl Name.str n
        match dtypeOfName? whole, whole with
        | some type, _ => .ok type
        | none, .str base "type" => .ok (if base == .anonymous then .named whole else .typeOf base)
        | none, _ => .ok (.named whole)
    | ([.word text stx], []) => if (elemNames.lookup text).isSome then typeOf [.word text stx] else .ok (.value (cut tokens))
    | (value, ["dtype"]) => .ok (.ofValue (cut value))
    | (value, ["dtype", "element_ty"]) | (value, ["type", "element_ty"]) => .ok (.elementOfValue (cut value))
    | _ => .ok (.value (cut tokens))

private def literal (stx : Syntax) : Except Reject ExprView :=
  match stx.isNatLit?, stx.isScientificLit?, stx.isStrLit? with
  | some n, _, _ => .ok (.number (.int (.known n)))
  | _, some (digits, negative, exponent), _ => .ok (.number (.float (.known (Float.ofScientific digits negative exponent))))
  | _, _, some text => .ok (.string text)
  | _, _, _ => missing "a literal"

private def boolOfWord? (text : String) : Option Bool :=
  if text == "True" || text == "true" then some Bool.true else if text == "False" || text == "false" then some Bool.false else none

/-! ## Arguments -/

/-- The arguments of a call by the names of the parameters, each as its tokens. -/
private abbrev Bound := List (String × List Token)

private def argument (tokens : List Token) : Option String × List Token :=
  match tokens with
  | name :: .word "=" _ :: value => match name.text? with
      | some name => (some name, value)
      | none => (none, tokens)
  | _ => (none, tokens)

/-- Gives the arguments to the parameters, as Python does. -/
private def bind (function : String) (params : List String) (args : List (List Token)) : Except Reject Bound := do
  let mut bound : Bound := []
  let mut free := params
  for arg in args do
    let (name, value) := argument arg
    let name ← match name, free with
      | some name, _ =>
          unless params.contains name do rejects function s!"it has no argument `{name}`"
          if (bound.lookup name).isSome then rejects function s!"the argument `{name}` is given twice"
          pure name
      | none, next :: _ =>
          free := free.drop 1
          if (bound.lookup next).isSome then rejects function s!"the argument `{next}` is given twice"
          pure next
      | none, [] => rejects function s!"it takes {params.length} arguments"
    bound := bound ++ [(name, value)]
  return bound

namespace Bound

private def expr (bound : Bound) (function name : String) : Except Reject Node :=
  match bound.lookup name with
  | some tokens => .ok (cut tokens)
  | none => rejects function s!"the argument `{name}` is missing"

/-- An argument that is `None` counts as missing, as in the functions of Triton. -/
private def expr? (bound : Bound) (name : String) : Option Node := do
  let tokens ← bound.lookup name
  let opened := match tokens with
    | [.node stx] => openTokens stx
    | _ => tokens
  if opened matches [.word "None" _] then none else some (cut tokens)

private def type (bound : Bound) (function name : String) : Except Reject TypeRef :=
  match bound.lookup name with
  | some tokens => typeOf tokens
  | none => rejects function s!"the argument `{name}` is missing"

private def type? (bound : Bound) (name : String) : Except Reject (Option TypeRef) := do
  match bound.expr? name with
  | none => return none
  | some _ => return some (← typeOf ((bound.lookup name).getD []))

/-- A list or tuple of expressions. One expression is a list of one. -/
private def list (bound : Bound) (function name : String) : Except Reject (List Node) := do
  let some tokens := bound.lookup name | rejects function s!"the argument `{name}` is missing"
  let whole := match tokens with
    | [.node stx] => openTokens stx
    | _ => tokens
  match whole.head?, lastBracket? whole with
  | some (.word "(" _), some ([], inner) | some (.word "[" _), some ([], inner) => return (commaParts inner).map cut
  | _, _ => return [cut tokens]

/-- A Python bool that decides which operation is meant. -/
private def flag (bound : Bound) (function name : String) : Except Reject Bool := do
  let some tokens := bound.lookup name | return Bool.false
  let whole := match tokens with
    | [.node stx] => openTokens stx
    | _ => tokens
  match whole with
  | [.word text _] | [.name (.str .anonymous text) _] => match boolOfWord? text with
      | some b => return b
      | none => unknown
  | _ => unknown
where unknown := .error { kind := .unsupported, subject := function, reason := s!"write `{name}` as True or False" }

private def rounding (bound : Bound) (function : String) : Except Reject (Option Rounding) := do
  let some value := bound.expr? "fp_downcast_rounding" | return none
  let text? := match openTokens value.raw with
    | [.node stx] => stx.isStrLit?
    | _ => none
  match text? with
  | some "rtne" => return some .nearestEven
  | some "rtz" => return some .towardZero
  | some other => rejects function s!"there is no rounding mode {other.quote}"
  | none => .error { kind := .unsupported, subject := function, reason := "write `fp_downcast_rounding` as \"rtne\" or \"rtz\"" }

/-- The argument is a name, here that of a descriptor. -/
private def name (bound : Bound) (function name : String) : Except Reject Name :=
  match bound.lookup name with
  | some [.name n _] => .ok n
  | some [.node x] => match openTokens x with
      | [.name n _] => .ok n
      | _ => rejects function s!"`{name}` must be a name"
  | some _ => rejects function s!"`{name}` must be a name"
  | none => rejects function s!"the argument `{name}` is missing"

end Bound

/-! ## Functions -/

/-- A function of Triton, or one that a pass writes. -/
structure Function where
  names : List String
  params : List String
  private view : String → Bound → Except Reject ExprView
  /-- The parameters that Triton needs while it compiles and `view` leaves out. -/
  compileTime : List String := []

private def one (names : List String) (view : Node → ExprView) (params : List String := ["x"]) : Function :=
  { names, params, view := fun f b => return view (← b.expr f (params.headD "")), compileTime := params.drop 1 }

private def two (names : List String) (view : Node → Node → ExprView) (a b : String) (more : List String := []) : Function :=
  { names, params := a :: b :: more, compileTime := more
    view := fun f bound => return view (← bound.expr f a) (← bound.expr f b) }

private def three (names : List String) (view : Node → Node → Node → ExprView) (a b c : String) (more : List String := []) :
    Function :=
  { names, params := a :: b :: c :: more, compileTime := more
    view := fun f bound => return view (← bound.expr f a) (← bound.expr f b) (← bound.expr f c) }

private def moved (name : String) (params : List String) : Function :=
  one [name] (.moved name) params

private def casts (names : List String) (view : Node → TypeRef → Option Rounding → ExprView) : Function :=
  { names, params := ["input", "dtype", "fp_downcast_rounding", "bitcast"]
    view := fun f b => do
      let (x, type) := (← b.expr f "input", ← b.type f "dtype")
      if ← b.flag f "bitcast" then return .bitcast x type
      return view x type (← b.rounding f) }

private def converts (names : List String) (view : Node → TypeRef → ExprView) : Function :=
  { names, params := ["input", "dtype"], view := fun f b => return view (← b.expr f "input") (← b.type f "dtype") }

private def reduction (name : String) (kind : Reduction) (params : List String) : Function :=
  { names := [name], params, compileTime := (params.drop 1).filter fun p => p != "dtype" && p != "tree"
    view := fun f b => return .reduce kind (← b.expr f (params.headD "")) (← b.type? "dtype") }

private def withIndices (name : String) (kind indices : Reduction) : Function :=
  { names := [name], params := ["input", "axis", "return_indices", "return_indices_tie_break_left", "keep_dims"]
    compileTime := ["axis", "keep_dims", "return_indices_tie_break_left"]
    view := fun f b => return .reduce (if ← b.flag f "return_indices" then indices else kind) (← b.expr f "input") none }

private def random (names : List String) (function : RandomFunction) (params : List String) (optional : List String := []) :
    Function :=
  { names, params := params ++ optional
    view := fun f b => return .random function ((← params.mapM (b.expr f)) ++ optional.filterMap b.expr?) }

private def memoryNotes : List String := ["sem", "scope"]

private def atomicParams (value : List String) : List String := "pointer" :: value ++ memoryNotes

/-- The functions by the names under which a kernel or a pass calls them. The
parameters have the names and the order of Triton 3.7.1. -/
def functions : List Function :=
  [("exp", MathFunction.exp), ("exp2", .exp2), ("log", .log), ("log2", .log2), ("sin", .sin), ("cos", .cos), ("sqrt", .sqrt),
    ("rsqrt", .rsqrt), ("erf", .erf), ("floor", .floor), ("ceil", .ceil), ("sqrt_rn", .sqrtRn)].map (fun (name, f) =>
      one ["tl." ++ name, "tl.math." ++ name] (.math f)) ++
  libdeviceTable.map (fun (name, _) => one ["libdevice." ++ name] (.libdevice name)) ++
  [("tl.atomic_add", AtomicOp.add), ("tl.atomic_max", .max), ("tl.atomic_min", .min), ("tl.atomic_and", .and),
    ("tl.atomic_or", .or), ("tl.atomic_xor", .xor), ("tl.atomic_xchg", .xchg)].map (fun (name, op) =>
      { names := [name], params := atomicParams ["val", "mask"], compileTime := memoryNotes
        view := fun f b => return .atomic op (← b.expr f "pointer") (← b.expr f "val") (b.expr? "mask") }) ++
  [ three ["tl.atomic_cas"] .atomicCas "pointer" "cmp" "val" memoryNotes,
    two ["tl.add"] (.tensorBinary .add) "x" "y" ["sanitize_overflow"],
    two ["tl.sub"] (.tensorBinary .sub) "x" "y" ["sanitize_overflow"],
    two ["tl.mul"] (.tensorBinary .mul) "x" "y" ["sanitize_overflow"],
    two ["max"] (.pythonExtremum Bool.true) "x" "y",
    two ["min"] (.pythonExtremum Bool.false) "x" "y",
    two ["tl.maximum"] (.extremum Bool.true) "x" "y" ["propagate_nan"],
    two ["tl.minimum"] (.extremum Bool.false) "x" "y" ["propagate_nan"],
    two ["tl.fdiv", "tl.math.fdiv"] .fdiv "x" "y" ["ieee_rounding"],
    two ["tl.div_rn", "tl.math.div_rn"] .divRn "x" "y",
    two ["tl.umulhi", "tl.math.umulhi"] .umulhi "x" "y",
    two ["tl.cdiv"] .cdiv "x" "div",
    two ["triton.cdiv"] .hostCdiv "x" "y",
    two ["libdevice.pow"] .libdevicePow "x" "y",
    -- The passes write these two for `&` and `|` of conditions.
    two ["tl.logical_and"] (.binary .and) "x" "y",
    two ["tl.logical_or"] (.binary .or) "x" "y",
    one ["tl.logical_not"] .not,
    three ["tl.clamp"] .clamp "x" "min" "max" ["propagate_nan"],
    three ["tl.fma", "tl.math.fma"] .fma "x" "y" "z",
    three ["tl.where"] .where_ "condition" "x" "y",
    one ["tl.sigmoid"] .sigmoid,
    one ["tl.abs"] .abs,
    one ["tl.to_tensor"] .toTensor,
    one ["tl.asm_word32_operand"] .wordOperand,
    one ["tl.__unsanitized", "tl.__number"] .same,
    moved "tl.multiple_of" ["input", "values"], moved "tl.max_contiguous" ["input", "values"],
    moved "tl.max_constancy" ["input", "values"],
    casts ["tl.cast"] .cast,
    converts ["tl.bitcast"] .bitcast,
    converts ["tl.implicit_store_cast"] .storeCast,
    converts ["tl.__python_integer"] .integerAs,
    { names := ["tl.program_id", "tl.num_programs"], params := ["axis"], compileTime := ["axis"], view := fun f b => do
        discard <| b.expr f "axis"
        return .launchIndex },
    { names := ["tl.arange"], params := ["start", "end"], view := fun f b =>
        return .arange (← b.expr f "start") (← b.expr f "end") },
    { names := ["tl.full"], params := ["shape", "value", "dtype"], compileTime := ["shape"], view := fun f b =>
        return .full (← b.expr f "value") (← b.type? "dtype") },
    { names := ["tl.zeros"], params := ["shape", "dtype"], compileTime := ["shape"], view := fun _ b =>
        return .full (cut [.node (Syntax.mkNumLit "0")]) (← b.type? "dtype") },
    one ["tl.zeros_like"] .zerosLike ["input"],
    moved "tl.expand_dims" ["input", "axis"], moved "tl.unsqueeze" ["x", "dim"], moved "tl.squeeze" ["x", "dim"],
    moved "tl.trans" ["input", "dims"], moved "tl.permute" ["input", "dims"],
    moved "tl.reshape" ["input", "shape", "can_reorder"], moved "tl.view" ["input", "shape"],
    moved "tl.ravel" ["x", "can_reorder"], moved "tl.flip" ["x", "dim"], moved "tl.broadcast_to" ["input", "shape"],
    moved "tl.bitonic_merge" ["x", "dim", "descending"],
    two ["tl.join"] (.joined "join") "a" "b",
    two ["tl.interleave"] (.joined "interleave") "a" "b",
    two ["tl.cat"] (.joined "cat") "input" "other" ["can_reorder", "dim"],
    one ["tl.split"] .split ["a"],
    { one ["tl.__split_part"] .splitPart ["a", "part"] with compileTime := [] },
    two ["tl.broadcast"] .broadcast "input" "other",
    two ["tl.gather"] .gather "src" "index" ["axis"],
    { names := ["tl.swizzle2d"], params := ["i", "j", "size_i", "size_j", "size_g"], view := fun f b =>
        return .swizzle2d (← b.expr f "i") (← b.expr f "j") (← b.expr f "size_i") (← b.expr f "size_j") (← b.expr f "size_g") },
    { names := ["tl.__rank"], params := ["x"], view := fun _ b => match b.lookup "x" with
        | some [.name n _] => return .rank n
        | _ => missing "a rank" },
    reduction "tl.sum" .sum ["input", "axis", "keep_dims", "dtype", "tree"],
    withIndices "tl.max" .max .maxWithIndices, withIndices "tl.min" .min .minWithIndices,
    reduction "tl.argmax" .argmax ["input", "axis", "tie_break_left", "keep_dims"],
    reduction "tl.argmin" .argmin ["input", "axis", "tie_break_left", "keep_dims"],
    reduction "tl.cumsum" .cumsum ["input", "axis", "reverse", "dtype"],
    reduction "tl.cumprod" .cumprod ["input", "axis", "reverse"],
    reduction "tl.xor_sum" .xorSum ["input", "axis", "keep_dims"],
    reduction "tl.reduce_or" .reduceOr ["input", "axis", "keep_dims"],
    reduction "tl.softmax" .softmax ["x", "dim", "keep_dims", "ieee_rounding"],
    reduction "tl.sort" .sort ["x", "dim", "descending"],
    two ["tl.topk"] .topk "x" "k" ["dim"],
    { names := ["tl.histogram"], params := ["input", "num_bins", "mask"], compileTime := ["num_bins"], view := fun f b =>
        return .histogram (← b.expr f "input") (b.expr? "mask") },
    -- The DSL reads the function before the axis.
    { names := ["tl.associative_scan"], params := ["input", "combine_fn", "axis", "reverse"], compileTime := ["axis", "reverse"], view := fun f b => do
        let x ← b.expr f "input"
        match b.lookup "combine_fn" with
        | some [.name n _] => return .associativeScan x n
        | _ => rejects f "`combine_fn` must be the name of a function" },
    { names := ["tl.dot"], compileTime := ["input_precision", "allow_tf32", "max_num_imprecise_acc"]
      params := ["input", "other", "acc", "input_precision", "allow_tf32", "max_num_imprecise_acc", "out_dtype"]
      view := fun f b => return .dot (← b.expr f "input") (← b.expr f "other") (b.expr? "acc") (← b.type? "out_dtype") },
    { names := ["triton_helpers.welford", "triton_helpers.welford_reduce"]
      params := ["x", "mean", "m2", "weight", "first", "tree"]
      view := fun _ b => return .welford ((b.filter (·.1 != "tree")).map fun (_, x) => cut x) },
    { names := ["tl.load"]
      compileTime := ["boundary_check", "padding_option", "cache_modifier", "eviction_policy", "volatile"]
      params := ["pointer", "mask", "other", "boundary_check", "padding_option", "cache_modifier", "eviction_policy",
        "volatile", "tl.__element_type"]
      view := fun f b => do
        let elem ← b.type? "tl.__element_type"
        return .load (← b.expr f "pointer") (b.expr? "mask") (b.expr? "other") elem (← b.flag f "volatile") },
    { names := ["tl.make_block_ptr"], params := ["base", "shape", "strides", "offsets", "block_shape", "order"]
      compileTime := ["block_shape", "order"]
      view := fun f b => return .blockPtr (← b.expr f "base") (← b.list f "shape") (← b.list f "strides") (← b.list f "offsets") },
    { names := ["tl.advance"], params := ["base", "offsets"], view := fun f b =>
        return .advance (← b.expr f "base") (← b.list f "offsets") },
    { names := ["tl.make_tensor_descriptor"], params := ["base", "shape", "strides", "block_shape", "padding_option"]
      compileTime := ["block_shape", "padding_option"]
      view := fun f b => do
        discard <| b.expr f "block_shape"
        return .descriptor (← b.expr f "base") (← b.list f "shape") (← b.list f "strides") },
    { names := ["tl.__descriptor_read"], params := ["block", "value", "rows"], view := fun f b =>
        return .descriptorRead (← b.expr f "value") (b.expr? "rows") },
    { names := ["tl.load_tensor_descriptor"], params := ["desc", "offsets"], view := fun f b =>
        return .descriptorCall (← b.name f "desc") "load" [← b.expr f "offsets"] },
    { names := ["tl.store_tensor_descriptor"], params := ["desc", "offsets", "value"], view := fun f b =>
        return .descriptorCall (← b.name f "desc") "store" [← b.expr f "offsets", ← b.expr f "value"] },
    { names := ["tl.inline_asm_elementwise"], params := ["asm", "constraints", "args", "dtype", "is_pure", "pack"]
      view := fun f b => do
        let [x, y] ← b.list f "args" | rejects f "the modeled `add.u32` takes two operands"
        return .wordAdd x y (← b.type f "dtype") },
    one ["tl.__finite_helper_resolved"] .finiteHelper,
    random ["tl.rand"] .rand ["seed", "offset"] ["n_rounds"],
    random ["tl.randn"] .randn ["seed", "offset"] ["n_rounds"],
    random ["tl.randint"] .randint ["seed", "offset"] ["n_rounds"],
    random ["tl.rand4x"] .rand4x ["seed", "offsets"] ["n_rounds"],
    random ["tl.randn4x"] .randn4x ["seed", "offset"] ["n_rounds"],
    random ["tl.randint4x"] .randint4x ["seed", "offset"] ["n_rounds"],
    random ["tl.philox"] .philox ["seed", "c0", "c1", "c2", "c3"] ["n_rounds"],
    random ["tl.philox_impl"] .philoxImpl ["c0", "c1", "c2", "c3", "k0", "k1"] ["n_rounds"],
    random ["tl.pair_uniform_to_normal"] .pairUniformToNormal ["u1", "u2"],
    random ["tl.__uniform32_profiled"] .uniform ["x"],
    { names := ["tl.__rand_profiled"], params := ["profile", "seed", "offset"], view := fun f b =>
        return .random .rand [← b.expr f "seed", ← b.expr f "offset"] },
    { names := ["tl.__philox_profiled"], params := ["profile", "seed", "c0", "c1", "c2", "c3"], view := fun f b =>
        return .random .philox (← ["seed", "c0", "c1", "c2", "c3"].mapM (b.expr f)) },
    { names := ["tl.__philox_rounds_profiled"], params := ["profile", "rounds", "seed", "c0", "c1", "c2", "c3"], view := fun f b =>
        return .random .philox (← ["seed", "c0", "c1", "c2", "c3"].mapM (b.expr f)) },
    { names := ["tl.__philox_field_profiled"], params := ["profile", "rounds", "word", "seed", "c0", "c1", "c2", "c3"]
      view := fun f b => return .random .philoxWord (← ["seed", "c0", "c1", "c2", "c3"].mapM (b.expr f)) },
    { names := ["tl.__signed_and64_profiled"], params := ["type", "x", "y"], view := fun f b =>
        return .binary .and (← b.expr f "x") (← b.expr f "y") },
    two ["tl.__signed_shift64_profiled", "tl.__unsigned_shift64_profiled"] (.binary .shr) "x" "count" ]

/-- The methods of a tensor (C 1114-1290). Each is the function of `tl` of that
name with the tensor as the first argument. -/
def tensorMethods : List String :=
  ["abs", "advance", "argmax", "argmin", "associative_scan", "atomic_add", "atomic_and", "atomic_cas", "atomic_max",
   "atomic_min", "atomic_or", "atomic_xchg", "atomic_xor", "broadcast_to", "cast", "cdiv", "ceil", "cos", "cumprod",
   "cumsum", "erf", "exp", "exp2", "expand_dims", "flip", "floor", "gather", "histogram", "log", "log2", "logical_and",
   "logical_or", "max", "min", "permute", "ravel", "reduce_or", "reshape", "rsqrt", "sigmoid", "sin", "softmax", "sort",
   "split", "sqrt", "sqrt_rn", "sum", "to", "trans", "view", "xor_sum"]

private def function? (name : String) : Option Function := functions.find? (·.names.contains name)

private partial def readsName (stx : Syntax) : Bool := stx.isIdent || stx.getArgs.any readsName

/-- The arguments that read a name. -/
private def namesIn (args : List (List Token)) : List Node :=
  -- A list that is written as a Lean term holds numbers.
  ((args.filter (!·.any (·.is ":"))).map cut).filter (readsName ·.raw)

private def callFunction (name : String) (args : List (List Token)) : Except Reject (Option ExprView) := do
  let some f := function? name | return none
  let bound ← bind name f.params args
  let view ← f.view name bound
  let parts := namesIn (f.compileTime.filterMap (bound.lookup ·))
  return some (if parts.isEmpty then view else .compileTime parts view)

/-- `x.trans(1, 0)` passes the axes one by one. -/
private def isVariadic (method : String) : Bool := ["trans", "permute", "reshape", "view", "broadcast_to"].contains method

/-- `tl.__number(5)`, also in parentheses. -/
private partial def isMarkedNumber (tokens : List Token) : Bool :=
  match tokens.filter fun token => !token.is "(" && !token.is ")" with
  | [.node stx] => !isLiteral stx && !stx.isIdent && isMarkedNumber (openTokens stx)
  | first :: _ => first.is "tl.__number"
  | [] => Bool.false

/-- `receiver.method(args)` on a tensor or pointer. -/
private def callMethod (receiver : List Token) (method : String) (args : List (List Token)) : Except Reject ExprView := do
  let subject := s!"`.{method}`"
  if method == "to" then
    -- The reader writes `tl.cast(5, x.dtype)` in this form and marks the number.
    let f := casts [subject] (bif isMarkedNumber receiver then .cast else .castMethod)
    return ← f.view subject (← bind subject f.params (receiver :: args))
  if method == "item" && args.isEmpty then return .moved "item" (cut receiver)
  unless tensorMethods.contains method do rejects subject "a tensor has no such method"
  let (args, sizes) := if isVariadic method then args.partition (argument · |>.1.isSome) else (args, [])
  match ← callFunction ("tl." ++ method) (receiver :: args) with
  | some view => return if (namesIn sizes).isEmpty then view else .compileTime (namesIn sizes) view
  | none => missing s!"the method `{method}`"

private def callArgs (args : List (List Token)) : CallArgs :=
  args.foldl (init := {}) fun all arg => match argument arg with
    | (some name, value) => { all with named := all.named ++ [(name, cut value)] }
    | (none, value) => { all with positional := all.positional ++ [cut value] }

/-! ## The view of an expression -/

private def binaryOps : List (String × BinaryOp) :=
  [("+", .add), ("-", .sub), ("*", .mul), ("/", .truediv), ("//", .floordiv), ("%", .mod), ("**", .pow), ("&", .and),
   ("|", .or), ("^", .xor), ("<<", .shl), (">>", .shr)]

private def compareOps : List (String × CompareOp) :=
  [("<", .lt), ("<=", .le), (">", .gt), (">=", .ge), ("==", .eq), ("!=", .ne)]

/-- Python reads `a and b and c` as one operation of three values. -/
private partial def operands (word : String) (x : Node) : List Node :=
  match openTokens x.raw with
  | [.node a, .word w _, b] => if w == word then operands word ⟨a⟩ ++ [cut [b]] else [x]
  | _ => [x]

/-- The name, or what a name with points asks for. -/
private def viewName (n : Name) : ExprView :=
  match dtypeOfName? n, n with
  | some type, _ => .dtype type
  | none, .str base "T" => if base == .anonymous then .name n else .moved "tl.trans" (cut [.name base (mkIdent base)])
  | none, .str base field => if base == .anonymous then .name n else .member base field
  | none, _ => .name n

/-- The questions that a dtype of Triton answers (C 442-516). -/
private def dtypeQuestions : List String :=
  ["is_fp8", "is_fp8e4nv", "is_fp8e4b8", "is_fp8e4b15", "is_fp8e5", "is_fp8e5b16", "is_fp16", "is_bf16", "is_fp32", "is_fp64",
   "is_int1", "is_int8", "is_int16", "is_int32", "is_int64", "is_uint8", "is_uint16", "is_uint32", "is_uint64", "is_floating",
   "is_standard_floating", "is_int_signed", "is_int_unsigned", "is_int", "is_bool", "is_ptr", "is_block", "is_const", "is_void",
   "get_int_max_value", "get_int_min_value"]

/-- What an expression means. `descriptors` are the names that hold a tensor
descriptor, whose methods are not those of a tensor. -/
def viewExpr (e : Node) (descriptors : List Name := []) : Except Reject ExprView := do
  let tokens := openTokens e.raw
  let none_ (_ : Unit) : Except Reject ExprView := missing s!"`{shown tokens}`"
  -- Forms without a bracket at the end
  match tokens with
  | [.node stx] =>
      if isLiteral stx then return ← literal stx
      if isDType stx then return .dtype (← typeOf tokens)
      return .same ⟨stx⟩
  | [.name `True _] => return .number (.bool (.known Bool.true))
  | [.name `False _] => return .number (.bool (.known Bool.false))
  | [.name n _] => return viewName n
  | [.word text _] =>
      if let some b := boolOfWord? text then return .number (.bool (.known b))
      if text == "None" then return .none
      if text == "end" then return .name `end
      if (elemNames.lookup text).isSome then return .dtype (← typeOf tokens)
      return ← none_ ()
  | [.word "$(" _, term, .word ")" _] => return .lean term.syntax_
  | [.word "float" _, .word "(" _, value, .word ")" _] => return .pythonFloat Bool.false value.syntax_
  | [.word "-" _, .word "float" _, .word "(" _, value, .word ")" _] => return .pythonFloat Bool.true value.syntax_
  | [x, .word "is" _, .word "None" _] => return .isNone (cut [x]) Bool.true
  | [x, .word "is" _, .word "not" _, .word "None" _] => return .isNone (cut [x]) Bool.false
  | [.name n _, .word op _, .node type] =>
      if isDType type && (op == "==" || op == "!=") then return .sameDType n (op == "==") (← typeOf [.node type])
  | _ => pure ()
  if let some (yes, _, rest) := splitAt? (·.is "if") tokens then
    let some (test, _, no) := splitAt? (·.is "else") rest | return ← none_ ()
    return .conditional (cut test) (cut yes) (cut no)
  if hasComma tokens then return .tuple ((commaParts tokens).map cut)
  match tokens with
  | .word "-" _ :: x => return .neg (cut x)
  | .word "~" _ :: x => return .invert (cut x)
  | .word "not" _ :: x => return .not (cut x)
  | [a, .word op _, b] =>
      let (a, b) := (cut [a], cut [b])
      if let some op := binaryOps.lookup op then return .binary op a b
      if let some op := compareOps.lookup op then return .compare op a b
      if op == "and" || op == "or" then
        match operands op a with
        | first :: rest => return .boolOp (op == "and") first (rest ++ [b])
        | [] => return ← none_ ()
  | _ => pure ()
  -- `( … )`, `f( … )` and `x[ … ]`
  let some (front, inner) := lastBracket? tokens | return ← none_ ()
  if tokens.getLast?.any (·.is "]") then
    let parts := commaParts inner
    if front.isEmpty then return .tuple (parts.map cut)
    -- `x[:, None]` puts in axes of length one.
    let isAxis (part : List Token) : Bool := part matches [.word ":" _] | [.word "None" _]
    if parts.all isAxis then return .moved "x[None]" (cut front)
    match parts with
    | [index] => return .component (cut front) (cut index)
    | _ => rejects "an index of a tensor" "it takes `:` and `None` only"
  else
    let args := commaParts inner
    match front.reverse with
    | [] =>
        if hasComma inner || inner.isEmpty then return .tuple (args.map cut)
        -- The brackets may hold any form.
        return .same (cut inner)
    | method :: .word "." _ :: receiver =>
        let some method := method.text? | return ← none_ ()
        match receiver with
        | [.name n _] => if descriptors.contains n then return .descriptorCall n method (args.map cut)
        | _ => pure ()
        callMethod receiver.reverse method args
    | [f] =>
        let some text := f.text? | return ← none_ ()
        if let some view ← callFunction text args then return view
        match f with
        | .name name@(.str base method) stx =>
            if base == .anonymous then return .call name (callArgs args)
            if descriptors.contains base then return .descriptorCall base method (args.map cut)
            if args.isEmpty && method == "is_fp64" then
              if let .str x "dtype" := base then return .isFp64 x
            if ["tl", "libdevice", "triton", "triton_helpers"].contains base.getRoot.toString then
              return .call name (callArgs args)
            if let .str _ "dtype" := base then
              unless dtypeQuestions.contains method do rejects s!"`.dtype.{method}`" "a dtype has no such method"
              unless args.isEmpty do rejects s!"`.dtype.{method}`" "it takes no argument"
              .error { kind := .unsupported, subject := s!"`.dtype.{method}()`"
                       reason := "compare the element type of a pointer, as in `X.dtype.element_ty == tl.float32`" }
            callMethod [.name base (mkIdentFrom stx base)] method args
        | .name name _ => return .call name (callArgs args)
        | _ => return ← none_ ()
    | _ => return ← none_ ()

/-! ## Lean terms -/

/-- What `$( … )` holds. -/
inductive LeanValue where
  /-- A named constant, or a number that a pass computed from constants. -/
  | constant (kind : ConstantKind) (term : Syntax)
  /-- A runtime argument of this type. -/
  | argument (type : Elem)
  /-- A runtime argument, an integer without a declared type. -/
  | integerArgument (natural : Bool)
  /-- No type is written. The place where the term stands decides it. -/
  | untyped (term : Syntax)

/-- Reads the marks that the passes put on a Lean term (`CallValue`). -/
def leanValue (term : Syntax) : LeanValue :=
  let term := if term.getKind == choiceKind then term[0] else term
  if !term.isOfKind ``Lean.Parser.Term.typeAscription then .untyped term else
  let value := if term[1].getKind == choiceKind then term[1][0] else term[1]
  let marked := if value.isOfKind ``Lean.Parser.Term.app && value[0].isIdent then
      match value[0].getId.eraseMacroScopes with
      | .str (.str _ "CallValue") mark => some mark
      | _ => none
    else none
  match marked with
  | some "fp32" => .argument .fp32
  | some "natural32" => .argument .int32
  | some "natural64" => .argument .int64
  | some "integer32" => .argument .int32
  | some "integer64" => .argument .int64
  | some "natural" => .integerArgument Bool.true
  | some "integer" => .integerArgument Bool.false
  | _ =>
      let type := (term[3].getArgs[0]?.getD .missing)
      let text := if type.isIdent then type.getId.eraseMacroScopes.getString! else (type.reprint.getD "").trimAscii.toString
      match text with
      | "Nat" | "ℕ" => .constant .natural value
      | "Int" | "ℤ" => .constant .integer value
      | "Bool" => .constant .bool value
      | "Real" | "ℝ" => .constant .float value
      | _ => .untyped term

/-! ## The view of a statement -/

private def updateOps : List (String × BinaryOp) :=
  binaryOps.flatMap fun (text, op) => [(text ++ "=", op)]

private def nameOf (token : List Token) : Except Reject Name :=
  match token with
  | [.name n _] => .ok n
  | [.word "_" _] => .ok `_
  | [.word "end" _] => .ok `end
  | _ => missing s!"the name `{shown token}`"

/-- `a`, `a, b` or `(a, b)` on the left of `=`. -/
private def targetOf (tokens : List Token) : Except Reject Target := do
  let inner := match tokens.head?, lastBracket? tokens with
    | some (.word "(" _), some ([], inner) => inner
    | _, _ => tokens
  if hasComma inner then return .tuple (← (commaParts inner).mapM nameOf)
  return .name (← nameOf inner)

/-- `if`, then `elif` any number of times, then `else`. -/
private def armsOf (fuel : Nat) (tokens : List Token) (arms : List (Node × Body)) : Except Reject StmtView :=
  match fuel, tokens with
  | _, [] => .ok (.branch arms #[])
  | _, [.word "else" _, .body no] => .ok (.branch arms no)
  | fuel + 1, tokens =>
      match splitAt? (· matches .body _) tokens with
      | some (.word _ _ :: test, .body yes, rest) => armsOf fuel rest (arms ++ [(cut test, yes)])
      | _ => missing s!"`{shown tokens}`"
  | _, _ => missing s!"`{shown tokens}`"

private def withParts (args : List (List Token)) (view : StmtView) : Except Reject StmtView :=
  .ok (if (namesIn args).isEmpty then view else .compileTime (namesIn args) view)

private def loopOf (tokens : List Token) (body : Body) : Except Reject StmtView := do
  let form := shown tokens
  let (.word first _ :: index :: .word "in" _ :: range) := tokens | missing s!"`{form}`"
  let index ← nameOf [index]
  let view (static : Bool) (args : List (List Token)) : Except Reject StmtView := do
    let (start, stop, step) ← match args with
      | [stop] => pure (none, some (cut stop), none)
      | [start, stop] => pure (some (cut start), some (cut stop), none)
      | [start, stop, step] => pure (some (cut start), some (cut stop), some (cut step))
      | _ => rejects s!"`{form}`" "a range takes one, two or three numbers"
    return if static then .staticFor index start stop step body else .for_ index start stop step body
  if first != "for" then
    match range with
    | .word "ascending" _ :: rest => return ← view Bool.true (commaParts rest)
    -- A pass writes the size of a negative step here.
    | .word "descending" minus :: rest => match commaParts rest with
        | [start, stop, step] => return ← view Bool.true [start, stop, .word "-" (mkAtomFrom minus "-") :: step]
        | _ => missing s!"`{form}`"
    | _ => return ← view (first == "tl.static_range") (commaParts range)
  let some ([f], args) := lastBracket? range | missing s!"`{form}`"
  let args := commaParts args
  match f.text? with
  | some "range" | some "tl.range" =>
      let notes := ["num_stages", "loop_unroll_factor", "disallow_acc_multi_buffer", "flatten", "warp_specialize", "disable_licm"]
      let bound ← bind "tl.range" (["arg1", "arg2", "step"] ++ notes) args
      withParts (notes.filterMap (bound.lookup ·)) (← view Bool.false (["arg1", "arg2", "step"].filterMap (bound.lookup ·)))
  | some "tl.static_range" => view Bool.true args
  | _ => missing s!"`{form}`"

/-- Statements that are calls of a function without a value. -/
private def callStatement (name : String) (args : List (List Token)) : Except Reject (Option StmtView) := do
  let bound (params : List String) := bind name params args
  match name with
  | "tl.store" =>
      let b ← bound ["pointer", "value", "mask", "boundary_check", "cache_modifier", "eviction_policy"]
      some <$> withParts (["boundary_check", "cache_modifier", "eviction_policy"].filterMap (b.lookup ·))
        (.store (← b.expr name "pointer") (← b.expr name "value") (b.expr? "mask"))
  | "tl.__descriptor_write" =>
      let b ← bound ["method", "block", "pointer", "mask", "value", "rows"]
      let method := match b.lookup "method" with
        | some [.node stx] => (stx.isStrLit?).getD ""
        | _ => ""
      return some (.descriptorWrite method (← b.expr name "pointer") (← b.expr name "mask") (← b.expr name "value") (b.expr? "rows"))
  | "tl.static_assert" => return some (.staticAssert (← (← bound ["cond", "msg"]).expr name "cond"))
  | "tl.device_assert" =>
      let b ← bound ["cond", "msg", "mask", "reads"]
      return some (.deviceAssert (← b.expr name "cond") (b.expr? "mask"))
  | "tl.assume" => return some (.assume (← (← bound ["cond"]).expr name "cond"))
  | "tl.static_print" | "tl.device_print" =>
      -- `reads` repeats what a pass has read in the arguments.
      let values := args.filter fun arg => (argument arg).1.isNone
      return some (.print (name == "tl.device_print") (values.map cut))
  | "tl.debug_barrier" => return some .nothing
  | "tl.async_copy" | "tl.async_wait" => rejects s!"`{name}`" "Triton 3.7.1 has no such function"
  | _ => return none

/-- What a statement means. -/
def viewStmt (s : TSyntax `tritonStmt) (descriptors : List Name := []) : Except Reject StmtView := do
  let tokens := openTokens s.raw
  let none_ (_ : Unit) : Except Reject StmtView := missing s!"`{shown tokens}`"
  match tokens with
  | [] | [.word "pass" _] | [.word ";" _] => return .nothing
  | .word "tl.evaluated" _ :: value => return .evaluate (cut value)
  | .word "tl.call_signature" _ :: _ | .word "tl.ports" _ :: _ | [.word "tl.__python_indices" _] => return .nothing
  | .word "tl.region" _ :: rest =>
      return .pointers (← (commaParts rest).mapM fun
        | .name n _ :: .word "=" _ :: type => return (n, ← typeOf type)
        | part => missing s!"`{shown part}`")
  | .word "tl.param" _ :: .name n _ :: .word ":" _ :: type
  | .word "tl.bound_argument" _ :: .name n _ :: .word ":" _ :: type
  | .word "tl.source_integer" _ :: .name n _ :: .word "=" _ :: type => return .argument n (← typeOf type)
  | [.word "tl.source_alias" _, .name n _, .word "=" _, .name f _] => return .helperAlias n f
  | [.word "tl.source_helper" _, .name n _, .word "=" _, .word f _] => return .helperAlias n f.toName
  | .word "tl.source_helper" _ :: .name n _ :: .word "(" _ :: .name x _ :: .word ")" _ :: .word "{" _ :: .word "return" _ :: rest =>
      return .helper n x (cut rest.dropLast)
  | .word "return" _ :: values =>
      let opened := match values with
        | [.node stx] => openTokens stx
        | _ => values
      return .return_ (if opened matches [.word "None" _] then [] else (commaParts values).map cut)
  | .word "while" _ :: rest => match rest.reverse with
      | .body body :: test => return .while_ (cut test.reverse) body
      | _ => return ← none_ ()
  | .word "if" _ :: _ | .word "tl.if" _ :: _ => return ← armsOf tokens.length tokens []
  | .word "for" _ :: _ | .word "tl.for" _ :: _ | .word "tl.static_range" _ :: _ => match tokens.reverse with
      | .body body :: rest => return ← loopOf rest.reverse body
      | _ => return ← none_ ()
  | _ => pure ()
  if tokens.all fun | .node stx => stx.isOfKind strLitKind | _ => Bool.false then return .nothing
  -- Assignments
  let isAssign (token : Token) : Bool := token.is "=" || token.is ":=" || updateOps.any fun (text, _) => token.is text
  if let some (left, .word op _, value) := splitAt? isAssign tokens then
    let value := cut value
    if let some op := updateOps.lookup op then return .update (← nameOf left) op value
    match left with
    | [.name n _, .word op _] => match binaryOps.lookup op with
        | some op => return .update n op value
        | none => return ← none_ ()
    | [.name n _, .word ":" _, annotation] =>
        if annotation.text? matches some "tl.constexpr" | some "constexpr" then return .assignConstexpr n value
        return .assign (.name n) value
    | _ => return .assign (← targetOf left) value
  -- Calls
  match tokens with
  | f :: .word "(" _ :: _ =>
      if let some ([_], args) := lastBracket? tokens then
        let args := commaParts args
        if let some name := f.text? then
          if let some view ← callStatement name args then return view
        if let .name (.str base "store") stx := f then
          if base != .anonymous && !descriptors.contains base then
            if let some view ← callStatement "tl.store" ([.name base (mkIdentFrom stx base)] :: args) then return view
  | _ => pure ()
  return .evaluate (cut tokens)

end VeriTile.Triton.DSL.View
