import VeriTile.Triton.DSL.PythonSyntaxText

/-! What an error message says about a piece of a kernel: its text as the
author writes it, and what is known of the Triton functions it names. -/
namespace VeriTile.Triton.DSL.ErrorText
open Lean

/-- The names of `triton.language` in Triton 3.7.1. -/
def languageNames : List String :=
  ["PropagateNan", "TRITON_MAX_TENSOR_NUMEL", "abs", "add", "advance", "arange", "argmax", "argmin",
   "associative_scan", "assume", "atomic_add", "atomic_and", "atomic_cas", "atomic_max", "atomic_min",
   "atomic_or", "atomic_xchg", "atomic_xor", "bfloat16", "bitonic_merge", "block_type", "broadcast",
   "broadcast_to", "cast", "cat", "cdiv", "ceil", "clamp", "condition", "const", "constexpr",
   "constexpr_type", "cos", "cumprod", "cumsum", "debug_barrier", "device_assert", "device_print",
   "div_rn", "dot", "dot_scaled", "dtype", "erf", "exp", "exp2", "expand_dims", "extra", "fdiv", "flip",
   "float16", "float32", "float64", "float8e4b15", "float8e4b8", "float8e4nv", "float8e5", "float8e5b16",
   "floor", "fma", "full", "gather", "histogram", "inline_asm_elementwise", "int1", "int16", "int32",
   "int64", "int8", "interleave", "join", "load", "load_tensor_descriptor", "log", "log2",
   "make_block_ptr", "make_tensor_descriptor", "map_elementwise", "math", "max", "max_constancy",
   "max_contiguous", "maximum", "min", "minimum", "mul", "multiple_of", "num_programs",
   "pair_uniform_to_normal", "permute", "philox", "philox_impl", "pi32_t", "pointer_type", "program_id",
   "rand", "rand4x", "randint", "randint4x", "randn", "randn4x", "range", "ravel", "reduce", "reduce_or",
   "reshape", "rsqrt", "sigmoid", "sin", "slice", "softmax", "sort", "split", "sqrt", "sqrt_rn", "squeeze",
   "static_assert", "static_print", "static_range", "store", "store_tensor_descriptor", "sub", "sum",
   "swizzle2d", "target_info", "tensor", "tensor_descriptor", "to_tensor", "topk", "trans", "tuple",
   "uint16", "uint32", "uint64", "uint8", "uint_to_uniform_float", "umulhi", "unsqueeze", "view", "void",
   "where", "xor_sum", "zeros", "zeros_like"]

/-- The members of a tensor in Triton 3.7.1. -/
def tensorMembers : List String :=
  ["T", "abs", "advance", "argmax", "argmin", "associative_scan", "atomic_add", "atomic_and", "atomic_cas",
   "atomic_max", "atomic_min", "atomic_or", "atomic_xchg", "atomic_xor", "broadcast_to", "cast", "cdiv",
   "ceil", "cos", "cumprod", "cumsum", "dtype", "erf", "exp", "exp2", "expand_dims", "flip", "floor",
   "gather", "histogram", "item", "log", "log2", "logical_and", "logical_or", "max", "min", "permute",
   "ravel", "reduce", "reduce_or", "reshape", "rsqrt", "shape", "sigmoid", "sin", "softmax", "sort",
   "split", "sqrt", "sqrt_rn", "store", "sum", "to", "trans", "type", "view", "xor_sum"]

/-- What is wrong with a name `tl.f` that the DSL does not read. -/
def languageName (name : String) : String :=
  let member := (name.drop 3).toString
  if member.contains '.' || languageNames.contains member then
    s!"the DSL does not support `{name}`"
  else s!"Triton 3.7.1 has no function `{name}`"

/-- What is wrong with a call of `name`, which is no function the DSL reads. -/
def calleeError (name : Name) : String :=
  let written := name.toString (escape := Bool.false)
  if name.getRoot == `tl then
    let text := languageName written
    if text.startsWith "Triton" then text else text ++ "; see documents/TritonSubset.md"
  else match name with
    | .str .anonymous _ =>
        if ["abs", "bool", "dict", "divmod", "enumerate", "getattr", "hasattr", "int", "isinstance", "len", "list",
            "pow", "print", "range", "reversed", "round", "set", "slice", "sorted", "str", "sum", "super", "tuple",
            "type", "zip"].contains written then s!"the DSL does not support the Python function `{written}` here"
        else s!"`{written}` is not defined; a helper function is given to the call, \
          `with_triton_call … pure_functions […]`"
    | .str receiver member =>
        if [`libdevice, `triton].contains receiver.getRoot || tensorMembers.contains member then
          s!"the DSL does not support `{written}`"
        else s!"a tensor has no member `{member}`"
    | _ => s!"the DSL does not support `{written}`"

/-- What is wrong where a kernel reads the pointer `name` as a value. -/
def pointerValue (name : String) : String :=
  s!"`{name}` is a pointer, and a value is needed here, such as `tl.load({name})`"

/-- The arguments of a load without the element type that the header gave it,
which Triton source does not write there. -/
private partial def withoutElementType (args : Array Syntax) : Array Syntax := Id.run do
  let mut out := #[]
  for arg in args do
    if arg.getNumArgs ≥ 3 && arg[0].isIdent && arg[0].getId == `dtype then
      if out.back?.any fun last => last.isAtom && last.getAtomVal.trimAscii.toString == "," then out := out.pop
    else if arg.isOfKind nullKind then out := out.push (mkNullNode (withoutElementType arg.getArgs))
    else out := out.push arg
  return out

/-- A name or word as the author wrote it: a pass spells `True` as Lean does and
names the registers it adds. -/
def authorWord (word : String) : String :=
  if word == "true" then "True" else if word == "false" then "False"
  else if word.startsWith "__veritile_" then "…" else word

/-- The words of a text by `authorWord`. -/
def authorText (text : String) : String := Id.run do
  let mut out := ""
  let mut word := ""
  for c in text.toList do
    if c == '«' || c == '»' then continue
    if c.isAlphanum || c == '_' then word := word.push c
    else
      out := out ++ (if word.isEmpty then "" else authorWord word) |>.push c
      word := ""
  return out ++ (if word.isEmpty then "" else authorWord word)

private partial def tokens (raw : Syntax) : List String :=
  if raw.getKind == choiceKind then tokens raw[0]
  -- `(n : Int)` around a constexpr is not written by the author.
  else if raw.isOfKind ``Lean.Parser.Term.typeAscription then tokens raw[1]
  else if raw.isOfKind ``Lean.Parser.Term.paren then
    match raw[1].getKind with
    | ``Lean.Parser.Term.typeAscription | ``Lean.Parser.Term.paren => tokens raw[1]
    | _ => "(" :: tokens raw[1] ++ [")"]
  else match raw with
    | .atom _ value => [authorWord value.trimAscii.toString]
    | .ident _ _ name _ =>
        let text := name.eraseMacroScopes.toString (escape := Bool.false)
        [authorWord ((text.splitOn " (argument)").head!)]
    | .node _ _ args =>
        let head := if args.size > 0 && args[0]!.isAtom then args[0]!.getAtomVal.trimAscii.toString else ""
        if head == "$(" then args.toList.tail.dropLast.flatMap tokens
        else if head == "tl.implicit_store_cast(" then tokens args[1]!
        else if head == "tl.load(" then (withoutElementType args).toList.flatMap tokens
        else args.toList.flatMap tokens
    | .missing => []

private def words : List String :=
  ["if", "elif", "else", "for", "in", "while", "and", "or", "not", "return", "is", "assert", "with"]

/-- The text of a form with the blanks Python code usually has. Of a statement
with a suite it is the header. -/
def shown (raw : Syntax) : String := Id.run do
  let mut out := ""
  let mut previous := ""
  -- After an operator, an opening bracket or a comma, `-` and `~` are signs.
  let mut operand := Bool.true
  let mut sign := Bool.false
  let mut depth := 0
  for token in tokens raw do
    if token == "{" then
      out := out ++ ":"
      break
    if token.isEmpty then continue
    let first := token.front
    let opens := first == '(' || first == '['
    let tight := previous.isEmpty || previous.endsWith "(" || previous.endsWith "[" || previous.endsWith "." ||
      sign || [')', ']', ',', '.', ':'].contains first && token != ":=" || (opens && !operand) ||
      (depth > 0 && (token == "=" || previous == "="))
    unless tight do out := out ++ " "
    out := out ++ token
    for ch in token.toList do
      if ch == '(' || ch == '[' then depth := depth + 1
      if ch == ')' || ch == ']' then depth := depth - 1
    sign := operand && (token == "-" || token == "~" || token == "+")
    operand := words.contains token ||
      !(token.back.isAlphanum || token.back == '_' || token.back == ')' || token.back == ']' || token.back == '"')
    previous := token
  return if out.length ≤ 90 then out else (out.take 87).toString ++ "..."

/-- Reject a form that no rule of the DSL reads, at its place. -/
def unsupported {α : Type} (raw : Syntax) (kind : String := "expression") : MacroM α := do
  let text := shown raw
  let head := (text.takeWhile fun c => c.isAlphanum || c == '_' || c == '.').toString
  if head.startsWith "tl." && !languageNames.contains (head.drop 3).toString then
    Macro.throwErrorAt raw (languageName head)
  let callee := raw[0]
  if callee.isIdent && raw[1].isAtom && raw[1].getAtomVal.trimAscii.toString == "(" then
    Macro.throwErrorAt raw (calleeError callee.getId.eraseMacroScopes)
  Macro.throwErrorAt raw s!"the DSL does not support this {kind}: `{text}`"

end VeriTile.Triton.DSL.ErrorText
