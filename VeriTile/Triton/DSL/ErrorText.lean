import VeriTile.Triton.DSL.PythonSyntaxText
import VeriTile.Triton.DSL.Signatures

/-! What an error message says about a piece of a kernel: its text as the
author writes it, and what is known of the Triton functions it names. -/
namespace VeriTile.Triton.DSL.ErrorText
open Lean

/-- What is wrong with a name `tl.f` that the DSL does not read. -/
def languageName (name : String) : String :=
  match Signatures.meaning (name.splitOn ".") with
  | .absent message => message
  | _ => s!"{name}: the DSL does not support this function"

/-- What is wrong with a call of `name`, which is no function the DSL reads. -/
def calleeError (name : Name) : String :=
  let name := name.toString (escape := Bool.false)
  match Signatures.meaning (name.splitOn ".") with
  | .absent message => message
  | .function .. | .other => s!"{name}: the DSL does not support this function"
  | .unknown =>
      match (name.splitOn ".").reverse with
      | [_] => s!"`{name}` is not defined; a helper function is given to the call, \
          `with_triton_call … pure_functions […]`"
      | "to" :: _ :: _ => s!"`{name}`: the DSL does not read these arguments; write the dtype itself, as in `{name}(tl.float32)`"
      | _ => s!"`{name}` is not defined"

/-- What is wrong where a kernel reads the pointer `name` as a value. -/
def pointerValue (name : String) : String :=
  s!"`{name}` is a pointer, and a value is needed here, such as `tl.load({name})`"

/-- The arguments of a load without the element type that the header gave it,
which Triton source does not write there. -/
private partial def withoutElementType (args : Array Syntax) : Array Syntax := Id.run do
  let mut out := #[]
  for arg in args do
    if arg.getNumArgs ≥ 3 && arg[0].isIdent && arg[0].getId.eraseMacroScopes == `dtype then
      if out.back?.any fun last => last.isAtom && last.getAtomVal.trimAscii.toString == "," then out := out.pop
    else if arg.isOfKind nullKind then out := out.push (mkNullNode (withoutElementType arg.getArgs))
    else out := out.push arg
  return out

/-- Component `k` of a tuple variable `t`, which has the register `__tuple_t_k`
(`tupleSlot`), as `t[k]`. -/
def tupleComponent? (register : String) : Option String := do
  guard (register.startsWith "__tuple_")
  match ((register.drop 8).toString.splitOn "_").reverse with
  | index :: rest@(_ :: _) => some s!"{String.intercalate "_" rest.reverse}[{index}]"
  | _ => none

/-- The variable of a helper function whose register is
`__veritile_statement_jit_local_K_name`, as its author reads it. A register
without the name of a variable is `…`. -/
def helperLocal (register : String) : String :=
  if !register.startsWith "__veritile_statement_jit_" then register
  else match (register.drop "__veritile_statement_jit_local_".length).toString.splitOn "_" with
    | _ :: rest@(_ :: _) => String.intercalate "_" rest
    | _ => "…"

/-- The variable of which `Typing/PythonNames.lean` made this register. -/
def reusedIndex? (register : String) : Option String :=
  ["__py_", "__tensor_", "__kind_"].findSome? fun front =>
    if register.startsWith front then some (register.drop front.length).toString else none

/-- A name or word as the author wrote it: a pass spells `True` as Lean does and
names the registers it adds. -/
def authorWord (word : String) : String :=
  if word == "true" then "True" else if word == "false" then "False"
  else if word.startsWith "__veritile_statement_jit_" then helperLocal word
  else if word.startsWith "__" then (tupleComponent? word <|> reusedIndex? word).getD "…" else word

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

/-- The text of a name. A pass renames a constexpr that the kernel assigns. -/
def nameText (name : Name) : String := ((name.toString (escape := Bool.false)).splitOn " (argument)").headD ""

/-- A name as the author wrote it. -/
def shownName (name : Name) : String := authorText (nameText name)

/-- A variable in an error. `PythonReader` makes one for a value that runs an atomic. -/
def variableText (name : Name) : String :=
  if (name.toString (escape := Bool.false)).startsWith "__atomic_value_" then
    "a conditional expression or an `and` or `or` with an atomic"
  else s!"`{shownName name}`"

private partial def tokens (raw : Syntax) : List String :=
  if raw.getKind == choiceKind then tokens raw[0]
  -- `(n : Int)` around a constexpr is not written by the author.
  else if raw.isOfKind ``Lean.Parser.Term.typeAscription then tokens raw[1]
  -- Nor is the function that a pass puts around the value of a run-time argument.
  else if raw.isOfKind ``Lean.Parser.Term.app && raw[0].isIdent &&
      raw[0].getId.eraseMacroScopes.getPrefix == `VeriTile.Triton.DSL.CallValue then tokens raw[1]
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
        else if head == "tl.__rank(" then "len(" :: tokens args[1]! ++ [".", "shape", ")"]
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
  if head.startsWith "tl." && !Signatures.exported (head.drop 3).toString then
    Macro.throwErrorAt raw (languageName head)
  let callee := raw[0]
  if callee.isIdent && raw[1].isAtom && raw[1].getAtomVal.trimAscii.toString == "(" then
    Macro.throwErrorAt raw (calleeError callee.getId.eraseMacroScopes)
  Macro.throwErrorAt raw s!"the DSL does not support this {kind}: `{text}`"

end VeriTile.Triton.DSL.ErrorText
