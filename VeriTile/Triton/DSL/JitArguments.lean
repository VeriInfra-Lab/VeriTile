import VeriTile.Triton.DSL.Expansion.PythonForms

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
    ["(", ")", "+", "-", "*", "/", "//", "%", "<", "<=", ">", ">=", "==", "!=", "and", "or", "not",
      "True", "False", "true", "false", "if", "else"].contains text || text.front.isDigit
  else if raw.getKind == choiceKind then isConstant constants raw[0]
  else !raw.isMissing && raw.getArgs.all (isConstant constants)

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

/-- The statements of the call with `value` for the parameter `name`. -/
private def placeOne (name : Name) (value : TSyntax `tritonExpr) (statements : Array (TSyntax `tritonStmt)) :
    MacroM (Array (TSyntax `tritonStmt)) := do
  let mut number := Bool.true
  let mut out := #[]
  for st in statements do
    unless number do out := out.push st; continue
    unless (PythonForms.writtenNames st.raw).contains name do
      out := out.push ⟨← read name value st.raw⟩
      continue
    let args := st.raw.getArgs
    let assignment? := args.findIdx? fun arg => ["=", ":="].contains (word arg) || (operation? (word arg)).isSome
    if args.any (word · == "{") || assignment?.isNone then
      Macro.throwErrorAt st "the call gives a number for a parameter of this helper function, and the function \
        assigns the parameter inside a block; Triton keeps the number there, and the DSL does not read this. \
        Assign the parameter to another name first"
    let equal := assignment?.get!
    number := Bool.false
    match operation? (word args[equal]!) with
    | none =>
        let values ← (args.extract (equal + 1) args.size).mapM (read name value)
        out := out.push ⟨st.raw.setArgs (args.extract 0 (equal + 1) ++ values)⟩
    | some operator =>
        let id := mkIdent name
        let change : TSyntax `tritonExpr := ⟨← read name value args[equal + 1]!⟩
        let result ← match operator with
          | "+" => `(tritonExpr| $value:tritonExpr + ($change:tritonExpr))
          | "-" => `(tritonExpr| $value:tritonExpr - ($change:tritonExpr))
          | "*" => `(tritonExpr| $value:tritonExpr * ($change:tritonExpr))
          | "/" => `(tritonExpr| $value:tritonExpr / ($change:tritonExpr))
          | _ => `(tritonExpr| $value:tritonExpr >> ($change:tritonExpr))
        out := out.push (← `(tritonStmt| $id:ident = $result:tritonExpr))
  return out

/-- The statements of the call with each number at the reads of its parameter. -/
def place (numbers : List (Name × TSyntax `tritonExpr)) (statements : Array (TSyntax `tritonStmt)) :
    MacroM (Array (TSyntax `tritonStmt)) :=
  numbers.foldlM (init := statements) fun statements (name, value) => do
    let value ← match value with
      | `(tritonExpr| $_:ident) | `(tritonExpr| $_:num) | `(tritonExpr| $_:scientific)
      | `(tritonExpr| ($_:tritonExpr)) => pure value
      | _ => `(tritonExpr| ($value:tritonExpr))
    placeOne name value statements

end VeriTile.Triton.DSL.JitArguments
