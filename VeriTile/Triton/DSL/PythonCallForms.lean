import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.PythonSyntaxText

/-! Calls of `triton.language` functions with the arguments spelled as Python
allows: by keyword (`tl.exp(x=a)`), keyword parameters by position
(`tl.load(p, mask, 0.0)`), and a shape as a tuple (`tl.zeros((4, 2), t)`).

The grammar has one form for each function. A call that no form reads is
parsed here with a free argument list, bound to the parameters of the
function as Python binds them, and written back in the form the grammar
reads. -/

namespace VeriTile.Triton.DSL
open Lean Elab Term

syntax tritonDType : tritonMethodArg
syntax ident "=" "(" tritonExpr,*,? ")" : tritonMethodArg
syntax ident "=" "[" tritonExpr,* "]" : tritonMethodArg

/-- `python_calls "tl.exp(" …`: the free argument list for these functions. Its
priority is below `low`, which some forms of the grammar have. -/
macro "python_calls " heads:str* : command => do
  let commands ← heads.mapM fun head => do
    let word := String.ofList (head.getString.toList.filter Char.isAlphanum)
    let name := mkIdent (Name.mkSimple ("tritonPythonCall_" ++ word))
    `(syntax (name := $name) (priority := 10) $head:str tritonMethodArg,+ ","? ")" : tritonExpr)
  return ⟨mkNullNode commands⟩

python_calls "tl.exp(" "tl.exp2(" "tl.log(" "tl.log2(" "tl.sqrt(" "tl.sqrt_rn(" "tl.rsqrt(" "tl.sin(" "tl.cos("
  "tl.erf(" "tl.floor(" "tl.ceil(" "tl.abs(" "tl.sigmoid(" "tl.load(" "tl.zeros(" "tl.full(" "tl.broadcast_to("
  "tl.where(" "tl.maximum(" "tl.minimum(" "tl.clamp(" "tl.fma(" "tl.cdiv(" "tl.umulhi(" "tl.arange(" "tl.sum("
  "tl.max(" "tl.min(" "tl.join(" "tl.gather(" "tl.expand_dims(" "tl.max_constancy(" "tl.make_tensor_descriptor("
  "tl.cast(" "tl.make_block_ptr(" "tl.multiple_of(" "tl.max_contiguous("
  "tl.atomic_xchg(" "tl.atomic_cas(" "tl.atomic_add(" "tl.atomic_max(" "tl.atomic_min(" "tl.atomic_and("
  "tl.atomic_or(" "tl.atomic_xor("

/-- The same for the calls that are statements. The priority is above that of
an expression as a statement, which reads the same text. -/
macro "python_call_statements " heads:str* : command => do
  let commands ← heads.mapM fun head => do
    let word := String.ofList (head.getString.toList.filter Char.isAlphanum)
    let name := mkIdent (Name.mkSimple ("tritonPythonCallStatement_" ++ word))
    `(syntax (name := $name) (priority := 11) $head:str tritonMethodArg,+ ","? ")" : tritonStmt)
  return ⟨mkNullNode commands⟩

python_call_statements "tl.store(" "tl.atomic_xchg(" "tl.atomic_cas(" "tl.atomic_add(" "tl.atomic_max("
  "tl.atomic_min(" "tl.atomic_and(" "tl.atomic_or(" "tl.atomic_xor("

namespace PythonCallForms

/-- How the grammar reads one parameter. -/
inductive Style where
  /-- By position, required. -/
  | position
  /-- By position, a shape: written `[…]`. -/
  | shape
  /-- By keyword, required. -/
  | keyword
  /-- By keyword, a tuple: written `name=(…)`. -/
  | tuple
  /-- By keyword, optional. -/
  | option
  deriving BEq

structure Parameter where
  name : String
  style : Style

private def parameters (required : String) (options : String := "") : List Parameter :=
  let words (text : String) := (text.splitOn " ").filter (!·.isEmpty)
  (words required).map (fun word =>
    if word.startsWith "[" then ⟨((word.drop 1).dropEnd 1).toString, .shape⟩
    else if word.endsWith "=()" then ⟨(word.dropEnd 3).toString, .tuple⟩
    else if word.endsWith "=" then ⟨(word.dropEnd 1).toString, .keyword⟩
    else ⟨word, .position⟩) ++
  (words options).map (⟨·, .option⟩)

/-- The parameters of the functions above, in the order of Triton 3.7.1. -/
def signature? (head : String) : Option (List Parameter) :=
  if ["tl.exp(", "tl.exp2(", "tl.log(", "tl.log2(", "tl.sqrt(", "tl.sqrt_rn(", "tl.rsqrt(", "tl.sin(", "tl.cos(",
      "tl.erf(", "tl.floor(", "tl.ceil(", "tl.abs(", "tl.sigmoid("].contains head then some (parameters "x")
  else match head with
    | "tl.load(" => some (parameters "pointer"
        "mask other boundary_check padding_option cache_modifier eviction_policy volatile")
    | "tl.store(" => some (parameters "pointer value" "mask boundary_check cache_modifier eviction_policy")
    | "tl.atomic_cas(" => some (parameters "pointer cmp val" "sem scope")
    | "tl.atomic_xchg(" | "tl.atomic_add(" | "tl.atomic_max(" | "tl.atomic_min(" | "tl.atomic_and("
    | "tl.atomic_or(" | "tl.atomic_xor(" => some (parameters "pointer val" "mask sem scope")
    | "tl.zeros(" => some (parameters "[shape] dtype=")
    | "tl.full(" => some (parameters "[shape] value dtype=")
    | "tl.where(" => some (parameters "condition x y")
    | "tl.maximum(" | "tl.minimum(" => some (parameters "x y" "propagate_nan")
    | "tl.clamp(" => some (parameters "x min max" "propagate_nan")
    | "tl.fma(" => some (parameters "x y z")
    | "tl.cdiv(" => some (parameters "x div")
    | "tl.umulhi(" => some (parameters "x y")
    | "tl.arange(" => some (parameters "start end")
    | "tl.sum(" => some (parameters "input" "axis keep_dims dtype")
    | "tl.max(" | "tl.min(" => some (parameters "input"
        "axis return_indices return_indices_tie_break_left keep_dims")
    | "tl.join(" => some (parameters "a b")
    | "tl.gather(" => some (parameters "src index axis")
    | "tl.expand_dims(" => some (parameters "input axis")
    | "tl.max_constancy(" | "tl.multiple_of(" | "tl.max_contiguous(" => some (parameters "input [values]")
    | "tl.make_block_ptr(" => some (parameters
        "base= shape=() strides=() offsets=() block_shape=() order=()")
    | "tl.make_tensor_descriptor(" => some (parameters "base [shape] [strides] [block_shape]" "padding_option")
    | "tl.cast(" => some (parameters "input dtype" "fp_downcast_rounding bitcast")
    | _ => none

/-- A shape argument in the grammar's spelling: a tuple or a list as `[…]`,
and `x.shape` as `[x.shape]`, which is read where the shape of `x` is known. -/
private def shapeText (text : String) : String :=
  let text := text.trimAscii.toString
  if text.startsWith "(" && text.endsWith ")" then
    let inner := ((text.drop 1).dropEnd 1).toString.trimAscii.toString
    if inner.endsWith "," then "[" ++ (inner.dropEnd 1).toString ++ "]"
    else if inner.isEmpty || inner.contains ',' then "[" ++ inner ++ "]" else text
  else if text.endsWith ".shape" then "[" ++ text ++ "]"
  else text

/-- `name=value`, when an argument is a keyword argument. -/
private def keyword? (text : String) : Option (String × String) :=
  let name := String.ofList (text.toList.takeWhile fun c => c.isAlphanum || c == '_')
  let rest := (text.drop name.length).toString.trimAsciiStart.toString
  if !name.isEmpty && rest.startsWith "=" && !rest.startsWith "==" then
    some (name, (rest.drop 1).toString.trimAscii.toString)
  else none

def isCall (raw : Syntax) : Bool :=
  match raw.getKind with
  | .str _ name => name.startsWith "tritonPythonCall"
  | _ => Bool.false

/-- The same call in the form the grammar reads. -/
def bind (raw : Syntax) : Except String String := do
  let head := raw[0].getAtomVal.trimAscii.toString
  let shown := (head.dropEnd 1).toString
  let arguments := (raw[1].getSepArgs.toList.map fun arg =>
    (PythonSyntaxText.render arg).trimAscii.toString)
  if head == "tl.broadcast_to(" then
    let input :: dims := arguments | throw "tl.broadcast_to: missing a required argument: 'input'"
    let shape := match dims with
      | [one] => let text := shapeText one
          if text.startsWith "[" then text else "[" ++ text ++ "]"
      | _ => "[" ++ String.intercalate ", " dims ++ "]"
    return head ++ input ++ ", " ++ shape ++ ")"
  let some params := signature? head | throw s!"{shown}: this argument list is not supported"
  let mut bound : List (String × String) := []
  let mut next := params
  let mut keywords := Bool.false
  let mut positional := 0
  for argument in arguments do
    match keyword? argument with
    | some (name, value) =>
        keywords := Bool.true
        unless params.any (·.name == name) do throw s!"{shown}: got an unexpected keyword argument '{name}'"
        if bound.any (·.1 == name) then throw s!"{shown}: multiple values for argument '{name}'"
        bound := bound ++ [(name, value)]
    | none =>
        if keywords then throw s!"{shown}: positional argument follows keyword argument"
        let param :: rest := next | throw s!"{shown}: too many positional arguments"
        bound := bound ++ [(param.name, argument)]
        positional := positional + 1
        next := rest
  -- Triton visits the keyword arguments of a call first, then the positional
  -- ones, each in the order they are written. An argument that is a keyword
  -- in the call and not in the grammar, or the other way round, moves.
  let readsMemory (value : String) : Bool :=
    (value.splitOn "tl.atomic_").length > 1 || (value.splitOn "tl.load(").length > 1
  let isKeyword (name : String) : Bool := params.any fun param =>
    param.name == name && param.style != .position && param.style != .shape
  let written := (bound.drop positional ++ bound.take positional).filter (readsMemory ·.2)
  let inOrder := params.filterMap fun param => bound.find? (·.1 == param.name)
  let read := (inOrder.filter (isKeyword ·.1) ++ inOrder.filter (!isKeyword ·.1)).filter (readsMemory ·.2)
  if read != written && written.any (fun (_, value) => (value.splitOn "tl.atomic_").length > 1) then
    throw s!"{shown}: an argument calls an atomic, and Triton evaluates these arguments in another order than \
      the DSL (keyword arguments first, then positional ones); assign the arguments to variables first"
  let mut out : List String := []
  for param in params do
    match bound.find? (·.1 == param.name) with
    | none =>
        unless param.style == .option do throw s!"{shown}: missing a required argument: '{param.name}'"
    | some (_, value) =>
        out := out ++ [match param.style with
          | .position => value
          | .shape => shapeText value
          | .tuple =>
              let value := value.trimAscii.toString
              param.name ++ "=" ++ (if value.startsWith "[" && value.endsWith "]" then
                "(" ++ ((value.drop 1).dropEnd 1).toString ++ ")" else value)
          | .keyword | .option => param.name ++ "=" ++ value]
  return head ++ String.intercalate ", " out ++ ")"

/-- The forms that a module for pasted bodies reads by a production of its own,
in the form of the grammar here: a shape as a tuple, the arguments of
`tl.make_block_ptr` by position, and an assignment to two names. -/
private def canonical (raw : Syntax) : TermElabM Syntax := do
  -- Several productions may read one text. They stay apart unless the forms
  -- below made them one.
  if raw.getKind == choiceKind then
    return if raw.getArgs.all fun other => other.structEq raw[0] then raw[0] else raw
  let args := raw.getArgs
  let word (i : Nat) : String := match args[i]? with
    | some arg => if arg.isAtom then arg.getAtomVal.trimAscii.toString else ""
    | none => ""
  if args.size == 7 && word 1 == "," && word 3 == "=" && word 5 == "," && args[0]!.isIdent && args[2]!.isIdent then
    let a : TSyntax `ident := ⟨args[0]!⟩
    let b : TSyntax `ident := ⟨args[2]!⟩
    let x : TSyntax `tritonExpr := ⟨args[4]!⟩
    let y : TSyntax `tritonExpr := ⟨args[6]!⟩
    return ← withRef raw `(tritonStmt| $a:ident, $b:ident = $x:tritonExpr, $y:tritonExpr)
  let render (stx : Syntax) : String := (PythonSyntaxText.render stx).trimAscii.toString
  let text? : Option String :=
    if ["tl.zeros(", "tl.full("].contains (word 0) && word 1 == "(" then
      let (dims, rest) := if word 2 == ")" then ([], args.toList.drop 3)
        else (args[2]!.getSepArgs.toList.map render, args.toList.drop 4)
      some (word 0 ++ "[" ++ String.intercalate ", " dims ++ "]" ++ String.join (rest.map (render · ++ " ")))
    else if word 0 == "tl.make_block_ptr(" && word 2 == "," && word 3 == "(" then
      let groups := (List.range args.size).filterMap fun i =>
        if i > 2 && word (i-1) == "(" then some ("(" ++ String.intercalate ", " (args[i]!.getSepArgs.toList.map render) ++ ")") else none
      let names := ["shape", "strides", "offsets", "block_shape", "order"]
      if groups.length == names.length then
        some (word 0 ++ render args[1]! ++ ", " ++
          String.intercalate ", " ((names.zip groups).map fun (name, group) => name ++ "=" ++ group) ++ ")")
      else none
    else none
  let some text := text? | return raw
  match Parser.runParserCategory (← getEnv) `tritonExpr text with
  | .ok parsed => return PythonSyntaxText.relocate raw parsed
  | .error message => throwErrorAt raw "{message}"

/-- The receiver and the name of the method in `x.method`, with the arguments. -/
private def dottedMethod? (callee : Syntax) (arguments : List String) :
    Option (String × String × List String) :=
  match callee.getId.eraseMacroScopes with
  | .str value method => some (value.toString, method, arguments)
  | _ => none

/-- Rewrite every such call inside a statement. -/
partial def lower (raw : Syntax) : TermElabM Syntax := do
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let raw := raw.setArgs (← raw.getArgs.mapM lower)
  -- `x.to(dtype=t)`, `x.cast(t)` and `x.cast(dtype=t)` are `x.to(t)`.
  let text (stx : Syntax) : String := (PythonSyntaxText.render stx).trimAscii.toString
  let method? : Option (String × String × List String) :=
    if raw.getKind == ``tritonDottedTensorMethodCall then
      dottedMethod? raw[0] (raw[2].getSepArgs.toList.map text)
    else if raw.getKind == ``tritonDottedIdentMethodCast || raw.getKind == ``tritonSourceHelperCall then
      dottedMethod? raw[0] [text raw[2]]
    else if raw.getKind == ``tritonTensorMethodCall then
      some (text raw[0], toString raw[2].getId.eraseMacroScopes, raw[4].getSepArgs.toList.map text)
    else if raw.getKind == ``tritonMethodCastKeyword then
      some (text raw[0], "to", ("dtype=" ++ text raw[6]) :: raw[7].getArgs.toList.map fun arg => text arg[1])
    else none
  if let some (value, name, first :: rest) := method? then
    let target := match keyword? first with
      | some ("dtype", target) => target
      | _ => first
    if name == "cast" || (name == "to" && target != first) then
      match Parser.runParserCategory (← getEnv) `tritonExpr
          (value ++ ".to(" ++ ", ".intercalate (target :: rest) ++ ")") with
      | .ok parsed => return PythonSyntaxText.relocate raw parsed
      | .error message => throwErrorAt raw "{message}"
  let raw ← canonical raw
  unless isCall raw do return raw
  let category := match raw.getKind with
    | .str _ name => if name.startsWith "tritonPythonCallStatement" then `tritonStmt else `tritonExpr
    | _ => `tritonExpr
  match bind raw with
  | .error message => throwErrorAt raw "{message}"
  | .ok text =>
      match Parser.runParserCategory (← getEnv) category text with
      | .ok parsed =>
          if isCall parsed then
            -- `tl.cast(x, y.dtype)` is `x.to(y.dtype)`; the grammar reads a type
            -- that a name gives in the method.
            if parsed[0].getAtomVal.trimAscii.toString == "tl.cast(" then
              if let [value, target] := parsed[1].getSepArgs.toList then
                let target := (PythonSyntaxText.render target).trimAscii.toString
                if target.all fun c => c.isAlphanum || c == '_' || c == '.' then
                  let value := (PythonSyntaxText.render value).trimAscii.toString
                  if let .ok cast := Parser.runParserCategory (← getEnv) category
                      ("(" ++ value ++ ").to(" ++ target ++ ")") then
                    return PythonSyntaxText.relocate raw cast
            throwErrorAt raw "the call `{text}` has an argument the DSL does not read there"
          return PythonSyntaxText.relocate raw parsed
      | .error message => throwErrorAt raw "{message}"

end PythonCallForms
end VeriTile.Triton.DSL
