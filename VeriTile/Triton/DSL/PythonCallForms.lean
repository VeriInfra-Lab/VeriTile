import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.PythonReader
import VeriTile.Triton.DSL.PythonSyntaxText

/-! Calls in the internal form that are spelled as Python allows and not as the
grammar has them.

`PythonReader` writes every call of a `triton { … }` body in the form of the
grammar before the body is parsed. A pasted body goes through passes that read
its syntax, so its calls are parsed first, here with a free argument list, and
written in the form of the grammar by the same reader. -/

namespace VeriTile.Triton.DSL
open Lean Elab Term

syntax tritonDType : tritonMethodArg
syntax ident "=" "(" tritonExpr,*,? ")" : tritonMethodArg
syntax ident "=" "[" tritonExpr,* "]" : tritonMethodArg
syntax ("propagate_nan=")? "tl.PropagateNan.ALL" : tritonMethodArg
syntax ("propagate_nan=")? "tl.PropagateNan.NONE" : tritonMethodArg

/-- A free argument list for each function of `Signatures`. The priority of an
expression is below `low`, which some forms of the grammar have; that of a
statement is above an expression as a statement, which reads the same text. -/
elab "declare_python_calls" : command => do
  let declare (head : String) (function : Signatures.Function) : Command.CommandElabM Unit := do
    if function.parameters.isEmpty then return
    let word := String.ofList (head.toList.map fun c => if c.isAlphanum then c else '_')
    let literal := Syntax.mkStrLit head
    let atomic := function.name.startsWith "atomic_"
    if function.result == .value then
      let name := mkIdent (Name.mkSimple ("tritonPythonCall_" ++ word))
      Command.elabCommand (← `(syntax (name := $name) (priority := 10) $literal:str tritonMethodArg,* ","? ")" : tritonExpr))
    if function.result == .none || atomic then
      let name := mkIdent (Name.mkSimple ("tritonPythonCallStatement_" ++ word))
      Command.elabCommand (← `(syntax (name := $name) (priority := 11) $literal:str tritonMethodArg,* ","? ")" : tritonStmt))
  for function in Signatures.functions do
    -- The two calls on a tensor descriptor are read as calls of a name.
    if function.name.endsWith "_tensor_descriptor" && function.name != "make_tensor_descriptor" then continue
    declare s!"tl.{function.name}(" function
    if Signatures.mathNames.contains function.name then declare s!"tl.math.{function.name}(" function
  for function in Signatures.deviceFunctions do
    declare s!"libdevice.{function.name}(" function
    declare s!"tl.extra.cuda.libdevice.{function.name}(" function

declare_python_calls

/-- The names bound by `d = tl.make_tensor_descriptor(…)`, at any depth. A
method of such a name is a tensor-descriptor method, not a tensor member. -/
partial def tensorDescriptorNames (stx : Syntax) : List String :=
  match stx with
  | .node _ _ args =>
      let here :=
        if args.size ≥ 3 && args[0]!.isIdent &&
            (args.any fun a => a.getKind == ``tritonMakeTensorDescriptor ||
              a.getKind == ``tritonMakeTensorDescriptorPositional ||
              a.getKind == `VeriTile.Triton.DSL.tritonPythonCall_tl_make_tensor_descriptor_) then
          [args[0]!.getId.eraseMacroScopes.toString]
        else []
      here ++ args.toList.flatMap tensorDescriptorNames
  | _ => []

namespace PythonCallForms

private def isCall (raw : Syntax) : Bool :=
  match raw.getKind with
  | .str _ name => name.startsWith "tritonPythonCall"
  | _ => Bool.false

private def word (raw : Syntax) (i : Nat) : String :=
  let arg := raw[i]
  if arg.isAtom then arg.getAtomVal.trimAscii.toString else ""

/-- A method call of a tensor. `x.to(t)` has forms of its own. -/
private def isMethod (names : PythonReader.Names) (raw : Syntax) : Bool :=
  let converts (arguments : Syntax) : Bool :=
    arguments.getSepArgs.size > 1 || (PythonSyntaxText.render arguments).contains '='
  if raw.getKind == ``tritonTensorMethodCall then
    raw.getNumArgs == 6 && (raw[2].getId.eraseMacroScopes != `to || converts raw[4])
  else if [``tritonDottedTensorMethodCall, ``tritonSourceHelperCall, ``tritonSourceIsFP64Dotted,
      ``tritonDescriptorCall].contains raw.getKind then
    match raw[0].getId.eraseMacroScopes.components.map toString |>.reverse with
    | ["len"] => raw.getKind == ``tritonSourceHelperCall
    | "to" :: _ :: _ => raw.getKind == ``tritonDottedTensorMethodCall && converts raw[2]
    | name :: owner@(_ :: _) =>
        Signatures.tensorMethods.contains name && !["tl", "triton", "libdevice", "triton_helpers", "math"].contains (owner.getLast?.getD "") &&
          !(owner.length == 1 && names.descriptors.contains (owner.headD ""))
    | _ => Bool.false
  else Bool.false

/-- A form that a module for pasted bodies declares: a shape as a tuple, or the
arguments of `tl.make_block_ptr` by position. -/
private def isTupleForm (raw : Syntax) : Bool :=
  (["tl.zeros(", "tl.full("].contains (word raw 0) && word raw 1 == "(") ||
    (word raw 0 == "tl.make_block_ptr(" && word raw 2 == "," && word raw 3 == "(")

/-- Rewrite every such call inside a statement. -/
partial def lower (names : PythonReader.Names) (raw : Syntax) : TermElabM Syntax := do
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return raw
  let raw := raw.setArgs (← raw.getArgs.mapM (lower names))
  -- Several productions may read one text. They stay apart unless the calls in
  -- them made them one.
  if raw.getKind == choiceKind then
    return if raw.getArgs.all fun other => other.structEq raw[0] then raw[0] else raw
  if raw.getNumArgs == 7 && word raw 1 == "," && word raw 3 == "=" && word raw 5 == "," &&
      raw[0].isIdent && raw[2].isIdent then
    let a : TSyntax `ident := ⟨raw[0]⟩
    let b : TSyntax `ident := ⟨raw[2]⟩
    let x : TSyntax `tritonExpr := ⟨raw[4]⟩
    let y : TSyntax `tritonExpr := ⟨raw[6]⟩
    return ← withRef raw `(tritonStmt| $a:ident, $b:ident = $x:tritonExpr, $y:tritonExpr)
  unless isCall raw || isMethod names raw || isTupleForm raw do return raw
  let statement := raw.getKind == ``tritonDescriptorCall ||
    (raw.getKind.toString.splitOn "tritonPythonCallStatement").length > 1
  match PythonReader.rewriteCall names statement (PythonSyntaxText.render raw) with
  | .error message => throwErrorAt raw "{message}"
  | .ok text =>
      match Parser.runParserCategory (← getEnv) (if statement then `tritonStmt else `tritonExpr) text with
      | .ok parsed =>
          if isCall parsed then
            throwErrorAt raw "the call `{text}` has an argument the DSL does not read there"
          return PythonSyntaxText.relocate raw parsed
      | .error _ => throwErrorAt raw "the DSL does not read the call `{text}`"

end PythonCallForms
end VeriTile.Triton.DSL
