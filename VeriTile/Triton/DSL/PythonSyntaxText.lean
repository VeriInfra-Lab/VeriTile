import Lean

/-! A parsed form written back as source text, for a pass that reads it again
as another form. -/
namespace VeriTile.Triton.DSL.PythonSyntaxText
open Lean

private partial def tokens : Syntax → List String
  | .atom _ value => [value]
  | .ident _ spelling _ _ => [spelling.toString]
  | .node _ kind args => if kind == choiceKind then tokens args[0]! else args.toList.flatMap tokens
  | .missing => []

/-- The tokens of a form, separated by blanks where two words would meet. -/
def render (raw : Syntax) : String := Id.run do
  let mut out := ""
  let mut previous := ""
  for token in tokens raw do
    if !out.isEmpty && token != "." && token != "(" && token != "[" && previous != "." then out := out ++ " "
    out := out ++ token
    previous := token
  return out

/-- Give the parts of a form read from generated text the position of `ref`. -/
partial def relocate (ref : Syntax) : Syntax → Syntax
  | .node _ kind args => .node (SourceInfo.fromRef ref) kind (args.map (relocate ref))
  | .atom _ value => .atom (SourceInfo.fromRef ref) value
  | .ident _ raw value resolved => .ident (SourceInfo.fromRef ref) raw value resolved
  | .missing => .missing

end VeriTile.Triton.DSL.PythonSyntaxText
