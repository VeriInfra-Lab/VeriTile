import Lean
import Lean.Util.Diff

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

private partial def leaves : Syntax → Array (String × SourceInfo)
  | .atom info value => #[(value.trimAscii.toString, info)]
  | .ident info _ name _ => #[(name.toString, info)]
  | .node _ kind args => if kind == choiceKind then leaves args[0]! else args.flatMap leaves
  | .missing => #[]

/-- Give the parts of a form read from generated text the positions they have in
`ref`, the form it is made from: a word or mark of both keeps its place, and
what the generated text adds stands at `ref`. -/
def relocate (ref parsed : Syntax) : Syntax := Id.run do
  let whole := SourceInfo.fromRef ref
  let old := leaves ref
  let new := leaves parsed
  let mut infos := #[]
  let mut i := 0
  for (action, _) in Diff.diff (old.map (·.1)) (new.map (·.1)) do
    match action with
    | .delete => i := i + 1
    | .insert => infos := infos.push whole
    | .skip =>
        infos := infos.push (SourceInfo.fromRef (.atom old[i]!.2 ""))
        i := i + 1
  let rec go (raw : Syntax) : StateM Nat Syntax := do
    let next : StateM Nat SourceInfo := modifyGet fun n => (infos[n]?.getD whole, n + 1)
    match raw with
    | .atom _ value => return .atom (← next) value
    | .ident _ text name resolved => return .ident (← next) text name resolved
    | .node _ kind args =>
        if kind == choiceKind then
          let start ← get
          return .node .none kind (← args.mapM fun arg => do set start; go arg)
        return .node .none kind (← args.mapM go)
    | .missing => return .missing
  let located := (go parsed).run' 0 |>.run
  return match located with
    | .node _ kind args => .node whole kind args
    | other => other

end VeriTile.Triton.DSL.PythonSyntaxText
