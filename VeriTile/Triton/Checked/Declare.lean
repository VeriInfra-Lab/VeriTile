import VeriTile.Triton.Checked.Quote
import VeriTile.Triton.Checked.Read

/-
The data of a kernel as declarations, for theorems about it.

`typed_kernel foo` (`Checked/Command.lean`) sets the option `triton.data` to `foo`. The walk then defines
`foo.typed`, the kernel, and `foo.consts`, its constants for the arguments of `foo`.
-/

open Lean Meta Elab Term

namespace VeriTile.Triton.DSL.Checked

register_option triton.data : String := {
  defValue := ""
  descr := "the declaration that gets the data of the kernel being elaborated; `typed_kernel` sets it" }

/-- Defines the data of the kernel, if `typed_kernel` asks for it. -/
def declareData (reading : Reading) : TermElabM Unit := do
  let base := triton.data.get (← getOptions)
  if base.isEmpty then return
  let base := base.toName
  if (← getEnv).contains (base ++ `typed) then return
  let (k, s) ← match (kernel reading).run {} with
    | .ok found => pure found
    | .error reason => throwError "no data: {reason}"
  let env ← zetaReduce (← (← values reading s).env)
  let parameters := (← getLCtx).decls.toList.filterMap fun
    | some d => if d.isAuxDecl || d.isImplementationDetail || d.isLet then none else some d.toExpr
    | none => none
  let constants ← instantiateMVars (← mkLambdaFVars parameters.toArray env)
  for (part, value) in [(`typed, k.toExpr), (`consts, constants)] do
    let decl := { name := base ++ part, levelParams := [], type := ← inferType value, value, hints := .abbrev, safety := .safe }
    if part == `typed then addAndCompile (.defnDecl decl) else addDecl (.defnDecl decl)

end VeriTile.Triton.DSL.Checked
