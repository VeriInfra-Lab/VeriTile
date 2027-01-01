import VeriTile.Triton.Checked.Declare

/-! `typed_kernel foo … := triton { … }` is `def foo … : ComputeKernel := triton { … }`. It also defines
`foo.typed` and `foo.consts` (`Checked/Declare.lean`), so `Accepts foo.typed (foo.consts …)` says that Triton accepts
the types of the kernel. -/

open Lean Meta Elab Command

namespace VeriTile.Triton.DSL.Checked

syntax (name := typedKernel) (docComment)? "typed_kernel " ident bracketedBinder* " := " term : command

@[command_elab typedKernel] def elabTypedKernel : CommandElab
  | `($[$doc:docComment]? typed_kernel $id:ident $bs:bracketedBinder* := $body) => do
      let base := (← getCurrNamespace) ++ id.getId
      withScope (fun s => { s with opts := triton.data.set (Elab.async.set s.opts Bool.false) base.toString }) do
        elabCommand (← `($[$doc:docComment]? def $id $bs* : ComputeKernel := $body))
      if (← get).messages.hasErrors then return
      unless (← getEnv).contains (base ++ `typed) do throwErrorAt id "no kernel was read"
      liftTermElabM do for part in [`typed, `consts] do enableRealizationsForConst (base ++ part)
  | _ => throwUnsupportedSyntax

end VeriTile.Triton.DSL.Checked
