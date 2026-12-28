import Lean.Elab.SyntheticMVars

/-! Operands that a statement evaluates and that no term of the kernel holds,
such as the arguments of `tl.static_print`. -/

namespace VeriTile.Triton.DSL
open Lean Elab Term

/-- `evaluated% [e, …] t` is `t`. The terms `e` are elaborated, so an unknown
name among them is an error. -/
syntax (name := evaluatedTerms) "evaluated% " "[" term,* "]" term : term

@[term_elab evaluatedTerms] def elabEvaluatedTerms : TermElab := fun stx expected => do
  let `(evaluated% [$terms,*] $body) := stx | throwUnsupportedSyntax
  for term in terms.getElems do discard <| withRef term <| elabTermAndSynthesize term none
  elabTerm body expected

end VeriTile.Triton.DSL
