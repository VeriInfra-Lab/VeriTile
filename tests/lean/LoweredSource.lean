import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature

/-! `lowered triton { … }` is a kernel body as the passes of the DSL write it.
The body may name internal forms such as `tl.call_signature`, which the DSL
rejects in a kernel that somebody wrote. Tests use it to state what a pass
produces, or to run one pass alone. -/
namespace VeriTile.Triton
open Lean Elab Term

private partial def asGenerated : Syntax → Syntax
  | .node info kind args => .node (generated info) kind (args.map asGenerated)
  | .atom info text => .atom (generated info) text
  | .ident info text name resolved => .ident (generated info) text name resolved
  | .missing => .missing
where
  generated : SourceInfo → SourceInfo
    | .original _ start _ stop => .synthetic start stop
    | info => info

elab "lowered " kernel:term : term <= expected => do
  elabTerm (asGenerated kernel.raw) expected

/-- `lowered_call s call_args [N := n] in "{ … }"`: the body of a call with
signature `s`, as a pass hands it on. -/
elab "lowered_call " signature:term " call_args " "[" bindings:tritonCallBinding,* "]" " in "
    body:str : term <= expected => do
  let call ← `(with_triton_call $signature call_args [$bindings,*] in triton {})
  let args := call.raw.getArgs
  elabTerm (call.raw.setArgs (args.set! (args.size - 1) (.atom .none body.getString))) expected

end VeriTile.Triton
