import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature

/-! A pasted body as a pass of the DSL hands it on. It may name internal forms
such as `tl.source_helper`, which the DSL rejects in a kernel that somebody
wrote. The internal form of a body in braces is `lowered_triton { … }`. -/
namespace VeriTile.Triton
open Lean Elab Term

/-- `lowered_call s call_args [N := n] in "{ … }"`: the body of a call with
signature `s`, as a pass hands it on. -/
elab "lowered_call " signature:term " call_args " "[" bindings:tritonCallBinding,* "]" " in "
    body:str : term <= expected => do
  let call ← `(with_triton_call $signature call_args [$bindings,*] in triton {})
  let args := call.raw.getArgs
  elabTerm (call.raw.setArgs (args.set! (args.size - 1) (.atom .none body.getString))) expected

end VeriTile.Triton
