import VeriTile.Triton.DSL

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

end VeriTile.Triton
