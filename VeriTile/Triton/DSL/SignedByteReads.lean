import VeriTile.Triton.DSL.RegisterShapeBroadcast

/-! Native signed-byte inputs are represented by the unbounded integer memory
channel. With this module imported, a kernel with a call signature interprets
each byte it reads before the byte enters arithmetic: the load is
`signed8(load.int)`, with the original mask and padding. The pointer decides
where it stands: a variable that points to int8 in one place and to int32 in
another is read as each. -/
namespace VeriTile.Triton.DSL.SignedByteReads
open Lean Elab Term Meta
@[term_elab tritonBlock] def elaborateReads : TermElab := fun stx expected => do
  let `(lowered_triton { $body:tritonStmt* }) := stx | throwUnsupportedSyntax
  if (← getOptions).getBool signedByteReadsOption then throwUnsupportedSyntax
  unless body.any (fun stmt => stmt.raw.getKind == ``tritonCallSignature) do throwUnsupportedSyntax
  unless (Inference.collectRegionDTypes body.toList).any (·.2 == DInfo.int8) do throwUnsupportedSyntax
  withOptions (·.setBool signedByteReadsOption Bool.true) do elabTerm stx expected
end VeriTile.Triton.DSL.SignedByteReads
