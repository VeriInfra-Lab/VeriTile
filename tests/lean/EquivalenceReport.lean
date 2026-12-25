import bench.examples.VectorAdd.FPEquiv
import VeriTile.Meta.StatementAudit

/-! The statement reports on `original ≡[M, R] candidate`: the claim keeps both
parameters, and the list of used rows is refused rather than printed empty. -/
namespace VeriTile.Tests.EquivalenceReport
open VeriTile Triton Bench.Examples
open scoped VeriTile.Spec

open Lean Elab Command in
/-- The messages of a command, as one string. -/
def messagesOf (command : TSyntax `command) : CommandElabM String := do
  let saved := (← get).messages
  modify fun s => { s with messages := {} }
  elabCommand command
  let texts ← (← get).messages.toList.mapM (·.data.toString)
  modify fun s => { s with messages := saved }
  return "\n".intercalate texts

open Lean Elab Command in
run_cmd do
  let report ← messagesOf (← `(command| #print_spec VectorAdd.RoundedFP.equivalence))
  for part in ["with Triton's integers", "≡[M, ", "ADD-COMMUTE"] do
    unless report.contains part do throwError "#print_spec omits {part}: {report}"

open Lean Elab Command in
run_cmd do
  let report ← messagesOf (← `(command| #print_fp_assumptions VectorAdd.RoundedFP.equivalence))
  unless report.contains "are not tracked" do
    throwError "#print_fp_assumptions does not refuse: {report}"

end VeriTile.Tests.EquivalenceReport
