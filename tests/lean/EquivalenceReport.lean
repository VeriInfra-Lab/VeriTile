import bench.examples.VectorAdd.FPEquiv
import bench.examples.RowWiseSum.FPEquiv
import bench.examples.SoftmaxReciprocal.FPEquiv
import VeriTile.Triton.Float.Rounded.SumRewrite
import VeriTile.Meta.StatementAudit

/-! The reports on `original ≡[M, R] candidate`. The claim keeps both
parameters. The list of used rules names every rule the proof applies, and says
so when a step hides which rule it uses; it never prints `none` for such a proof. -/
namespace VeriTile.Tests.EquivalenceReport
open VeriTile Triton Bench.Examples Bench.RoundedExt Bench.RoundedKernelPair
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

/-! ### Rules used by the examples -/

/-- info: FP assumptions used by equivalence:
---
info:   none -/
#guard_msgs in #print_fp_assumptions VectorAdd.RoundedFP.equivalence

/-- info: FP assumptions used by equivalence:
---
info:   div_one
---
info:   div_mul_rcp -/
#guard_msgs in #print_fp_assumptions SoftmaxReciprocal.RoundedFP.equivalence

/-- info: FP assumptions used by equivalence:
---
info:   mul_assoc
---
info:   mul_distrib
---
info:   cancel
---
info:   mul_one
---
info:   mul_rcp_cancel
---
info:   fma_contract -/
#guard_msgs in #print_fp_assumptions RowWiseSum.RoundedFP.equivalence

/-! ### Every way a proof can reach a rule

Each statement is VectorAdd's; the added step uses the rule in a different way. -/

section
variable (B : Nat) (M : TritonConfig) (R : Rules)

abbrev Claim : Prop := VectorAdd.RoundedFP.original B ≡[M, R] VectorAdd.RoundedFP.candidate B

/-- Add a use of the hypothesis to the proof of the claim. -/
theorem withUse {P : Rounding → Prop} (_ : ∀ r, AdmitsRules R.assumptions r → P r) : Claim B M R :=
  VectorAdd.RoundedFP.equivalence B M R

theorem table {r : Rounding} (ok : AdmitsRules R.assumptions r) : AdmitsTable r :=
  (admitsRules_iff R r).mp ok

abbrev Law (r : Rounding) (atom : FP.ScalarArithmetic.Atom) : Prop :=
  ∀ a b c, FP.ScalarArithmetic.Inputs (guards r) a b c atom → ∀ plans,
    FP.ScalarArithmetic.leftValue (algebraOf r plans) a b c atom =
      FP.ScalarArithmetic.rightValue (algebraOf r plans) a b c atom

theorem direct : Claim B M R := withUse B M R (P := (Law · .addAssociate)) fun _ ok =>
  (table R ok).1 .addAssociate (by decide)

theorem helper {r : Rounding} (h : Admits r) : Law r .mulOne := h .mulOne (by decide)
theorem throughHelper : Claim B M R :=
  withUse B M R (P := (Law · .mulOne)) fun _ ok => helper (table R ok).1

theorem destructured : Claim B M R :=
  withUse B M R (P := fun r => Law r .cancel ∧ FmaContract r ∧ MmaAddZero r) fun r ok => by
    obtain ⟨scalar, fused, zero⟩ := table R ok
    have law := scalar .cancel (by decide)
    exact ⟨law, fun plans => fused plans, zero⟩

/-- Half of the zero-accumulation rule. -/
theorem half : Claim B M R := withUse B M R
  (P := fun r => ∀ p d, r.round (some .mma) p d 0 = .fin 0) fun _ ok => (table R ok).2.2.2

/-- The rule is returned as the plain proposition it unfolds to. -/
theorem fmaPlain {r : Rounding} (h : FmaContract r) :
    ∀ (plans : Plans) (a b c : Ext), guards r .finite a → guards r .finite b →
      guards r .finite c → FP.ScalarArithmetic.add (algebraOf r plans)
        (FP.ScalarArithmetic.mul (algebraOf r plans) a b) c =
          r.apply none (some .fp32) .real ((a.mul b).add c) := h
theorem returned : Claim B M R := withUse B M R (P := fun _ => True) fun _ ok =>
  have _ := fmaPlain (table R ok).2.1; trivial

/-! A lemma that takes the rule as a parameter is read with the rule it is given. -/

theorem anyRule {r : Rounding} (h : Admits r) (atom : FP.ScalarArithmetic.Atom)
    (ha : atom.Available) : Law r atom := h atom ha
theorem givenRule : Claim B M R := withUse B M R (P := (Law · .addZero)) fun _ ok =>
  anyRule (table R ok).1 .addZero (by decide)

theorem anyRuleAgain (atom : FP.ScalarArithmetic.Atom) (ha : atom.Available) :
    ∀ {r : Rounding}, Admits r → Law r atom := fun h => anyRule h atom ha
theorem givenTwice : Claim B M R :=
  withUse B M R (P := fun r => Law r .mulCommute ∧ Law r .addZero) fun _ ok =>
    ⟨anyRuleAgain .mulCommute (by decide) (table R ok).1,
      anyRule (table R ok).1 .addZero (by decide)⟩

/-- Another rule for each atom: only the branch of the given atom is used. -/
theorem byCases {r : Rounding} (h : Admits r) (atom : FP.ScalarArithmetic.Atom) :
    (match atom with | .addZero => Law r .mulOne | _ => Law r .cancel) := by
  cases atom <;> first | exact h .mulOne (by decide) | exact h .cancel (by decide)
theorem chosenBranch : Claim B M R := withUse B M R (P := (Law · .mulOne)) fun _ ok =>
  byCases (table R ok).1 .addZero

/-- Here the rule is a variable at the call. -/
theorem symbolic : Claim B M R :=
  withUse B M R (P := fun r => ∀ atom : FP.ScalarArithmetic.Atom, atom.Available → Law r atom)
    fun _ ok atom ha => anyRule (table R ok).1 atom ha

theorem unfolded : Claim B M R := withUse B M R (P := (Law · .divOne)) fun r ok => by
  have h := (table R ok).1
  unfold Admits at h
  exact h .divOne (by decide)

theorem rewritten : Claim B M R := withUse B M R (P := (Law · .addZero)) fun r ok =>
  (cast (show Admits r = (Admits r ∧ True) by simp) (table R ok).1).1 .addZero (by decide)

theorem premise (h : Claim B M R) : Claim B M R := h

theorem unusedTable : Claim B M R := withUse B M R fun _ ok => table R ok
end

open Lean Elab Command in
/-- The lines of the report, without its heading. An unresolved step is
shortened to `?`. -/
def rulesOf (name : Name) : CommandElabM (List String) := do
  let id := mkIdent name
  let report ← messagesOf (← `(command| #print_fp_assumptions $id:ident))
  return (report.splitOn "\n").tail.filterMap fun line =>
    if line.startsWith "  unresolved FP proof" then some "?"
    else if line.startsWith "  " then some line.trimAscii.toString else none

open Lean Elab Command in
run_cmd do
  for (name, expected) in [
      (``direct, ["add_assoc"]), (``throughHelper, ["mul_one"]),
      (``destructured, ["cancel", "fma_contract"]), (``half, ["mma_add_zero"]),
      (``returned, ["fma_contract"]), (``unfolded, ["div_one"]),
      -- The table is passed on, and no rule of it is applied.
      (``unusedTable, ["none"]),
      (``givenRule, ["add_zero"]), (``givenTwice, ["mul_commute", "add_zero"]),
      (``chosenBranch, ["mul_one"]),
      -- Which rule is used, or whether one is, cannot be read off.
      (``symbolic, ["?"]), (``rewritten, ["add_zero", "?"]), (``premise, ["?"])] do
    let found ← rulesOf name
    unless found == expected do throwError "{name}: expected {expected}, found {found}"

end VeriTile.Tests.EquivalenceReport
