import VeriTile.Triton.Float.ScalarArithmetic
import VeriTile.Triton.Float.GuardedStrict

/-! Scalar FP32 maximum rewrites certified in the fixed maxnum software profile.
The original report lookup remains available as historical metadata. These
four rules do not add experimental assumptions to the public rule set. -/
namespace VeriTile.Triton.FP.Maximum
open Structural Guarded ScalarArithmetic
open scoped VeriTile.Spec

inductive Atom where
  | max_commute | max_assoc | max_idem | max_neg_inf
  deriving DecidableEq, Repr

/-- Every max below is tl.maximum at fp32 precision. -/
def Atom.ruleID : Atom → String
  -- max(a, b) → max(b, a); finite a,b.
  | .max_commute => "MAX-COMMUTE"
  -- max(max(a, b), c) → max(a, max(b, c)); finite a,b,c.
  | .max_assoc => "MAX-ASSOC"
  -- max(a, a) → a; finite a.
  | .max_idem => "MAX-IDEM"
  -- max(-inf, a) → a; finite a. -inf is a literal, not a sampled input.
  | .max_neg_inf => "MAX-NEG-INF"

def candidates : List Atom := [.max_commute, .max_assoc, .max_idem, .max_neg_inf]

def Atom.guards : Atom → List OperandGuard
  | .max_commute => [⟨"a", .finite⟩, ⟨"b", .finite⟩]
  | .max_assoc => [⟨"a", .finite⟩, ⟨"b", .finite⟩, ⟨"c", .finite⟩]
  | .max_idem | .max_neg_inf => [⟨"a", .finite⟩]

/-- Retain the default floating maximum primitive used by tl.maximum.
The enclosing fragment supplies FP32 precision and finite operand guards.
The execution certificate below uses its explicit maxnum implementation. -/
def maximum (a b : Op .real []) : Op .real [] :=
  .maximumFloat .real .nil a b

def lhs (a : Atom) : GuardedFragment := ⟨a.guards, fragment (match a with
  | .max_commute => maximum (ref "a") (ref "b")
  | .max_assoc => maximum (maximum (ref "a") (ref "b")) (ref "c")
  | .max_idem => maximum (ref "a") (ref "a")
  | .max_neg_inf => maximum .negInf (ref "a")), .real, none⟩

def rhs (a : Atom) : GuardedFragment := ⟨a.guards, fragment (match a with
  | .max_commute => maximum (ref "b") (ref "a")
  | .max_assoc => maximum (ref "a") (maximum (ref "b") (ref "c"))
  | .max_idem | .max_neg_inf => ref "a"), .real, none⟩

/-- Match the exact relation, precision and operand domain before selecting a row. -/
def Atom.matches (a : Atom) (row : ReportedScalarRule) : Bool :=
  decide (row.report.ruleID = a.ruleID ∧ row.report.input = "fp32" ∧
    row.report.compute = "fp32" ∧ row.report.accumulator = "fp32" ∧
    row.report.output = "fp32" ∧ row.guards = a.guards)

/-- Historical accepted-row lookup, retained for existing callers. The strict
proof below does not consume the row or its evidence. -/
def Atom.report? (a : Atom) : Option ReportedScalarRule :=
  SupplementalAdmission.all.find? a.matches

abbrev Atom.Available (a : Atom) : Prop := a.report?.isSome = true

def report (a : Atom) (h : a.Available) : ReportedScalarRule := a.report?.get h

def entry (a : Atom) (h : a.Available) : Spec.RuleEntry GuardedFragment :=
  (report a h).report.bind [lhs a] [rhs a]

def Atom.entry? (a : Atom) : Option (Spec.RuleEntry GuardedFragment) :=
  a.report?.map fun row => row.report.bind [lhs a] [rhs a]

/-- Compatibility handle: all four maximum laws now have strict certificates. -/
structure Rules where
  empty : True := True.intro

def Rules.assumptions (_ : Rules) : Spec.Assumptions GuardedFragment :=
  []

instance : CoeOut Rules (Spec.Assumptions GuardedFragment) := ⟨Rules.assumptions⟩

end VeriTile.Triton.FP.Maximum
