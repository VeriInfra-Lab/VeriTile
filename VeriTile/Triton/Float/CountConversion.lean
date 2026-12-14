import VeriTile.Triton.Float.ScalarArithmetic
import VeriTile.Triton.Float.GuardedStrict
import VeriTile.Triton.Float.CountConversionExact

/-! Strict count-conversion rules for the fixed FP32 software profile.
The count is a nonnegative signed-int32 value embedded in Nat. Exact proves
that the whole range, including its successor, fits signed int32, and proves
the selected conversion/addition identity using nearest-even without flushing.

The successor bound is retained in the fragment syntax: outside `i < 2^24`
both fragments return zero. These rules have concrete execution certificates;
only the separate arithmetic rules remain in the experimental assumption set.
Historical experiment records remain in CountAdmission, outside this module. -/
namespace VeriTile.Triton.FP.CountConversion
open Structural Guarded ScalarArithmetic
open scoped VeriTile.Spec

inductive Atom where
  | zero | successor
  deriving DecidableEq, Repr

def Atom.ruleID : Atom → String
  -- fp32(int32(0)) → fp32(0); no variable operands.
  | .zero => "COUNT-ZERO"
  -- fp32(i + 1) → fp32(i) + fp32(1); integer 0 ≤ i < 2^24.
  -- The increment is performed in int32; the addition on the right is fp32.
  | .successor => "COUNT-SUCCESSOR"

def candidates : List Atom := [.zero, .successor]

/-- The strict successor domain is part of the scalar syntax. The endpoint
also fits signed int32, as proved in `Exact.int32_ofNat_toInt`. -/
def limit : Nat := 16777216

def index : Op .nat [] := .ref .nat [] "i"
def bounded (e : Op .real []) : Op .real [] :=
  .where (.lt .nat .nil index (.constNat limit)) e (.const 0)

def lhsCode : Atom → List ComputeStmt
  | .zero => fragment (.natToReal (.constNat 0))
  | .successor => fragment (bounded (.natToReal (.add .nat .nil index (.constNat 1))))

def rhsCode : Atom → List ComputeStmt
  | .zero => fragment (.const 0)
  | .successor => fragment (bounded (plus (.natToReal index) (.const 1)))

def lhs (a : Atom) : GuardedFragment := ⟨[], lhsCode a, .real, none⟩
def rhs (a : Atom) : GuardedFragment := ⟨[], rhsCode a, .real, none⟩

set_option maxHeartbeats 1600000
set_option maxRecDepth 4000
private theorem run_zero_left {α : Type} [Inhabited α] (M : Algebra α) (s : State α) :
    run M (lhsCode .zero) s =
      some (s.setReg "out" .real [] (fun _ => M.fromNat (some .fp32) 0)) := by
  simp [lhsCode, fragment, run, step, evalExpr, evalComputeOp, evalOp_unfold]

private theorem run_zero_right {α : Type} [Inhabited α] (M : Algebra α) (s : State α) :
    run M (rhsCode .zero) s =
      some (s.setReg "out" .real [] (fun _ => M.literal (some .fp32) .real 0)) := by
  simp [rhsCode, fragment, run, step, evalExpr, evalComputeOp, evalOp_unfold]

private theorem run_successor_left {α : Type} [Inhabited α] (M : Algebra α) (s : State α) :
    run M (lhsCode .successor) s =
      (s.regs .nat [] "i").map (fun v => s.setReg "out" .real []
        (fun _ => if v PUnit.unit < limit then M.fromNat (some .fp32) (v PUnit.unit + 1)
          else M.literal (some .fp32) .real 0)) := by
  cases h : s.regs .nat [] "i" <;>
    simp [lhsCode, fragment, bounded, index, run, step, evalExpr, evalComputeOp,
      evalOp_unfold, numeric, numericLt, natLt, bop, h]
  all_goals rfl

/-- A checked count step is available for any experimental assumption set. -/
@[spec_rule] theorem strict (R : Spec.Assumptions GuardedFragment) (a : Atom) :
    Spec.Derivation R [lhs a] [rhs a] :=
  Guarded.strict_derivation R (strict_sound a)

/-- Count rewrites already hold with an empty empirical rule set. -/
theorem strict_rewrite (a : Atom) :
    [lhs a] ≡[([] : Spec.Assumptions GuardedFragment)] [rhs a] :=
  Spec.FloatingPoint.ofDerivation rfl trivial (strict [] a)

end VeriTile.Triton.FP.CountConversion
