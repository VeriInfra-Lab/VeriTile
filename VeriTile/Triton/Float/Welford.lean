/- Local Welford identities derived from the admitted fp32 scalar atoms.
The floating count is explicit. Identifying it with an integer conversion is
a separate obligation, not an assumption hidden in this algebraic proof. -/
import VeriTile.Triton.Float.ScalarArithmeticLaws
import VeriTile.Triton.Float.ScalarReduction

namespace VeriTile.Triton.FP.Welford
open Structural Guarded ScalarArithmetic

def nextCount {α : Type} (M : Algebra α) (n : α) : α := ScalarArithmetic.add M n (one M)
def difference {α : Type} (M : Algebra α) (x mean : α) : α := ScalarArithmetic.sub M x mean
def correction {α : Type} (M : Algebra α) (x mean n : α) : α :=
  ScalarArithmetic.div M (difference M x mean) (nextCount M n)
def nextMean {α : Type} (M : Algebra α) (x mean n : α) : α :=
  ScalarArithmetic.add M mean (correction M x mean n)
def residual {α : Type} (M : Algebra α) (x mean n : α) : α :=
  ScalarArithmetic.sub M x (nextMean M x mean n)
def square {α : Type} (M : Algebra α) (x : α) : α := ScalarArithmetic.mul M x x
def increment {α : Type} (M : Algebra α) (x mean n : α) : α :=
  ScalarArithmetic.mul M (difference M x mean) (residual M x mean n)

/-- Only finite/nonzero predicates occur here. In particular the updated mean
or its weighted sum is never supplied as an equality premise. -/
structure MeanStepDomain {α : Type} (M : Algebra α) (D : Domain α)
    (x m n : α) : Prop where
  input : D .finite x
  mean : D .finite m
  count : D .finite n
  one : D .finite (ScalarArithmetic.one M)
  difference : D .finite (Welford.difference M x m)
  nextCount : D .finite (Welford.nextCount M n)
  countNonzero : D .nonzero (Welford.nextCount M n)
  inverseCount : D .finite (ScalarArithmetic.div M (ScalarArithmetic.one M) (Welford.nextCount M n))
  correction : D .finite (Welford.correction M x m n)
  nextMean : D .finite (Welford.nextMean M x m n)
  weightedMean : D .finite (ScalarArithmetic.mul M m n)

/-- Additional domains used when cancelling the updated mean and expanding
the variance increment. These remain predicates on values, not equations. -/
structure VarianceStepDomain {α : Type} (M : Algebra α) (D : Domain α)
    (x m n : α) : Prop extends MeanStepDomain M D x m n where
  residual : D .finite (Welford.residual M x m n)
  scaledCorrection : D .finite (ScalarArithmetic.mul M n (Welford.correction M x m n))
  zero : D .finite (ScalarArithmetic.zero M)
  negativeNextMean : D .finite (ScalarArithmetic.sub M (ScalarArithmetic.zero M) (Welford.nextMean M x m n))

section Variance
variable {α : Type} [Inhabited α] (R : Rules) (M : Algebra α) (D : Domain α)
  (hM : Models R.assumptions M D) (s : State α)
  (x m n : α) (hd : VarianceStepDomain M D x m n)
include R hM s hd

end Variance

/-- Domains for recentering an arbitrary sample from m to m'. -/
structure CenterShiftDomain {α : Type} (M : Algebra α) (D : Domain α)
    (x m m' : α) : Prop where
  input : D .finite x
  oldMean : D .finite m
  newMean : D .finite m'
  oldDeviation : D .finite (ScalarArithmetic.sub M x m)
  meanShift : D .finite (ScalarArithmetic.sub M m m')
  joinedDeviation : D .finite (ScalarArithmetic.add M (ScalarArithmetic.sub M x m) (ScalarArithmetic.sub M m m'))
  newDeviation : D .finite (ScalarArithmetic.sub M x m')
  zero : D .finite (ScalarArithmetic.zero M)
  negativeNewMean : D .finite (ScalarArithmetic.sub M (ScalarArithmetic.zero M) m')

def deviationSquares {α : Type} (M : Algebra α) (xs : Fin N → α) (m : α) : Fin N → α :=
  fun i => square M (ScalarArithmetic.sub M (xs i) m)

def crossTerms {α : Type} (M : Algebra α) (xs : Fin N → α) (m m' : α) : Fin N → α :=
  fun i => ScalarArithmetic.mul M (ScalarArithmetic.sub M (xs i) m) (ScalarArithmetic.sub M m m')

def oldPlusCross {α : Type} (M : Algebra α) (xs : Fin N → α) (m m' : α) : Fin N → α :=
  fun i => ScalarArithmetic.add M (deviationSquares M xs m i) (crossTerms M xs m m' i)

def crossPlusShift {α : Type} (M : Algebra α) (xs : Fin N → α) (m m' : α) : Fin N → α :=
  fun i => ScalarArithmetic.add M (crossTerms M xs m m' i) (square M (ScalarArithmetic.sub M m m'))

/-- Domains for all explicit addition trees used in square recentering.
The transformed partial sums are checked too; finite input leaves alone are
insufficient for the association rules used by reduction linearity. -/
structure CenterShiftTreeDomain {α : Type} (M : Algebra α) (D : Domain α)
    (xs : Fin N → α) (m m' : α) (tree : Equational.ReductionTree N) : Prop where
  pointwise : ∀ i, CenterShiftDomain M D (xs i) m m'
  zero : D .finite (ScalarArithmetic.zero M)
  oldSquares : ScalarReduction.FiniteTree M D (deviationSquares M xs m) (ScalarArithmetic.zero M) tree
  cross : ScalarReduction.FiniteTree M D (crossTerms M xs m m') (ScalarArithmetic.zero M) tree
  shiftSquares : ScalarReduction.FiniteTree M D (fun _ => square M (ScalarArithmetic.sub M m m'))
    (ScalarArithmetic.zero M) tree
  leftSum : ScalarReduction.FiniteTree M D (oldPlusCross M xs m m') (ScalarArithmetic.zero M) tree
  rightSum : ScalarReduction.FiniteTree M D (crossPlusShift M xs m m') (ScalarArithmetic.zero M) tree
  newSquares : ScalarReduction.FiniteTree M D (deviationSquares M xs m') (ScalarArithmetic.zero M) tree

end VeriTile.Triton.FP.Welford
