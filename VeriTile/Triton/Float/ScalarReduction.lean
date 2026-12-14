/- Factor a common fp32 scale through an explicit addition tree.
This is a derivation from scalar atoms, not a numerical reduction assumption.
The tree and its padding remain visible, and all arithmetic domains are kept. -/
import VeriTile.Triton.Float.ScalarArithmeticLaws
import VeriTile.Triton.Float.TermModel

namespace VeriTile.Triton.FP.ScalarReduction
open Structural Guarded ScalarArithmetic
open Equational (ReductionTree ReductionPlan)

def value {α : Type} (M : Algebra α) (xs : Fin n → α) (seed : α) : ReductionTree n → α
  | .input i => xs i
  | .zero => seed
  | .add a b => ScalarArithmetic.add M (value M xs seed a) (value M xs seed b)

/-- This condition checks actual intermediate additions, not just input leaves.
For an IEEE interpretation it excludes overflowing partial sums at rule sites. -/
def FiniteTree {α : Type} (M : Algebra α) (D : Domain α) (xs : Fin n → α)
    (seed : α) : ReductionTree n → Prop
  | .input i => D .finite (xs i)
  | .zero => D .finite seed
  | .add a b => FiniteTree M D xs seed a ∧ FiniteTree M D xs seed b ∧
      D .finite (ScalarArithmetic.add M (value M xs seed a) (value M xs seed b))

theorem value_finite {α : Type} (M : Algebra α) (D : Domain α) (xs : Fin n → α)
    (seed : α) (tree : ReductionTree n) (h : FiniteTree M D xs seed tree) :
    D .finite (value M xs seed tree) := by
  cases tree with
  | input => exact h
  | zero => exact h
  | add => exact h.2.2

theorem value_congr {α : Type} (M : Algebra α) (xs ys : Fin n → α) (seed seed' : α)
    (h : ∀ i, xs i = ys i) (hs : seed = seed') (tree : ReductionTree n) :
    value M xs seed tree = value M ys seed' tree := by
  induction tree with
  | input i => exact h i
  | zero => exact hs
  | add a b ih₁ ih₂ => simp only [value, ih₁, ih₂]

theorem finiteTree_congr {α : Type} (M : Algebra α) (D : Domain α)
    (xs ys : Fin n → α) (seed seed' : α)
    (h : ∀ i, xs i = ys i) (hs : seed = seed') (tree : ReductionTree n) :
    FiniteTree M D xs seed tree ↔ FiniteTree M D ys seed' tree := by
  induction tree with
  | input i => simp only [FiniteTree, h i]
  | zero => simp only [FiniteTree, hs]
  | add a b ih₁ ih₂ =>
    simp only [FiniteTree, ih₁, ih₂, value_congr M xs ys seed seed' h hs]

section Factor
variable {α : Type} [Inhabited α] (R : Rules) (M : Algebra α) (D : Domain α)
  (hM : Models R.assumptions M D) (s : State α)
include R hM s

end Factor

/-- Arithmetic domains needed when normalizing a row before/after a common
scale. This record contains only finite/nonzero predicates, never equations. -/
structure NormalizationDomain {α : Type} (M : Algebra α) (D : Domain α)
    (xs : Fin n → α) (c : α) (tree : ReductionTree n) : Prop where
  inputs : ∀ i, D .finite (xs i)
  scale : D .finite c
  scaleNonzero : D .nonzero c
  zeroFinite : D .finite (zero M)
  scaledZero : D .finite (ScalarArithmetic.mul M c (zero M))
  negScaledZero : D .finite (ScalarArithmetic.sub M (zero M) (ScalarArithmetic.mul M c (zero M)))
  partialSums : FiniteTree M D xs (zero M) tree
  sumNonzero : D .nonzero (value M xs (zero M) tree)
  scaledInputs : ∀ i, D .finite (ScalarArithmetic.mul M (xs i) c)
  scaledSum : D .finite (ScalarArithmetic.mul M (value M xs (zero M) tree) c)
  scaledSumNonzero : D .nonzero (ScalarArithmetic.mul M (value M xs (zero M) tree) c)
  inverseSum : D .finite (ScalarArithmetic.div M (one M) (value M xs (zero M) tree))
  inverseScale : D .finite (ScalarArithmetic.div M (one M) c)
  inverseScaledSum : D .finite (ScalarArithmetic.div M (one M) (ScalarArithmetic.mul M (value M xs (zero M) tree) c))
  quotient : ∀ i, D .finite (ScalarArithmetic.div M (xs i) (value M xs (zero M) tree))
  scaledQuotient : ∀ i, D .finite
    (ScalarArithmetic.div M (ScalarArithmetic.mul M (xs i) c) (ScalarArithmetic.mul M (value M xs (zero M) tree) c))
  recoveredNumerator : ∀ i, D .finite
    (ScalarArithmetic.mul M (ScalarArithmetic.div M (ScalarArithmetic.mul M (xs i) c) (ScalarArithmetic.mul M (value M xs (zero M) tree) c))
      (value M xs (zero M) tree))

def inputs {α : Type} (shape : TileShape) (axis : Fin shape.length) (keepDims : Bool)
    (xs : Values α .real shape) :
    TileIndex (TileShape.reduceShape shape axis keepDims) →
      Fin (TileShape.axisDim shape axis) → α :=
  match keepDims with
  | false => fun i k => xs (TileShape.insertAxisIndex shape axis i k)
  | true => fun i k => xs (TileShape.replaceAxisIndex shape axis i k)

/-- Expose an fp32 sum's explicit schedule to the execution interpreter.
Other precisions and all non-sum operations retain their original meanings. -/
def algebra {α : Type} (M : Algebra α) (plans : Equational.Schedules) : Algebra α :=
  { M with reduceSum := fun precision {shape} axis keepDims xs i =>
      match precision with
      | some .fp32 =>
        value M (inputs shape axis keepDims xs i) (zero M)
          (plans (some .fp32) shape axis keepDims i).tree
      | _ => M.reduceSum precision axis keepDims xs i }

theorem scalar_values_unchanged {α : Type} (M : Algebra α) (plans : Equational.Schedules)
    (a b c : α) (atom : Atom) :
    leftValue (algebra M plans) a b c atom = leftValue M a b c atom ∧
      rightValue (algebra M plans) a b c atom = rightValue M a b c atom := by
  cases atom <;> exact ⟨rfl, rfl⟩

end VeriTile.Triton.FP.ScalarReduction
