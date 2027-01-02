/-
VeriTile.Triton.Semantics.TileOps

Tile-level semantic operators used by expression evaluation.
-/

import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import VeriTile.Triton.Math.Erf
import VeriTile.Triton.Semantics.State
import VeriTile.Triton.Core.DiscreteReduction

namespace VeriTile.Triton

def Tile.bop {dtype a b out}
    (op : TileCarrier dtype → TileCarrier dtype → TileCarrier dtype)
    (bc : Broadcast a b out) (x : Tile dtype a) (y : Tile dtype b) :
    Tile dtype out :=
  ⟨fun i => op (x.data (bc.leftIndex i)) (y.data (bc.rightIndex i))⟩

@[simp] theorem Tile.bop_data {dtype a b out}
    (op : TileCarrier dtype → TileCarrier dtype → TileCarrier dtype)
    (bc : Broadcast a b out) (x : Tile dtype a) (y : Tile dtype b)
    (i : TileIndex out) :
    (Tile.bop op bc x y).data i =
      op (x.data (bc.leftIndex i)) (y.data (bc.rightIndex i)) := rfl

def Tile.cop {dtype a b out}
    (op : TileCarrier dtype → TileCarrier dtype → Bool)
    (bc : Broadcast a b out) (x : Tile dtype a) (y : Tile dtype b) :
    Tile .bool out :=
  ⟨fun i => op (x.data (bc.leftIndex i)) (y.data (bc.rightIndex i))⟩

@[simp] theorem Tile.cop_data {dtype a b out}
    (op : TileCarrier dtype → TileCarrier dtype → Bool)
    (bc : Broadcast a b out) (x : Tile dtype a) (y : Tile dtype b)
    (i : TileIndex out) :
    (Tile.cop op bc x y).data i =
      op (x.data (bc.leftIndex i)) (y.data (bc.rightIndex i)) := rfl

def Tile.ptrAdd {a b out}
    (bc : Broadcast a b out) (ptrs : Tile .ptr a) (offs : Tile .nat b) :
    Tile .ptr out :=
  ⟨fun i =>
    let p := ptrs.data (bc.leftIndex i)
    let o := offs.data (bc.rightIndex i)
    (p.1, p.2 + (o : Int))⟩

@[simp] theorem Tile.ptrAdd_data {a b out}
    (bc : Broadcast a b out) (ptrs : Tile .ptr a) (offs : Tile .nat b)
    (i : TileIndex out) :
    (Tile.ptrAdd bc ptrs offs).data i =
      ((ptrs.data (bc.leftIndex i)).1,
       (ptrs.data (bc.leftIndex i)).2 + offs.data (bc.rightIndex i)) := rfl

def Tile.ptrSub {a b out}
    (bc : Broadcast a b out) (ptrs : Tile .ptr a) (offs : Tile .nat b) :
    Tile .ptr out :=
  ⟨fun i =>
    let p := ptrs.data (bc.leftIndex i)
    let o := offs.data (bc.rightIndex i)
    (p.1, p.2 - (o : Int))⟩

@[simp] theorem Tile.ptrSub_data {a b out}
    (bc : Broadcast a b out) (ptrs : Tile .ptr a) (offs : Tile .nat b)
    (i : TileIndex out) :
    (Tile.ptrSub bc ptrs offs).data i =
      ((ptrs.data (bc.leftIndex i)).1,
       (ptrs.data (bc.leftIndex i)).2 - offs.data (bc.rightIndex i)) := rfl

def Tile.ptrAddInt {a b out}
    (bc : Broadcast a b out) (ptrs : Tile .ptr a) (offs : Tile .int b) :
    Tile .ptr out :=
  ⟨fun i =>
    let p := ptrs.data (bc.leftIndex i)
    let o := offs.data (bc.rightIndex i)
    (p.1, p.2 + o)⟩

@[simp] theorem Tile.ptrAddInt_data {a b out}
    (bc : Broadcast a b out) (ptrs : Tile .ptr a) (offs : Tile .int b)
    (i : TileIndex out) :
    (Tile.ptrAddInt bc ptrs offs).data i =
      ((ptrs.data (bc.leftIndex i)).1,
       (ptrs.data (bc.leftIndex i)).2 + offs.data (bc.rightIndex i)) := rfl

/-- The lanes of an access through pointer values are at natural offsets:
an active lane whose pointer is below its region has no address. -/
def Tile.ptrLanesValid {shape} (ptrs : Tile .ptr shape) (active : TileIndex shape → Bool) : Bool :=
  (TileShape.allIndices shape).all fun i => !active i || decide (0 ≤ (ptrs.data i).2)

theorem Tile.ptrLanesValid_iff {shape} (ptrs : Tile .ptr shape) (active : TileIndex shape → Bool) :
    ptrs.ptrLanesValid active = true ↔ ∀ i, active i = true → 0 ≤ (ptrs.data i).2 := by
  simp only [Tile.ptrLanesValid, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true',
    decide_eq_true_eq]
  constructor
  · intro h i hi
    rcases h i (TileShape.mem_allIndices _ i) with h | h
    · simp [hi] at h
    · exact h
  · intro h i _
    cases hi : active i with
    | false => exact Or.inl rfl
    | true => exact Or.inr (h i hi)

/-- The lanes of an access through a block pointer are at natural positions:
a lane that is accessed, active and inside the checked bounds, whose position
is before the tensor has no address. -/
def Tile.blockLanesValid {shape} (ptrs : Tile .blockPtr shape) (boundaryCheck : List Nat)
    (active : TileIndex shape → Bool) : Bool :=
  (TileShape.allIndices shape).all fun i =>
    !(active i && (ptrs.data i).inBounds (TileShape.indexToList shape i) boundaryCheck) ||
      decide (0 ≤ (ptrs.data i).address (TileShape.indexToList shape i))

theorem Tile.blockLanesValid_iff {shape} (ptrs : Tile .blockPtr shape)
    (boundaryCheck : List Nat) (active : TileIndex shape → Bool) :
    ptrs.blockLanesValid boundaryCheck active = true ↔
      ∀ i, active i = true →
        (ptrs.data i).inBounds (TileShape.indexToList shape i) boundaryCheck = true →
        0 ≤ (ptrs.data i).address (TileShape.indexToList shape i) := by
  simp only [Tile.blockLanesValid, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true',
    decide_eq_true_eq, Bool.and_eq_false_iff]
  constructor
  · intro h i hi hb
    rcases h i (TileShape.mem_allIndices _ i) with h | h
    · rcases h with h | h
      · simp [hi] at h
      · simp [hb] at h
    · exact h
  · intro h i _
    cases hi : active i with
    | false => exact Or.inl (Or.inl rfl)
    | true =>
        cases hb : (ptrs.data i).inBounds (TileShape.indexToList shape i) boundaryCheck with
        | false => exact Or.inl (Or.inr rfl)
        | true => exact Or.inr (h i hi hb)

def Tile.uop {dtype shape} (op : TileCarrier dtype → TileCarrier dtype)
    (x : Tile dtype shape) : Tile dtype shape :=
  ⟨fun i => op (x.data i)⟩

@[simp] theorem Tile.uop_data {dtype shape}
    (op : TileCarrier dtype → TileCarrier dtype)
    (x : Tile dtype shape) (i : TileIndex shape) :
    (Tile.uop op x).data i = op (x.data i) := rfl

def Tile.remap {dtype inShape outShape}
    (map : TileIndex outShape → TileIndex inShape)
    (x : Tile dtype inShape) : Tile dtype outShape :=
  ⟨fun i => x.data (map i)⟩

/-- Generic masked row load carrier: valid lanes read `load`, inactive lanes
produce `other`. This is Triton carrier plumbing, not an operator-specific
math bridge. -/
def Tile.maskedRowLoad {α : Type*} {n : Nat}
    (load : Fin n → α)
    (active : Fin n → Prop) [DecidablePred active]
    (other : α) (i : Fin n) : α :=
  if active i then load i else other

/-- Generic one-dimensional masked tile with `other` for inactive lanes. -/
def Tile.maskedRowTile {dtype : TileDType} {n : Nat}
    (load : Fin n → TileCarrier dtype)
    (active : Fin n → Prop) [DecidablePred active]
    (other : TileCarrier dtype) : Tile dtype [n] :=
  ⟨fun i => Tile.maskedRowLoad load active other i.1⟩

@[simp] theorem Tile.maskedRowLoad_active {α : Type*} {n : Nat}
    (load : Fin n → α)
    (active : Fin n → Prop) [DecidablePred active]
    (other : α) {i : Fin n} (h : active i) :
    Tile.maskedRowLoad load active other i = load i := by
  simp [Tile.maskedRowLoad, h]

@[simp] theorem Tile.maskedRowLoad_inactive {α : Type*} {n : Nat}
    (load : Fin n → α)
    (active : Fin n → Prop) [DecidablePred active]
    (other : α) {i : Fin n} (h : ¬ active i) :
    Tile.maskedRowLoad load active other i = other := by
  simp [Tile.maskedRowLoad, h]

@[simp] theorem Tile.maskedRowTile_data {dtype : TileDType} {n : Nat}
    (load : Fin n → TileCarrier dtype)
    (active : Fin n → Prop) [DecidablePred active]
    (other : TileCarrier dtype) (i : TileIndex [n]) :
    (Tile.maskedRowTile load active other).data i =
      Tile.maskedRowLoad load active other i.1 := rfl

def Tile.reshape {dtype inShape outShape}
    (x : Tile dtype inShape) : Tile dtype outShape :=
  let inputs := TileShape.allIndices inShape
  ⟨fun i =>
    match inputs[TileShape.linearIndex outShape i]? with
    | some j => x.data j
    | none => BlockState.defaultCarrier dtype⟩

def Tile.join {dtype shape}
    (a b : Tile dtype shape) : Tile dtype (shape ++ [2]) :=
  ⟨fun i =>
    let parts := TileShape.splitLastIndex shape i
    if parts.2.val = 0 then a.data parts.1 else b.data parts.1⟩

def Tile.split {dtype shape}
    (side : Fin 2) (x : Tile dtype (shape ++ [2])) : Tile dtype shape :=
  ⟨fun i => x.data (TileShape.appendAxisIndex shape i side)⟩

/-! ### Lifted unary functions on `Ext`

On a real number each function is the real function, total as in Mathlib: the
value at a point outside the domain (`log` of a negative number, a division
by zero) is Mathlib's, not an infinity or NaN. On `-∞`, `+∞` and NaN the value
is the IEEE-754 one. `exp(-∞) = 0` is what makes the OnlineSoftmax `m`-seed
flow: with `m_0 = ⊥`, the first iteration's `exp(m_0 - m_1) * l_0` is `0`. -/

noncomputable def Ext.realExp : Ext → Ext
  | .fin r => .fin (Real.exp r)
  | .negInf => .fin 0
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realLog : Ext → Ext
  | .fin r => if r < 0 then .nan else if r = 0 then .negInf else .fin (Real.log r)
  | .negInf => .nan
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realExpm1 : Ext → Ext
  | .fin r => .fin (Real.exp r - 1)
  | .negInf => .fin (-1)
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realLog1p : Ext → Ext
  | .fin r =>
      if 1 + r < 0 then .nan else if 1 + r = 0 then .negInf else .fin (Real.log (1 + r))
  | .negInf => .nan
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realLog2 : Ext → Ext
  | .fin r =>
      if r < 0 then .nan else if r = 0 then .negInf else .fin (Real.log r / Real.log 2)
  | .negInf => .nan
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realExp2 : Ext → Ext
  | .fin r => .fin (Real.exp (r * Real.log 2))
  | .negInf => .fin 0
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realSigmoid : Ext → Ext
  | .fin r => .fin (Real.sigmoid r)
  | .negInf => .fin 0
  | .posInf => .fin 1
  | .nan => .nan

noncomputable def Ext.realSqrt : Ext → Ext
  | .fin r => if r < 0 then .nan else .fin (Real.sqrt r)
  | .negInf => .nan
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realRsqrt : Ext → Ext
  | .fin r => if r < 0 then .nan else if r = 0 then .posInf else .fin (1 / Real.sqrt r)
  | .negInf => .nan
  | .posInf => .fin 0
  | .nan => .nan

noncomputable def Ext.realTanh : Ext → Ext
  | .fin r => .fin (Real.tanh r)
  | .negInf => .fin (-1)
  | .posInf => .fin 1
  | .nan => .nan

noncomputable def Ext.realSin : Ext → Ext
  | .fin r => .fin (Real.sin r)
  | .negInf => .nan
  | .posInf => .nan
  | .nan => .nan

noncomputable def Ext.realCos : Ext → Ext
  | .fin r => .fin (Real.cos r)
  | .negInf => .nan
  | .posInf => .nan
  | .nan => .nan

noncomputable def Ext.realTan : Ext → Ext
  | .fin r => .fin (Real.tan r)
  | .negInf => .nan
  | .posInf => .nan
  | .nan => .nan

noncomputable def Ext.realAtan : Ext → Ext
  | .fin r => .fin (Real.arctan r)
  | .negInf => .fin (-(Real.pi / 2))
  | .posInf => .fin (Real.pi / 2)
  | .nan => .nan

noncomputable def Ext.realCosh : Ext → Ext
  | .fin r => .fin (Real.cosh r)
  | .negInf => .posInf
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realSinh : Ext → Ext
  | .fin r => .fin (Real.sinh r)
  | .negInf => .negInf
  | .posInf => .posInf
  | .nan => .nan

noncomputable def Ext.realErf : Ext → Ext
  | .fin r => .fin (VeriTile.Math.realErf r)
  | .negInf => .fin (-1)
  | .posInf => .fin 1
  | .nan => .nan

open Classical in
/-- Element-wise power (`Op.pow` carrier semantics): `Real.rpow` on two real
numbers where the power is a real number; NaN for a negative base with a
non-integer exponent; `+∞` for zero to a negative exponent; the IEEE-754
value when an operand is infinite; NaN when an operand is NaN. -/
noncomputable def Ext.realPow : Ext → Ext → Ext
  | .nan, _ | _, .nan => .nan
  | .fin a, .fin b =>
      if a < 0 ∧ ¬ ∃ n : Int, (n : ℝ) = b then .nan
      else if a = 0 ∧ b < 0 then .posInf
      else .fin (Real.rpow a b)
  | .posInf, .fin b => if 0 < b then .posInf else if b = 0 then .fin 1 else .fin 0
  | .fin a, .posInf => if 1 < |a| then .posInf else if |a| = 1 then .fin 1 else .fin 0
  | .fin a, .negInf => if 1 < |a| then .fin 0 else if |a| = 1 then .fin 1 else .posInf
  | .posInf, .posInf => .posInf
  | .posInf, .negInf => .fin 0
  | .negInf, _ => .nan

/-- The mathematical interpretation of native integer power. Integer exponents
stay exact on a real base; zero to a negative exponent is `+∞`. This
definition imposes no FP backend law. -/
noncomputable def Ext.realPowi : Ext → Int → Ext
  | .nan, _ => .nan
  | .fin x, n => if x = 0 ∧ n < 0 then .posInf else .fin (x ^ n)
  | .posInf, n => if 0 < n then .posInf else if n = 0 then .fin 1 else .fin 0
  | .negInf, n =>
      if 0 < n then (if Even n then .posInf else .negInf) else if n = 0 then .fin 1 else .fin 0

theorem Ext.realPowi_some (x : ℝ) (n : Int) (h : x ≠ 0 ∨ 0 ≤ n) :
    Ext.realPowi (.fin x) n = .fin (x ^ n) := by
  have : ¬ (x = 0 ∧ n < 0) := by
    rintro ⟨hx, hn⟩; rcases h with h | h
    · exact h hx
    · omega
  simp [Ext.realPowi, this]

@[simp] theorem Ext.realPowi_some_nonneg (x : ℝ) {n : Int} (h : 0 ≤ n) :
    Ext.realPowi (.fin x) n = .fin (x ^ n) := Ext.realPowi_some x n (Or.inr h)

/-- Exponent two is a square only on the mathematical channel. -/
theorem Ext.realPowi_two (x : Ext) :
    Ext.realPowi x 2 = Ext.realMul x x := by
  cases x with
  | fin x =>
      rw [Ext.realPowi_some x 2 (Or.inr (by decide))]
      change Ext.fin (x ^ (2 : Int)) = Ext.fin (x * x)
      simp [zpow_ofNat, pow_two]
  | posInf => simp [Ext.realPowi, Ext.realMul, Ext.mul, Ext.isZero, Ext.positive]
  | negInf =>
      have h : Even (2 : Int) := ⟨1, rfl⟩
      simp [Ext.realPowi, Ext.realMul, Ext.mul, Ext.isZero, Ext.positive, h]
  | nan => rfl

/-- Broadcasting for mixed real-base/integer-exponent tiles. -/
noncomputable def Tile.libdevicePowi (bc : Broadcast a b out)
    (x : Tile .real a) (n : Tile .int b) : Tile .real out :=
  ⟨fun i => Ext.realPowi (x.data (bc.leftIndex i)) (n.data (bc.rightIndex i))⟩

@[simp] theorem Tile.libdevicePowi_data (bc : Broadcast a b out)
    (x : Tile .real a) (n : Tile .int b) (i : TileIndex out) :
    (Tile.libdevicePowi bc x n).data i =
      Ext.realPowi (x.data (bc.leftIndex i)) (n.data (bc.rightIndex i)) := rfl

noncomputable def ScanOp.eval : ScanOp → List (Ext) → Ext
  | .sum, xs => xs.foldl Ext.realAdd ((0 : ℝ) : Ext)
  | .prod, xs => xs.foldl Ext.realMul ((1 : ℝ) : Ext)
  | .max, xs => xs.foldl (fun acc x => if acc ≤ x then x else acc) Ext.negInf
  | .min, [] => Ext.negInf
  | .min, x :: xs => xs.foldl (fun acc x => if acc ≤ x then acc else x) x

/-- `ScanOp.sum.eval` unfolds to the standard `foldl + 0` pattern over
`Ext.realAdd`. Useful for cumsum kernel proofs. -/
@[simp] theorem ScanOp.eval_sum (xs : List (Ext)) :
    ScanOp.eval .sum xs = xs.foldl Ext.realAdd ((0 : ℝ) : Ext) := rfl

/-- `ScanOp.prod.eval` unfolds to the standard `foldl * 1` pattern over
`Ext.realMul`. -/
@[simp] theorem ScanOp.eval_prod (xs : List (Ext)) :
    ScanOp.eval .prod xs = xs.foldl Ext.realMul ((1 : ℝ) : Ext) := rfl

/-- `ScanOp.max.eval` unfolds to `foldl` with the strict-less-than
comparator over `Ext`. -/
@[simp] theorem ScanOp.eval_max (xs : List (Ext)) :
    ScanOp.eval .max xs =
      xs.foldl (fun acc x => if acc ≤ x then x else acc) Ext.negInf := rfl

/-- `ScanOp.min.eval` on the empty list yields `⊥`. -/
@[simp] theorem ScanOp.eval_min_nil :
    ScanOp.eval .min ([] : List (Ext)) = Ext.negInf := rfl

/-- `ScanOp.min.eval` on `x :: xs` folds with the strict-greater-than
comparator starting from `x`. -/
@[simp] theorem ScanOp.eval_min_cons (x : Ext) (xs : List (Ext)) :
    ScanOp.eval .min (x :: xs) =
      xs.foldl (fun acc x => if acc ≤ x then acc else x) x := rfl

@[simp] theorem Ext.realExp_some (r : ℝ) :
    Ext.realExp (.fin r) = .fin (Real.exp r) := rfl
@[simp] theorem Ext.realLog_some (r : ℝ) (h : 0 < r) :
    Ext.realLog (.fin r) = .fin (Real.log r) := by
  simp [Ext.realLog, not_lt.mpr h.le, h.ne']
@[simp] theorem Ext.realExpm1_some (r : ℝ) :
    Ext.realExpm1 (.fin r) = .fin (Real.exp r - 1) := rfl
@[simp] theorem Ext.realLog1p_some (r : ℝ) (h : 0 < 1 + r) :
    Ext.realLog1p (.fin r) = .fin (Real.log (1 + r)) := by
  simp [Ext.realLog1p, not_lt.mpr h.le, h.ne']
@[simp] theorem Ext.realLog2_some (r : ℝ) (h : 0 < r) :
    Ext.realLog2 (.fin r) = .fin (Real.log r / Real.log 2) := by
  simp [Ext.realLog2, not_lt.mpr h.le, h.ne']
@[simp] theorem Ext.realExp2_some (r : ℝ) :
    Ext.realExp2 (.fin r) = .fin (Real.exp (r * Real.log 2)) := rfl
@[simp] theorem Ext.realSigmoid_some (r : ℝ) :
    Ext.realSigmoid (.fin r) = .fin (Real.sigmoid r) := rfl
@[simp] theorem Ext.realSqrt_some (r : ℝ) (h : 0 ≤ r) :
    Ext.realSqrt (.fin r) = .fin (Real.sqrt r) := by
  simp [Ext.realSqrt, not_lt.mpr h]
@[simp] theorem Ext.realRsqrt_some (r : ℝ) (h : 0 < r) :
    Ext.realRsqrt (.fin r) = .fin (1 / Real.sqrt r) := by
  simp [Ext.realRsqrt, not_lt.mpr h.le, h.ne']
@[simp] theorem Ext.realTanh_some (r : ℝ) :
    Ext.realTanh (.fin r) = .fin (Real.tanh r) := rfl
@[simp] theorem Ext.realSin_some (r : ℝ) :
    Ext.realSin (.fin r) = .fin (Real.sin r) := rfl
@[simp] theorem Ext.realCos_some (r : ℝ) :
    Ext.realCos (.fin r) = .fin (Real.cos r) := rfl
@[simp] theorem Ext.realTan_some (r : ℝ) :
    Ext.realTan (.fin r) = .fin (Real.tan r) := rfl
@[simp] theorem Ext.realAtan_some (r : ℝ) :
    Ext.realAtan (.fin r) = .fin (Real.arctan r) := rfl
@[simp] theorem Ext.realCosh_some (r : ℝ) :
    Ext.realCosh (.fin r) = .fin (Real.cosh r) := rfl
@[simp] theorem Ext.realSinh_some (r : ℝ) :
    Ext.realSinh (.fin r) = .fin (Real.sinh r) := rfl
@[simp] theorem Ext.realErf_some (r : ℝ) :
    Ext.realErf (.fin r) = .fin (VeriTile.Math.realErf r) := rfl
theorem Ext.realPow_some (a b : ℝ) (h : 0 < a ∨ (a = 0 ∧ 0 ≤ b)) :
    Ext.realPow (.fin a) (.fin b) = .fin (Real.rpow a b) := by
  have h1 : ¬ (a < 0 ∧ ¬ ∃ n : Int, (n : ℝ) = b) := by
    rintro ⟨ha, -⟩; rcases h with h | ⟨h, -⟩ <;> linarith
  have h2 : ¬ (a = 0 ∧ b < 0) := by
    rintro ⟨ha, hb⟩; rcases h with h | ⟨-, h⟩ <;> linarith
  simp only [Ext.realPow, ite_eq_right h1, ite_eq_right h2]

@[simp] theorem Ext.realPow_some_pos {a : ℝ} (b : ℝ) (h : 0 < a) :
    Ext.realPow (.fin a) (.fin b) = .fin (Real.rpow a b) :=
  Ext.realPow_some a b (Or.inl h)

@[simp] theorem Ext.realExp_bot :
    Ext.realExp Ext.negInf = .fin 0 := rfl
@[simp] theorem Ext.realExp_posInf :
    Ext.realExp .posInf = .posInf := rfl
@[simp] theorem Ext.realExp_nan :
    Ext.realExp .nan = .nan := rfl
@[simp] theorem Ext.realLog_bot :
    Ext.realLog Ext.negInf = .nan := rfl
@[simp] theorem Ext.realLog_posInf :
    Ext.realLog .posInf = .posInf := rfl
@[simp] theorem Ext.realLog_nan :
    Ext.realLog .nan = .nan := rfl
@[simp] theorem Ext.realExpm1_bot :
    Ext.realExpm1 Ext.negInf = .fin (-1) := rfl
@[simp] theorem Ext.realExpm1_posInf :
    Ext.realExpm1 .posInf = .posInf := rfl
@[simp] theorem Ext.realExpm1_nan :
    Ext.realExpm1 .nan = .nan := rfl
@[simp] theorem Ext.realLog1p_bot :
    Ext.realLog1p Ext.negInf = .nan := rfl
@[simp] theorem Ext.realLog1p_posInf :
    Ext.realLog1p .posInf = .posInf := rfl
@[simp] theorem Ext.realLog1p_nan :
    Ext.realLog1p .nan = .nan := rfl
@[simp] theorem Ext.realLog2_bot :
    Ext.realLog2 Ext.negInf = .nan := rfl
@[simp] theorem Ext.realLog2_posInf :
    Ext.realLog2 .posInf = .posInf := rfl
@[simp] theorem Ext.realLog2_nan :
    Ext.realLog2 .nan = .nan := rfl
@[simp] theorem Ext.realExp2_bot :
    Ext.realExp2 Ext.negInf = .fin 0 := rfl
@[simp] theorem Ext.realExp2_posInf :
    Ext.realExp2 .posInf = .posInf := rfl
@[simp] theorem Ext.realExp2_nan :
    Ext.realExp2 .nan = .nan := rfl
@[simp] theorem Ext.realSigmoid_bot :
    Ext.realSigmoid Ext.negInf = .fin 0 := rfl
@[simp] theorem Ext.realSigmoid_posInf :
    Ext.realSigmoid .posInf = .fin 1 := rfl
@[simp] theorem Ext.realSigmoid_nan :
    Ext.realSigmoid .nan = .nan := rfl
@[simp] theorem Ext.realSqrt_bot :
    Ext.realSqrt Ext.negInf = .nan := rfl
@[simp] theorem Ext.realSqrt_posInf :
    Ext.realSqrt .posInf = .posInf := rfl
@[simp] theorem Ext.realSqrt_nan :
    Ext.realSqrt .nan = .nan := rfl
@[simp] theorem Ext.realRsqrt_bot :
    Ext.realRsqrt Ext.negInf = .nan := rfl
@[simp] theorem Ext.realRsqrt_posInf :
    Ext.realRsqrt .posInf = .fin 0 := rfl
@[simp] theorem Ext.realRsqrt_nan :
    Ext.realRsqrt .nan = .nan := rfl
@[simp] theorem Ext.realTanh_bot :
    Ext.realTanh Ext.negInf = .fin (-1) := rfl
@[simp] theorem Ext.realTanh_posInf :
    Ext.realTanh .posInf = .fin 1 := rfl
@[simp] theorem Ext.realTanh_nan :
    Ext.realTanh .nan = .nan := rfl
@[simp] theorem Ext.realSin_bot :
    Ext.realSin Ext.negInf = .nan := rfl
@[simp] theorem Ext.realSin_posInf :
    Ext.realSin .posInf = .nan := rfl
@[simp] theorem Ext.realSin_nan :
    Ext.realSin .nan = .nan := rfl
@[simp] theorem Ext.realCos_bot :
    Ext.realCos Ext.negInf = .nan := rfl
@[simp] theorem Ext.realCos_posInf :
    Ext.realCos .posInf = .nan := rfl
@[simp] theorem Ext.realCos_nan :
    Ext.realCos .nan = .nan := rfl
@[simp] theorem Ext.realTan_bot :
    Ext.realTan Ext.negInf = .nan := rfl
@[simp] theorem Ext.realTan_posInf :
    Ext.realTan .posInf = .nan := rfl
@[simp] theorem Ext.realTan_nan :
    Ext.realTan .nan = .nan := rfl
@[simp] theorem Ext.realAtan_bot :
    Ext.realAtan Ext.negInf = .fin (-(Real.pi / 2)) := rfl
@[simp] theorem Ext.realAtan_posInf :
    Ext.realAtan .posInf = .fin (Real.pi / 2) := rfl
@[simp] theorem Ext.realAtan_nan :
    Ext.realAtan .nan = .nan := rfl
@[simp] theorem Ext.realCosh_bot :
    Ext.realCosh Ext.negInf = .posInf := rfl
@[simp] theorem Ext.realCosh_posInf :
    Ext.realCosh .posInf = .posInf := rfl
@[simp] theorem Ext.realCosh_nan :
    Ext.realCosh .nan = .nan := rfl
@[simp] theorem Ext.realSinh_bot :
    Ext.realSinh Ext.negInf = .negInf := rfl
@[simp] theorem Ext.realSinh_posInf :
    Ext.realSinh .posInf = .posInf := rfl
@[simp] theorem Ext.realSinh_nan :
    Ext.realSinh .nan = .nan := rfl
@[simp] theorem Ext.realErf_bot :
    Ext.realErf Ext.negInf = .fin (-1) := rfl
@[simp] theorem Ext.realErf_posInf :
    Ext.realErf .posInf = .fin 1 := rfl
@[simp] theorem Ext.realErf_nan :
    Ext.realErf .nan = .nan := rfl

theorem Ext.realExp_coe (r : ℝ) :
    Ext.realExp ((r : ℝ) : Ext) = (((Real.exp r : ℝ)) : Ext) := rfl
theorem Ext.realLog_coe (r : ℝ) (h : 0 < r) :
    Ext.realLog ((r : ℝ) : Ext) = (((Real.log r : ℝ)) : Ext) := Ext.realLog_some r h
theorem Ext.realExpm1_coe (r : ℝ) :
    Ext.realExpm1 ((r : ℝ) : Ext) = (((Real.exp r - 1 : ℝ)) : Ext) := rfl
theorem Ext.realLog1p_coe (r : ℝ) (h : 0 < 1 + r) :
    Ext.realLog1p ((r : ℝ) : Ext) = (((Real.log (1 + r) : ℝ)) : Ext) := Ext.realLog1p_some r h
theorem Ext.realLog2_coe (r : ℝ) (h : 0 < r) :
    Ext.realLog2 ((r : ℝ) : Ext) = (((Real.log r / Real.log 2 : ℝ)) : Ext) := Ext.realLog2_some r h
theorem Ext.realExp2_coe (r : ℝ) :
    Ext.realExp2 ((r : ℝ) : Ext) = (((Real.exp (r * Real.log 2) : ℝ)) : Ext) := rfl
theorem Ext.realSigmoid_coe (r : ℝ) :
    Ext.realSigmoid ((r : ℝ) : Ext) = (((Real.sigmoid r : ℝ)) : Ext) := rfl
theorem Ext.realSqrt_coe (r : ℝ) (h : 0 ≤ r) :
    Ext.realSqrt ((r : ℝ) : Ext) = (((Real.sqrt r : ℝ)) : Ext) := Ext.realSqrt_some r h
theorem Ext.realRsqrt_coe (r : ℝ) (h : 0 < r) :
    Ext.realRsqrt ((r : ℝ) : Ext) = (((1 / Real.sqrt r : ℝ)) : Ext) := Ext.realRsqrt_some r h
theorem Ext.realTanh_coe (r : ℝ) :
    Ext.realTanh ((r : ℝ) : Ext) = (((Real.tanh r : ℝ)) : Ext) := rfl
theorem Ext.realSin_coe (r : ℝ) :
    Ext.realSin ((r : ℝ) : Ext) = (((Real.sin r : ℝ)) : Ext) := rfl
theorem Ext.realCos_coe (r : ℝ) :
    Ext.realCos ((r : ℝ) : Ext) = (((Real.cos r : ℝ)) : Ext) := rfl
theorem Ext.realTan_coe (r : ℝ) :
    Ext.realTan ((r : ℝ) : Ext) = (((Real.tan r : ℝ)) : Ext) := rfl
theorem Ext.realAtan_coe (r : ℝ) :
    Ext.realAtan ((r : ℝ) : Ext) = (((Real.arctan r : ℝ)) : Ext) := rfl
theorem Ext.realCosh_coe (r : ℝ) :
    Ext.realCosh ((r : ℝ) : Ext) = (((Real.cosh r : ℝ)) : Ext) := rfl
theorem Ext.realSinh_coe (r : ℝ) :
    Ext.realSinh ((r : ℝ) : Ext) = (((Real.sinh r : ℝ)) : Ext) := rfl
theorem Ext.realErf_coe (r : ℝ) :
    Ext.realErf ((r : ℝ) : Ext) = (((VeriTile.Math.realErf r : ℝ)) : Ext) := rfl

/-! ### Algebraic simp lemmas on `Ext` arithmetic helpers -/

@[simp] theorem Ext.realAdd_coe_coe (a b : ℝ) :
    Ext.realAdd ((a : ℝ) : Ext) ((b : ℝ) : Ext)
      = (((a + b : ℝ)) : Ext) := rfl
@[simp] theorem Ext.realSub_coe_coe (a b : ℝ) :
    Ext.realSub ((a : ℝ) : Ext) ((b : ℝ) : Ext)
      = (((a - b : ℝ)) : Ext) := Ext.fin_sub_fin a b
@[simp] theorem Ext.realMul_coe_coe (a b : ℝ) :
    Ext.realMul ((a : ℝ) : Ext) ((b : ℝ) : Ext)
      = (((a * b : ℝ)) : Ext) := rfl
@[simp] theorem Ext.realDiv_coe_coe (a b : ℝ) (h : b ≠ 0) :
    Ext.realDiv ((a : ℝ) : Ext) ((b : ℝ) : Ext)
      = (((a / b : ℝ)) : Ext) := Ext.realDiv_fin_fin a b h
theorem Ext.realDiv_fin_pos (a : ℝ) {b : ℝ} (h : 0 < b) :
    Ext.realDiv (.fin a) (.fin b) = .fin (a / b) := Ext.realDiv_fin_fin a b h.ne'

/-! Divisors and logarithm arguments that are positive by their form. -/

@[simp] theorem Ext.realDiv_fin_exp (a t : ℝ) :
    Ext.realDiv (.fin a) (.fin (Real.exp t)) = .fin (a / Real.exp t) :=
  Ext.realDiv_fin_pos a (Real.exp_pos t)
@[simp] theorem Ext.realDiv_fin_one_add_exp (a t : ℝ) :
    Ext.realDiv (.fin a) (.fin (1 + Real.exp t)) = .fin (a / (1 + Real.exp t)) :=
  Ext.realDiv_fin_pos a (by positivity)
@[simp] theorem Ext.realLog_fin_exp (t : ℝ) :
    Ext.realLog (.fin (Real.exp t)) = .fin t := by
  rw [Ext.realLog_some _ (Real.exp_pos t), Real.log_exp]
theorem Ext.realDiv_fin_sum_exp {n : Nat} (hn : 0 < n) (a : ℝ) (f : Fin n → ℝ) :
    Ext.realDiv (.fin a) (.fin (∑ j, Real.exp (f j))) = .fin (a / ∑ j, Real.exp (f j)) :=
  Ext.realDiv_fin_pos a
    (Finset.sum_pos (fun j _ => Real.exp_pos (f j)) ⟨⟨0, hn⟩, Finset.mem_univ _⟩)
theorem Ext.realLog_fin_sum_exp {n : Nat} (hn : 0 < n) (f : Fin n → ℝ) :
    Ext.realLog (.fin (∑ j, Real.exp (f j))) = .fin (Real.log (∑ j, Real.exp (f j))) :=
  Ext.realLog_some _
    (Finset.sum_pos (fun j _ => Real.exp_pos (f j)) ⟨⟨0, hn⟩, Finset.mem_univ _⟩)

theorem Ext.realPow_coe_coe (a b : ℝ) (h : 0 < a ∨ (a = 0 ∧ 0 ≤ b)) :
    Ext.realPow ((a : ℝ) : Ext) ((b : ℝ) : Ext)
      = (((Real.rpow a b : ℝ)) : Ext) := Ext.realPow_some a b h

/-- `-∞ - x = -∞` for a real number `x`. The OnlineSoftmax L proof uses it at
iteration 0 (`exp(M_0 - M_1) = exp(⊥ - ↑x₀) = exp(⊥) = 0`). -/
@[simp] theorem Ext.realSub_bot_left (x : ℝ) :
    Ext.realSub Ext.negInf (.fin x) = Ext.negInf := rfl
@[simp] theorem Ext.realSub_bot_right (x : ℝ) :
    Ext.realSub (.fin x) Ext.negInf = Ext.posInf := rfl

theorem Ext.realMul_coe_zero (a : ℝ) :
    Ext.realMul ((a : ℝ) : Ext) (((0 : ℝ)) : Ext)
      = (((0 : ℝ)) : Ext) := by
  show ((a * 0 : ℝ) : Ext) = _
  simp

/-- `↑a + ↑b = ↑(a + b)` for `Ext`. -/
theorem Ext.coe_add_coe_eq (a b : ℝ) :
    ((a : ℝ) : Ext) + ((b : ℝ) : Ext) = (((a + b : ℝ)) : Ext) := rfl

/-- Reduce-sum with `keep_dims = false` along an arbitrary Triton axis. -/
noncomputable def Tile.reduceSumDrop {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile .real (TileShape.eraseAxis shape axis) :=
  ⟨fun outIdx =>
    @Finset.sum (Fin (TileShape.axisDim shape axis)) (Ext) _ Finset.univ
      (fun k => x.data (TileShape.insertAxisIndex shape axis outIdx k))⟩

/-- Reduce-sum with `keep_dims = true` along an arbitrary Triton axis. -/
noncomputable def Tile.reduceSumKeep {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile .real (TileShape.setAxisOne shape axis) :=
  ⟨fun outIdx =>
    @Finset.sum (Fin (TileShape.axisDim shape axis)) (Ext) _ Finset.univ
      (fun k => x.data (TileShape.replaceAxisIndex shape axis outIdx k))⟩

/-- Reduce-sum along an arbitrary Triton axis. -/
noncomputable def Tile.reduceSum {shape : TileShape}
    (axis : Fin shape.length) (keepDims : Bool) (x : Tile .real shape) :
    Tile .real (TileShape.reduceShape shape axis keepDims) := by
  cases keepDims
  · exact Tile.reduceSumDrop axis x
  · exact Tile.reduceSumKeep axis x

/-- The real interpreter of a typed floating sum. Dtype tags are retained in
the AST and FP interpreter; here every floating carrier is projected to real
arithmetic, exactly as for typed dot. This is not a rounding model. -/
noncomputable def Tile.reduceSumTyped {shape : TileShape}
    (dtype : FloatDType) (axis : Fin shape.length) (keepDims : Bool)
    (x : Tile dtype.toTileDType shape) :
    Tile dtype.toTileDType (TileShape.reduceShape shape axis keepDims) :=
  let sum := Tile.reduceSum axis keepDims
    (⟨fun i => FloatDType.cast dtype .real (x.data i)⟩ : Tile .real shape)
  ⟨fun i => FloatDType.cast .real dtype (sum.data i)⟩

/-! ### `simp` lemmas for the structural cases of reduceSum -/

@[simp] theorem Tile.reduceSum_false {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile.reduceSum axis false x = Tile.reduceSumDrop axis x := rfl

@[simp] theorem Tile.reduceSum_true {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile.reduceSum axis true x = Tile.reduceSumKeep axis x := rfl

/-- Body of `reduceSumDrop` at an output index. Lets `simp` push past the
opaque `Tile` constructor so kernel proofs can reach the `Finset.sum` form. -/
@[simp] theorem Tile.reduceSumDrop_data {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape)
    (outIdx : TileIndex (TileShape.eraseAxis shape axis)) :
    (Tile.reduceSumDrop axis x).data outIdx =
      @Finset.sum (Fin (TileShape.axisDim shape axis)) (Ext) _ Finset.univ
        (fun k => x.data (TileShape.insertAxisIndex shape axis outIdx k)) := rfl

@[simp] theorem Tile.reduceSumKeep_data {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape)
    (outIdx : TileIndex (TileShape.setAxisOne shape axis)) :
    (Tile.reduceSumKeep axis x).data outIdx =
      @Finset.sum (Fin (TileShape.axisDim shape axis)) (Ext) _ Finset.univ
        (fun k => x.data (TileShape.replaceAxisIndex shape axis outIdx k)) := rfl

/-! ### `simp` helpers for the `Ext` boundary

A typical kernel proof reduces `tl.sum(x)` to `∑ i, Ext.fin (xs i)`, then
`tl.store` reads the real number back with `unbotD 0`. `Ext.coe_sum` collapses
the sum of finite values to the finite value of the sum. -/

/-- `Ext.unbotD` on a real number projects out the value. -/
theorem Ext.unbotD_some (d a : ℝ) : Ext.unbotD d (Ext.fin a) = a := rfl

@[simp] theorem Ext.sum_some_eq_some {ι} (s : Finset ι) (f : ι → ℝ) :
    (∑ i ∈ s, ((f i : ℝ) : Ext)) = (((∑ i ∈ s, f i) : ℝ) : Ext) :=
  (Ext.coe_sum s f).symm

/-- `some`-form companion to `Ext.sum_some_eq_some`. The explicit
`AddCommMonoid (Ext)` ascription via `@Finset.sum` is what makes the
typeclass resolution fire — bare `some _ : Ext` ascription elaborates
to `Option ℝ` for typeclass purposes. -/
@[simp] theorem Ext.sum_someTerm_eq_some {ι} (s : Finset ι) (f : ι → ℝ) :
    @Finset.sum ι (Ext) _ s (fun i => (Ext.fin (f i) : Ext))
      = (Ext.fin (∑ i ∈ s, f i) : Ext) := by
  show @Finset.sum ι (Ext) _ s (fun i => ((f i : ℝ) : Ext)) = _
  rw [Ext.sum_some_eq_some]


/-- After a `tl.sum` reduce on a `some`-lifted tile, demoting via `unbotD 0`
(used by `tl.store`) recovers the underlying ℝ-valued sum.

Stated in the `some`-form (rather than `↑`) because Real `tl.load` values
arrive in the `some` carrier and `tl.sum` on a tile of `some`-values gives
`∑ some (xs i)` literally. -/
@[simp] theorem Ext.unbotD_sum_some {ι} (s : Finset ι) (f : ι → ℝ) :
    Ext.unbotD (0 : ℝ) (∑ i ∈ s, (Ext.fin (f i) : Ext)) = ∑ i ∈ s, f i := by
  show Ext.unbotD (0 : ℝ) (∑ i ∈ s, ((f i : ℝ) : Ext)) = ∑ i ∈ s, f i
  rw [Ext.sum_some_eq_some]
  rfl

/-- `some`-form of `Ext.sup'_coe`. Required because `evalOp` produces
literal `some _` calls, not `↑`. The `@Finset.sup' (Ext) ι` ascription
forces typeclass resolution to use `SemilatticeSup (Ext)` rather than
the elaborated `Option ℝ`. -/
@[simp] theorem Ext.sup'_someTerm_eq_some {ι} [LinearOrder ι]
    (s : Finset ι) (h : s.Nonempty) (f : ι → ℝ) :
    @Finset.sup' (Ext) ι _ s h (fun i => (Ext.fin (f i) : Ext))
      = (Ext.fin (s.sup' h f) : Ext) := by
  show @Finset.sup' (Ext) ι _ s h (fun i => ((f i : ℝ) : Ext)) = _
  rw [Ext.sup'_coe]

/-- Companion to `Ext.sup'_coe`: store-side demote on a max reduce. -/
@[simp] theorem Ext.unbotD_sup'_some {ι} [LinearOrder ι] (s : Finset ι)
    (h : s.Nonempty) (f : ι → ℝ) :
    Ext.unbotD (0 : ℝ) (s.sup' h (fun i => (Ext.fin (f i) : Ext)))
      = s.sup' h f := by
  show Ext.unbotD (0 : ℝ) (s.sup' h (fun i => ((f i : ℝ) : Ext))) = _
  rw [Ext.sup'_coe]
  rfl

/-! ### Real minimum and maximum along an arbitrary axis

Return `none` when the reduced dimension is `0`, where the nonempty finite
infimum/supremum is undefined. -/

noncomputable def Tile.reduceMinDrop {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Option (Tile .real (TileShape.eraseAxis shape axis)) :=
  if h : 0 < TileShape.axisDim shape axis then
    some ⟨fun outIdx =>
      (Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).inf'
        (by exact ⟨⟨0, h⟩, Finset.mem_univ _⟩)
        (fun k => x.data (TileShape.insertAxisIndex shape axis outIdx k))⟩
  else
    none

/-- Tile.reduceMinDrop returns `none` when the reduction axis has zero
length. Useful as a simp lemma when proving correctness of kernels that
guard `tl.min(..., return_indices=False)` against empty axes. -/
@[simp] theorem Tile.reduceMinDrop_eq_none {shape : TileShape}
    {axis : Fin shape.length} {x : Tile .real shape}
    (h : TileShape.axisDim shape axis = 0) :
    Tile.reduceMinDrop axis x = none := by
  unfold Tile.reduceMinDrop
  rw [dite_eq_right (by omega)]

noncomputable def Tile.reduceMinKeep {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Option (Tile .real (TileShape.setAxisOne shape axis)) :=
  if h : 0 < TileShape.axisDim shape axis then
    some ⟨fun outIdx =>
      (Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).inf'
        (by exact ⟨⟨0, h⟩, Finset.mem_univ _⟩)
        (fun k => x.data (TileShape.replaceAxisIndex shape axis outIdx k))⟩
  else
    none

noncomputable def Tile.reduceMin {shape : TileShape}
    (axis : Fin shape.length) (keepDims : Bool) (x : Tile .real shape) :
    Option (Tile .real (TileShape.reduceShape shape axis keepDims)) := by
  cases keepDims
  · exact Tile.reduceMinDrop axis x
  · exact Tile.reduceMinKeep axis x

noncomputable def Tile.reduceMaxDrop {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Option (Tile .real (TileShape.eraseAxis shape axis)) :=
  if h : 0 < TileShape.axisDim shape axis then
    some ⟨fun outIdx =>
      (Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).sup'
        (by exact ⟨⟨0, h⟩, Finset.mem_univ _⟩)
        (fun k => x.data (TileShape.insertAxisIndex shape axis outIdx k))⟩
  else
    none

/-- Tile.reduceMaxDrop returns `none` when the reduction axis has zero
length. Useful as a simp lemma when proving correctness of kernels that
guard `tl.max(..., return_indices=False)` against empty axes. -/
@[simp] theorem Tile.reduceMaxDrop_eq_none {shape : TileShape}
    {axis : Fin shape.length} {x : Tile .real shape}
    (h : TileShape.axisDim shape axis = 0) :
    Tile.reduceMaxDrop axis x = none := by
  unfold Tile.reduceMaxDrop
  rw [dite_eq_right (by omega)]

noncomputable def Tile.reduceMaxKeep {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Option (Tile .real (TileShape.setAxisOne shape axis)) :=
  if h : 0 < TileShape.axisDim shape axis then
    some ⟨fun outIdx =>
      (Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).sup'
        (by exact ⟨⟨0, h⟩, Finset.mem_univ _⟩)
        (fun k => x.data (TileShape.replaceAxisIndex shape axis outIdx k))⟩
  else
    none

noncomputable def Tile.reduceMax {shape : TileShape}
    (axis : Fin shape.length) (keepDims : Bool) (x : Tile .real shape) :
    Option (Tile .real (TileShape.reduceShape shape axis keepDims)) := by
  cases keepDims
  · exact Tile.reduceMaxDrop axis x
  · exact Tile.reduceMaxKeep axis x

/-- Real interpretation of dtype-preserving floating maximum. The existing
maximum supplies the empty-axis failure behavior; these casts do not round. -/
noncomputable def Tile.reduceMaxTyped {shape : TileShape}
    (dtype : FloatDType) (axis : Fin shape.length) (keepDims : Bool)
    (x : Tile dtype.toTileDType shape) :
    Option (Tile dtype.toTileDType (TileShape.reduceShape shape axis keepDims)) := do
  let result ← Tile.reduceMax axis keepDims
    (⟨fun i => FloatDType.cast dtype .real (x.data i)⟩ : Tile .real shape)
  pure ⟨fun i => FloatDType.cast .real dtype (result.data i)⟩

@[simp] theorem Tile.reduceMaxTyped_eq_none {shape : TileShape}
    (dtype : FloatDType) (axis : Fin shape.length) (keepDims : Bool)
    (x : Tile dtype.toTileDType shape) (h : TileShape.axisDim shape axis = 0) :
    Tile.reduceMaxTyped dtype axis keepDims x = none := by
  cases keepDims <;>
    simp [Tile.reduceMaxTyped, Tile.reduceMax, Tile.reduceMaxDrop, Tile.reduceMaxKeep, h]

/-- Nat-valued reduce-max along an arbitrary axis. -/
noncomputable def Tile.reduceMaxNatDrop {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .nat shape) :
    Option (Tile .nat (TileShape.eraseAxis shape axis)) :=
  if h : 0 < TileShape.axisDim shape axis then
    some ⟨fun outIdx =>
      (Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).sup'
        (by exact ⟨⟨0, h⟩, Finset.mem_univ _⟩)
        (fun k => x.data (TileShape.insertAxisIndex shape axis outIdx k))⟩
  else
    none

noncomputable def Tile.reduceMaxNatKeep {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .nat shape) :
    Option (Tile .nat (TileShape.setAxisOne shape axis)) :=
  if h : 0 < TileShape.axisDim shape axis then
    some ⟨fun outIdx =>
      (Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).sup'
        (by exact ⟨⟨0, h⟩, Finset.mem_univ _⟩)
        (fun k => x.data (TileShape.replaceAxisIndex shape axis outIdx k))⟩
  else
    none

noncomputable def Tile.reduceMaxNat {shape : TileShape}
    (axis : Fin shape.length) (keepDims : Bool) (x : Tile .nat shape) :
    Option (Tile .nat (TileShape.reduceShape shape axis keepDims)) := by
  cases keepDims
  · exact Tile.reduceMaxNatDrop axis x
  · exact Tile.reduceMaxNatKeep axis x

/-- Signed integer maximum, preserving an all-negative input maximum. -/
noncomputable def Tile.reduceMaxInt {shape : TileShape}
    (axis : Fin shape.length) (keepDims : Bool) (x : Tile .int shape) :
    Option (Tile .int (TileShape.reduceShape shape axis keepDims)) :=
  (TileShape.discreteMaximum axis keepDims x.data).map Tile.mk

/-- Signed integer sum over an axis. -/
noncomputable def Tile.reduceSumInt {shape : TileShape}
    (axis : Fin shape.length) (keepDims : Bool) (x : Tile .int shape) :
    Option (Tile .int (TileShape.reduceShape shape axis keepDims)) :=
  (TileShape.discreteSum axis keepDims x.data).map Tile.mk

/-- Directed scan along an axis. At each output index, folds all input lanes
whose coordinate on `axis` is `≤` the output coordinate (`.forward`, a prefix
scan) or `≥` it (`.reverse`, a suffix scan — `reverse=True`). Every `ScanOp`
is commutative and associative, so the fold order within the kept lane set is
immaterial. -/
noncomputable def Tile.scan {shape : TileShape}
    (op : ScanOp) (axis : Fin shape.length) (dir : ScanDirection)
    (x : Tile .real shape) : Tile .real shape :=
  match dir with
  | .forward =>
    ⟨fun idx =>
      let coord := TileShape.axisCoord shape axis idx
      let vals :=
        ((Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).filter
          (fun k => k.val ≤ coord.val)).toList.map
          (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))
      op.eval vals⟩
  | .reverse =>
    ⟨fun idx =>
      let coord := TileShape.axisCoord shape axis idx
      let vals :=
        ((Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).filter
          (fun k => coord.val ≤ k.val)).toList.map
          (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))
      op.eval vals⟩

/-- Direct unfolding of forward `Tile.scan.data` to a list-folded `op.eval`
over the prefix of lanes at most the output coordinate on `axis`. Useful as a
simp lemma when proving cumsum/recurrent kernel correctness. -/
@[simp] theorem Tile.scan_data {shape : TileShape}
    (op : ScanOp) (axis : Fin shape.length) (x : Tile .real shape)
    (idx : TileIndex shape) :
    (Tile.scan op axis .forward x).data idx =
      op.eval
        (((Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).filter
          (fun k => k.val ≤ (TileShape.axisCoord shape axis idx).val)).toList.map
          (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))) := rfl

/-- Direct unfolding of reverse `Tile.scan.data` to a list-folded `op.eval`
over the suffix of lanes at least the output coordinate on `axis`. -/
@[simp] theorem Tile.scan_reverse_data {shape : TileShape}
    (op : ScanOp) (axis : Fin shape.length) (x : Tile .real shape)
    (idx : TileIndex shape) :
    (Tile.scan op axis .reverse x).data idx =
      op.eval
        (((Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).filter
          (fun k => (TileShape.axisCoord shape axis idx).val ≤ k.val)).toList.map
          (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))) := rfl

noncomputable def Tile.argBestDrop {shape : TileShape}
    (better : Ext → Ext → Bool)
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile .nat (TileShape.eraseAxis shape axis) :=
  ⟨fun outIdx =>
    if h : 0 < TileShape.axisDim shape axis then
      let first : Fin (TileShape.axisDim shape axis) := ⟨0, h⟩
      let best :=
        (List.finRange (TileShape.axisDim shape axis)).foldl
          (fun best k =>
            if better
                (x.data (TileShape.insertAxisIndex shape axis outIdx k))
                (x.data (TileShape.insertAxisIndex shape axis outIdx best)) then
              k
            else
              best)
          first
      best.val
    else
      0⟩

/-- Axis index of the maximum value. Ties keep the earlier/smaller axis
coordinate because replacement only occurs on strict improvement. -/
noncomputable def Tile.argMaxDrop {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile .nat (TileShape.eraseAxis shape axis) :=
  Tile.argBestDrop (fun candidate current => decide (current < candidate)) axis x

/-- Real projection of typed argmax; casts change only the carrier.
Like the legacy real argmax, an empty axis has index zero. -/
noncomputable def Tile.argMaxTyped {shape : TileShape}
    (dtype : FloatDType) (axis : Fin shape.length)
    (x : Tile dtype.toTileDType shape) : Tile .nat (TileShape.eraseAxis shape axis) :=
  Tile.argMaxDrop axis ⟨fun i => FloatDType.cast dtype .real (x.data i)⟩

/-- Axis index of the minimum value. Ties keep the earlier/smaller axis
coordinate because replacement only occurs on strict improvement. -/
noncomputable def Tile.argMinDrop {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile .nat (TileShape.eraseAxis shape axis) :=
  Tile.argBestDrop (fun candidate current => decide (candidate < current)) axis x

/-- Definitional unfolding of `Tile.argMaxDrop` to `Tile.argBestDrop` over
strict-less-than. Useful as a simp lemma for proving argmax kernel
correctness. -/
@[simp] theorem Tile.argMaxDrop_unfold {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile.argMaxDrop axis x =
      Tile.argBestDrop (fun candidate current => decide (current < candidate)) axis x :=
  rfl

/-- The combine of an integer scan over the kept lanes. A scan keeps the
lane it writes, so the list is never empty; the empty cases are unused. -/
def ScanOp.evalInt : ScanOp → List Int → Int
  | .sum, xs => xs.foldl (· + ·) 0
  | .prod, xs => xs.foldl (· * ·) 1
  | .max, [] => 0
  | .max, x :: xs => xs.foldl Max.max x
  | .min, [] => 0
  | .min, x :: xs => xs.foldl Min.min x

/-- `Tile.scan` on exact integers. -/
noncomputable def Tile.scanInt {shape : TileShape}
    (op : ScanOp) (axis : Fin shape.length) (dir : ScanDirection)
    (x : Tile .int shape) : Tile .int shape :=
  match dir with
  | .forward =>
    ⟨fun idx =>
      let coord := TileShape.axisCoord shape axis idx
      let vals :=
        ((Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).filter
          (fun k => k.val ≤ coord.val)).toList.map
          (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))
      op.evalInt vals⟩
  | .reverse =>
    ⟨fun idx =>
      let coord := TileShape.axisCoord shape axis idx
      let vals :=
        ((Finset.univ : Finset (Fin (TileShape.axisDim shape axis))).filter
          (fun k => coord.val ≤ k.val)).toList.map
          (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))
      op.evalInt vals⟩

/-- `Tile.sortAxis` on exact integers: ascending along `axis`. -/
noncomputable def Tile.sortAxisInt {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .int shape) :
    Tile .int shape :=
  ⟨fun idx =>
    let coord := TileShape.axisCoord shape axis idx
    let vals : List Int :=
      (List.finRange (TileShape.axisDim shape axis)).map
        (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))
    (vals.mergeSort (fun a b => decide (a ≤ b))).getD coord.val 0⟩

/-- Definitional unfolding of `Tile.argMinDrop` to `Tile.argBestDrop` over
strict-less-than (with arguments swapped). -/
@[simp] theorem Tile.argMinDrop_unfold {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile.argMinDrop axis x =
      Tile.argBestDrop (fun candidate current => decide (candidate < current)) axis x :=
  rfl

/-- Sort values along `axis` in ascending order, preserving all other
coordinates. -/
noncomputable def Tile.sortAxis {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile .real shape :=
  ⟨fun idx =>
    let coord := TileShape.axisCoord shape axis idx
    let vals :=
      (List.finRange (TileShape.axisDim shape axis)).map
        (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))
    (vals.mergeSort (fun a b => decide (a ≤ b))).getD coord.val ⊥⟩

/-- One compare-and-swap round of Triton's bitonic merge on a row. Lane `j`
is paired with the lane whose index differs in bit `i`. Ascending, the lane
with that bit clear keeps the smaller value and the other lane the larger;
`descending` exchanges the two roles. -/
def bitonicStage {α : Type*} (gt : α → α → Bool) (descending : Bool) (i : Nat)
    {n : Nat} (v : Fin n → α) : Fin n → α :=
  fun j =>
    if h : j.val ^^^ 2 ^ i < n then
      let y := v ⟨j.val ^^^ 2 ^ i, h⟩
      if (gt (v j) y) != (descending != j.val.testBit i) then y else v j
    else v j

/-- Triton's `tl.bitonic_merge` on a row of `2 ^ k` lanes: `k` compare-and-swap
rounds, from the widest pairing down to neighbours. It orders a bitonic row;
on any other row it is this same fixed network and need not sort. -/
def bitonicMergeRow {α : Type*} (gt : α → α → Bool) (descending : Bool)
    {n : Nat} (v : Fin n → α) : Fin n → α :=
  (List.range (Nat.log2 n)).reverse.foldl (fun acc i => bitonicStage gt descending i acc) v

/-- `tl.bitonic_merge` along `axis`, preserving all other coordinates. -/
noncomputable def Tile.bitonicMergeAxis {shape : TileShape}
    (descending : Bool) (axis : Fin shape.length) (x : Tile .real shape) :
    Tile .real shape :=
  ⟨fun idx =>
    bitonicMergeRow (fun a b => decide (b < a)) descending
      (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))
      (TileShape.axisCoord shape axis idx)⟩

/-- `Tile.bitonicMergeAxis` on exact integers. -/
def Tile.bitonicMergeAxisInt {shape : TileShape}
    (descending : Bool) (axis : Fin shape.length) (x : Tile .int shape) :
    Tile .int shape :=
  ⟨fun idx =>
    bitonicMergeRow (fun a b : Int => decide (b < a)) descending
      (fun k => x.data (TileShape.replaceAxisCoord shape axis idx k))
      (TileShape.axisCoord shape axis idx)⟩

/-- `tl.gather`: output lane `i` reads the source lane `map i (index i)`.
`map` places the index value on the gathered axis and answers `none` when it
is outside that axis. The gather has a value only when every index is inside:
Triton reads an unspecified lane otherwise. -/
def Tile.gather {dtype : TileDType} {inShape outShape : TileShape}
    (map : TileIndex outShape → Int → Option (TileIndex inShape))
    (x : Tile dtype inShape) (index : Tile .int outShape) :
    Option (Tile dtype outShape) :=
  if (TileShape.allIndices outShape).all (fun i => (map i (index.data i)).isSome) then
    some ⟨fun i =>
      match map i (index.data i) with
      | some j => x.data j
      | none => BlockState.defaultCarrier dtype⟩
  else none

/-! ### `simp` lemmas for the structural cases of reduceMax -/

@[simp] theorem Tile.reduceMax_false {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile.reduceMax axis false x = Tile.reduceMaxDrop axis x := rfl

@[simp] theorem Tile.reduceMax_true {shape : TileShape}
    (axis : Fin shape.length) (x : Tile .real shape) :
    Tile.reduceMax axis true x = Tile.reduceMaxKeep axis x := rfl

def Tile.natToReal {shape} (x : Tile .nat shape) : Tile .real shape :=
  ⟨fun i => Ext.fin ((x.data i : ℝ))⟩

/-- `Tile.natToReal` lifts each `Nat` lane to a `some` real value. Useful
when bridging Nat-channel indices into Real-channel arithmetic (e.g. when
adding `tl.arange(0, BLOCK_SIZE)` to a pointer that's then multiplied by a
real value). -/
@[simp] theorem Tile.natToReal_data {shape : TileShape}
    (x : Tile .nat shape) (idx : TileIndex shape) :
    (Tile.natToReal x).data idx = Ext.fin ((x.data idx : ℝ)) := rfl

def Tile.intToReal {shape} (x : Tile .int shape) : Tile .real shape :=
  ⟨fun i => Ext.fin ((x.data i : ℝ))⟩

/-- `Tile.intToReal` lifts each `Int` lane to a `some` real value: the signed
sibling of `Tile.natToReal`, for bridging Int-channel values (e.g. signed
zero-point differences in dequantization) into Real-channel arithmetic. -/
@[simp] theorem Tile.intToReal_data {shape : TileShape}
    (x : Tile .int shape) (idx : TileIndex shape) :
    (Tile.intToReal x).data idx = Ext.fin ((x.data idx : ℝ)) := rfl

/-- Block-level (possibly batched) matrix multiply (Triton's `tl.dot`):
`c[…, m, n] = ∑_k a[…, m, k] * b[…, k, n]`.

Operates on the trailing two dims; any batch prefix `batch : TileShape` is
broadcast pointwise. Structural recursion on the batch fixes one outer
index per level and recurses on the remaining batch.

`⊥`-propagating: if any factor in any pair is `⊥` the corresponding
summand is `⊥`, and `Finset.sum` over `Ext` propagates `⊥` through
the whole entry. Well-formed kernels load real (non-`⊥`) values into the
operands, so the dot product collapses to a regular `↑(∑ a*b)` term and
the `tl.store` demotion via `unbotD 0` recovers the underlying ℝ value. -/
noncomputable def Tile.dot : (batch : TileShape) → {M K N : Nat} →
    Tile .real (batch ++ [M, K]) → Tile .real (batch ++ [K, N]) →
    Tile .real (batch ++ [M, N])
  | [], _, K, _, a, b =>
      ⟨fun (m, n, _) =>
        @Finset.sum (Fin K) (Ext) _ Finset.univ
          (fun k => Ext.realMul
                      (a.data (m, k, PUnit.unit))
                      (b.data (k, n, PUnit.unit)))⟩
  | _ :: rest, M, K, N, a, b =>
      ⟨fun (i, restIdx) =>
        (Tile.dot rest (M := M) (K := K) (N := N)
            ⟨fun rIdx => a.data (i, rIdx)⟩
            ⟨fun rIdx => b.data (i, rIdx)⟩).data restIdx⟩

/-- Body of `Tile.dot` at the rank-2 base case (`batch = []`); lets `simp`
expose the `Finset.sum` form for kernel proofs. -/
@[simp] theorem Tile.dot_nil_data {M K N : Nat}
    (a : Tile .real [M, K]) (b : Tile .real [K, N])
    (m : Fin M) (n : Fin N) (rest : TileIndex []) :
    (Tile.dot [] a b).data (m, n, rest) =
      @Finset.sum (Fin K) (Ext) _ Finset.univ
        (fun k => Ext.realMul
                    (a.data (m, k, PUnit.unit))
                    (b.data (k, n, PUnit.unit))) := rfl

/-- Recursive step: `(Tile.dot (b :: rest) a b').data (i, restIdx)` slices
each operand at outer index `i` and recurses on the remaining batch. -/
@[simp] theorem Tile.dot_cons_data {b : Nat} {rest : TileShape} {M K N : Nat}
    (a : Tile .real ((b :: rest) ++ [M, K]))
    (b' : Tile .real ((b :: rest) ++ [K, N]))
    (i : Fin b) (restIdx : TileIndex (rest ++ [M, N])) :
    (Tile.dot (b :: rest) a b').data (i, restIdx) =
      (Tile.dot rest (M := M) (K := K) (N := N)
          ⟨fun rIdx => a.data (i, rIdx)⟩
          ⟨fun rIdx => b'.data (i, rIdx)⟩).data restIdx := rfl

/-- Integer block-level (possibly batched) matrix multiply (Triton's
`tl.dot` with an int32 accumulator): the `.int`-channel sibling of
`Tile.dot`. The `.int` carrier is a total `Int`, so there is no `⊥`
bookkeeping — each entry is the plain ℤ sum-product
`c[…, m, n] = ∑_k a[…, m, k] * b[…, k, n]`. -/
def Tile.dotInt : (batch : TileShape) → {M K N : Nat} →
    Tile .int (batch ++ [M, K]) → Tile .int (batch ++ [K, N]) →
    Tile .int (batch ++ [M, N])
  | [], _, K, _, a, b =>
      ⟨fun (m, n, _) =>
        @Finset.sum (Fin K) Int _ Finset.univ
          (fun k => a.data (m, k, PUnit.unit) * b.data (k, n, PUnit.unit))⟩
  | _ :: rest, M, K, N, a, b =>
      ⟨fun (i, restIdx) =>
        (Tile.dotInt rest (M := M) (K := K) (N := N)
            ⟨fun rIdx => a.data (i, rIdx)⟩
            ⟨fun rIdx => b.data (i, rIdx)⟩).data restIdx⟩

/-- Body of `Tile.dotInt` at the rank-2 base case (`batch = []`); lets `simp`
expose the ℤ `Finset.sum` form for kernel proofs. -/
@[simp] theorem Tile.dotInt_nil_data {M K N : Nat}
    (a : Tile .int [M, K]) (b : Tile .int [K, N])
    (m : Fin M) (n : Fin N) (rest : TileIndex []) :
    (Tile.dotInt [] a b).data (m, n, rest) =
      @Finset.sum (Fin K) Int _ Finset.univ
        (fun k => a.data (m, k, PUnit.unit) * b.data (k, n, PUnit.unit)) := rfl

/-- Recursive step: `(Tile.dotInt (b :: rest) a b').data (i, restIdx)` slices
each operand at outer index `i` and recurses on the remaining batch. -/
@[simp] theorem Tile.dotInt_cons_data {b : Nat} {rest : TileShape} {M K N : Nat}
    (a : Tile .int ((b :: rest) ++ [M, K]))
    (b' : Tile .int ((b :: rest) ++ [K, N]))
    (i : Fin b) (restIdx : TileIndex (rest ++ [M, N])) :
    (Tile.dotInt (b :: rest) a b').data (i, restIdx) =
      (Tile.dotInt rest (M := M) (K := K) (N := N)
          ⟨fun rIdx => a.data (i, rIdx)⟩
          ⟨fun rIdx => b'.data (i, rIdx)⟩).data restIdx := rfl

/-- Trailing-two-axes transpose (`Tile.dot`-style framework: matrix dims
are the trailing two, leading dims are an unchanged `batch` prefix). -/
def Tile.transpose : {dtype : TileDType} → (batch : TileShape) →
    {M N : Nat} →
    Tile dtype (batch ++ [M, N]) → Tile dtype (batch ++ [N, M])
  | _, [],         _, _, x =>
      ⟨fun (n, m, _) => x.data (m, n, PUnit.unit)⟩
  | _, _ :: rest,  _, _, x =>
      ⟨fun (i, restIdx) =>
        (Tile.transpose rest
            ⟨fun rIdx => x.data (i, rIdx)⟩).data restIdx⟩

/-- Body of `Tile.transpose` at the rank-2 base case: swap `(m, n) ↔ (n, m)`. -/
@[simp] theorem Tile.transpose_nil_data {dtype : TileDType} {M N : Nat}
    (x : Tile dtype [M, N]) (n : Fin N) (m : Fin M) (rest : TileIndex []) :
    (Tile.transpose [] x).data (n, m, rest) =
      x.data (m, n, PUnit.unit) := rfl

/-- Recursive step: `(Tile.transpose (b :: rest) x).data (i, restIdx)`
slices at outer index `i` and recurses on the remaining batch. -/
@[simp] theorem Tile.transpose_cons_data {dtype : TileDType}
    {b : Nat} {rest : TileShape} {M N : Nat}
    (x : Tile dtype ((b :: rest) ++ [M, N]))
    (i : Fin b) (restIdx : TileIndex (rest ++ [N, M])) :
    (Tile.transpose (b :: rest) x).data (i, restIdx) =
      (Tile.transpose rest (M := M) (N := N)
          ⟨fun rIdx => x.data (i, rIdx)⟩).data restIdx := rfl

/-- Insert a unit-size axis at position `axis`. The output index is
projected back to the input by `dropInsertedIndex`, which throws away
the inserted slot's `Fin 1` coordinate. -/
def Tile.expandDim {dtype : TileDType} {shape : TileShape}
    (axis : Fin (shape.length + 1)) (x : Tile dtype shape) :
    Tile dtype (TileShape.insertAxis shape axis 1) :=
  ⟨fun idx => x.data (TileShape.dropInsertedIndex shape axis 1 idx)⟩

@[simp] theorem Tile.expandDim_data {dtype : TileDType} {shape : TileShape}
    (axis : Fin (shape.length + 1)) (x : Tile dtype shape)
    (idx : TileIndex (TileShape.insertAxis shape axis 1)) :
    (Tile.expandDim axis x).data idx =
      x.data (TileShape.dropInsertedIndex shape axis 1 idx) := rfl

/-- Lift a plain ℝ-valued tile-shaped function into a `Tile .real`. Useful
at the spec / boundary layer: `BlockState.readMem` reads ℝ, never an infinity or NaN, so a
`tl.load`-fed kernel input is naturally a `TileIndex shape → ℝ`. The
non-finite values of `Ext` are reserved for `-inf` / masked-off /
`tl.full(_, -float("inf"), dtype=...)` values introduced *inside* a kernel; spec-level
inputs and outputs should round-trip through `ofReal` / `unbotD 0`. -/
def Tile.ofReal {shape : TileShape} (x : TileIndex shape → ℝ) :
    Tile .real shape :=
  ⟨fun i => Ext.fin (x i)⟩

@[simp] theorem Tile.ofReal_data {shape : TileShape}
    (x : TileIndex shape → ℝ) (i : TileIndex shape) :
    (Tile.ofReal x).data i = Ext.fin (x i) := rfl

/-- Element-wise select (`tl.where(cond, a, b)`): per-cell, pick from `a`
when `cond` is `true`, else from `b`. Same-shape; broadcast lifting is
done at the DSL layer. Named `select` to avoid the Lean `where` keyword
in definition position; the AST constructor `Op.where` and DSL surface
`tl.where(...)` keep the user-facing Triton spelling. -/
def Tile.select {dtype : TileDType} {shape : TileShape}
    (c : Tile .bool shape) (a b : Tile dtype shape) :
    Tile dtype shape :=
  ⟨fun idx => if c.data idx then a.data idx else b.data idx⟩

@[simp] theorem Tile.select_data {dtype : TileDType} {shape : TileShape}
    (c : Tile .bool shape) (a b : Tile dtype shape) (idx : TileIndex shape) :
    (Tile.select c a b).data idx = if c.data idx then a.data idx else b.data idx := rfl

end VeriTile.Triton
