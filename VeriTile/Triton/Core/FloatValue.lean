/-
VeriTile.Triton.Core.FloatValue

The floating value of the core semantics: a real number, an infinity or NaN.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Order.WithBot
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

namespace VeriTile.Triton

open Classical

noncomputable section

/-- A floating value: a real number, an infinity, or NaN. Signed zeros and NaN
payloads are not distinguished. -/
inductive Ext where
  | fin (x : ℝ) | posInf | negInf | nan

namespace Ext

instance : Inhabited Ext := ⟨.fin 0⟩
instance : Coe ℝ Ext := ⟨Ext.fin⟩
instance : Zero Ext := ⟨Ext.fin 0⟩
instance : One Ext := ⟨Ext.fin 1⟩

@[simp] theorem zero_eq : (0 : Ext) = fin 0 := rfl
@[simp] theorem one_eq : (1 : Ext) = fin 1 := rfl

@[simp] theorem fin_inj {a b : ℝ} : (fin a = fin b) ↔ a = b :=
  ⟨fun h => by injection h, fun h => h ▸ rfl⟩

theorem fin_injective : Function.Injective fin := fun _ _ h => fin_inj.mp h

def neg : Ext → Ext
  | fin x => fin (-x) | posInf => negInf | negInf => posInf | nan => nan

/-- `true` for a positive value, used for the sign of an infinite product. -/
def positive : Ext → Bool
  | fin x => decide (0 < x) | posInf => Bool.true | _ => Bool.false

def isZero : Ext → Bool
  | fin x => decide (x = 0) | _ => Bool.false

def add : Ext → Ext → Ext
  | nan, _ | _, nan => nan
  | fin a, fin b => fin (a + b)
  | posInf, negInf | negInf, posInf => nan
  | posInf, _ | _, posInf => posInf
  | negInf, _ | _, negInf => negInf

def mul : Ext → Ext → Ext
  | nan, _ | _, nan => nan
  | fin a, fin b => fin (a * b)
  | a, b => if a.isZero || b.isZero then nan
            else if a.positive == b.positive then posInf else negInf

def div : Ext → Ext → Ext
  | nan, _ | _, nan => nan
  | fin a, fin b =>
      if b = 0 then (if a = 0 then nan else if 0 < a then posInf else negInf) else fin (a / b)
  | fin _, _ => fin 0
  | a, fin b => if a.positive == decide (0 ≤ b) then posInf else negInf
  | _, _ => nan

def abs : Ext → Ext
  | fin x => fin |x| | nan => nan | _ => posInf

/-- Ordered comparison; false whenever an operand is NaN. -/
def lt : Ext → Ext → Bool
  | nan, _ | _, nan => Bool.false
  | fin a, fin b => decide (a < b)
  | negInf, negInf => Bool.false
  | negInf, _ => Bool.true
  | _, negInf => Bool.false
  | posInf, _ => Bool.false
  | _, posInf => Bool.true

/-- Ordered equality; false whenever an operand is NaN. -/
def eq : Ext → Ext → Bool
  | fin a, fin b => decide (a = b)
  | posInf, posInf | negInf, negInf => Bool.true
  | _, _ => Bool.false

def le (a b : Ext) : Bool := a.lt b || a.eq b

/-- Maximum that ignores a NaN operand when the other is a number. -/
def maxNum : Ext → Ext → Ext
  | nan, b => b
  | a, nan => a
  | a, b => if a.lt b then b else a

def minNum : Ext → Ext → Ext
  | nan, b => b
  | a, nan => a
  | a, b => if b.lt a then b else a

def isFin : Ext → Bool
  | fin _ => Bool.true | _ => Bool.false

def isNaN : Ext → Bool
  | nan => Bool.true | _ => Bool.false

/-- The real number of a finite value, and `d` otherwise. -/
def unbotD (d : ℝ) : Ext → ℝ
  | fin x => x | _ => d

/-- The real number of a finite value; an infinity and NaN read as `0`. -/
abbrev toReal (x : Ext) : ℝ := x.unbotD 0

/-- Apply a real function to a finite value; an infinity and NaN are kept. -/
def map (f : ℝ → ℝ) : Ext → Ext
  | fin x => fin (f x) | x => x

instance : Neg Ext := ⟨neg⟩
instance : Add Ext := ⟨add⟩
instance : Sub Ext := ⟨fun a b => add a (neg b)⟩
instance : Mul Ext := ⟨mul⟩
instance : Div Ext := ⟨div⟩

theorem add_def (a b : Ext) : a + b = add a b := rfl
theorem sub_def (a b : Ext) : a - b = add a (neg b) := rfl
theorem mul_def (a b : Ext) : a * b = mul a b := rfl
theorem div_def (a b : Ext) : a / b = div a b := rfl
theorem neg_def (a : Ext) : -a = neg a := rfl

/-- The real number a value is, or `none` for an infinity or NaN. -/
def toReal? : Ext → Option ℝ
  | fin x => some x
  | _ => none

@[simp] theorem toReal?_fin (x : ℝ) : (fin x).toReal? = some x := rfl
@[simp] theorem toReal?_coe (x : ℝ) : ((x : ℝ) : Ext).toReal? = some x := rfl
@[simp] theorem toReal?_posInf : posInf.toReal? = none := rfl
@[simp] theorem toReal?_negInf : negInf.toReal? = none := rfl
@[simp] theorem toReal?_nan : nan.toReal? = none := rfl

@[simp] theorem toReal?_eq_some {x : Ext} {r : ℝ} : x.toReal? = some r ↔ x = fin r := by
  cases x <;> simp [toReal?]

@[simp] theorem unbotD_fin (d x : ℝ) : (fin x).unbotD d = x := rfl
@[simp] theorem unbotD_coe (d x : ℝ) : ((x : ℝ) : Ext).unbotD d = x := rfl
@[simp] theorem unbotD_posInf (d : ℝ) : posInf.unbotD d = d := rfl
@[simp] theorem unbotD_negInf (d : ℝ) : negInf.unbotD d = d := rfl
@[simp] theorem unbotD_nan (d : ℝ) : nan.unbotD d = d := rfl

@[simp] theorem map_fin (f : ℝ → ℝ) (x : ℝ) : (fin x).map f = fin (f x) := rfl
@[simp] theorem map_posInf (f : ℝ → ℝ) : posInf.map f = posInf := rfl
@[simp] theorem map_negInf (f : ℝ → ℝ) : negInf.map f = negInf := rfl
@[simp] theorem map_nan (f : ℝ → ℝ) : nan.map f = nan := rfl

@[simp] theorem map_id (x : Ext) : x.map id = x := by cases x <;> rfl
@[simp] theorem map_id' (x : Ext) : x.map (fun a => a) = x := by cases x <;> rfl
@[simp] theorem map_coe (f : ℝ → ℝ) (x : ℝ) : ((x : ℝ) : Ext).map f = ((f x : ℝ) : Ext) := rfl
theorem map_map (f g : ℝ → ℝ) (x : Ext) : (x.map f).map g = x.map (g ∘ f) := by cases x <;> rfl

@[simp] theorem neg_fin (x : ℝ) : (fin x).neg = fin (-x) := rfl
@[simp] theorem neg_posInf : posInf.neg = negInf := rfl
@[simp] theorem neg_negInf : negInf.neg = posInf := rfl
@[simp] theorem neg_nan : nan.neg = nan := rfl
@[simp] theorem neg_fin' (x : ℝ) : -(fin x) = fin (-x) := rfl
@[simp] theorem abs_fin (x : ℝ) : (fin x).abs = fin |x| := rfl

@[simp] theorem add_fin_fin (a b : ℝ) : (fin a).add (fin b) = fin (a + b) := rfl
@[simp] theorem fin_add_fin (a b : ℝ) : fin a + fin b = fin (a + b) := rfl
@[simp] theorem fin_sub_fin (a b : ℝ) : fin a - fin b = fin (a - b) := by
  show fin (a + -b) = _; rw [sub_eq_add_neg]
/-- A subtraction of real numbers, in the form `a + (-b)` takes after `neg_fin`. -/
@[simp high] theorem add_fin_fin_neg (a b : ℝ) : (fin a).add (fin (-b)) = fin (a - b) := by
  rw [add_fin_fin, sub_eq_add_neg]
theorem exists_coe_of_ne {x : Ext} (h : x = negInf ∨ ∃ r : ℝ, x = fin r) (hne : x ≠ negInf) :
    ∃ r : ℝ, ((r : ℝ) : Ext) = x := by
  rcases h with h | ⟨r, h⟩
  · exact absurd h hne
  · exact ⟨r, h.symm⟩
@[simp] theorem mul_fin_fin (a b : ℝ) : (fin a).mul (fin b) = fin (a * b) := rfl
@[simp] theorem fin_mul_fin (a b : ℝ) : fin a * fin b = fin (a * b) := rfl
@[simp] theorem add_nan_left (a : Ext) : nan.add a = nan := by cases a <;> rfl
@[simp] theorem add_nan_right (a : Ext) : a.add nan = nan := by cases a <;> rfl
@[simp] theorem mul_nan_left (a : Ext) : nan.mul a = nan := by cases a <;> rfl
@[simp] theorem mul_nan_right (a : Ext) : a.mul nan = nan := by cases a <;> rfl
@[simp] theorem add_negInf_fin (a : ℝ) : negInf.add (fin a) = negInf := rfl
@[simp] theorem add_fin_negInf (a : ℝ) : (fin a).add negInf = negInf := rfl
@[simp] theorem add_posInf_fin (a : ℝ) : posInf.add (fin a) = posInf := rfl
@[simp] theorem add_fin_posInf (a : ℝ) : (fin a).add posInf = posInf := rfl
@[simp] theorem add_negInf_negInf : negInf.add negInf = negInf := rfl
@[simp] theorem add_posInf_posInf : posInf.add posInf = posInf := rfl
@[simp] theorem add_posInf_negInf : posInf.add negInf = nan := rfl
@[simp] theorem add_negInf_posInf : negInf.add posInf = nan := rfl

theorem div_fin_fin (a b : ℝ) (hb : b ≠ 0) : (fin a).div (fin b) = fin (a / b) := by
  simp [div, hb]

theorem add_comm' (a b : Ext) : a.add b = b.add a := by
  cases a <;> cases b <;> simp [add, add_comm]

theorem mul_comm' (a b : Ext) : a.mul b = b.mul a := by
  cases a <;> cases b <;> simp [mul, mul_comm, Bool.or_comm, Bool.beq_comm]

theorem add_assoc' (a b c : Ext) : (a.add b).add c = a.add (b.add c) := by
  cases a <;> cases b <;> cases c <;> simp [add, add_assoc]

theorem zero_add' (a : Ext) : (fin 0).add a = a := by cases a <;> simp [add]

instance : AddCommMonoid Ext where
  add_assoc := add_assoc'
  zero_add := zero_add'
  add_zero a := by rw [show a + 0 = (0 : Ext) + a from add_comm' a 0]; exact zero_add' a
  add_comm := add_comm'
  nsmul := nsmulRec

/-- The finite values as an additive monoid homomorphism. -/
def finHom : ℝ →+ Ext where
  toFun := fin
  map_zero' := rfl
  map_add' _ _ := rfl

@[simp] theorem finHom_apply (x : ℝ) : finHom x = fin x := rfl

/-! ### The order of the running maximum

`nan < negInf < fin x < posInf`. Its `max` is `maxNum`: a NaN operand is
ignored when the other operand is a number. It is not the ordered comparison
of floating-point numbers, which is `Ext.lt` and is false on a NaN operand;
the two agree on numbers. -/

/-- The position of a value in the order of the running maximum. -/
def rank : Ext → WithBot (WithBot (WithTop ℝ))
  | nan => ⊥
  | negInf => ((⊥ : WithBot (WithTop ℝ)) : WithBot (WithBot (WithTop ℝ)))
  | fin x => (((x : WithTop ℝ) : WithBot (WithTop ℝ)) : WithBot (WithBot (WithTop ℝ)))
  | posInf => (((⊤ : WithTop ℝ) : WithBot (WithTop ℝ)) : WithBot (WithBot (WithTop ℝ)))

theorem rank_injective : Function.Injective rank := by
  intro a b h
  cases a <;> cases b <;> simp [rank] at h <;> first | rfl | (subst h; rfl)

instance : LinearOrder Ext := LinearOrder.lift' rank rank_injective

theorem le_iff_rank {a b : Ext} : a ≤ b ↔ rank a ≤ rank b := Iff.rfl
theorem lt_iff_rank {a b : Ext} : a < b ↔ rank a < rank b := Iff.rfl

@[simp] theorem fin_le_fin {a b : ℝ} : fin a ≤ fin b ↔ a ≤ b := by
  simp [le_iff_rank, rank]
@[simp] theorem fin_lt_fin {a b : ℝ} : fin a < fin b ↔ a < b := by
  simp [lt_iff_rank, rank]
@[simp] theorem negInf_lt_fin (a : ℝ) : negInf < fin a := by
  simp [lt_iff_rank, rank]
@[simp] theorem negInf_le (a : ℝ) : negInf ≤ fin a := le_of_lt (negInf_lt_fin a)
@[simp] theorem fin_lt_posInf (a : ℝ) : fin a < posInf :=
  WithBot.coe_lt_coe.mpr (WithBot.coe_lt_coe.mpr (WithTop.coe_lt_top a))
@[simp] theorem negInf_lt_posInf : negInf < posInf :=
  WithBot.coe_lt_coe.mpr (WithBot.bot_lt_coe _)
theorem le_posInf (a : Ext) : a ≤ posInf := by
  cases a
  · exact le_of_lt (fin_lt_posInf _)
  · exact le_refl _
  · exact le_of_lt negInf_lt_posInf
  · exact bot_le (α := WithBot (WithBot (WithTop ℝ)))
instance : OrderBot Ext where
  bot := nan
  bot_le a := by simp [le_iff_rank, rank]
instance : OrderTop Ext where
  top := posInf
  le_top := le_posInf

/-- The least element of the order is NaN, not `-∞`. -/
@[simp] theorem bot_eq : (⊥ : Ext) = nan := rfl
@[simp] theorem top_eq : (⊤ : Ext) = posInf := rfl
theorem negInf_le_of_ne_nan {a : Ext} (h : a ≠ nan) : negInf ≤ a := by
  cases a
  · exact negInf_le _
  · exact le_of_lt negInf_lt_posInf
  · exact le_refl _
  · exact absurd rfl h
@[simp] theorem max_negInf_negInf : max negInf negInf = negInf := max_self _
@[simp] theorem fin_ne_bot (a : ℝ) : fin a ≠ (⊥ : Ext) := by intro h; cases h
@[simp] theorem coe_ne_nan (a : ℝ) : ((a : ℝ) : Ext) ≠ nan := by intro h; cases h
@[simp] theorem coe_ne_negInf (a : ℝ) : ((a : ℝ) : Ext) ≠ negInf := by intro h; cases h
theorem coe_le_coe {a b : ℝ} : ((a : ℝ) : Ext) ≤ ((b : ℝ) : Ext) ↔ a ≤ b := fin_le_fin
theorem coe_lt_coe {a b : ℝ} : ((a : ℝ) : Ext) < ((b : ℝ) : Ext) ↔ a < b := fin_lt_fin
theorem coe_eq_coe {a b : ℝ} : ((a : ℝ) : Ext) = ((b : ℝ) : Ext) ↔ a = b := fin_inj
theorem coe_add (a b : ℝ) : ((a + b : ℝ) : Ext) = (a : Ext) + (b : Ext) := rfl
theorem coe_mul (a b : ℝ) : ((a * b : ℝ) : Ext) = (a : Ext) * (b : Ext) := rfl
theorem coe_zero : ((0 : ℝ) : Ext) = 0 := rfl
theorem coe_one : ((1 : ℝ) : Ext) = 1 := rfl
theorem some_eq_coe (a : ℝ) : fin a = ((a : ℝ) : Ext) := rfl
/-- A value is a real number exactly when it is finite. -/
theorem isFin_iff_exists {x : Ext} : x.isFin = Bool.true ↔ ∃ a : ℝ, ((a : ℝ) : Ext) = x := by
  cases x <;> simp [isFin]
@[simp] theorem isFin_fin (a : ℝ) : (fin a).isFin = Bool.true := rfl
@[simp] theorem max_posInf_left (a : Ext) : max posInf a = posInf := max_eq_left (le_posInf a)
@[simp] theorem max_posInf_right (a : Ext) : max a posInf = posInf := max_eq_right (le_posInf a)
@[simp] theorem nan_le (a : Ext) : nan ≤ a := by
  simp [le_iff_rank, rank]
@[simp] theorem not_fin_le_negInf (a : ℝ) : ¬ fin a ≤ negInf := not_le.mpr (negInf_lt_fin a)
@[simp] theorem not_fin_lt_negInf (a : ℝ) : ¬ fin a < negInf := not_lt.mpr (negInf_le a)
@[simp] theorem fin_ne_negInf (a : ℝ) : fin a ≠ negInf := by intro h; cases h
@[simp] theorem negInf_ne_fin (a : ℝ) : negInf ≠ fin a := by intro h; cases h
@[simp] theorem fin_ne_posInf (a : ℝ) : fin a ≠ posInf := by intro h; cases h
@[simp] theorem fin_ne_nan (a : ℝ) : fin a ≠ nan := by intro h; cases h

theorem fin_mono : Monotone fin := fun _ _ h => fin_le_fin.mpr h

@[simp] theorem max_fin_fin (a b : ℝ) : max (fin a) (fin b) = fin (max a b) :=
  (fin_mono.map_max).symm
@[simp] theorem min_fin_fin (a b : ℝ) : min (fin a) (fin b) = fin (min a b) :=
  (fin_mono.map_min).symm
@[simp] theorem max_negInf_fin (a : ℝ) : max negInf (fin a) = fin a :=
  max_eq_right (negInf_le a)
@[simp] theorem max_fin_negInf (a : ℝ) : max (fin a) negInf = fin a :=
  max_eq_left (negInf_le a)
@[simp] theorem max_nan_left (a : Ext) : max nan a = a := max_eq_right (nan_le a)
@[simp] theorem max_nan_right (a : Ext) : max a nan = a := max_eq_left (nan_le a)

theorem max_eq_maxNum (a b : Ext) : max a b = maxNum a b := by
  cases a with
  | nan => simp [maxNum]
  | fin x =>
      cases b with
      | nan => simp [maxNum]
      | fin y =>
          simp only [max_fin_fin, maxNum, lt]
          by_cases h : x < y
          · simp [h, max_eq_right h.le]
          · simp [h, max_eq_left (not_lt.mp h)]
      | posInf => simp [maxNum, lt]
      | negInf => simp [maxNum, lt]
  | posInf => cases b <;> simp [maxNum, lt]
  | negInf =>
      cases b with
      | nan => simp [maxNum]
      | fin y => simp [maxNum, lt]
      | posInf => simp [maxNum, lt]
      | negInf => simp [maxNum, lt]

/-- `sup'` over real numbers is the real `sup'`. -/
theorem sup'_coe {ι} (s : Finset ι) (h : s.Nonempty) (f : ι → ℝ) :
    s.sup' h (fun i => ((f i : ℝ) : Ext)) = ((s.sup' h f : ℝ) : Ext) := by
  refine h.cons_induction ?_ ?_
  · intro a; rfl
  · intro a s' ha hne ih
    rw [Finset.sup'_cons hne, Finset.sup'_cons hne, ih]
    exact max_fin_fin _ _

/-- The finite value of a sum is the sum of the finite values. -/
theorem coe_sum {ι} (s : Finset ι) (f : ι → ℝ) :
    ((∑ i ∈ s, f i : ℝ) : Ext) = ∑ i ∈ s, ((f i : ℝ) : Ext) :=
  map_sum finHom f s

/-- The maximum as a comparison and a selection. The right operand must not be
NaN: the selection would keep it, and the maximum ignores it. -/
theorem max_eq_ite_lt {a b : Ext} (hb : b ≠ nan) :
    max a b = if b.lt a = Bool.true then a else b := by
  rw [max_eq_maxNum]
  cases a with
  | nan => cases b <;> simp [maxNum, lt]
  | fin x =>
      cases b with
      | nan => exact absurd rfl hb
      | fin y =>
          simp only [maxNum, lt, decide_eq_true_eq]
          by_cases h : x < y
          · simp [h, not_lt.mpr h.le]
          · rcases lt_or_eq_of_le (not_lt.mp h) with h' | h'
            · simp [h, h']
            · simp [h']
      | posInf => simp [maxNum, lt]
      | negInf => simp [maxNum, lt]
  | posInf => cases b <;> simp_all [maxNum, lt]
  | negInf => cases b <;> simp_all [maxNum, lt]

/-- The absolute value as a comparison with zero and a negation. -/
theorem abs_eq_ite (x : Ext) :
    x.abs = if x.lt (fin 0) = Bool.true then (fin 0).add x.neg else x := by
  cases x with
  | fin r =>
      by_cases h : r < 0
      · simp [abs, lt, h, abs_of_neg h, neg, add]
      · simp [abs, lt, h, abs_of_nonneg (not_lt.mp h)]
  | posInf => simp [abs, lt]
  | negInf => simp [abs, lt, neg, add]
  | nan => simp [abs, lt]

@[simp] theorem minNum_fin_fin (a b : ℝ) : minNum (fin a) (fin b) = fin (min a b) := by
  simp only [minNum, lt]
  by_cases h : b < a
  · simp [h, min_eq_right (le_of_lt h)]
  · simp [h, min_eq_left (not_lt.mp h)]

@[simp] theorem lt_fin_fin (a b : ℝ) : (fin a).lt (fin b) = decide (a < b) := rfl
@[simp] theorem eq_fin_fin (a b : ℝ) : (fin a).eq (fin b) = decide (a = b) := rfl
@[simp] theorem le_fin_fin (a b : ℝ) : (fin a).le (fin b) = decide (a ≤ b) := by
  simp [le, le_iff_lt_or_eq]

end Ext

end

end VeriTile.Triton
