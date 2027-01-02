/-
VeriTile.Triton.Semantics.Scalar

Scalar carrier operations and typed dtype witness semantics.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.Order.Floor.Ring
import VeriTile.Triton.Core

namespace VeriTile.Triton

namespace Tile

@[simp] theorem scalar_data {dtype : TileDType} (x : TileCarrier dtype) :
    (Tile.scalar x).data PUnit.unit = x := rfl

@[simp] theorem scalar_data_index {dtype : TileDType}
    (x : TileCarrier dtype) (i : TileIndex []) :
    (Tile.scalar x).data i = x := by
  cases i
  rfl

@[simp] theorem scalar_eta {dtype : TileDType} (x : TileCarrier dtype) :
    ({ data := fun _ : TileIndex [] => x } : Tile dtype []) =
      Tile.scalar x := rfl

@[simp] theorem vec_data {dtype : TileDType} {n : Nat}
    (f : Fin n → TileCarrier dtype) (i : TileIndex [n]) :
    (Tile.vec f).data i = f i.1 := rfl

@[simp] theorem vec_data_fin {dtype : TileDType} {n : Nat}
    (f : Fin n → TileCarrier dtype) (i : Fin n) :
    (Tile.vec f).data (i, PUnit.unit) = f i := rfl

end Tile

/-- Arithmetic on `Ext`. On two real numbers it is the real operation, with
a nonzero divisor. Division by zero and an infinity or NaN operand follow
IEEE-754: `∞ - ∞` and `0 * ∞` are NaN, and NaN propagates. -/
abbrev Ext.realAdd : Ext → Ext → Ext := Ext.add
abbrev Ext.realSub (a b : Ext) : Ext := Ext.add a (Ext.neg b)
noncomputable abbrev Ext.realMul : Ext → Ext → Ext := Ext.mul
noncomputable def Ext.realDiv : Ext → Ext → Ext
  | .nan, _ | _, .nan => .nan
  | .fin a, .fin b =>
      if b = 0 then (if a = 0 then .nan else if 0 < a then .posInf else .negInf)
      else .fin (a / b)
  | .fin _, _ => .fin 0
  | a, .fin b => if a.positive == decide (0 ≤ b) then .posInf else .negInf
  | _, _ => .nan

@[simp] theorem Ext.realDiv_fin_fin (a b : ℝ) (h : b ≠ 0) :
    Ext.realDiv (.fin a) (.fin b) = .fin (a / b) := by
  simp [Ext.realDiv, h]

/-- Division is multiplication by the reciprocal, for every value: `1 / 0`
is `+∞`, so `a / 0` is `a · ∞`. -/
theorem Ext.realDiv_eq_mul_rcp (a b : Ext) :
    Ext.realDiv a b = Ext.mul a (Ext.realDiv (.fin 1) b) := by
  cases a with
  | fin a =>
      cases b with
      | fin b =>
          by_cases hb : b = 0
          · rcases lt_trichotomy a 0 with ha | ha | ha
            · simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive, hb, ha.ne, not_lt.mpr ha.le]
            · simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive, hb, ha]
            · simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive, hb, ha.ne', ha]
          · simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive, hb, div_eq_mul_inv]
      | _ => simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive]
  | _ =>
      cases b with
      | fin b =>
          by_cases hb : b = 0
          · simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive, hb]
          · rcases lt_or_gt_of_ne hb with h | h
            · simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive, hb, not_le.mpr h, not_lt.mpr h.le,
                inv_lt_zero.mpr h, not_lt.mpr (inv_lt_zero.mpr h).le]
            · simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive, hb, h.le, h, inv_pos.mpr h]
      | _ => simp [Ext.realDiv, Ext.mul, Ext.isZero, Ext.positive]

def tritonInt8Min : Int := -128

def tritonInt8Max : Int := 127

noncomputable def tritonTruncTowardZero (x : ℝ) : Int :=
  if 0 ≤ x then Int.floor x else -Int.floor (-x)

noncomputable def tritonInt8CastInRange (x : ℝ) : Prop :=
  tritonInt8Min ≤ tritonTruncTowardZero x ∧
    tritonTruncTowardZero x ≤ tritonInt8Max

/--
Value-level semantics for Triton's `.to(tl.int8)` on VeriTile real tiles.

The cast truncates finite real inputs toward zero into VeriTile's unbounded
`.int` carrier. Quantization proofs that need hardware-width behavior can state
`tritonInt8CastInRange`; under that obligation no saturation or wraparound path
is exercised. An infinity or NaN maps to zero, the convention of the model for
a conversion whose result the hardware does not define.
-/
noncomputable def Ext.realToInt8 : Ext → Int
  | .fin x => tritonTruncTowardZero x
  | _ => 0

@[simp] theorem Ext.realToInt8_some (x : ℝ) :
    Ext.realToInt8 (.fin x) = tritonTruncTowardZero x := rfl

@[simp] theorem Ext.realToInt8_none :
    Ext.realToInt8 Ext.negInf = 0 := rfl

/-- A float converted to a signed integer of `width` bits: truncation toward
zero (LLVM `fptosi`). An infinity, NaN, or a result outside the type has no
value. -/
noncomputable def Ext.truncSigned (width : Nat) : Ext → Option Int
  | .fin x =>
      if -(2 : ℤ) ^ (width - 1) ≤ tritonTruncTowardZero x ∧
          tritonTruncTowardZero x < (2 : ℤ) ^ (width - 1) then
        some (tritonTruncTowardZero x) else none
  | _ => none

/-- A float converted to an unsigned integer of `width` bits (LLVM `fptoui`):
the truncated value must be in the type, so -0.5 is 0 and -1 has no value. -/
noncomputable def Ext.truncUnsigned (width : Nat) : Ext → Option Nat
  | .fin x =>
      if 0 ≤ tritonTruncTowardZero x ∧ tritonTruncTowardZero x < (2 : ℤ) ^ width then
        some (tritonTruncTowardZero x).toNat else none
  | _ => none

namespace NumericDType

def add : NumericDType dtype → TileCarrier dtype → TileCarrier dtype → TileCarrier dtype
  | .real, x, y => Ext.realAdd x y
  | .fp32, x, y => Ext.realAdd x y
  | .fp16, x, y => Ext.realAdd x y
  | .bf16, x, y => Ext.realAdd x y
  | .f8e4, x, y => Ext.realAdd x y
  | .f8e5, x, y => Ext.realAdd x y
  | .int, x, y => x + y
  | .nat, x, y => x + y

def sub : NumericDType dtype → TileCarrier dtype → TileCarrier dtype → TileCarrier dtype
  | .real, x, y => Ext.realSub x y
  | .fp32, x, y => Ext.realSub x y
  | .fp16, x, y => Ext.realSub x y
  | .bf16, x, y => Ext.realSub x y
  | .f8e4, x, y => Ext.realSub x y
  | .f8e5, x, y => Ext.realSub x y
  | .int, x, y => x - y
  | .nat, x, y => x - y

noncomputable def mul : NumericDType dtype → TileCarrier dtype → TileCarrier dtype → TileCarrier dtype
  | .real, x, y => Ext.realMul x y
  | .fp32, x, y => Ext.realMul x y
  | .fp16, x, y => Ext.realMul x y
  | .bf16, x, y => Ext.realMul x y
  | .f8e4, x, y => Ext.realMul x y
  | .f8e5, x, y => Ext.realMul x y
  | .int, x, y => x * y
  | .nat, x, y => x * y

noncomputable def div : NumericDType dtype → TileCarrier dtype → TileCarrier dtype → TileCarrier dtype
  | .real, x, y => Ext.realDiv x y
  | .fp32, x, y => Ext.realDiv x y
  | .fp16, x, y => Ext.realDiv x y
  | .bf16, x, y => Ext.realDiv x y
  | .f8e4, x, y => Ext.realDiv x y
  | .f8e5, x, y => Ext.realDiv x y
  | .int, x, y => x / y
  | .nat, x, y => x / y

/-- `.nat` channel addition unfolds to `Nat.+`. -/
theorem nat_add (x y : Nat) : NumericDType.add .nat x y = x + y := rfl

/-- `.int` channel addition unfolds to `Int.+`. -/
theorem int_add (x y : Int) : NumericDType.add .int x y = x + y := rfl

/-- `.nat` channel subtraction unfolds to `Nat.-` (truncated). -/
theorem nat_sub (x y : Nat) : NumericDType.sub .nat x y = x - y := rfl

/-- `.int` channel subtraction unfolds to `Int.-`. -/
theorem int_sub (x y : Int) : NumericDType.sub .int x y = x - y := rfl

/-- `.nat` channel multiplication unfolds to `Nat.*`. -/
theorem nat_mul (x y : Nat) : NumericDType.mul .nat x y = x * y := rfl

/-- `.int` channel multiplication unfolds to `Int.*`. -/
theorem int_mul (x y : Int) : NumericDType.mul .int x y = x * y := rfl

end NumericDType

namespace IntegralDType

def floorDiv : IntegralDType dtype → TileCarrier dtype → TileCarrier dtype → TileCarrier dtype
  | .int, x, y => x / y
  | .nat, x, y => x / y

def mod : IntegralDType dtype → TileCarrier dtype → TileCarrier dtype → TileCarrier dtype
  | .int, x, y => x % y
  | .nat, x, y => x % y

/-- `IntegralDType.nat.floorDiv` unfolds to natural-number `/`. -/
@[simp] theorem nat_floorDiv (x y : Nat) :
    IntegralDType.floorDiv .nat x y = x / y := rfl

/-- `IntegralDType.int.floorDiv` unfolds to integer `/`. -/
@[simp] theorem int_floorDiv (x y : Int) :
    IntegralDType.floorDiv .int x y = x / y := rfl

/-- `IntegralDType.nat.mod` unfolds to natural-number `%`. -/
@[simp] theorem nat_mod (x y : Nat) :
    IntegralDType.mod .nat x y = x % y := rfl

/-- `IntegralDType.int.mod` unfolds to integer `%`. -/
@[simp] theorem int_mod (x y : Int) :
    IntegralDType.mod .int x y = x % y := rfl

end IntegralDType

namespace ComparableDType

noncomputable def lt :
    ComparableDType dtype → TileCarrier dtype → TileCarrier dtype → Bool
  | .real, x, y => x.lt y
  | .fp32, x, y => x.lt y
  | .fp16, x, y => x.lt y
  | .bf16, x, y => x.lt y
  | .f8e4, x, y => x.lt y
  | .f8e5, x, y => x.lt y
  | .int, x, y => decide (x < y)
  | .nat, x, y => decide (x < y)

noncomputable def le :
    ComparableDType dtype → TileCarrier dtype → TileCarrier dtype → Bool
  | .real, x, y => x.le y
  | .fp32, x, y => x.le y
  | .fp16, x, y => x.le y
  | .bf16, x, y => x.le y
  | .f8e4, x, y => x.le y
  | .f8e5, x, y => x.le y
  | .int, x, y => decide (x ≤ y)
  | .nat, x, y => decide (x ≤ y)

noncomputable def eq :
    ComparableDType dtype → TileCarrier dtype → TileCarrier dtype → Bool
  | .real, x, y => x.eq y
  | .fp32, x, y => x.eq y
  | .fp16, x, y => x.eq y
  | .bf16, x, y => x.eq y
  | .f8e4, x, y => x.eq y
  | .f8e5, x, y => x.eq y
  | .int, x, y => decide (x = y)
  | .nat, x, y => decide (x = y)

noncomputable def gt :
    ComparableDType dtype → TileCarrier dtype → TileCarrier dtype → Bool
  | .real, x, y => y.lt x
  | .fp32, x, y => y.lt x
  | .fp16, x, y => y.lt x
  | .bf16, x, y => y.lt x
  | .f8e4, x, y => y.lt x
  | .f8e5, x, y => y.lt x
  | .int, x, y => decide (x > y)
  | .nat, x, y => decide (x > y)

noncomputable def ge :
    ComparableDType dtype → TileCarrier dtype → TileCarrier dtype → Bool
  | .real, x, y => y.le x
  | .fp32, x, y => y.le x
  | .fp16, x, y => y.le x
  | .bf16, x, y => y.le x
  | .f8e4, x, y => y.le x
  | .f8e5, x, y => y.le x
  | .int, x, y => decide (x ≥ y)
  | .nat, x, y => decide (x ≥ y)

@[simp] theorem nat_ge_eq_true (x y : Nat) :
    (ComparableDType.nat.ge x y = Bool.true) = (y ≤ x) := by
  simp [ge]

noncomputable def ne :
    ComparableDType dtype → TileCarrier dtype → TileCarrier dtype → Bool
  | .real, x, y => !(x.eq y)
  | .fp32, x, y => !(x.eq y)
  | .fp16, x, y => !(x.eq y)
  | .bf16, x, y => !(x.eq y)
  | .f8e4, x, y => !(x.eq y)
  | .f8e5, x, y => !(x.eq y)
  | .int, x, y => decide (x ≠ y)
  | .nat, x, y => decide (x ≠ y)

/-! ### Bridge lemmas: `ComparableDType.{gt,lt,ge,le,eq,ne} = Bool.true ↔ _`

These let `simp` unfold the Bool-valued comparison forms produced by
`tl.maximum` / `tl.minimum` / `tl.where(... > ...)` / `tl.where(... != ...)`
into ordinary propositional inequalities on the underlying carrier. Without
these, bench proofs end up stuck on `decide ... = Bool.true` subgoals. -/

/-! On two real numbers the comparisons are the real ones. On an infinity
they follow the order; on NaN every comparison but `ne` is false. -/

@[simp] theorem real_gt_fin (x y : ℝ) :
    (ComparableDType.real.gt (Ext.fin x) (Ext.fin y) = Bool.true) ↔ x > y := by
  simp [gt]

@[simp] theorem real_lt_fin (x y : ℝ) :
    (ComparableDType.real.lt (Ext.fin x) (Ext.fin y) = Bool.true) ↔ x < y := by
  simp [lt]

@[simp] theorem real_ge_fin (x y : ℝ) :
    (ComparableDType.real.ge (Ext.fin x) (Ext.fin y) = Bool.true) ↔ x ≥ y := by
  simp [ge]

@[simp] theorem real_le_fin (x y : ℝ) :
    (ComparableDType.real.le (Ext.fin x) (Ext.fin y) = Bool.true) ↔ x ≤ y := by
  simp [le]

@[simp] theorem real_eq_fin (x y : ℝ) :
    (ComparableDType.real.eq (Ext.fin x) (Ext.fin y) = Bool.true) ↔ x = y := by
  simp [eq]

@[simp] theorem real_ne_fin (x y : ℝ) :
    (ComparableDType.real.ne (Ext.fin x) (Ext.fin y) = Bool.true) ↔ x ≠ y := by
  simp [ne]

@[simp] theorem int_gt_eq_true (x y : Int) :
    (ComparableDType.int.gt x y = Bool.true) ↔ x > y := by
  simp [gt]

@[simp] theorem int_lt_eq_true (x y : Int) :
    (ComparableDType.int.lt x y = Bool.true) ↔ x < y := by
  simp [lt]

@[simp] theorem nat_gt_eq_true (x y : Nat) :
    (ComparableDType.nat.gt x y = Bool.true) ↔ x > y := by
  simp [gt]

@[simp] theorem nat_lt_eq_true (x y : Nat) :
    (ComparableDType.nat.lt x y = Bool.true) ↔ x < y := by
  simp [lt]

@[simp] theorem nat_le_eq_true (x y : Nat) :
    (ComparableDType.nat.le x y = Bool.true) ↔ x ≤ y := by
  simp [le]

@[simp] theorem nat_eq_eq_true (x y : Nat) :
    (ComparableDType.nat.eq x y = Bool.true) ↔ x = y := by
  simp [eq]

@[simp] theorem nat_ne_eq_true (x y : Nat) :
    (ComparableDType.nat.ne x y = Bool.true) ↔ x ≠ y := by
  simp [ne]

@[simp] theorem int_ge_eq_true (x y : Int) :
    (ComparableDType.int.ge x y = Bool.true) ↔ x ≥ y := by
  simp [ge]

@[simp] theorem int_le_eq_true (x y : Int) :
    (ComparableDType.int.le x y = Bool.true) ↔ x ≤ y := by
  simp [le]

@[simp] theorem int_eq_eq_true (x y : Int) :
    (ComparableDType.int.eq x y = Bool.true) ↔ x = y := by
  simp [eq]

@[simp] theorem int_ne_eq_true (x y : Int) :
    (ComparableDType.int.ne x y = Bool.true) ↔ x ≠ y := by
  simp [ne]

end ComparableDType

namespace FloatDType

def ofExt : (dtype : FloatDType) → Ext → TileCarrier dtype.toTileDType
  | .real, x => x
  | .fp32, x => x
  | .fp16, x => x
  | .bf16, x => x
  | .f8e4, x => x
  | .f8e5, x => x

def toExt : (dtype : FloatDType) → TileCarrier dtype.toTileDType → Ext
  | .real, x => x
  | .fp32, x => x
  | .fp16, x => x
  | .bf16, x => x
  | .f8e4, x => x
  | .f8e5, x => x

def ofReal (h : FloatDType) (x : ℝ) : TileCarrier h.toTileDType :=
  h.ofExt (.fin x)

def cast (src dst : FloatDType)
    (x : TileCarrier src.toTileDType) : TileCarrier dst.toTileDType :=
  dst.ofExt (src.toExt x)

/-- The value a float store writes: the value itself, an infinity and NaN
included. -/
def storeValue (h : FloatDType) (x : TileCarrier h.toTileDType) : Ext :=
  h.toExt x

@[simp] theorem real_ofExt (x : Ext) :
    FloatDType.real.ofExt x = x := rfl

@[simp] theorem real_toExt (x : TileCarrier FloatDType.real.toTileDType) :
    FloatDType.real.toExt x = x := rfl

@[simp] theorem real_ofReal (x : ℝ) :
    FloatDType.real.ofReal x = Ext.fin x := rfl

@[simp] theorem ofExt_storeValue (h : FloatDType) (x : TileCarrier h.toTileDType) :
    h.ofExt (h.storeValue x) = x := by
  cases h <;> rfl

@[simp] theorem storeValue_ofExt (h : FloatDType) (x : Ext) :
    h.storeValue (h.ofExt x) = x := by
  cases h <;> rfl

@[simp] theorem real_storeValue (x : TileCarrier FloatDType.real.toTileDType) :
    FloatDType.real.storeValue x = x := rfl

/-- `FloatDType.fp32.ofExt` is the identity in the current placeholder
implementation. Documents that fp32→bytes rounding is not yet modeled; once
rounding is added (#129/#137), this lemma will need an explicit rounding
adjustment. -/
@[simp] theorem fp32_ofExt (x : Ext) :
    FloatDType.fp32.ofExt x = x := rfl

@[simp] theorem fp32_toExt (x : TileCarrier FloatDType.fp32.toTileDType) :
    FloatDType.fp32.toExt x = x := rfl

@[simp] theorem fp16_ofExt (x : Ext) :
    FloatDType.fp16.ofExt x = x := rfl

@[simp] theorem fp16_toExt (x : TileCarrier FloatDType.fp16.toTileDType) :
    FloatDType.fp16.toExt x = x := rfl

@[simp] theorem bf16_ofExt (x : Ext) :
    FloatDType.bf16.ofExt x = x := rfl

@[simp] theorem bf16_toExt (x : TileCarrier FloatDType.bf16.toTileDType) :
    FloatDType.bf16.toExt x = x := rfl

@[simp] theorem f8e4_ofExt (x : Ext) :
    FloatDType.f8e4.ofExt x = x := rfl

@[simp] theorem f8e4_toExt (x : TileCarrier FloatDType.f8e4.toTileDType) :
    FloatDType.f8e4.toExt x = x := rfl

@[simp] theorem f8e5_ofExt (x : Ext) :
    FloatDType.f8e5.ofExt x = x := rfl

@[simp] theorem f8e5_toExt (x : TileCarrier FloatDType.f8e5.toTileDType) :
    FloatDType.f8e5.toExt x = x := rfl

end FloatDType

/-- Cast a typed tile across definitional dtype/shape equalities. -/
def castTile {dtype shape dtype' shape'}
    (hd : dtype = dtype') (hs : shape = shape')
    (v : Tile dtype' shape') : Tile dtype shape := by
  subst dtype'
  subst shape'
  exact v

@[simp] theorem castTile_self {dtype shape}
    (hd : dtype = dtype) (hs : shape = shape) (v : Tile dtype shape) :
    castTile hd hs v = v := by
  cases hd
  cases hs
  rfl

end VeriTile.Triton
