/-
VeriTile.Triton.Semantics.SignedIndex
-/
import VeriTile.Triton.Semantics.EvalOp
import VeriTile.Triton.Core.Integer

/-!
An int32 index (`tl.program_id`, `tl.arange`, a loop index) is held as a
natural number, and every value computed from one is a signed integer, as in
Triton. An address is formed by converting the signed offset back. These are
the evaluation rules of the two conversions and the arithmetic that returns
a signed offset built from natural numbers to its natural form.
-/

namespace VeriTile.Triton

@[simp] theorem evalOp_castNatToInt {shape : TileShape} (a : Op .nat shape) (s : BlockState) :
    evalOp (Op.castNatToInt a) s =
      (evalOp a s).bind fun va => some ⟨fun i => ((va.data i : Nat) : Int)⟩ := by
  rw [evalOp]; rfl

@[simp] theorem evalOp_castIntToNat {shape : TileShape} (a : Op .int shape) (s : BlockState) :
    evalOp (Op.castIntToNat a) s =
      (evalOp a s).bind fun va => some ⟨fun i => (va.data i).toNat⟩ := by
  rw [evalOp]; rfl

/-- `z` is the image of the natural number `n`. Instances follow the shape
of a signed expression built from natural numbers by `+`, `*` and numerals,
so the rules below recover the natural form whatever the expression is. -/
class IsNatImage (z : Int) (n : outParam Nat) : Prop where
  eq : z = (n : Int)

instance IsNatImage.cast (n : Nat) : IsNatImage (n : Int) n := ⟨rfl⟩

instance IsNatImage.ofNat (k : Nat) : IsNatImage (no_index (OfNat.ofNat k : Int)) k := ⟨rfl⟩

instance IsNatImage.add {a b : Int} {m n : Nat} [ha : IsNatImage a m] [hb : IsNatImage b n] :
    IsNatImage (a + b) (m + n) := ⟨by rw [ha.eq, hb.eq]; push_cast; rfl⟩

instance IsNatImage.mul {a b : Int} {m n : Nat} [ha : IsNatImage a m] [hb : IsNatImage b n] :
    IsNatImage (a * b) (m * n) := ⟨by rw [ha.eq, hb.eq]; push_cast; rfl⟩

instance IsNatImage.numericAdd {a b : Int} {m n : Nat} [IsNatImage a m] [IsNatImage b n] :
    IsNatImage (NumericDType.int.add a b) (m + n) := IsNatImage.add

instance IsNatImage.numericMul {a b : Int} {m n : Nat} [IsNatImage a m] [IsNatImage b n] :
    IsNatImage (NumericDType.int.mul a b) (m * n) := IsNatImage.mul

@[simp] theorem Int.toNat_natImage {z : Int} {n : Nat} [h : IsNatImage z n] : z.toNat = n := by
  rw [h.eq]; exact Int.toNat_natCast n

/-- A difference of signed offsets, converted to an address, is the truncated
natural difference. -/
@[simp] theorem Int.toNat_sub_natImage {z b : Int} {n : Nat} [h : IsNatImage b n] :
    (z - b).toNat = z.toNat - n := by
  rw [h.eq]; omega

/-- The same inside a sum: `base + (z - b)` with a natural `base`, when the
difference is not negative. -/
theorem Int.toNat_natImage_add_sub {a z b : Int} {m n : Nat} [ha : IsNatImage a m]
    [hb : IsNatImage b n] (h : b ≤ z) : (a + (z - b)).toNat = m + (z.toNat - n) := by
  rw [ha.eq, hb.eq] at *; omega

@[simp] theorem Int.natImage_lt {a b : Int} {m n : Nat} [ha : IsNatImage a m] [hb : IsNatImage b n] :
    a < b ↔ m < n := by rw [ha.eq, hb.eq]; exact Int.ofNat_lt

@[simp] theorem Int.natImage_le {a b : Int} {m n : Nat} [ha : IsNatImage a m] [hb : IsNatImage b n] :
    a ≤ b ↔ m ≤ n := by rw [ha.eq, hb.eq]; exact Int.ofNat_le

/-- A signed tile whose every element is the image of a natural number inside
the type keeps its value in the strict mode. The lower bound is then free. -/
theorem IntCheck.fitAll_strict_of_natImage {shape : TileShape} (c : IntCheck)
    (v : TileIndex shape → Int) (hw : 0 < c.ty.width) (hlo : c.ty.lo ≤ 0)
    (n : TileIndex shape → Nat) (hv : ∀ i, v i = (n i : Int))
    (h : ∀ i, (n i : Int) ≤ c.ty.hi) :
    c.fitAll .strict v = some v :=
  IntCheck.fitAll_strict_of_forall c v hw fun i => by
    rw [hv i]; exact ⟨le_trans hlo (Int.natCast_nonneg _), h i⟩

/-- The signed register that holds a tile of natural offsets. -/
def Tile.toInt {shape : TileShape} (t : Tile .nat shape) : Tile .int shape :=
  ⟨fun i => ((t.data i : Nat) : Int)⟩

@[simp] theorem Tile.toInt_data {shape : TileShape} (t : Tile .nat shape) (i : TileIndex shape) :
    t.toInt.data i = ((t.data i : Nat) : Int) := rfl

@[simp] theorem Tile.toInt_scalar (n : Nat) :
    (Tile.scalar n : Tile .nat []).toInt = Tile.scalar ((n : Nat) : Int) := rfl

@[simp] theorem Tile.toInt_vec {n : Nat} (f : Fin n → Nat) :
    (Tile.vec f : Tile .nat [n]).toInt = Tile.vec (fun i => ((f i : Nat) : Int)) := rfl

@[simp] theorem Tile.toInt_mk {shape : TileShape} (f : TileIndex shape → Nat) :
    (⟨f⟩ : Tile .nat shape).toInt = ⟨fun i => ((f i : Nat) : Int)⟩ := rfl

theorem Tile.toInt_injective {shape : TileShape} :
    Function.Injective (Tile.toInt (shape := shape)) := by
  intro a b h
  cases a; cases b
  congr 1
  funext i
  exact Int.ofNat_inj.mp (congrFun (congrArg Tile.data h) i)

/-- An address read from a signed register that holds natural offsets. -/
theorem evalOp_castIntToNat_ref {shape : TileShape} {name : RegName} {s : BlockState}
    {t : Tile .nat shape} (h : s.regs .int shape name = some t.toInt) :
    evalOp (Op.castIntToNat (Op.ref .int shape name)) s = some t := by
  rw [evalOp_castIntToNat, evalOp, h]
  cases t
  simp [Tile.toInt]

/-! An access at a signed offset has a value only where the offset is not
below zero: `Op.accessOffset` and, under a mask, `Op.maskedAccessOffset`. -/

/-- The image of a natural number is not below zero. -/
@[simp] theorem Int.natImage_nonneg {z : Int} {n : Nat} [h : IsNatImage z n] : 0 ≤ z := by
  rw [h.eq]; exact Int.natCast_nonneg n

open Classical in
/-- The value of a checked offset: the natural offsets, when none is below
zero. -/
@[simp high] theorem evalOp_accessOffset_eq {shape : TileShape} (off : Op .int shape)
    (s : BlockState) :
    evalOp (Op.accessOffset off) s =
      (evalOp off s).bind fun v =>
        if ∀ i, 0 ≤ v.data i then some ⟨fun i => (v.data i).toNat⟩ else none := by
  cases h : evalOp off s with
  | none => simp only [Op.accessOffset, evalOp_natRequire, evalOp, h, Option.bind_eq_bind,
      Option.bind_none]
  | some v =>
      simp only [Op.accessOffset, evalOp_natRequire, evalOp, h, Option.bind_eq_bind,
        Option.bind_some, Option.pure_def]
      congr 1
      apply propext
      simp only [List.all_eq_true]
      constructor
      · intro hall i
        have := hall i (TileShape.mem_allIndices _ i)
        simpa [Tile.cop, ComparableDType.ge] using this
      · intro hv i _
        simp [Tile.cop, ComparableDType.ge, hv i]

open Classical in
/-- The same under a mask: only the lanes it keeps are checked. -/
@[simp high] theorem evalOp_maskedAccessOffset_eq {shape : TileShape} (mask : Op .bool shape)
    (off : Op .int shape) (s : BlockState) :
    evalOp (Op.maskedAccessOffset mask off) s =
      (evalOp mask s).bind fun m => (evalOp off s).bind fun v =>
        if ∀ i, m.data i = true → 0 ≤ v.data i then some ⟨fun i => (v.data i).toNat⟩
        else none := by
  cases hm : evalOp mask s with
  | none => simp only [Op.maskedAccessOffset, evalOp_natRequire, evalOp, hm, Option.bind_eq_bind,
      Option.bind_none]
  | some m =>
      cases h : evalOp off s with
      | none => simp only [Op.maskedAccessOffset, evalOp_natRequire, evalOp, hm, h,
          Option.bind_eq_bind, Option.bind_some, Option.bind_none]
      | some v =>
          simp only [Op.maskedAccessOffset, evalOp_natRequire, evalOp, hm, h, Option.bind_eq_bind,
            Option.bind_some, Option.pure_def]
          congr 1
          apply propext
          simp only [List.all_eq_true]
          constructor
          · intro hall i hi
            have := hall i (TileShape.mem_allIndices _ i)
            simpa [Tile.bop, Tile.uop, Tile.cop, ComparableDType.ge, hi] using this
          · intro hv i _
            cases hmi : m.data i with
            | false => simp [Tile.bop, Tile.uop, hmi]
            | true => simp [Tile.bop, Tile.uop, Tile.cop, ComparableDType.ge, hmi, hv i hmi]

/-- A checked offset whose signed value is nowhere below zero. -/
theorem evalOp_accessOffset {shape : TileShape} {off : Op .int shape} {s : BlockState}
    {v : Tile .int shape} (h : evalOp off s = some v) (hv : ∀ i, 0 ≤ v.data i) :
    evalOp (Op.accessOffset off) s = some ⟨fun i => (v.data i).toNat⟩ := by
  rw [evalOp_accessOffset_eq, h, Option.bind_some, ite_eq_left hv]

/-- A checked offset below zero somewhere has no value. -/
theorem evalOp_accessOffset_neg {shape : TileShape} {off : Op .int shape} {s : BlockState}
    {v : Tile .int shape} (h : evalOp off s = some v) {i : TileIndex shape} (hi : v.data i < 0) :
    evalOp (Op.accessOffset off) s = none := by
  rw [evalOp_accessOffset_eq, h, Option.bind_some, ite_eq_right]
  exact fun hall => absurd (hall i) (not_le.mpr hi)

/-- Under a mask, only the lanes it keeps are accesses. -/
theorem evalOp_maskedAccessOffset {shape : TileShape} {mask : Op .bool shape}
    {off : Op .int shape} {s : BlockState} {m : Tile .bool shape} {v : Tile .int shape}
    (hm : evalOp mask s = some m) (h : evalOp off s = some v)
    (hv : ∀ i, m.data i = true → 0 ≤ v.data i) :
    evalOp (Op.maskedAccessOffset mask off) s = some ⟨fun i => (v.data i).toNat⟩ := by
  rw [evalOp_maskedAccessOffset_eq, hm, Option.bind_some, h, Option.bind_some, ite_eq_left hv]

/-- A checked address whose signed offset holds natural offsets. -/
theorem evalOp_accessOffset_natImage {shape : TileShape} {off : Op .int shape} {s : BlockState}
    {t : Tile .nat shape} (h : evalOp off s = some t.toInt) :
    evalOp (Op.accessOffset off) s = some t := by
  rw [evalOp_accessOffset h (fun i => Int.natCast_nonneg _)]
  cases t
  simp [Tile.toInt]

theorem evalOp_maskedAccessOffset_natImage {shape : TileShape} {mask : Op .bool shape}
    {off : Op .int shape} {s : BlockState} {m : Tile .bool shape} {t : Tile .nat shape}
    (hm : evalOp mask s = some m) (h : evalOp off s = some t.toInt) :
    evalOp (Op.maskedAccessOffset mask off) s = some t := by
  rw [evalOp_maskedAccessOffset hm h (fun i _ => Int.natCast_nonneg _)]
  cases t
  simp [Tile.toInt]

/-- An address read from a signed register that holds natural offsets. -/
theorem evalOp_accessOffset_ref {shape : TileShape} {name : RegName} {s : BlockState}
    {t : Tile .nat shape} (h : s.regs .int shape name = some t.toInt) :
    evalOp (Op.accessOffset (Op.ref .int shape name)) s = some t :=
  evalOp_accessOffset_natImage (by rw [evalOp, h])

theorem evalOp_maskedAccessOffset_ref {shape : TileShape} {mask : Op .bool shape}
    {name : RegName} {s : BlockState} {m : Tile .bool shape} {t : Tile .nat shape}
    (hm : evalOp mask s = some m) (h : s.regs .int shape name = some t.toInt) :
    evalOp (Op.maskedAccessOffset mask (Op.ref .int shape name)) s = some t :=
  evalOp_maskedAccessOffset_natImage hm (by rw [evalOp, h])

end VeriTile.Triton
