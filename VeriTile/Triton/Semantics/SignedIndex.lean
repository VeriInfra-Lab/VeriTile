/-
VeriTile.Triton.Semantics.SignedIndex
-/
import VeriTile.Triton.Semantics.EvalOp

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

end VeriTile.Triton
