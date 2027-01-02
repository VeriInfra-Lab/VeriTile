import VeriTile.Triton.Core.Ast

/-! Reasoning about `IntCheck.fit`, the value of a Triton integer result in
each integer mode.

The central fact is `fit_of_strict`: a result that has a value in the strict
mode lies in its type, and then every mode gives it that same value. The
simulation theorem of `VeriTile.Triton.Float.IntSimulation` lifts it from one
result to whole programs. -/
namespace VeriTile.Triton

namespace IntType

/-- A value in the type keeps its value under `wrap`. -/
theorem wrap_of_range (t : IntType) (v : Int) (hw : 0 < t.width)
    (h : t.lo ≤ v ∧ v ≤ t.hi) : t.wrap v = v := by
  rw [wrap_def]
  obtain ⟨signed, w⟩ := t
  obtain ⟨hlo, hhi⟩ := h
  simp only [lo, hi] at hlo hhi hw ⊢
  have hpow : (2 : Int) ^ w = 2 ^ (w - 1) * 2 := by
    rw [← pow_succ]; congr 1; omega
  have hpos : (0 : Int) < 2 ^ (w - 1) := pow_pos (by decide) _
  cases signed with
  | true =>
      simp only [ite_true] at hlo hhi ⊢
      rw [Int.emod_eq_of_lt (by omega) (by rw [hpow]; omega)]
      omega
  | false =>
      simp only [Bool.false_eq_true, ite_false] at hlo hhi ⊢
      exact Int.emod_eq_of_lt hlo (by omega)

end IntType

namespace IntCheck

/-- The strict mode gives a value exactly when the result lies in its type. -/
theorem fit_strict (c : IntCheck) (v : Int) :
    c.fit .strict v = if 0 < c.ty.width ∧ c.ty.lo ≤ v ∧ v ≤ c.ty.hi then some v else none := by
  cases h : c.kind <;> simp [fit, h]

/-- A result that has a value in the strict mode has the same value in every
mode. -/
theorem fit_of_strict (c : IntCheck) {v r : Int}
    (h : c.fit .strict v = some r) (m : IntMode) : c.fit m v = some r := by
  rw [fit_strict] at h
  split_ifs at h with hr
  cases h
  obtain ⟨hw, hr⟩ := hr
  have hwrap := c.ty.wrap_of_range v hw hr
  obtain ⟨⟨signed, w⟩, kind⟩ := c
  obtain ⟨hlo, hhi⟩ := hr
  have hmod : signed = false → v % 2 ^ w = v := by
    intro hs
    subst hs
    simp only [IntType.lo, IntType.hi, Bool.false_eq_true, ite_false] at hlo hhi
    exact Int.emod_eq_of_lt hlo (by omega)
  cases m <;> cases kind <;> cases signed <;>
    simp_all [fit, IntType.lo, IntType.hi]

/-- A strict value is the result itself; an unsigned one is below `2^width`. -/
theorem fit_strict_eq (c : IntCheck) {v r : Int} (h : c.fit .strict v = some r) :
    r = v ∧ (c.ty.signed = false → v % 2 ^ c.ty.width = v) := by
  rw [fit_strict] at h
  split_ifs at h with hr
  cases h
  refine ⟨rfl, fun hs => ?_⟩
  obtain ⟨_, hlo, hhi⟩ := hr
  obtain ⟨⟨signed, w⟩, kind⟩ := c
  simp only at hs ⊢
  subst hs
  simp only [IntType.lo, IntType.hi, Bool.false_eq_true, ite_false] at hlo hhi
  exact Int.emod_eq_of_lt hlo (by omega)

theorem fitNat_of_strict (c : IntCheck) {n r : Nat}
    (h : c.fitNat .strict n = some r) (m : IntMode) : c.fitNat m n = some r := by
  unfold fitNat at h ⊢
  cases hs : c.fit .strict n with
  | none => rw [hs] at h; cases h
  | some x => rw [hs] at h; rw [c.fit_of_strict hs m]; exact h

theorem fitNatAll_of_strict {shape : TileShape} (c : IntCheck)
    {v r : TileIndex shape → Nat} (h : c.fitNatAll .strict v = some r) (m : IntMode) :
    c.fitNatAll m v = some r := by
  unfold fitNatAll at h ⊢
  split_ifs at h with hall
  cases h
  have hsome : ∀ i, ∃ x, c.fitNat .strict (v i) = some x := fun i => by
    have := List.all_eq_true.mp hall i (TileShape.mem_allIndices shape i)
    exact Option.isSome_iff_exists.mp this
  rw [ite_eq_left (List.all_eq_true.mpr fun i _ => by
    obtain ⟨x, hx⟩ := hsome i
    rw [c.fitNat_of_strict hx m]; rfl)]
  congr 1
  funext i
  obtain ⟨x, hx⟩ := hsome i
  rw [hx, c.fitNat_of_strict hx m]

theorem fitAll_of_strict {shape : TileShape} (c : IntCheck)
    {v r : TileIndex shape → Int} (h : c.fitAll .strict v = some r) (m : IntMode) :
    c.fitAll m v = some r := by
  unfold fitAll at h ⊢
  split_ifs at h with hall
  cases h
  have hsome : ∀ i, ∃ x, c.fit .strict (v i) = some x := fun i => by
    have := List.all_eq_true.mp hall i (TileShape.mem_allIndices shape i)
    exact Option.isSome_iff_exists.mp this
  rw [ite_eq_left (List.all_eq_true.mpr fun i _ => by
    obtain ⟨x, hx⟩ := hsome i
    rw [c.fit_of_strict hx m]; rfl)]
  congr 1
  funext i
  obtain ⟨x, hx⟩ := hsome i
  rw [hx, c.fit_of_strict hx m]

/-- A strict tile is the result itself, and every unsigned element is below
`2^width`. -/
theorem fitNatAll_strict_eq {shape : TileShape} (c : IntCheck)
    {v r : TileIndex shape → Nat} (h : c.fitNatAll .strict v = some r) :
    r = v ∧ (c.ty.signed = false → ∀ i, v i % 2 ^ c.ty.width = v i) := by
  unfold fitNatAll at h
  split_ifs at h with hall
  cases h
  have hsome : ∀ i, ∃ x, c.fitNat .strict (v i) = some x := fun i => by
    have := List.all_eq_true.mp hall i (TileShape.mem_allIndices shape i)
    exact Option.isSome_iff_exists.mp this
  have hone : ∀ i, c.fitNat .strict (v i) = some (v i) ∧
      (c.ty.signed = false → v i % 2 ^ c.ty.width = v i) := fun i => by
    obtain ⟨x, hx⟩ := hsome i
    unfold fitNat at hx
    cases hf : c.fit .strict (v i) with
    | none => rw [hf] at hx; cases hx
    | some y =>
        obtain ⟨rfl, hmod⟩ := c.fit_strict_eq hf
        refine ⟨?_, fun hs => ?_⟩
        · unfold fitNat; rw [hf]; simp
        · have := hmod hs
          exact_mod_cast this
  refine ⟨funext fun i => by rw [(hone i).1]; rfl, fun hs i => (hone i).2 hs⟩

/-- A strict tile is the result itself, and every unsigned element is below
`2^width`. -/
theorem fitAll_strict_eq {shape : TileShape} (c : IntCheck)
    {v r : TileIndex shape → Int} (h : c.fitAll .strict v = some r) :
    r = v ∧ (c.ty.signed = false → ∀ i, v i % 2 ^ c.ty.width = v i) := by
  unfold fitAll at h
  split_ifs at h with hall
  cases h
  have hsome : ∀ i, ∃ x, c.fit .strict (v i) = some x := fun i => by
    have := List.all_eq_true.mp hall i (TileShape.mem_allIndices shape i)
    exact Option.isSome_iff_exists.mp this
  have hone : ∀ i, c.fit .strict (v i) = some (v i) ∧
      (c.ty.signed = false → v i % 2 ^ c.ty.width = v i) := fun i => by
    obtain ⟨x, hx⟩ := hsome i
    obtain ⟨rfl, hmod⟩ := c.fit_strict_eq hx
    exact ⟨hx, hmod⟩
  refine ⟨funext fun i => by rw [(hone i).1]; rfl, fun hs i => (hone i).2 hs⟩

/-- Every element lies in the type: the strict mode keeps the tile. -/
theorem fitNatAll_strict_of_forall {shape : TileShape} (c : IntCheck)
    (v : TileIndex shape → Nat) (hw : 0 < c.ty.width) (hlo : c.ty.lo ≤ 0)
    (h : ∀ i, (v i : Int) ≤ c.ty.hi) :
    c.fitNatAll .strict v = some v := by
  have hfit : ∀ i, c.fitNat .strict (v i) = some (v i) := fun i => by
    unfold fitNat
    rw [fit_strict, ite_eq_left ⟨hw, le_trans hlo (by omega), h i⟩]
    simp
  unfold fitNatAll
  rw [ite_eq_left (List.all_eq_true.mpr fun i _ => by rw [hfit i]; rfl)]
  congr 1
  funext i
  rw [hfit i]; rfl

/-- Every element lies in the type: the strict mode keeps the tile. -/
theorem fitAll_strict_of_forall {shape : TileShape} (c : IntCheck)
    (v : TileIndex shape → Int) (hw : 0 < c.ty.width)
    (h : ∀ i, c.ty.lo ≤ v i ∧ v i ≤ c.ty.hi) :
    c.fitAll .strict v = some v := by
  have hfit : ∀ i, c.fit .strict (v i) = some (v i) := fun i => by
    rw [fit_strict, ite_eq_left ⟨hw, h i⟩]
  unfold fitAll
  rw [ite_eq_left (List.all_eq_true.mpr fun i _ => by rw [hfit i]; rfl)]
  congr 1
  funext i
  rw [hfit i]; rfl

/-- Some element has no value: the tile has none. -/
theorem fitNatAll_eq_none {shape : TileShape} (m : IntMode) (c : IntCheck)
    (v : TileIndex shape → Nat) (i : TileIndex shape) (h : c.fitNat m (v i) = none) :
    c.fitNatAll m v = none := by
  unfold fitNatAll
  rw [ite_eq_right]
  intro hall
  have := List.all_eq_true.mp hall i (TileShape.mem_allIndices shape i)
  simp [h] at this

/-- Some element has no value: the tile has none. -/
theorem fitAll_eq_none {shape : TileShape} (m : IntMode) (c : IntCheck)
    (v : TileIndex shape → Int) (i : TileIndex shape) (h : c.fit m (v i) = none) :
    c.fitAll m v = none := by
  unfold fitAll
  rw [ite_eq_right]
  intro hall
  have := List.all_eq_true.mp hall i (TileShape.mem_allIndices shape i)
  simp [h] at this

@[simp] theorem i8_hi : IntType.i8.hi = 127 := rfl
@[simp] theorem i8_lo : IntType.i8.lo = -128 := rfl
@[simp] theorem i16_hi : IntType.i16.hi = 32767 := rfl
@[simp] theorem i16_lo : IntType.i16.lo = -32768 := rfl
@[simp] theorem i32_hi : IntType.i32.hi = 2147483647 := rfl
@[simp] theorem i32_lo : IntType.i32.lo = -2147483648 := rfl
@[simp] theorem i64_hi : IntType.i64.hi = 9223372036854775807 := rfl
@[simp] theorem i64_lo : IntType.i64.lo = -9223372036854775808 := rfl
@[simp] theorem u8_hi : IntType.u8.hi = 255 := rfl
@[simp] theorem u16_hi : IntType.u16.hi = 65535 := rfl
@[simp] theorem u32_hi : IntType.u32.hi = 4294967295 := rfl
@[simp] theorem u64_hi : IntType.u64.hi = 18446744073709551615 := rfl
@[simp] theorem unsigned_lo (w : Nat) : (IntType.mk Bool.false w).lo = 0 := rfl
@[simp] theorem i8_signed : IntType.i8.signed = true := rfl
@[simp] theorem i16_signed : IntType.i16.signed = true := rfl
@[simp] theorem i32_signed : IntType.i32.signed = true := rfl
@[simp] theorem i64_signed : IntType.i64.signed = true := rfl
@[simp] theorem u8_signed : IntType.u8.signed = false := rfl
@[simp] theorem u16_signed : IntType.u16.signed = false := rfl
@[simp] theorem u32_signed : IntType.u32.signed = false := rfl
@[simp] theorem u64_signed : IntType.u64.signed = false := rfl
@[simp] theorem i8_width : IntType.i8.width = 8 := rfl
@[simp] theorem i16_width : IntType.i16.width = 16 := rfl
@[simp] theorem i32_width : IntType.i32.width = 32 := rfl
@[simp] theorem i64_width : IntType.i64.width = 64 := rfl
@[simp] theorem u8_width : IntType.u8.width = 8 := rfl
@[simp] theorem u16_width : IntType.u16.width = 16 := rfl
@[simp] theorem u32_width : IntType.u32.width = 32 := rfl
@[simp] theorem u64_width : IntType.u64.width = 64 := rfl

end IntCheck

/-! ### int32 tiles in the strict mode -/

/-- In the strict mode an int32 tile whose elements lie in int32 is kept. -/
theorem fitAll_i32 {shape : TileShape} (kind : FitKind) (v : TileIndex shape → Int)
    (h : ∀ i, -2147483648 ≤ v i ∧ v i ≤ 2147483647) :
    IntCheck.fitAll .strict ⟨IntType.i32, kind⟩ v = some v :=
  IntCheck.fitAll_strict_of_forall _ _ (by simp [IntType.i32]) fun i => by
    simpa [IntType.i32, IntType.lo, IntType.hi] using h i

/-- `fitAll_i32` for int32 values held as natural numbers. -/
theorem fitNatAll_i32 {shape : TileShape} (kind : FitKind) (v : TileIndex shape → Nat)
    (h : ∀ i, v i ≤ 2147483647) :
    IntCheck.fitNatAll .strict ⟨IntType.i32, kind⟩ v = some v :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by simp [IntType.i32])
    (by simp [IntType.i32, IntType.lo]) fun i => by
      simpa [IntType.i32, IntType.hi] using h i

/-- Proves the range of an int32 tile: every element is linear in the lane
numbers and in terms the context bounds. -/
macro "int32_range" : tactic => `(tactic| (
  intro i
  try have := i.1.isLt
  try have := i.2.1.isLt
  first
    | omega
    | (dsimp only [Tile.scalar]; omega)
    | (dsimp only [Tile.scalar]; push_cast; omega)))

/-- An int32 tile whose elements are the naturals `n` below 2^31. -/
theorem fitAll_i32_nat {shape : TileShape} (v : TileIndex shape → Int) (n : TileIndex shape → Nat)
    (hv : ∀ i, v i = (n i : Int)) (h : ∀ i, n i < 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck) v = some v :=
  fitAll_i32 _ v fun i => by have := h i; have := hv i; omega

/-- `fitAll_i32_nat` for one value. -/
theorem fitAll_i32_scalar (z : Int) (v : Nat) (hz : z = (v : Int)) (h : v < 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck) (Tile.scalar z : Tile .int []).data =
      some (Tile.scalar z : Tile .int []).data :=
  fitAll_i32_nat _ (fun _ => v) (fun _ => hz) fun _ => h

/-- A program window that ends by 2^31, as facts about integers. -/
theorem int_window {p c B : Nat} (h : p * c + B ≤ 2147483648) :
    (0 : Int) ≤ (p : Int) * c ∧ (p : Int) * c + B ≤ 2147483648 :=
  ⟨by exact_mod_cast Nat.zero_le (p * c), by exact_mod_cast h⟩

/-- The offsets of a nonempty window lie below `n` when the window ends by `n`. -/
theorem window_end {n base B : Nat} (hB : 0 < B) (h : ∀ j : Fin B, base + j.val < n) :
    base + B ≤ n := by
  have := h ⟨B - 1, by omega⟩
  simp only at this
  omega

end VeriTile.Triton
