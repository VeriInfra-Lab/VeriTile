import VeriTile.Triton.Core.Ast

/-! Reasoning about `IntType.fit`, the value of a Triton integer `+`, `-` or
`*` in its type. A result below 64 bits exists only inside its type's range;
these lemmas state that range for each type and lift it to whole tiles. -/
namespace VeriTile.Triton.IntType

@[simp] theorem i32_fit (v : Int) :
    i32.fit v = if -2147483648 ≤ v ∧ v < 2147483648 then some v else none := by
  unfold fit lo hi i32
  by_cases h : -2147483648 ≤ v ∧ v < 2147483648
  · rw [if_pos h]; simp only [Nat.reduceLT, if_true]; rw [if_pos]; norm_num; omega
  · rw [if_neg h]; simp only [Nat.reduceLT, if_true]; rw [if_neg]; norm_num; omega

@[simp] theorem i32_fitNat (n : Nat) :
    i32.fitNat n = if n < 2147483648 then some n else none := by
  unfold fitNat
  rw [i32_fit]
  by_cases h : n < 2147483648
  · rw [if_pos (by omega), if_pos h]; simp
  · rw [if_neg (by omega), if_neg h]

@[simp] theorem i8_fit (v : Int) :
    i8.fit v = if -128 ≤ v ∧ v < 128 then some v else none := by
  unfold fit lo hi i8
  by_cases h : -128 ≤ v ∧ v < 128
  · rw [if_pos h]; simp only [Nat.reduceLT, if_true]; rw [if_pos]; norm_num; omega
  · rw [if_neg h]; simp only [Nat.reduceLT, if_true]; rw [if_neg]; norm_num; omega

@[simp] theorem i16_fit (v : Int) :
    i16.fit v = if -32768 ≤ v ∧ v < 32768 then some v else none := by
  unfold fit lo hi i16
  by_cases h : -32768 ≤ v ∧ v < 32768
  · rw [if_pos h]; simp only [Nat.reduceLT, if_true]; rw [if_pos]; norm_num; omega
  · rw [if_neg h]; simp only [Nat.reduceLT, if_true]; rw [if_neg]; norm_num; omega

/-- An unsigned type below 64 bits: the value fits when it is below `2^width`. -/
theorem fitNat_unsigned (w n : Nat) (hw : w < 64) :
    (IntType.mk Bool.false w).fitNat n = if n < 2 ^ w then some n else none := by
  unfold fitNat fit lo hi
  simp only [hw, if_true, Bool.false_eq_true, if_false]
  by_cases h : n < 2 ^ w
  · have : ((n : Int) ≤ 2 ^ w - 1) := by
      have : ((n : Int) < 2 ^ w) := by exact_mod_cast h
      omega
    rw [if_pos ⟨by omega, this⟩, if_pos h]; simp
  · have : ¬ ((n : Int) ≤ 2 ^ w - 1) := by
      have : ¬ ((n : Int) < 2 ^ w) := by exact_mod_cast h
      omega
    rw [if_neg (fun h' => this h'.2), if_neg h]

@[simp] theorem u8_fitNat (n : Nat) : u8.fitNat n = if n < 256 then some n else none :=
  fitNat_unsigned 8 n (by decide)
@[simp] theorem u16_fitNat (n : Nat) : u16.fitNat n = if n < 65536 then some n else none :=
  fitNat_unsigned 16 n (by decide)
@[simp] theorem u32_fitNat (n : Nat) : u32.fitNat n = if n < 4294967296 then some n else none :=
  fitNat_unsigned 32 n (by decide)

@[simp] theorem i8_fitNat (n : Nat) : i8.fitNat n = if n < 128 then some n else none := by
  unfold fitNat; rw [i8_fit]
  by_cases h : n < 128
  · rw [if_pos (by omega), if_pos h]; simp
  · rw [if_neg (by omega), if_neg h]

@[simp] theorem i16_fitNat (n : Nat) : i16.fitNat n = if n < 32768 then some n else none := by
  unfold fitNat; rw [i16_fit]
  by_cases h : n < 32768
  · rw [if_pos (by omega), if_pos h]; simp
  · rw [if_neg (by omega), if_neg h]

/-- Every element fits: the tile keeps its values. Simp discharges the
hypothesis when the elements evaluate to numerals. -/
@[simp high] theorem fitNatAll_of_forall {shape : TileShape} (t : IntType) (v : TileIndex shape → Nat)
    (h : ∀ i, t.fitNat (v i) = some (v i)) : t.fitNatAll v = some v := by
  unfold fitNatAll
  rw [if_pos (List.all_eq_true.mpr fun i _ => by simp [h i])]
  congr 1; funext i; simp [h i]

/-- Some element does not fit: there is no value. -/
theorem fitNatAll_eq_none {shape : TileShape} (t : IntType) (v : TileIndex shape → Nat)
    (i : TileIndex shape) (h : t.fitNat (v i) = none) : t.fitNatAll v = none := by
  unfold fitNatAll
  rw [if_neg]
  intro hall
  have := List.all_eq_true.mp hall i (TileShape.mem_allIndices shape i)
  simp [h] at this

/-- Every element fits: the tile keeps its values. Simp discharges the
hypothesis when the elements evaluate to numerals. -/
@[simp high] theorem fitAll_of_forall {shape : TileShape} (t : IntType) (v : TileIndex shape → Int)
    (h : ∀ i, t.fit (v i) = some (v i)) : t.fitAll v = some v := by
  unfold fitAll
  rw [if_pos (List.all_eq_true.mpr fun i _ => by simp [h i])]
  congr 1; funext i; simp [h i]

/-- Some element does not fit: there is no value. -/
theorem fitAll_eq_none {shape : TileShape} (t : IntType) (v : TileIndex shape → Int)
    (i : TileIndex shape) (h : t.fit (v i) = none) : t.fitAll v = none := by
  unfold fitAll
  rw [if_neg]
  intro hall
  have := List.all_eq_true.mp hall i (TileShape.mem_allIndices shape i)
  simp [h] at this

/-- An int32 tile whose elements are below 2^31. -/
theorem i32_fitNatAll {shape : TileShape} (v : TileIndex shape → Nat)
    (h : ∀ i, v i < 2147483648) : i32.fitNatAll v = some v :=
  fitNatAll_of_forall _ v fun i => by simp [h i]

/-- A scalar int32 value below 2^31. -/
@[simp] theorem i32_fitNatAll_scalar (v : TileIndex [] → Nat) :
    i32.fitNatAll v = if v PUnit.unit < 2147483648 then some v else none := by
  by_cases h : v PUnit.unit < 2147483648
  · rw [if_pos h]; exact i32_fitNatAll _ (fun i => by cases i; exact h)
  · rw [if_neg h]; exact fitNatAll_eq_none _ _ PUnit.unit (by simp [h])

/-- A scalar int32 value in [-2^31, 2^31). -/
@[simp] theorem i32_fitAll_scalar (v : TileIndex [] → Int) :
    i32.fitAll v = if -2147483648 ≤ v PUnit.unit ∧ v PUnit.unit < 2147483648 then some v else none := by
  by_cases h : -2147483648 ≤ v PUnit.unit ∧ v PUnit.unit < 2147483648
  · rw [if_pos h]; exact fitAll_of_forall _ v fun i => by cases i; simp [h]
  · rw [if_neg h]; exact fitAll_eq_none _ _ PUnit.unit (by simp [h])

/-! ### 64-bit wrapping

int64 and uint64 arithmetic is not checked: a result keeps its low 64 bits.
The wrap is stated through `wrapInt64` and `wrapNat64`, which the kernel cannot
unfold. Unfolding the formula on a symbolic value would make the kernel add
the literal 2^63 to it one successor at a time. -/

private opaque wrapInt64Impl :
    { f : Int → Int // f = fun v => (v + 9223372036854775808) % 18446744073709551616
      - 9223372036854775808 } :=
  ⟨_, rfl⟩

private opaque wrapNat64Impl : { f : Nat → Nat // f = fun n => n % 18446744073709551616 } :=
  ⟨_, rfl⟩

/-- The int64 value with the low 64 bits of `v`. -/
def wrapInt64 (v : Int) : Int := wrapInt64Impl.1 v

/-- The uint64 value with the low 64 bits of `n`. -/
def wrapNat64 (n : Nat) : Nat := wrapNat64Impl.1 n

theorem wrapInt64_def (v : Int) :
    wrapInt64 v = (v + 9223372036854775808) % 18446744073709551616 - 9223372036854775808 := by
  unfold wrapInt64; rw [wrapInt64Impl.2]

theorem wrapNat64_def (n : Nat) : wrapNat64 n = n % 18446744073709551616 := by
  unfold wrapNat64; rw [wrapNat64Impl.2]

/-- An int64 value in range is unchanged. -/
@[simp] theorem wrapInt64_of_range (v : Int)
    (h : -9223372036854775808 ≤ v ∧ v < 9223372036854775808) : wrapInt64 v = v := by
  rw [wrapInt64_def, Int.emod_eq_of_lt (by omega) (by omega)]; omega

/-- A uint64 value in range is unchanged. -/
@[simp] theorem wrapNat64_of_range (n : Nat) (h : n < 18446744073709551616) :
    wrapNat64 n = n := by
  rw [wrapNat64_def, Nat.mod_eq_of_lt h]

/-- int64 arithmetic keeps the low 64 bits. -/
@[simp] theorem i64_fit (v : Int) : i64.fit v = some (wrapInt64 v) := by
  rw [wrapInt64_def]; simp [fit, i64]

/-- An int64 tile keeps the low 64 bits of every element. -/
@[simp] theorem i64_fitAll {shape : TileShape} (v : TileIndex shape → Int) :
    i64.fitAll v = some (fun i => wrapInt64 (v i)) := by
  unfold fitAll
  rw [if_pos (List.all_eq_true.mpr fun i _ => by simp)]
  simp

/-- uint64 arithmetic keeps the low 64 bits. -/
@[simp] theorem u64_fitNat (n : Nat) : u64.fitNat n = some (wrapNat64 n) := by
  rw [wrapNat64_def]
  simp only [fitNat, fit, u64, Nat.lt_irrefl, if_false, Bool.false_eq_true]
  rw [if_pos (by omega)]
  simp only [Option.some.injEq]
  omega

/-- A uint64 tile keeps the low 64 bits of every element. -/
@[simp] theorem u64_fitNatAll {shape : TileShape} (v : TileIndex shape → Nat) :
    u64.fitNatAll v = some (fun i => wrapNat64 (v i)) := by
  unfold fitNatAll
  rw [if_pos (List.all_eq_true.mpr fun i _ => by simp)]
  simp

/-- A scalar of any integer type: the one element's value in the type. -/
@[simp low] theorem fitNatAll_scalar (t : IntType) (v : TileIndex [] → Nat) :
    t.fitNatAll v = (t.fitNat (v PUnit.unit)).map fun r _ => r := by
  unfold fitNatAll
  cases h : t.fitNat (v PUnit.unit) with
  | none =>
      rw [if_neg]; · rfl
      simp [TileShape.allIndices, h]
  | some r =>
      rw [if_pos (by simp [TileShape.allIndices, h])]
      simp only [Option.map_some, Option.some.injEq]
      funext i; cases i; simp [h]

/-- A scalar of any integer type: the one element's value in the type. -/
@[simp low] theorem fitAll_scalar (t : IntType) (v : TileIndex [] → Int) :
    t.fitAll v = (t.fit (v PUnit.unit)).map fun r _ => r := by
  unfold fitAll
  cases h : t.fit (v PUnit.unit) with
  | none =>
      rw [if_neg]; · rfl
      simp [TileShape.allIndices, h]
  | some r =>
      rw [if_pos (by simp [TileShape.allIndices, h])]
      simp only [Option.map_some, Option.some.injEq]
      funext i; cases i; simp [h]

end VeriTile.Triton.IntType
