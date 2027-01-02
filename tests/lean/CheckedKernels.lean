import VeriTile.Triton.Checked.Tactic

/-! For which constants Triton compiles some small kernels (`VeriTile/Triton/Checked`). The data
of each kernel comes from its text, and Triton 3.7.1 gives the same answers at the border values. -/

set_option linter.unusedVariables false

namespace VeriTile.Tests.CheckedKernels
open VeriTile.Triton VeriTile.Triton.DSL.Checked
noncomputable section

typed_kernel k1 (L : RegionName) (n : Nat) := triton (L : *i64) {
  if n > 5:
      tl.static_assert(False)
  tl.store(L, 1)
}
typed_kernel k2 (L : RegionName) (n : Nat) := triton (L : *i64) {
  if n > 3:
      y = 1
  tl.store(L, y)
}
-- Python rounds `n * 0.5`, which `check` does not do. So it has no answer here.
typed_kernel k3 (L : RegionName) (n : Nat) := triton (L : *i64) {
  a = tl.load(L)
  tl.atomic_add(L, 1, mask=n * 0.5 > 1.5 or a > 0)
}
typed_kernel k4 (L : RegionName) (n m : Nat) (r : ℝ) := triton (L : *i64) {
  for q in tl.static_range(n):
      if q == m and r:
          tl.store(L, 2)
}
typed_kernel k4b (L : RegionName) (n m : Nat) (r : Bool) := triton (L : *i64) {
  for q in tl.static_range(n):
      if q == m and r:
          tl.store(L, 2)
}
typed_kernel k5 (L : RegionName) (n m : Nat) := triton (L : *i64) {
  a = tl.load(L)
  for q in tl.static_range(n):
      tl.atomic_add(L, 1, mask=(q == m) or a > 0)
}
typed_kernel k6 (L : RegionName) (n : Nat) := triton (L : *i64) {
  for q in tl.static_range(n):
      tl.store(L, 2)
  tl.store(L, q)
}
typed_kernel k7 (L : RegionName) (R : Nat) := triton (L : *i64) {
  for q in tl.static_range(4):
      tl.store(L, q * R)
}
typed_kernel k7n (L : RegionName) (n R : Nat) := triton (L : *i64) {
  for q in tl.static_range(n):
      tl.store(L, q * R)
}
typed_kernel k8 (L : RegionName) (n : Nat) := triton (L : *i64) {
  a = tl.load(L)
  if a > 0:
      return
  tl.static_assert(n > 2)
  tl.store(L, 2)
}
/-- error: .to(d): the DSL does not support a dtype in the variable `d`; write the dtype itself -/
#guard_msgs in
typed_kernel k9 (d : FloatDType) (X : Region d.toTileDType) (n : Nat) := triton {
  x = tl.load(X)
  tl.store(X, (x * n).to(d))
}
typed_kernel k9b (d : FloatDType) (X : Region d.toTileDType) := triton {
  x = tl.load(X)
  tl.store(X, tl.exp(x))
}
typed_kernel k10 (X : RegionName) (n m : Nat) := triton (X : *fp32) {
  x = tl.load(X)
  if n % m == 0:
      tl.store(X, x)
}
theorem k1_ok (L n) : Accepts k1.typed (k1.consts L n) ↔ n ≤ 5 := by triton_check
theorem k2_ok (L n) : Accepts k2.typed (k2.consts L n) ↔ 4 ≤ n := by triton_check
theorem k3_unknown (L n) : ¬ Accepts k3.typed (k3.consts L n) := by triton_check
theorem k4_ok (L n m r) : Accepts k4.typed (k4.consts L n m r) ↔ n ≤ m := by triton_check
theorem k4b_ok (L n m r) : Accepts k4b.typed (k4b.consts L n m r) := by triton_check
theorem k5_ok (L n m) : Accepts k5.typed (k5.consts L n m) ↔ n ≤ m := by triton_check
theorem k6_ok (L n) : Accepts k6.typed (k6.consts L n) ↔ 1 ≤ n ∧ n ≤ 2^64 := by triton_check
theorem k7_ok (L R) : Accepts k7.typed (k7.consts L R) ↔ 3 * R < 2^64 := by triton_check
theorem k7n_ok (L n R) : Accepts k7n.typed (k7n.consts L n R) ↔ (n - 1) * R < 2 ^ 64 := by
  triton_formula
  constructor
  · intro h
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    · have := h (n - 1) (by omega)
      have e : (R : ℤ) * ((n - 1 : ℕ) : ℤ) = (((n - 1) * R : ℕ) : ℤ) := by push_cast; ring
      omega
  · intro h k hk
    have e : (R : ℤ) * (k : ℤ) = ((k * R : ℕ) : ℤ) := by push_cast; ring
    have : k * R ≤ (n - 1) * R := Nat.mul_le_mul_right _ (by omega)
    omega
theorem k8_ok (L n) : Accepts k8.typed (k8.consts L n) ↔ 2 < n := by triton_check
theorem k9b_ok (d) (X : Region d.toTileDType) : Accepts k9b.typed (k9b.consts d X) ↔ d = .real ∨ d = .fp32 := by triton_check
theorem k10_ok (X n m) : Accepts k10.typed (k10.consts X n m) ↔ m ≠ 0 := by triton_check
/-! Programs whose reading depends on what a name holds at that place. -/

/-- The constants `ns` pass the check. -/
def passes (k : VeriTile.Triton.DSL.Checked.Kernel) (ns : List Int) : Bool := (check .triton k (Env.of (R := ℚ) (ns.map .int))) matches .ok _

-- A loop at run time cannot turn the argument `A` into an index.
/-- error: Triton rejects the change of `A` in this loop: it is int32 before the loop and becomes the Python integer 2 -/
#guard_msgs in
typed_kernel argumentAsIndex (L : RegionName) (A : Int) := triton (L : *i64, A : i32 := A) {
  for j in range(3):
    for A in tl.static_range(3):
      pass
  tl.store(L, A)
}

/-- `m` is the parameter if the outer loop does nothing, else the last index. -/
typed_kernel parameterAsIndex (L : RegionName) (n m : Nat) := triton (L : *i64) {
  for j in tl.static_range(n):
    for m in tl.static_range(3):
      pass
  tl.static_assert(m > 1)
  tl.store(L, 1)
}
#guard passes parameterAsIndex.typed [0, 3]
#guard !passes parameterAsIndex.typed [0, 1]
#guard passes parameterAsIndex.typed [1, 1]

-- The checker must see the narrowed divisor even when a runtime branch
-- skips its use and the second cast widens a local.
typed_kernel widenLocal (L : RegionName) (n : Nat) := triton (L : *i64) {
  d = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(L, 7 // d.to(tl.int64))
}
#guard !passes widenLocal.typed [256]
#guard passes widenLocal.typed [254]
#guard passes widenLocal.typed [258]

-- The same narrowing through a tuple, including a nonzero second component.
typed_kernel bytePair (L : RegionName) (n : Nat) := triton (L : *i64) {
  x, y = tl.cast(n, tl.int8), 1
  if tl.program_id(0) > 0:
      tl.store(L, 7 // x.to(tl.int64))
}
#guard !passes bytePair.typed [256]
#guard passes bytePair.typed [258]

-- A nonzero literal in the outer division cannot hide the inner check.
typed_kernel secondByte (L : RegionName) (n : Nat) := triton (L : *i64) {
  first, x = 1, tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(L, (7 // x.to(tl.int64)) // 2)
}
#guard !passes secondByte.typed [256]
#guard passes secondByte.typed [258]

-- Equal values survive a runtime join. A repeated test can also select
-- the nonzero arm even if the earlier value was zero.
typed_kernel sameByte (L : RegionName) (n : Nat) := triton (L : *i64) {
  x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(L, 7 // x.to(tl.int64))
}
#guard !passes sameByte.typed [256]
#guard passes sameByte.typed [254]

typed_kernel changedByte (L : RegionName) (n : Nat) := triton (L : *i64) {
  x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(2, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(L, 7 // x.to(tl.int64))
}
#guard passes changedByte.typed [256]

typed_kernel repeatedByte (L : RegionName) (n : Nat) := triton (L : *i64) {
  x = tl.cast(2, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(L, 7 // x.to(tl.int64))
}
#guard !passes repeatedByte.typed [256]
#guard passes repeatedByte.typed [254]

-- The false arm has its own value.
typed_kernel repeatedElse (L : RegionName) (n : Nat) := triton (L : *i64) {
  if tl.program_id(0) > 0:
      x = tl.cast(2, tl.int8)
  else:
      x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(L, 1)
  else:
      tl.store(L, 7 % x.to(tl.int64))
}
#guard !passes repeatedElse.typed [256]
#guard passes repeatedElse.typed [2]

-- A later write to flag does not invalidate the earlier pair.
typed_kernel sameFlag (L : RegionName) (n : Nat) := triton (L : *i64) {
  flag = tl.program_id(0) > 0
  x = tl.cast(2, tl.int8)
  if flag:
      x = tl.cast(n, tl.int8)
  if flag:
      tl.store(L, tl.cdiv(7, x.to(tl.int64)))
  flag = tl.program_id(1) > 0
  if flag:
      tl.store(L + 1, 1)
}
#guard !passes sameFlag.typed [256]
#guard passes sameFlag.typed [2]

-- Neither a new value of the flag nor a different axis repeats the test.
typed_kernel newFlag (L : RegionName) (n : Nat) := triton (L : *i64) {
  flag = tl.program_id(0) > 0
  x = tl.cast(2, tl.int8)
  if flag:
      x = tl.cast(n, tl.int8)
  flag = tl.program_id(1) > 0
  if flag:
      tl.store(L, 7 // x.to(tl.int64))
}
#guard passes newFlag.typed [256]

typed_kernel otherAxis (L : RegionName) (n : Nat) := triton (L : *i64) {
  x = tl.cast(2, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(n, tl.int8)
  if tl.program_id(1) > 0:
      tl.store(L, 7 // x.to(tl.int64))
}
#guard passes otherAxis.typed [256]

-- A fresh load can see a different value.
typed_kernel freshLoad (L : RegionName) (n : Nat) := triton (L : *i64) {
  x = tl.cast(2, tl.int8)
  if tl.load(L) > 0:
      x = tl.cast(n, tl.int8)
  tl.store(L, 0)
  if tl.load(L) > 0:
      tl.store(L + 1, 7 // x.to(tl.int64))
}
#guard passes freshLoad.typed [256]

-- Leaving the second arm restores the ordinary join.
typed_kernel afterRepeat (L : RegionName) (n : Nat) := triton (L : *i64) {
  x = tl.cast(2, tl.int8)
  if tl.program_id(0) > 0:
      x = tl.cast(n, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(L, 1)
  tl.store(L + 1, 7 // x.to(tl.int64))
}
#guard passes afterRepeat.typed [256]

-- At n = 256 the arms agree only after specialization and narrowing.
-- Otherwise zero is only one possible value at the division.
typed_kernel specializedByte (L : RegionName) (n : Nat) := triton (L : *i64) {
  x = tl.cast(n, tl.int8)
  if tl.program_id(0) == 2:
      x = tl.cast(0, tl.int8)
  if tl.program_id(0) > 0:
      tl.store(L, 7 // x.to(tl.int64))
}
#guard !passes specializedByte.typed [256]
#guard passes specializedByte.typed [2]
#guard passes specializedByte.typed [254]

-- Check the width of the product and the sign of a tensor remainder.
typed_kernel doubleByte (L : RegionName) (n : Nat) := triton (L : *i64) {
  if tl.program_id(0) > 0:
      tl.store(L, 7 // (tl.cast(n, tl.int8) * 2))
}
#guard !passes doubleByte.typed [128]
#guard passes doubleByte.typed [129]

typed_kernel signedRemainder (L : RegionName) (n : Nat) := triton (L : *i64) {
  if tl.program_id(0) > 0:
      tl.store(L, 7 // (tl.cast(n, tl.int8) % 3 + 1))
}
#guard !passes signedRemainder.typed [252]
#guard passes signedRemainder.typed [251]

-- Triton rejects `n // m` for `m = 0`, which the number of iterations does not show.
/-- error: no data: the division in `n / m`, a number that Triton computes -/
#guard_msgs in
typed_kernel dividedCount (L : RegionName) (n m : Nat) := triton (L : *i64) {
  for q in tl.static_range(n // m):
    pass
  tl.store(L, 1)
}

/-- info: 'VeriTile.Tests.CheckedKernels.k5_ok' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms k5_ok

end

end VeriTile.Tests.CheckedKernels
