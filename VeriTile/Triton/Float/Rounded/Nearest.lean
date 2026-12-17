import Mathlib

/-! Round-to-nearest, ties-to-even, to `p` significant bits on the real numbers.
The exponent is unbounded here; overflow is added where the rounding is used. -/
namespace VeriTile.Bench.Nearest
noncomputable section

/-- Nearest integer, ties to even. -/
def rne (t : ℝ) : ℤ :=
  if t - ⌊t⌋ < 1 / 2 then ⌊t⌋
  else if 1 / 2 < t - ⌊t⌋ then ⌊t⌋ + 1
  else if Even ⌊t⌋ then ⌊t⌋ else ⌊t⌋ + 1

theorem rne_spec (t : ℝ) :
    |(rne t : ℝ) - t| < 1 / 2 ∨ (|(rne t : ℝ) - t| = 1 / 2 ∧ Even (rne t)) := by
  have h0 := Int.floor_le t
  have h1 := Int.lt_floor_add_one t
  unfold rne
  split_ifs with a b c
  · left; rw [abs_lt]; constructor <;> linarith
  · left; push_cast; rw [abs_lt]; constructor <;> linarith
  · right
    have e : t - ⌊t⌋ = 1 / 2 := le_antisymm (not_lt.mp b) (not_lt.mp a)
    refine ⟨?_, c⟩
    rw [show ((⌊t⌋ : ℤ) : ℝ) - t = -(1 / 2) by linarith]; norm_num
  · right
    have e : t - ⌊t⌋ = 1 / 2 := le_antisymm (not_lt.mp b) (not_lt.mp a)
    refine ⟨?_, ?_⟩
    · push_cast; rw [show ((⌊t⌋ : ℤ) : ℝ) + 1 - t = 1 / 2 by linarith]; norm_num
    · exact Int.even_add_one.mpr c

theorem rne_abs_le (t : ℝ) : |(rne t : ℝ) - t| ≤ 1 / 2 := by
  rcases rne_spec t with h | h
  · exact h.le
  · exact h.1.le

/-- The specification determines the result. -/
theorem rne_unique (t : ℝ) (n : ℤ)
    (h : |(n : ℝ) - t| < 1 / 2 ∨ (|(n : ℝ) - t| = 1 / 2 ∧ Even n)) : rne t = n := by
  have s := rne_spec t
  have close : |((rne t : ℝ) - n)| ≤ 1 := by
    have a : |(rne t : ℝ) - t| ≤ 1 / 2 := rne_abs_le t
    have b : |(n : ℝ) - t| ≤ 1 / 2 := by rcases h with h | h; exact h.le; exact h.1.le
    rw [abs_le] at a b ⊢
    constructor <;> linarith [a.1, a.2, b.1, b.2]
  by_contra ne
  have one : |((rne t - n : ℤ) : ℝ)| = 1 := by
    have ge : (1 : ℤ) ≤ |rne t - n| := Int.one_le_abs (sub_ne_zero.mpr ne)
    have le : |rne t - n| ≤ 1 := by
      have : ((|rne t - n| : ℤ) : ℝ) ≤ 1 := by push_cast; exact close
      exact_mod_cast this
    have : |rne t - n| = 1 := le_antisymm le ge
    have : ((|rne t - n| : ℤ) : ℝ) = 1 := by rw [this]; norm_num
    simpa using this
  -- distance exactly one forces both to be ties on opposite sides, hence different parity
  have both : |(rne t : ℝ) - t| = 1 / 2 ∧ |(n : ℝ) - t| = 1 / 2 := by
    have a : |(rne t : ℝ) - t| ≤ 1 / 2 := rne_abs_le t
    have b : |(n : ℝ) - t| ≤ 1 / 2 := by rcases h with h | h; exact h.le; exact h.1.le
    have tri : (1 : ℝ) ≤ |(rne t : ℝ) - t| + |(n : ℝ) - t| := by
      have : |((rne t - n : ℤ) : ℝ)| ≤ |(rne t : ℝ) - t| + |(n : ℝ) - t| := by
        push_cast
        calc |(rne t : ℝ) - n| = |((rne t : ℝ) - t) - ((n : ℝ) - t)| := by ring_nf
          _ ≤ |(rne t : ℝ) - t| + |(n : ℝ) - t| := abs_sub _ _
      linarith
    constructor <;> linarith
  have e1 : Even (rne t) := by
    rcases s with s | s
    · exact absurd both.1 (ne_of_lt s)
    · exact s.2
  have e2 : Even n := by
    rcases h with h | h
    · exact absurd both.2 (ne_of_lt h)
    · exact h.2
  have : Even (rne t - n) := e1.sub e2
  have odd : ¬ Even (rne t - n) := by
    have : |rne t - n| = 1 := by
      have : ((|rne t - n| : ℤ) : ℝ) = 1 := by push_cast; simpa using one
      exact_mod_cast this
    intro ev
    obtain ⟨k, hk⟩ := ev
    rw [hk] at this
    rcases (abs_eq (by norm_num : (0 : ℤ) ≤ 1)).mp this with h | h <;> omega
  exact odd this

theorem rne_int (z : ℤ) : rne (z : ℝ) = z := rne_unique _ _ (Or.inl (by simp))

theorem rne_neg (t : ℝ) : rne (-t) = -rne t := by
  apply rne_unique
  rcases rne_spec t with h | h
  · left; push_cast; rw [show -(rne t : ℝ) - -t = -((rne t : ℝ) - t) by ring, abs_neg]; exact h
  · right; push_cast
    rw [show -(rne t : ℝ) - -t = -((rne t : ℝ) - t) by ring, abs_neg]
    exact ⟨h.1, h.2.neg⟩

theorem rne_mono {s t : ℝ} (h : s ≤ t) : rne s ≤ rne t := by
  by_contra lt
  have gt : rne t + 1 ≤ rne s := by omega
  have a := rne_abs_le s
  have b := rne_abs_le t
  rw [abs_le] at a b
  have gtR : (rne t : ℝ) + 1 ≤ rne s := by exact_mod_cast gt
  have st : s = t := by linarith [a.1, a.2, b.1, b.2]
  subst st
  omega

/-! ### `p` significant bits -/

/-- Exponent of the last kept bit of `x`. -/
def lastBit (p : ℕ) (x : ℝ) : ℤ := Int.log 2 |x| - ((p : ℤ) - 1)

/-- Round to nearest with `p` significant bits, ties to even. -/
def roundP (p : ℕ) (x : ℝ) : ℝ := rne (x / (2 : ℝ) ^ lastBit p x) * (2 : ℝ) ^ lastBit p x

theorem two_zpow_pos (k : ℤ) : (0 : ℝ) < (2 : ℝ) ^ k := zpow_pos (by norm_num) k

theorem log_lo {x : ℝ} (hx : x ≠ 0) : (2 : ℝ) ^ Int.log 2 |x| ≤ |x| := by
  have := Int.zpow_log_le_self (b := 2) (r := |x|) (by norm_num) (abs_pos.mpr hx)
  simpa using this

theorem log_hi (x : ℝ) : |x| < (2 : ℝ) ^ (Int.log 2 |x| + 1) := by
  have := Int.lt_zpow_succ_log_self (b := 2) (by norm_num) |x|
  simpa using this

@[simp] theorem roundP_zero (p : ℕ) : roundP p 0 = 0 := by
  simp [roundP]
  left
  have := rne_int 0
  simpa using this

theorem roundP_neg (p : ℕ) (x : ℝ) : roundP p (-x) = -roundP p x := by
  simp only [roundP, lastBit, abs_neg, neg_div, rne_neg]
  push_cast
  ring

/-- Half a unit in the last place. -/
theorem abs_roundP_sub_le_half (p : ℕ) (x : ℝ) :
    |roundP p x - x| ≤ (2 : ℝ) ^ lastBit p x / 2 := by
  have q := two_zpow_pos (lastBit p x)
  have h := rne_abs_le (x / (2 : ℝ) ^ lastBit p x)
  have e : roundP p x - x =
      ((rne (x / (2 : ℝ) ^ lastBit p x) : ℝ) - x / (2 : ℝ) ^ lastBit p x) * (2 : ℝ) ^ lastBit p x := by
    unfold roundP
    field_simp
  rw [e, abs_mul, abs_of_pos q]
  nlinarith

/-- Relative error at most `2^(-p)`. -/
theorem abs_roundP_sub_le (p : ℕ) (x : ℝ) :
    |roundP p x - x| ≤ (2 : ℝ) ^ (-(p : ℤ)) * |x| := by
  by_cases hx : x = 0
  · subst hx; simp
  have h := abs_roundP_sub_le_half p x
  have lo := log_lo hx
  have e : (2 : ℝ) ^ lastBit p x / 2 = (2 : ℝ) ^ (-(p : ℤ)) * (2 : ℝ) ^ Int.log 2 |x| := by
    unfold lastBit
    rw [show Int.log 2 |x| - ((p : ℤ) - 1) = Int.log 2 |x| + -(p : ℤ) + 1 by ring,
      zpow_add₀ (by norm_num), zpow_add₀ (by norm_num)]
    simp
    ring
  rw [e] at h
  exact h.trans (mul_le_mul_of_nonneg_left lo (two_zpow_pos _).le)

/-- If the scaled value is already an integer, rounding changes nothing. -/
theorem roundP_of_scaled_int (p : ℕ) (x : ℝ) (m : ℤ)
    (h : x / (2 : ℝ) ^ lastBit p x = m) : roundP p x = x := by
  have q := two_zpow_pos (lastBit p x)
  unfold roundP
  rw [h, rne_int, ← h]
  field_simp

theorem natpow_cast (n : ℕ) : (((2 : ℤ) ^ n : ℤ) : ℝ) = (2 : ℝ) ^ (n : ℤ) := by
  push_cast; rw [zpow_natCast]

/-- A value `z · 2^k` whose integer part `z` fits in `p` bits (or is exactly
`± 2^p`) is representable. -/
theorem roundP_of_int_mul {p : ℕ} (hp : 1 ≤ p) (z k : ℤ) (hz : |z| ≤ 2 ^ p) :
    roundP p ((z : ℝ) * (2 : ℝ) ^ k) = (z : ℝ) * (2 : ℝ) ^ k := by
  by_cases z0 : z = 0
  · subst z0; simp
  set x : ℝ := (z : ℝ) * (2 : ℝ) ^ k with hx
  have kpos := two_zpow_pos k
  have zR : (z : ℝ) ≠ 0 := by exact_mod_cast z0
  have xne : x ≠ 0 := mul_ne_zero zR kpos.ne'
  have absx : |x| = |(z : ℝ)| * (2 : ℝ) ^ k := by rw [hx, abs_mul, abs_of_pos kpos]
  have hzR : |(z : ℝ)| ≤ (2 : ℝ) ^ (p : ℤ) := by
    have : ((|z| : ℤ) : ℝ) ≤ (((2 : ℤ) ^ p : ℤ) : ℝ) := by exact_mod_cast hz
    rw [natpow_cast] at this
    simpa using this
  have lo := log_lo xne
  -- the exponent is at most p + k
  have ele : Int.log 2 |x| ≤ (p : ℤ) + k := by
    have : (2 : ℝ) ^ Int.log 2 |x| ≤ (2 : ℝ) ^ ((p : ℤ) + k) := by
      rw [zpow_add₀ (by norm_num)]
      exact lo.trans (by rw [absx]; exact mul_le_mul_of_nonneg_right hzR kpos.le)
    exact (zpow_le_zpow_iff_right₀ (by norm_num : (1 : ℝ) < 2)).mp this
  by_cases hk : lastBit p x ≤ k
  · -- enough room: the scaled value is z times a nonnegative power of two
    obtain ⟨n, hn⟩ := Int.eq_ofNat_of_zero_le (sub_nonneg.mpr hk)
    apply roundP_of_scaled_int p x (z * 2 ^ n)
    have : (2 : ℝ) ^ k = (2 : ℝ) ^ lastBit p x * (2 : ℝ) ^ (n : ℤ) := by
      rw [← zpow_add₀ (by norm_num), ← hn]; ring_nf
    have hxj : x = (z : ℝ) * ((2 : ℝ) ^ lastBit p x * (2 : ℝ) ^ n) := by
      rw [← zpow_natCast (2 : ℝ) n, ← this]
    rw [div_eq_iff (two_zpow_pos _).ne']
    push_cast
    linear_combination hxj
  · -- no room: then z = ± 2^p and one factor of two moves across
    have hk' : k < lastBit p x := not_le.mp hk
    have eeq : Int.log 2 |x| = (p : ℤ) + k := by unfold lastBit at hk'; omega
    have jeq : lastBit p x = k + 1 := by unfold lastBit; omega
    have zge : (2 : ℝ) ^ (p : ℤ) ≤ |(z : ℝ)| := by
      have h1 : (2 : ℝ) ^ ((p : ℤ) + k) ≤ |(z : ℝ)| * (2 : ℝ) ^ k := by
        rw [← eeq, ← absx]; exact lo
      rw [zpow_add₀ (by norm_num)] at h1
      exact le_of_mul_le_mul_right h1 kpos
    have zabs : |z| = 2 ^ p := by
      apply le_antisymm hz
      have : (((2 : ℤ) ^ p : ℤ) : ℝ) ≤ ((|z| : ℤ) : ℝ) := by
        rw [natpow_cast]; simpa using zge
      exact_mod_cast this
    obtain ⟨n, rfl⟩ : ∃ n, p = n + 1 := ⟨p - 1, by omega⟩
    have two : z = 2 * (z / 2) := by
      rcases abs_eq (by positivity : (0 : ℤ) ≤ 2 ^ (n + 1)) |>.mp zabs with h | h
      · rw [h, pow_succ]; omega
      · rw [h, pow_succ]; omega
    apply roundP_of_scaled_int _ x (z / 2)
    rw [jeq, hx, zpow_add₀ (by norm_num)]
    have : (z : ℝ) = 2 * ((z / 2 : ℤ) : ℝ) := by exact_mod_cast two
    rw [this]
    field_simp

theorem roundP_zpow {p : ℕ} (hp : 1 ≤ p) (k : ℤ) : roundP p ((2 : ℝ) ^ k) = (2 : ℝ) ^ k := by
  have := roundP_of_int_mul hp 1 k (by
    rw [abs_one]; exact one_le_pow₀ (by norm_num))
  simpa using this

/-- The scaled value lies strictly inside `(-2^p, 2^p)`. -/
theorem scaled_lt {p : ℕ} (x : ℝ) : |x / (2 : ℝ) ^ lastBit p x| < (2 : ℝ) ^ (p : ℤ) := by
  have q := two_zpow_pos (lastBit p x)
  rw [abs_div, abs_of_pos q, div_lt_iff₀ q, ← zpow_add₀ (by norm_num)]
  have : (p : ℤ) + lastBit p x = Int.log 2 |x| + 1 := by unfold lastBit; ring
  rw [this]
  exact log_hi x

theorem roundP_idem {p : ℕ} (hp : 1 ≤ p) (x : ℝ) : roundP p (roundP p x) = roundP p x := by
  have s := abs_lt.mp (scaled_lt (p := p) x)
  have up : rne (x / (2 : ℝ) ^ lastBit p x) ≤ 2 ^ p := by
    have := rne_mono s.2.le
    rwa [← natpow_cast, rne_int] at this
  have dn : -(2 ^ p : ℤ) ≤ rne (x / (2 : ℝ) ^ lastBit p x) := by
    have := rne_mono s.1.le
    rwa [← natpow_cast, ← Int.cast_neg, rne_int] at this
  exact roundP_of_int_mul hp _ _ (abs_le.mpr ⟨dn, up⟩)

/-- A positive value rounds into its own binade, endpoints included. -/
theorem roundP_binade {p : ℕ} (hp : 1 ≤ p) {x : ℝ} (hx : 0 < x) :
    (2 : ℝ) ^ Int.log 2 |x| ≤ roundP p x ∧ roundP p x ≤ (2 : ℝ) ^ (Int.log 2 |x| + 1) := by
  have q := two_zpow_pos (lastBit p x)
  obtain ⟨n, rfl⟩ : ∃ n, p = n + 1 := ⟨p - 1, by omega⟩
  have lo := log_lo hx.ne'
  have hi := log_hi x
  rw [abs_of_pos hx] at lo hi ⊢
  have e1 : (2 : ℝ) ^ Int.log 2 x = (2 : ℝ) ^ (n : ℤ) * (2 : ℝ) ^ lastBit (n + 1) x := by
    rw [← zpow_add₀ (by norm_num)]; congr 1; unfold lastBit; rw [abs_of_pos hx]; push_cast; ring
  have e2 : (2 : ℝ) ^ (Int.log 2 x + 1) = (2 : ℝ) ^ ((n + 1 : ℕ) : ℤ) * (2 : ℝ) ^ lastBit (n + 1) x := by
    rw [← zpow_add₀ (by norm_num)]; congr 1; unfold lastBit; rw [abs_of_pos hx]; push_cast; ring
  have s1 : (2 : ℝ) ^ (n : ℤ) ≤ x / (2 : ℝ) ^ lastBit (n + 1) x := by
    rw [le_div_iff₀ q, ← e1]; exact lo
  have s2 : x / (2 : ℝ) ^ lastBit (n + 1) x ≤ (2 : ℝ) ^ ((n + 1 : ℕ) : ℤ) := by
    rw [div_le_iff₀ q, ← e2]; exact hi.le
  have r1 := rne_mono s1
  have r2 := rne_mono s2
  rw [← natpow_cast, rne_int] at r1 r2
  have r1' : (2 : ℝ) ^ (n : ℤ) ≤ (rne (x / (2 : ℝ) ^ lastBit (n + 1) x) : ℝ) := by
    rw [← natpow_cast]; exact_mod_cast r1
  have r2' : (rne (x / (2 : ℝ) ^ lastBit (n + 1) x) : ℝ) ≤ (2 : ℝ) ^ ((n + 1 : ℕ) : ℤ) := by
    rw [← natpow_cast]; exact_mod_cast r2
  unfold roundP
  rw [e1, e2]
  exact ⟨mul_le_mul_of_nonneg_right r1' q.le, mul_le_mul_of_nonneg_right r2' q.le⟩

theorem roundP_pos {p : ℕ} (hp : 1 ≤ p) {x : ℝ} (hx : 0 < x) : 0 < roundP p x :=
  (two_zpow_pos _).trans_le (roundP_binade hp hx).1

theorem roundP_mono_pos {p : ℕ} (hp : 1 ≤ p) {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) :
    roundP p x ≤ roundP p y := by
  have hy : 0 < y := hx.trans_le hxy
  have le : Int.log 2 |x| ≤ Int.log 2 |y| := by
    rw [abs_of_pos hx, abs_of_pos hy]; exact Int.log_mono_right hx hxy
  rcases le.eq_or_lt with e | lt
  · have j : lastBit p x = lastBit p y := by unfold lastBit; rw [e]
    have q := two_zpow_pos (lastBit p y)
    unfold roundP
    rw [j]
    have : rne (x / (2 : ℝ) ^ lastBit p y) ≤ rne (y / (2 : ℝ) ^ lastBit p y) :=
      rne_mono (div_le_div_of_nonneg_right hxy q.le)
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast this) q.le
  · calc roundP p x ≤ (2 : ℝ) ^ (Int.log 2 |x| + 1) := (roundP_binade hp hx).2
      _ ≤ (2 : ℝ) ^ Int.log 2 |y| := zpow_le_zpow_right₀ (by norm_num) (by omega)
      _ ≤ roundP p y := (roundP_binade hp hy).1

theorem roundP_mono {p : ℕ} (hp : 1 ≤ p) {x y : ℝ} (hxy : x ≤ y) : roundP p x ≤ roundP p y := by
  rcases lt_trichotomy 0 x with hx | hx | hx
  · exact roundP_mono_pos hp hx hxy
  · subst hx
    rcases hxy.eq_or_lt with e | lt
    · rw [← e]
    · rw [roundP_zero]; exact (roundP_pos hp lt).le
  · have nx : roundP p x < 0 := by
      have := roundP_pos hp (neg_pos.mpr hx); rw [roundP_neg] at this; linarith
    rcases lt_trichotomy 0 y with hy | hy | hy
    · exact nx.le.trans (roundP_pos hp hy).le
    · subst hy; rw [roundP_zero]; exact nx.le
    · have := roundP_mono_pos hp (neg_pos.mpr hy) (neg_le_neg hxy)
      rw [roundP_neg, roundP_neg] at this
      linarith

/-- Rounding at most doubles the magnitude. -/
theorem abs_roundP_le {p : ℕ} (x : ℝ) : |roundP p x| ≤ 2 * |x| := by
  have h := abs_roundP_sub_le p x
  have one : (2 : ℝ) ^ (-(p : ℤ)) ≤ 1 := zpow_le_one_of_nonpos₀ (by norm_num) (by omega)
  have : |roundP p x| ≤ |roundP p x - x| + |x| := by
    calc |roundP p x| = |(roundP p x - x) + x| := by ring_nf
      _ ≤ _ := abs_add_le _ _
  nlinarith [abs_nonneg x]

theorem log_unit {x : ℝ} (h1 : 1 ≤ x) (h2 : x < 2) : Int.log 2 |x| = 0 := by
  have pos : 0 < x := by linarith
  rw [abs_of_pos pos]
  have lo : (0 : ℤ) ≤ Int.log 2 x := by
    rw [← Int.zpow_le_iff_le_log (by norm_num) pos]; simpa using h1
  have hi : Int.log 2 x < 1 := by
    rw [← Int.lt_zpow_iff_log_lt (by norm_num) pos]; simpa using h2
  omega

/-- Rounding a value in `[1, 2)`: scale by `2^(p-1)`, round to an integer. -/
theorem roundP_unit {p : ℕ} (hp : 1 ≤ p) {x : ℝ} (h1 : 1 ≤ x) (h2 : x < 2) (m : ℤ)
    (hm : rne (x * (2 : ℝ) ^ (p - 1 : ℕ)) = m) :
    roundP p x = (m : ℝ) / (2 : ℝ) ^ (p - 1 : ℕ) := by
  have j : lastBit p x = -((p - 1 : ℕ) : ℤ) := by
    unfold lastBit; rw [log_unit h1 h2]; omega
  unfold roundP
  rw [j, zpow_neg, zpow_natCast, div_inv_eq_mul, hm]
  rfl

/-! ### Gradual underflow

Below the smallest normal magnitude the spacing of representable values stops
shrinking: the last kept bit never goes below exponent `jmin`. -/

/-- Exponent of the last kept bit, never below `jmin`. -/
def lastBitQ (p : ℕ) (jmin : ℤ) (x : ℝ) : ℤ := max (lastBit p x) jmin

/-- Round to nearest with `p` significant bits and gradual underflow. -/
def roundQ (p : ℕ) (jmin : ℤ) (x : ℝ) : ℝ :=
  rne (x / (2 : ℝ) ^ lastBitQ p jmin x) * (2 : ℝ) ^ lastBitQ p jmin x

theorem roundQ_eq_roundP {p : ℕ} {jmin : ℤ} {x : ℝ} (h : jmin ≤ lastBit p x) :
    roundQ p jmin x = roundP p x := by
  unfold roundQ roundP lastBitQ; rw [max_eq_left h]

theorem roundQ_neg (p : ℕ) (jmin : ℤ) (x : ℝ) : roundQ p jmin (-x) = -roundQ p jmin x := by
  simp only [roundQ, lastBitQ, lastBit, abs_neg, neg_div, rne_neg]
  push_cast
  ring

theorem roundQ_of_scaled_int (p : ℕ) (jmin : ℤ) (x : ℝ) (m : ℤ)
    (h : x / (2 : ℝ) ^ lastBitQ p jmin x = m) : roundQ p jmin x = x := by
  have q := two_zpow_pos (lastBitQ p jmin x)
  unfold roundQ
  rw [h, rne_int, ← h]
  field_simp

/-- Error: the usual relative bound, or half the subnormal spacing. -/
theorem abs_roundQ_sub_le (p : ℕ) (jmin : ℤ) (x : ℝ) :
    |roundQ p jmin x - x| ≤ (2 : ℝ) ^ (-(p : ℤ)) * |x| + (2 : ℝ) ^ jmin / 2 := by
  have q := two_zpow_pos (lastBitQ p jmin x)
  have h := rne_abs_le (x / (2 : ℝ) ^ lastBitQ p jmin x)
  have e : roundQ p jmin x - x =
      ((rne (x / (2 : ℝ) ^ lastBitQ p jmin x) : ℝ) - x / (2 : ℝ) ^ lastBitQ p jmin x) *
        (2 : ℝ) ^ lastBitQ p jmin x := by
    unfold roundQ; field_simp
  have half : |roundQ p jmin x - x| ≤ (2 : ℝ) ^ lastBitQ p jmin x / 2 := by
    rw [e, abs_mul, abs_of_pos q]; nlinarith
  have n1 : 0 ≤ (2 : ℝ) ^ (-(p : ℤ)) * |x| := mul_nonneg (two_zpow_pos _).le (abs_nonneg x)
  have n2 : 0 ≤ (2 : ℝ) ^ jmin / 2 := by have := two_zpow_pos jmin; positivity
  rcases le_total jmin (lastBit p x) with c | c
  · have r := abs_roundP_sub_le p x
    rw [roundQ_eq_roundP c]; linarith
  · have : lastBitQ p jmin x = jmin := max_eq_right c
    rw [this] at half; linarith

/-- A value `z · 2^k` with `|z| ≤ 2^p` and `k` not below the subnormal spacing is representable. -/
theorem roundQ_of_int_mul {p : ℕ} (hp : 1 ≤ p) (jmin : ℤ) (z k : ℤ) (hz : |z| ≤ 2 ^ p)
    (hk : jmin ≤ k) : roundQ p jmin ((z : ℝ) * (2 : ℝ) ^ k) = (z : ℝ) * (2 : ℝ) ^ k := by
  rcases le_total jmin (lastBit p ((z : ℝ) * (2 : ℝ) ^ k)) with c | c
  · rw [roundQ_eq_roundP c]; exact roundP_of_int_mul hp z k hz
  · obtain ⟨n, hn⟩ := Int.eq_ofNat_of_zero_le (sub_nonneg.mpr hk)
    apply roundQ_of_scaled_int p jmin _ (z * 2 ^ n)
    have j : lastBitQ p jmin ((z : ℝ) * (2 : ℝ) ^ k) = jmin := max_eq_right c
    have e : (2 : ℝ) ^ k = (2 : ℝ) ^ jmin * (2 : ℝ) ^ n := by
      rw [← zpow_natCast (2 : ℝ) n, ← zpow_add₀ (by norm_num), ← hn]; ring_nf
    rw [j, div_eq_iff (two_zpow_pos _).ne', e]
    push_cast
    ring

/-- The result of rounding is `m · 2^j` with `|m| ≤ 2^p` and `j ≥ jmin`. -/
theorem roundQ_form {p : ℕ} (jmin : ℤ) (x : ℝ) :
    ∃ m : ℤ, |m| ≤ 2 ^ p ∧ roundQ p jmin x = (m : ℝ) * (2 : ℝ) ^ lastBitQ p jmin x := by
  refine ⟨rne (x / (2 : ℝ) ^ lastBitQ p jmin x), ?_, rfl⟩
  have q := two_zpow_pos (lastBitQ p jmin x)
  have q0 := two_zpow_pos (lastBit p x)
  have ge : (2 : ℝ) ^ lastBit p x ≤ (2 : ℝ) ^ lastBitQ p jmin x :=
    zpow_le_zpow_right₀ (by norm_num) (le_max_left _ _)
  have s0 := scaled_lt (p := p) x
  have s : |x / (2 : ℝ) ^ lastBitQ p jmin x| < (2 : ℝ) ^ (p : ℤ) := by
    rw [abs_div, abs_of_pos q]
    rw [abs_div, abs_of_pos q0] at s0
    exact lt_of_le_of_lt (div_le_div_of_nonneg_left (abs_nonneg x) q0 ge) s0
  have s' := abs_lt.mp s
  have up : rne (x / (2 : ℝ) ^ lastBitQ p jmin x) ≤ 2 ^ p := by
    have := rne_mono s'.2.le
    rwa [← natpow_cast, rne_int] at this
  have dn : -(2 ^ p : ℤ) ≤ rne (x / (2 : ℝ) ^ lastBitQ p jmin x) := by
    have := rne_mono s'.1.le
    rwa [← natpow_cast, ← Int.cast_neg, rne_int] at this
  exact abs_le.mpr ⟨dn, up⟩

/-- Rounding to `p'` bits gives a value representable with `p ≥ p'` bits and a
finer (or equal) subnormal spacing. In particular rounding is idempotent. -/
theorem roundQ_coarse {p p' : ℕ} (hp : 1 ≤ p) (hpp : p' ≤ p) {jmin jmin' : ℤ} (hj : jmin ≤ jmin')
    (x : ℝ) : roundQ p jmin (roundQ p' jmin' x) = roundQ p' jmin' x := by
  obtain ⟨m, hm, e⟩ := roundQ_form (p := p') jmin' x
  rw [e]
  exact roundQ_of_int_mul hp jmin m _ (hm.trans (pow_le_pow_right₀ (by norm_num) hpp))
    (hj.trans (le_max_right _ _))

theorem roundQ_idem {p : ℕ} (hp : 1 ≤ p) (jmin : ℤ) (x : ℝ) :
    roundQ p jmin (roundQ p jmin x) = roundQ p jmin x :=
  roundQ_coarse hp le_rfl le_rfl x

theorem roundQ_nonneg {p : ℕ} (jmin : ℤ) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ roundQ p jmin x := by
  have q := two_zpow_pos (lastBitQ p jmin x)
  have : rne 0 ≤ rne (x / (2 : ℝ) ^ lastBitQ p jmin x) := rne_mono (div_nonneg hx q.le)
  have z : rne (0 : ℝ) = 0 := by simpa using rne_int 0
  rw [z] at this
  exact mul_nonneg (by exact_mod_cast this) q.le

theorem roundQ_mono_pos {p : ℕ} (hp : 1 ≤ p) (jmin : ℤ) {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) :
    roundQ p jmin x ≤ roundQ p jmin y := by
  have hy : 0 < y := hx.trans_le hxy
  have lg : Int.log 2 |x| ≤ Int.log 2 |y| := by
    rw [abs_of_pos hx, abs_of_pos hy]; exact Int.log_mono_right hx hxy
  have jl : lastBitQ p jmin x ≤ lastBitQ p jmin y := by
    unfold lastBitQ lastBit; exact max_le_max (by omega) le_rfl
  rcases jl.eq_or_lt with e | lt
  · have q := two_zpow_pos (lastBitQ p jmin y)
    unfold roundQ
    rw [e]
    have : rne (x / (2 : ℝ) ^ lastBitQ p jmin y) ≤ rne (y / (2 : ℝ) ^ lastBitQ p jmin y) :=
      rne_mono (div_le_div_of_nonneg_right hxy q.le)
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast this) q.le
  · -- the spacing grows: y is normal, in a strictly higher binade
    have ynorm : jmin < lastBit p y := by
      unfold lastBitQ at lt
      rcases le_total (lastBit p y) jmin with c | c
      · rw [max_eq_right c] at lt; exact absurd lt (not_lt.mpr (le_max_right _ _))
      · rcases c.eq_or_lt with c | c
        · rw [← c, max_self] at lt; exact absurd lt (not_lt.mpr (le_max_right _ _))
        · exact c
    have yeq : roundQ p jmin y = roundP p y := roundQ_eq_roundP ynorm.le
    have loglt : Int.log 2 |x| < Int.log 2 |y| := by
      by_contra h
      have : Int.log 2 |x| = Int.log 2 |y| := le_antisymm lg (not_lt.mp h)
      unfold lastBitQ lastBit at lt; rw [this] at lt; exact lt_irrefl _ lt
    -- 2^(log y) is an integer multiple of the spacing at x
    have room : lastBitQ p jmin x ≤ Int.log 2 |y| := by
      unfold lastBitQ lastBit at *; omega
    obtain ⟨n, hn⟩ := Int.eq_ofNat_of_zero_le (sub_nonneg.mpr room)
    have q := two_zpow_pos (lastBitQ p jmin x)
    have pw : (2 : ℝ) ^ Int.log 2 |y| = ((2 ^ n : ℤ) : ℝ) * (2 : ℝ) ^ lastBitQ p jmin x := by
      rw [natpow_cast, ← zpow_add₀ (by norm_num), ← hn]; ring_nf
    have xle : x ≤ (2 : ℝ) ^ Int.log 2 |y| := by
      have h1 := log_hi x
      have lx : Int.log 2 |x| = Int.log 2 x := by rw [abs_of_pos hx]
      rw [abs_of_pos hx] at h1
      exact h1.le.trans (zpow_le_zpow_right₀ (by norm_num) (by omega))
    have sc : x / (2 : ℝ) ^ lastBitQ p jmin x ≤ ((2 ^ n : ℤ) : ℝ) := by
      rw [div_le_iff₀ q, ← pw]; exact xle
    have r := rne_mono sc
    rw [rne_int] at r
    have rx : roundQ p jmin x ≤ (2 : ℝ) ^ Int.log 2 |y| := by
      rw [pw]; unfold roundQ
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast r) q.le
    rw [yeq]
    exact rx.trans (roundP_binade hp hy).1

theorem roundQ_mono {p : ℕ} (hp : 1 ≤ p) (jmin : ℤ) {x y : ℝ} (hxy : x ≤ y) :
    roundQ p jmin x ≤ roundQ p jmin y := by
  rcases lt_or_ge 0 x with hx | hx
  · exact roundQ_mono_pos hp jmin hx hxy
  · have nx : roundQ p jmin x ≤ 0 := by
      have := roundQ_nonneg (p := p) jmin (neg_nonneg.mpr hx)
      rw [roundQ_neg] at this; linarith
    rcases le_or_gt 0 y with hy | hy
    · exact nx.trans (roundQ_nonneg jmin hy)
    · have hx' : x < 0 := lt_of_le_of_lt hxy hy
      have := roundQ_mono_pos hp jmin (neg_pos.mpr hy) (neg_le_neg hxy)
      rw [roundQ_neg, roundQ_neg] at this
      linarith

end
end VeriTile.Bench.Nearest
