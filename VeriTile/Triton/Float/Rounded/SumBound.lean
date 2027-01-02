import VeriTile.Triton.Float.Rounded.SumRewrite

/-! Under an input bound no partial sum overflows, for any rounding that
satisfies the axioms: every sum tree over at most `N` bounded representable
leaves has a finite representable value. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural FP.Guarded FP.ScalarArithmetic
open VeriTile.Triton.FP.ScalarReduction VeriTile.Triton.FP.Equational VeriTile.Triton.FP.ReductionSchedule
noncomputable section

set_option maxRecDepth 4096

/-- The fp32 computation slot: unit roundoff, absolute allowance, safe magnitude. -/
abbrev u32 : ℝ := roundoff (some .fp32) .real
abbrev t32 : ℝ := tiny (some .fp32) .real
abbrev s32 : ℝ := safeMax (some .fp32) .real

theorem u32_pos : 0 < u32 := zpow_pos (by norm_num) _
theorem t32_pos : 0 < t32 := zpow_pos (by norm_num) _
theorem s32_pos : 0 < s32 := zpow_pos (by norm_num) _

variable (r : Rounding)

alias round_zero := VeriTile.Bench.RoundedExt.Rounding.round_none_zero

/-- One fp32 addition of finite values that does not overflow. -/
theorem add_step (dots) (a b : ℝ) (h : |a + b| ≤ s32) :
    ∃ y, y ∈ r.grid (some .fp32) .real ∧
      add (algebraOf r dots) (.fin a) (.fin b) = .fin y ∧ |y - (a + b)| ≤ u32 * |a + b| + t32 := by
  obtain ⟨y, hy⟩ := r.finite none (some .fp32) .real (a + b) h
  refine ⟨y, r.into _ _ _ _ _ hy, ?_, ?_⟩
  · simpa [add, algebraOf, Rounding.apply, binaryExact, Ext.add] using hy
  · simpa [slack] using r.near none (some .fp32) .real (a + b) y hy

/-- Adding a representable value to zero returns it unchanged. -/
theorem add_zero_left (dots) (b : ℝ) (hb : b ∈ r.grid (some .fp32) .real) :
    add (algebraOf r dots) (.fin 0) (.fin b) = .fin b := by
  simpa [add, algebraOf, Rounding.apply, binaryExact, Ext.add] using r.exactOn _ _ b hb

theorem add_zero_right (dots) (a : ℝ) (ha : a ∈ r.grid (some .fp32) .real) :
    add (algebraOf r dots) (.fin a) (.fin 0) = .fin a := by
  simpa [add, algebraOf, Rounding.apply, binaryExact, Ext.add] using r.exactOn _ _ a ha

theorem zero_value (dots) : zero (algebraOf r dots) = .fin 0 := by
  simpa [zero, algebraOf] using round_zero r (some .fp32) .real

/-- Every sum tree over at most `N` leaves, each a representable value of
magnitude at most `K`, has a finite representable value. The hypothesis says
the worst-case accumulated bound stays below the overflow threshold. -/
theorem tree_finite (dots) {n : Nat} (xs : Fin n → Ext) (a : Fin n → ℝ) (K : ℝ) (N : ℕ)
    (hxs : ∀ i, xs i = .fin (a i)) (hgrid : ∀ i, a i ∈ r.grid (some .fp32) .real)
    (hK : ∀ i, |a i| ≤ K) (tK : t32 ≤ K)
    (room : (1 + u32) ^ N * (2 * N) * K ≤ s32) (t : ReductionTree n)
    (ht : (lanes t).length ≤ N) :
    ∃ y, y ∈ r.grid (some .fp32) .real ∧
      value (algebraOf r dots) xs (zero (algebraOf r dots)) t = .fin y ∧
      ((lanes t).length = 0 → y = 0) ∧
      (1 ≤ (lanes t).length → |y| + K ≤ (1 + u32) ^ (lanes t).length * (2 * (lanes t).length) * K) := by
  have c1 : (1 : ℝ) ≤ 1 + u32 := by linarith [u32_pos]
  have Kpos : 0 < K := t32_pos.trans_le tK
  -- the bound is monotone in the number of leaves
  have mono : ∀ m : ℕ, m ≤ N → (1 + u32) ^ m * (2 * m) * K ≤ (1 + u32) ^ N * (2 * N) * K := by
    intro m hm
    have p : (1 + u32) ^ m ≤ (1 + u32) ^ N := pow_le_pow_right₀ c1 hm
    have q : (m : ℝ) ≤ N := by exact_mod_cast hm
    have p0 : 0 ≤ (1 + u32) ^ m := by positivity
    have : (1 + u32) ^ m * (2 * m) ≤ (1 + u32) ^ N * (2 * N) :=
      mul_le_mul p (by linarith) (by positivity) (by positivity)
    exact mul_le_mul_of_nonneg_right this Kpos.le
  induction t with
  | input i =>
    refine ⟨a i, hgrid i, by simp [value, hxs], by simp [lanes], ?_⟩
    intro _
    simp only [lanes, List.length_singleton, pow_one, Nat.cast_one, _root_.mul_one]
    nlinarith [hK i, u32_pos]
  | zero =>
    exact ⟨0, by simpa using r.into _ _ _ _ _ (round_zero r (some .fp32) .real),
      by simp [value, zero_value], fun _ => rfl, by simp [lanes]⟩
  | add l rt ihl ihr =>
    have len : (lanes (ReductionTree.add l rt)).length = (lanes l).length + (lanes rt).length := by
      simp [lanes]
    obtain ⟨yl, gl, vl, zl, bl⟩ := ihl (by omega)
    obtain ⟨yr, gr, vr, zr, br⟩ := ihr (by omega)
    rcases Nat.eq_zero_or_pos (lanes l).length with l0 | lpos
    · -- left side is a sum of zeros
      have := zl l0; subst this
      refine ⟨yr, gr, ?_, ?_, ?_⟩
      · simp only [value, vl, vr]; exact add_zero_left r dots yr gr
      · intro h; exact zr (by omega)
      · intro h; rw [len, l0, Nat.zero_add]; exact br (by omega)
    rcases Nat.eq_zero_or_pos (lanes rt).length with r0 | rpos
    · have := zr r0; subst this
      refine ⟨yl, gl, ?_, ?_, ?_⟩
      · simp only [value, vl, vr]; exact add_zero_right r dots yl gl
      · intro h; exact zl (by omega)
      · intro h; rw [len, r0, Nat.add_zero]; exact bl (by omega)
    -- both sides contain inputs: one genuine addition
    have bl' := bl lpos
    have br' := br rpos
    set ml := (lanes l).length
    set mr := (lanes rt).length
    set A := (1 + u32) ^ ml * (2 * ml) * K
    set Bv := (1 + u32) ^ mr * (2 * mr) * K
    have big : (1 + u32) * (A + Bv) ≤ (1 + u32) ^ (ml + mr) * (2 * ((ml + mr : ℕ) : ℝ)) * K := by
      have e1 : (1 + u32) * (1 + u32) ^ ml ≤ (1 + u32) ^ (ml + mr) := by
        rw [← pow_succ']; exact pow_le_pow_right₀ c1 (by omega)
      have e2 : (1 + u32) * (1 + u32) ^ mr ≤ (1 + u32) ^ (ml + mr) := by
        rw [← pow_succ']; exact pow_le_pow_right₀ c1 (by omega)
      have nl : (0 : ℝ) ≤ 2 * ml * K := by positivity
      have nr : (0 : ℝ) ≤ 2 * mr * K := by positivity
      have h1 := mul_le_mul_of_nonneg_right e1 nl
      have h2 := mul_le_mul_of_nonneg_right e2 nr
      push_cast
      simp only [A, Bv]
      nlinarith
    have sabs : |yl + yr| ≤ A + Bv - 2 * K := by
      have := abs_add_le yl yr; linarith
    have fits : |yl + yr| ≤ s32 := by
      have top := mono (ml + mr) (by omega)
      have : A + Bv ≤ (1 + u32) * (A + Bv) := by
        have : 0 ≤ A + Bv := by positivity
        nlinarith [u32_pos]
      linarith [big, room]
    obtain ⟨y, gy, vy, ey⟩ := add_step r dots yl yr fits
    refine ⟨y, gy, by simp only [value, vl, vr]; exact vy, by intro h; omega, ?_⟩
    intro _
    rw [len]
    have tri : |y| ≤ |y - (yl + yr)| + |yl + yr| := by
      calc |y| = |(y - (yl + yr)) + (yl + yr)| := by ring_nf
        _ ≤ _ := abs_add_le _ _
    have nn : 0 ≤ |yl + yr| := abs_nonneg _
    nlinarith [u32_pos, t32_pos]

omit r in
/-- A rearrangement keeps the number of input leaves, and every operand it
touches has no more input leaves than the tree being rearranged. -/
theorem rewrite_lanes {n : Nat} {a b : ReductionTree n} (p : Rewrite a b) :
    (lanes a).length = (lanes b).length ∧
      ∀ t ∈ p.operands, (lanes t).length ≤ (lanes a).length := by
  induction p with
  | refl => exact ⟨rfl, by simp [Rewrite.operands]⟩
  | commute a b =>
    refine ⟨by simp [lanes, Nat.add_comm], ?_⟩
    intro t ht
    simp only [Rewrite.operands, List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl <;> simp [lanes]
  | associate a b c =>
    refine ⟨by simp [lanes], ?_⟩
    intro t ht
    simp only [Rewrite.operands, List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl | rfl <;> simp [lanes] <;> omega
  | zeroRight a =>
    refine ⟨by simp [lanes], ?_⟩
    intro t ht
    simp only [Rewrite.operands, List.mem_cons, List.not_mem_nil, or_false] at ht
    subst ht; simp [lanes]
  | zeroLeft a =>
    refine ⟨by simp [lanes], ?_⟩
    intro t ht
    simp only [Rewrite.operands, List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl <;> simp [lanes]
  | congr p q ihp ihq =>
    refine ⟨by simp [lanes, ihp.1, ihq.1], ?_⟩
    intro t ht
    simp only [Rewrite.operands, List.mem_append] at ht
    rcases ht with ht | ht
    · have := ihp.2 t ht; simp [lanes]; omega
    · have := ihq.2 t ht; simp [lanes]; omega
  | symm p ih =>
    exact ⟨ih.1.symm, fun t ht => ih.1 ▸ ih.2 t ht⟩
  | trans p q ihp ihq =>
    refine ⟨ihp.1.trans ihq.1, ?_⟩
    intro t ht
    simp only [Rewrite.operands, List.mem_append] at ht
    rcases ht with ht | ht
    · exact ihp.2 t ht
    · exact ihp.1 ▸ ihq.2 t ht

/-! Numbers for the fp32 slot. -/
theorem u32_eq : u32 = (2 : ℝ) ^ (-(24 : ℤ)) := by simp [roundoff, format]
theorem t32_le_one : t32 ≤ 1 := by
  simp only [tiny, format]; exact zpow_le_one_of_nonpos₀ (by norm_num) (by norm_num)
theorem u32_le : u32 ≤ 1 / 2048 := by
  rw [u32_eq]
  calc (2 : ℝ) ^ (-(24 : ℤ)) ≤ (2 : ℝ) ^ (-(11 : ℤ)) := zpow_le_zpow_right₀ (by norm_num) (by norm_num)
    _ = 1 / 2048 := by norm_num
theorem s32_eq : s32 = (2 : ℝ) ^ (127 : ℕ) := by
  simp only [safeMax, format]; norm_cast

/-- 2048 consecutive roundings inflate a bound by less than a factor of three. -/
theorem growth_le : (1 + u32) ^ (2048 : ℕ) ≤ 3 := by
  have h1 : 1 + u32 ≤ Real.exp u32 := by linarith [Real.add_one_le_exp u32]
  have h0 : (0 : ℝ) ≤ 1 + u32 := by linarith [u32_pos]
  have h3 : Real.exp u32 ^ (2048 : ℕ) = Real.exp (((2048 : ℕ) : ℝ) * u32) :=
    (Real.exp_natCast_mul 2048 u32).symm
  have h4 : Real.exp (((2048 : ℕ) : ℝ) * u32) ≤ Real.exp 1 := by
    apply Real.exp_le_exp.mpr
    have := u32_le
    push_cast
    linarith
  have h5 : Real.exp 1 ≤ 3 := (lt_trans Real.exp_one_lt_d9 (by norm_num)).le
  exact (pow_le_pow_left₀ h0 h1 2048).trans (h3.le.trans (h4.trans h5))

#print axioms tree_finite
end
end VeriTile.Bench.RoundedExt
