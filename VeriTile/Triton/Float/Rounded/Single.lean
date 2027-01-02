import VeriTile.Triton.Float.Rounded.Model

/-! The backend whose fp32 arithmetic is exact and whose every other operation
(conversions, loads, library functions, tensor-core products) rounds to
nearest, ties to even. It admits the whole rule table. Shared by the
precision counterexamples. -/
namespace VeriTile.Bench.RoundedExt.Single
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.Nearest
noncomputable section
set_option linter.unusedSimpArgs false

abbrev N : Rounding := nearestExactSingle

def plans : Plans where
  sums := fun _ _ _ _ _ => FP.Equational.ReductionPlan.withSeed _
  dots := fun k => .fusedChain (List.finRange k) (List.Perm.refl _)
  scans := fun n => FP.Equational.ReductionPlan.withSeed n

def back : Algebra Ext := FP.ScalarReduction.algebra (algebraOf N plans) plans.sums

instance : back.ExactInt := ⟨rfl⟩

/-! Arithmetic in the fp32 slot is exact. -/
theorem back_add (a b : ℝ) : back.binary (some .fp32) .real .add (.fin a) (.fin b) = .fin (a + b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, binaryExact, Ext.add]
theorem back_mul (a b : ℝ) : back.binary (some .fp32) .real .mul (.fin a) (.fin b) = .fin (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, binaryExact, Ext.mul]
theorem back_mul_inf (c : ℝ) (hc : 0 < c) :
    back.binary (some .fp32) .real .mul .posInf (.fin c) = .posInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, binaryExact, Ext.mul, Ext.isZero, Ext.positive, hc, hc.ne']
theorem back_div (a b : ℝ) (h : b ≠ 0) :
    back.binary (some .fp32) .real .div (.fin a) (.fin b) = .fin (a / b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, binaryExact, Ext.div, h]
theorem back_literal (x : ℝ) : back.literal (some .fp32) .real x = .fin x := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat]
/-- Widening into the fp32 slot is exact. -/
theorem back_widen (s) (a : ℝ) : back.cast (some .fp32) s .real (.fin a) = .fin a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat]
theorem back_widen_inf (p s d) : back.cast p s d .posInf = .posInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat]
/-- Loading an fp32 word rounds to 24 bits. -/
theorem back_load (a : ℝ) : back.fp32Load (.fin a) = nearestIn ⟨24, 127, -150⟩ a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, format]
/-- Conversion to fp16 rounds to 11 bits with largest exponent 15. -/
theorem back_half (s) (a : ℝ) :
    back.cast (some .fp32) s .fp16 (.fin a) = nearestIn ⟨11, 15, -25⟩ a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, format]
/-- The stored bf16 result rounds to 8 bits. -/
theorem back_store (a : ℝ) : back.cast none .real .bf16 (.fin a) = nearestIn ⟨8, 127, -134⟩ a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, format]
/-- The reciprocal square root is rounded to 24 bits after the exact function. -/
theorem back_rsqrt (a : ℝ) : back.unary (some .fp32) .rsqrt (.fin a) =
    if a < 0 then .nan else if a = 0 then .posInf else nearestIn ⟨24, 127, -150⟩ (1 / Real.sqrt a) := by
  simp only [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle,
    exactSingle, arith, nearest, unaryFin, format, kindFormat]
  split_ifs <;> simp_all

theorem add_fin (d) (a b : ℝ) :
    FP.ScalarArithmetic.add (algebraOf N d) (.fin a) (.fin b) = .fin (a + b) := by
  simp [FP.ScalarArithmetic.add, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, binaryExact, Ext.add]

theorem zero_fin (d) : FP.ScalarArithmetic.zero (algebraOf N d) = .fin 0 := by
  simp [FP.ScalarArithmetic.zero, algebraOf, nearestExactSingle, exactSingle, arith]

theorem tree_value {n : Nat} (xs : Fin n → Ext) (f : Fin n → ℝ) (h : ∀ i, xs i = .fin (f i))
    (t : FP.Equational.ReductionTree n) :
    FP.ScalarReduction.value (algebraOf N plans) xs
        (FP.ScalarArithmetic.zero (algebraOf N plans)) t =
      .fin ((t.leaves.map fun o => o.elim 0 f).sum) := by
  induction t with
  | input i => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, h]
  | zero => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, zero_fin]
  | add a b iha ihb =>
      simp only [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, iha, ihb, add_fin,
        List.map_append, List.sum_append]

theorem plan_sum_const {n : Nat} (c : ℝ) (p : FP.Equational.ReductionPlan n) :
    (p.tree.leaves.map fun o => o.elim 0 (fun _ : Fin n => c)).sum = n * c := by
  rw [(p.valid.map _).sum_eq]
  simp [List.map_append, List.sum_append, Function.comp_def]

theorem rowSum_const (rows width : Nat) (c : ℝ) (i) :
    back.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true (fun _ => Ext.fin c) i =
      .fin (width * c) := by
  show FP.ScalarReduction.value (algebraOf N plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [rows,width] 1 Bool.true (fun _ => Ext.fin c) i)
    (fun _ => c) (fun _ => rfl) _).trans ?_
  rw [plan_sum_const]
  rfl

/-- A value of magnitude between one half and two is in the normal range of
any format with `emax ≥ 2`: no overflow, no underflow. -/
theorem nearestIn_small (f : Format) (x : ℝ) (hlo : 1 / 2 ≤ |x|) (hx : |x| ≤ 2) (he : 2 ≤ f.emax)
    (hj : f.jmin ≤ -(f.prec : ℤ)) : nearestIn f x = .fin (roundP f.prec x) := by
  have pos : 0 < |x| := by linarith
  have lg : (-1 : ℤ) ≤ Int.log 2 |x| := by
    rw [← Int.zpow_le_iff_le_log (by norm_num) pos]
    norm_num; linarith
  have q : roundQ f.prec f.jmin x = roundP f.prec x :=
    roundQ_eq_roundP (by unfold lastBit; omega)
  have lt : |roundP f.prec x| < (2 : ℝ) ^ (f.emax + 1) := by
    have h := abs_roundP_le (p := f.prec) x
    have big : (4 : ℝ) < (2 : ℝ) ^ (f.emax + 1) := by
      calc (4 : ℝ) = (2 : ℝ) ^ (2 : ℤ) := by norm_num
        _ < _ := zpow_lt_zpow_right₀ (by norm_num) (by omega)
    linarith
  simp only [nearestIn, q, lt, ite_true]


/-- Zero is kept by every format. -/
theorem nearestIn_zero (f : Format) : nearestIn f 0 = .fin 0 := by
  have z : roundQ f.prec f.jmin 0 = 0 := by
    have r : rne (0 : ℝ) = 0 := by simpa using rne_int 0
    simp [roundQ, r]
  have pos : (0 : ℝ) < (2 : ℝ) ^ (f.emax + 1) := two_zpow_pos _
  simp [nearestIn, z, pos]

/-- A value `z·2^k` with `|z| ≤ 2^p`, `k` not below the subnormal spacing and
magnitude inside the range is kept by the format. -/
theorem nearestIn_rep (f : Format) (hp : 1 ≤ f.prec) (z k : ℤ) (hz : |z| ≤ 2 ^ f.prec) (hk : f.jmin ≤ k)
    (inside : |(z : ℝ) * (2 : ℝ) ^ k| < (2 : ℝ) ^ (f.emax + 1)) :
    nearestIn f ((z : ℝ) * (2 : ℝ) ^ k) = .fin ((z : ℝ) * (2 : ℝ) ^ k) := by
  have q := roundQ_of_int_mul (p := f.prec) hp f.jmin z k hz hk
  simp only [nearestIn, q, inside, ite_true]

theorem log_half {x : ℝ} (h1 : 1 / 2 ≤ x) (h2 : x < 1) : Int.log 2 |x| = -1 := by
  have pos : 0 < x := by linarith
  rw [abs_of_pos pos]
  have lo : (-1 : ℤ) ≤ Int.log 2 x := by
    rw [← Int.zpow_le_iff_le_log (by norm_num) pos]; norm_num; linarith
  have hi : Int.log 2 x < 0 := by
    rw [← Int.lt_zpow_iff_log_lt (by norm_num) pos]; simpa using h2
  omega

/-- Rounding a value in `[1/2, 1)`: scale by `2^p`, round to an integer. -/
theorem roundP_half {p : ℕ} (hp : 1 ≤ p) {x : ℝ} (h1 : 1 / 2 ≤ x) (h2 : x < 1) (m : ℤ)
    (hm : rne (x * (2 : ℝ) ^ p) = m) : roundP p x = (m : ℝ) / (2 : ℝ) ^ p := by
  have j : lastBit p x = -(p : ℤ) := by
    unfold lastBit; rw [log_half h1 h2]; omega
  unfold roundP
  rw [j, zpow_neg, zpow_natCast, div_inv_eq_mul, hm]
  rfl

/-- A product computed in bf16 is rounded to 8 significant bits. -/
theorem back_mul16 (a b : ℝ) :
    back.binary none .bf16 .mul (.fin a) (.fin b) = nearestIn ⟨8, 127, -134⟩ (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.mul]

set_option maxRecDepth 4096 in
/-- A value of ordinary magnitude is rounded to the format's precision: no
overflow, no gradual underflow. -/
theorem nearestIn_mid (f : Format) (x : ℝ) (lo : (2 : ℝ) ^ (-100 : ℤ) ≤ |x|) (hi : |x| ≤ (2 : ℝ) ^ (100 : ℤ))
    (he : 127 ≤ f.emax) (hj : f.jmin + f.prec ≤ -99) : nearestIn f x = .fin (roundP f.prec x) := by
  have pos : 0 < |x| := lt_of_lt_of_le (two_zpow_pos _) lo
  have lg : (-100 : ℤ) ≤ Int.log 2 |x| := by
    rw [← Int.zpow_le_iff_le_log (by norm_num) pos]; exact lo
  have q : roundQ f.prec f.jmin x = roundP f.prec x :=
    roundQ_eq_roundP (by unfold lastBit; omega)
  have lt : |roundP f.prec x| < (2 : ℝ) ^ (f.emax + 1) := by
    have h := abs_roundP_le (p := f.prec) x
    have big : (2 : ℝ) ^ (101 : ℤ) < (2 : ℝ) ^ (f.emax + 1) :=
      zpow_lt_zpow_right₀ (by norm_num) (by omega)
    have two : (2 : ℝ) * (2 : ℝ) ^ (100 : ℤ) = (2 : ℝ) ^ (101 : ℤ) := by norm_num
    linarith
  simp only [nearestIn, q, lt, ite_true]

/-- A finite value within given bounds. -/
def In (lo hi : ℝ) (v : Ext) : Prop := ∃ y, v = .fin y ∧ lo ≤ y ∧ y ≤ hi

/-- Rounding keeps a value between two representable bounds. -/
theorem near_in (f : Format) (hp : 1 ≤ f.prec) (he : 127 ≤ f.emax) (hj : f.jmin + f.prec ≤ -99)
    {lo hi x : ℝ} (rlo : roundP f.prec lo = lo) (rhi : roundP f.prec hi = hi)
    (pos : (2 : ℝ) ^ (-100 : ℤ) ≤ lo) (top : hi ≤ (2 : ℝ) ^ (100 : ℤ)) (hx : lo ≤ x) (hx' : x ≤ hi) :
    In lo hi (nearestIn f x) := by
  have xpos : 0 < x := lt_of_lt_of_le (lt_of_lt_of_le (two_zpow_pos _) pos) hx
  refine ⟨roundP f.prec x, nearestIn_mid f x ?_ ?_ he hj, ?_, ?_⟩
  · rw [abs_of_pos xpos]; linarith
  · rw [abs_of_pos xpos]; linarith
  · have := roundP_mono (p := f.prec) hp hx; rwa [rlo] at this
  · have := roundP_mono (p := f.prec) hp hx'; rwa [rhi] at this

/-! Operations in a storage format, whatever the computation precision. -/

theorem back_cast16 (s) (a : ℝ) : back.cast none s .bf16 (.fin a) = nearestIn ⟨8, 127, -134⟩ a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]

theorem back_mul16s (a b : ℝ) :
    back.binary (some .fp32) .bf16 .mul (.fin a) (.fin b) = nearestIn ⟨8, 127, -134⟩ (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.mul]

theorem back_add16s (a b : ℝ) :
    back.binary (some .fp32) .bf16 .add (.fin a) (.fin b) = nearestIn ⟨8, 127, -134⟩ (a + b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.add]

theorem back_literal_none (x : ℝ) : back.literal none .real x = nearestIn ⟨24, 127, -150⟩ x := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]

theorem back_div_none (a b : ℝ) (h : b ≠ 0) :
    back.binary none .real .div (.fin a) (.fin b) = nearestIn ⟨24, 127, -150⟩ (a / b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.div, h]

/-- bf16 rounding inside the typed reductions. -/
theorem bf16_apply (a : ℝ) : N.apply none none .bf16 (.fin a) = nearestIn ⟨8, 127, -134⟩ a := by
  simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]

theorem bf16_zero : N.round none none .bf16 0 = Ext.fin 0 := by
  have h : N.round none none .bf16 0 = nearestIn ⟨8, 127, -134⟩ 0 := by
    simp [N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]
  rw [h, nearestIn_zero]

end
end VeriTile.Bench.RoundedExt.Single
