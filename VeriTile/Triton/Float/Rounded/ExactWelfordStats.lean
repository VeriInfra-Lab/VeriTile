import VeriTile.Triton.Float.Rounded.ConstantWelford
import VeriTile.Triton.Float.WelfordInduction
import VeriTile.Triton.Math.Reduction

/-! Exact statistics in the nearest rounding backend with exact fp32 arithmetic.
The FP values in this theorem are already loaded, and are finite. No source
program, IO contract, or physical hardware behavior is assumed. -/
namespace VeriTile.Bench.RoundedExt.Single
open VeriTile Triton FP.Structural RoundedExt
open TiledReduction.WelfordRec
noncomputable section

theorem welford_state_exact {n : Nat} (x : Fin n → ℝ) (xs : Nat → Ext)
    (hx : ∀ i : Fin n, xs i.val = .fin (x i)) (k : Nat) (hk : k ≤ n) :
    FP.WelfordInduction.state back xs k = (.fin (welfordMean x k), .fin (welfordS x k)) := by
  induction k with
  | zero =>
    change (back.literal (some .fp32) .real 0, back.literal (some .fp32) .real 0) = _
    rw [back_literal, welfordMean, welfordS]
  | succ k ih =>
    have lt : k < n := by omega
    rw [FP.WelfordInduction.state, ih (by omega), hx ⟨k,lt⟩, welfordS, dite_eq_left lt]
    have nz : (k : ℝ) + 1 ≠ 0 := by positivity
    have hm : welfordMean x (k+1) = welfordMean x k +
        (x ⟨k,lt⟩ - welfordMean x k) / ((k:ℝ)+1) := by rw [welfordMean, dite_eq_left lt]
    simp only [FP.WelfordInduction.update, FP.Welford.nextMean, FP.Welford.increment,
      FP.Welford.nextCount, FP.Welford.difference, FP.Welford.correction, FP.Welford.residual, FP.ScalarArithmetic.add, FP.ScalarArithmetic.sub,
      FP.ScalarArithmetic.div, FP.ScalarArithmetic.mul, FP.ScalarArithmetic.one,
      ConstantWelford.nat_cast, back_literal, back_sub, back_add, back_div _ _ nz, back_mul, hm, sub_eq_add_neg]

theorem sum_vector_exact {n : Nat} (x : Fin n → ℝ) :
    back.reduceSum (some .fp32) (shape := [n]) (0 : Fin 1) Bool.false
      (fun i => Ext.fin (x i.1)) PUnit.unit = .fin (∑ i, x i) := by
  show FP.ScalarReduction.value (algebraOf Single.N plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [n] 0 Bool.false (fun i => Ext.fin (x i.1)) PUnit.unit)
    x (fun _ => rfl) _).trans ?_
  exact congrArg Ext.fin (Exact.plan_sum x _)

/-- Finite samples give precisely the two-pass real statistics, despite the
nearest rounding of other precisions and libdevice operations. -/
theorem welford_statistics_exact {n : Nat} (x : Fin n → ℝ) (hn : 0 < n) (xs : Nat → Ext)
    (hx : ∀ i : Fin n, xs i.val = .fin (x i)) :
    FP.WelfordInduction.state back xs n = (.fin (twoPassMean x), .fin (twoPassS x)) := by
  rw [welford_state_exact x xs hx n le_rfl, (welford_eq_two_pass hn x).1,
    (welford_eq_two_pass hn x).2]

/-- The two original reductions and division by the positive count give the
real mean and population variance on a finite row. -/
theorem two_pass_statistics_exact {n : Nat} (x : Fin n → ℝ) (hn : 0 < n) :
    let xs := fun i : TileIndex [n] => Ext.fin (x i.1)
    let count := back.fromNat (some .fp32) n
    let mean := back.binary (some .fp32) .real .div
      (back.reduceSum (some .fp32) (shape := [n]) (0 : Fin 1) Bool.false xs PUnit.unit) count
    let delta := fun i : TileIndex [n] => back.binary (some .fp32) .real .sub (xs i) mean
    let squares := fun i : TileIndex [n] => back.binary (some .fp32) .real .mul (delta i) (delta i)
    mean = .fin (twoPassMean x) ∧
      back.binary (some .fp32) .real .div
        (back.reduceSum (some .fp32) (shape := [n]) (0 : Fin 1) Bool.false squares PUnit.unit) count =
        .fin (twoPassS x / n) := by
  dsimp only
  have nz : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  rw [sum_vector_exact x, ConstantWelford.nat_cast, back_div _ _ nz]
  change Ext.fin (twoPassMean x) = _ ∧ _
  refine ⟨rfl, ?_⟩
  have he : (fun i : TileIndex [n] =>
        back.binary (some .fp32) .real .mul
          (back.binary (some .fp32) .real .sub (.fin (x i.1)) (.fin (twoPassMean x)))
          (back.binary (some .fp32) .real .sub (.fin (x i.1)) (.fin (twoPassMean x)))) =
      fun i => .fin ((x i.1 - twoPassMean x)^2) := by
    funext i
    rw [back_sub, back_mul, pow_two, sub_eq_add_neg]
  change back.binary (some .fp32) .real .div (back.reduceSum (some .fp32) (shape := [n]) (0 : Fin 1) Bool.false _ PUnit.unit) (.fin (n : ℝ)) = _
  rw [← show twoPassMean x = (∑ i, x i) / n from rfl]
  rw [he, sum_vector_exact (fun i => (x i - twoPassMean x)^2), back_div _ _ nz]
  rfl

/-- Loading a finite value within the standard input bound cannot overflow
the actual FP32 load conversion. -/
theorem standard_load_finite (a : ℝ) (ha : |a| ≤ (2 : ℝ) ^ (15 : ℤ)) :
    ∃ b, back.fp32Load (.fin a) = .fin b := by
  rw [back_load]
  apply nearestIn_finite ⟨24,127,-150⟩ (by decide) (by decide)
  exact ha.trans (by norm_num)

/-- The explicit and implicit computation tags agree for BF16 output casts. -/
theorem bf16_cast_profile : back.cast (some .fp32) .real .bf16 =
    back.cast none .real .bf16 := by
  funext x
  cases x <;> simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply,
    nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]

/-- The only untagged real constants in the common recurrence prefix are zero. -/
theorem initial_pattern_profile (s : State Ext) :
    run back ConstantWelford.initialPattern s =
      run (back.withDefaultPrecision .fp32) ConstantWelford.initialPattern s := by
  simp [ConstantWelford.initialPattern, run, step, evalExpr, evalOp_unfold,
    Algebra.withDefaultPrecision, resolvePrecision, ConstantWelford.literal_zero, back_literal]

/-- The common loop body uses explicit precision tags for every real operation. -/
theorem body_pattern_profile (stride : Nat) (s : State Ext) :
    run back (ConstantWelford.bodyPattern stride) s =
      run (back.withDefaultPrecision .fp32) (ConstantWelford.bodyPattern stride) s := by
  simp [ConstantWelford.bodyPattern, run, step, evalExpr, evalComputeOp, evalOp_unfold,
    numeric, Algebra.withDefaultPrecision, resolvePrecision]

/-- When a precision profile leaves every iteration unchanged, the entire
counted loop is unchanged, including failure and successful states. -/
theorem loop_agree {M M' : Algebra Ext} {body : List ComputeStmt}
    (same : ∀ s, run M body s = run M' body s)
    (idx : RegName) (start remaining : Nat) (s : State Ext) :
    loop M idx start (start + remaining) body s =
      loop M' idx start (start + remaining) body s := by
  induction remaining generalizing start s with
  | zero => rw [loop_done M, loop_done M'] <;> omega
  | succ r ih =>
    have lt : start < start + r.succ := by omega
    rw [loop_step M _ _ _ _ _ lt, loop_step M' _ _ _ _ _ lt, same]
    cases h : run M' body (s.setReg idx .nat [] (fun _ => start)) with
    | none => rfl
    | some t =>
      simp only [Option.bind_some]
      have eq : start + r.succ = start + 1 + r := by omega
      rw [eq]
      exact ih _ _

#axiomsClean standard_load_finite
#axiomsClean bf16_cast_profile
#axiomsClean initial_pattern_profile
#axiomsClean body_pattern_profile
#axiomsClean loop_agree
#axiomsClean welford_state_exact
#axiomsClean sum_vector_exact
#axiomsClean welford_statistics_exact
#axiomsClean two_pass_statistics_exact
end
end VeriTile.Bench.RoundedExt.Single
