import VeriTile.Triton.Float.Rounded.AdmissionExactness
import VeriTile.Triton.Float.Rounded.ExactWelfordStats

/-! Statistics of finite rows in every interpretation admitting the full
rounded-real rule table, for arbitrary reduction plans. -/
namespace VeriTile.Bench.RoundedExt.Admitted
open VeriTile Triton FP.Structural RoundedExt
open TiledReduction.WelfordRec
noncomputable section

abbrev back (r : Rounding) (plans : Plans) : Algebra Ext :=
  FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

theorem add_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) (a b : ℝ) :
    (back r plans).binary (some .fp32) .real .add (.fin a) (.fin b)=.fin (a+b) := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,binaryExact,Ext.add,admitted_fp32_exact r h]
theorem sub_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) (a b : ℝ) :
    (back r plans).binary (some .fp32) .real .sub (.fin a) (.fin b)=.fin (a + -b) := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,binaryExact,Ext.add,Ext.neg,admitted_fp32_exact r h]
theorem mul_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) (a b : ℝ) :
    (back r plans).binary (some .fp32) .real .mul (.fin a) (.fin b)=.fin (a*b) := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,binaryExact,Ext.mul,admitted_fp32_exact r h]
theorem div_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) (a b : ℝ) (nz : b≠0) :
    (back r plans).binary (some .fp32) .real .div (.fin a) (.fin b)=.fin (a/b) := by
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,binaryExact,Ext.div,nz,format,admitted_fp32_div_exact r h]
theorem literal_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) (a : ℝ) :
    (back r plans).literal (some .fp32) .real a=.fin a := admitted_fp32_exact r h a
theorem nat_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) (a : Nat) :
    (back r plans).fromNat (some .fp32) a=.fin (a:ℝ) := admitted_fp32_exact r h _
theorem standard_load_finite (r : Rounding) (plans : Plans) (a : ℝ)
    (ha : |a| ≤ (2:ℝ)^(15:ℤ)) : ∃ b, (back r plans).fp32Load (.fin a)=.fin b := by
  change ∃ b, r.round none (some .fp32) .fp32 a = .fin b
  exact r.finite none (some .fp32) .fp32 a (ha.trans (by norm_num [safeMax,format]))

theorem tree_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) {n : Nat}
    (xs : Fin n → Ext) (f : Fin n → ℝ) (he : ∀ i,xs i=.fin (f i))
    (t : FP.Equational.ReductionTree n) :
    FP.ScalarReduction.value (algebraOf r plans) xs
      (FP.ScalarArithmetic.zero (algebraOf r plans)) t =
        .fin ((t.leaves.map fun o=>o.elim 0 f).sum) := by
  have add (a b : ℝ) : FP.ScalarArithmetic.add (algebraOf r plans) (.fin a) (.fin b)=.fin (a+b) :=
    add_exact r h plans a b
  have zero : FP.ScalarArithmetic.zero (algebraOf r plans)=.fin 0 := literal_exact r h plans 0
  induction t with
  | input i => simp [FP.ScalarReduction.value,FP.Equational.ReductionTree.leaves,he]
  | zero => simp [FP.ScalarReduction.value,FP.Equational.ReductionTree.leaves,zero]
  | add a b iha ihb =>
    simp only [FP.ScalarReduction.value,FP.Equational.ReductionTree.leaves,iha,ihb,add,
      List.map_append,List.sum_append]

/-- The source's untagged output cast is kept untagged when using the older
profiled execution lemmas. All other fields are unchanged. This is used only
with a proved equality of executions of the actual source. -/
def retainUntypedCast (M : Algebra Ext) : Algebra Ext :=
  { M with cast := fun _ src dst => M.cast none src dst }

instance (M : Algebra Ext) [h : M.ExactInt] : (retainUntypedCast M).ExactInt := ⟨h.int_eq⟩

theorem state_retained (M : Algebra Ext) (xs : Nat → Ext) (n : Nat) :
    FP.WelfordInduction.state (retainUntypedCast M) xs n = FP.WelfordInduction.state M xs n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [FP.WelfordInduction.state, FP.WelfordInduction.state, ih]
    rfl

theorem initial_profile (r : Rounding) (h : AdmitsTable r) (plans : Plans) (s : State Ext) :
    run (back r plans) ConstantWelford.initialPattern s =
      run ((retainUntypedCast (back r plans)).withDefaultPrecision .fp32) ConstantWelford.initialPattern s := by
  have zero : (back r plans).literal none .real 0 = .fin 0 := r.round_none_zero _ _
  simp [ConstantWelford.initialPattern,run,step,evalExpr,evalOp_unfold,
    retainUntypedCast,Algebra.withDefaultPrecision,resolvePrecision,zero,literal_exact r h plans]

theorem body_profile (r : Rounding) (plans : Plans) (stride : Nat) (s : State Ext) :
    run (back r plans) (ConstantWelford.bodyPattern stride) s =
      run ((retainUntypedCast (back r plans)).withDefaultPrecision .fp32) (ConstantWelford.bodyPattern stride) s := by
  simp [ConstantWelford.bodyPattern,run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,
    retainUntypedCast,Algebra.withDefaultPrecision,resolvePrecision]

theorem welford_state_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) {n : Nat} (x : Fin n → ℝ) (xs : Nat → Ext)
    (hx : ∀ i : Fin n, xs i.val = .fin (x i)) (k : Nat) (hk : k ≤ n) :
    FP.WelfordInduction.state (back r plans) xs k = (.fin (welfordMean x k), .fin (welfordS x k)) := by
  induction k with
  | zero =>
    change ((back r plans).literal (some .fp32) .real 0, (back r plans).literal (some .fp32) .real 0) = _
    rw [literal_exact r h plans, welfordMean, welfordS]
  | succ k ih =>
    have lt : k < n := by omega
    rw [FP.WelfordInduction.state, ih (by omega), hx ⟨k,lt⟩, welfordS, dite_eq_left lt]
    have nz : (k : ℝ) + 1 ≠ 0 := by positivity
    have hm : welfordMean x (k+1) = welfordMean x k +
        (x ⟨k,lt⟩ - welfordMean x k) / ((k:ℝ)+1) := by rw [welfordMean, dite_eq_left lt]
    simp only [FP.WelfordInduction.update, FP.Welford.nextMean, FP.Welford.increment,
      FP.Welford.nextCount, FP.Welford.difference, FP.Welford.correction, FP.Welford.residual, FP.ScalarArithmetic.add, FP.ScalarArithmetic.sub,
      FP.ScalarArithmetic.div, FP.ScalarArithmetic.mul, FP.ScalarArithmetic.one,
      nat_exact r h plans, literal_exact r h plans, sub_exact r h plans, add_exact r h plans, div_exact r h plans _ _ nz, mul_exact r h plans, hm, sub_eq_add_neg]

theorem sum_vector_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) {n : Nat} (x : Fin n → ℝ) :
    (back r plans).reduceSum (some .fp32) (shape := [n]) (0 : Fin 1) Bool.false
      (fun i => Ext.fin (x i.1)) PUnit.unit = .fin (∑ i, x i) := by
  show FP.ScalarReduction.value (algebraOf r plans) _ _ _ = _
  refine (tree_exact r h plans (FP.ScalarReduction.inputs [n] 0 Bool.false (fun i => Ext.fin (x i.1)) PUnit.unit)
    x (fun _ => rfl) _).trans ?_
  exact congrArg Ext.fin (Exact.plan_sum x _)

/-- Finite samples give precisely the two-pass real statistics, despite the
potential rounding of other precisions and libdevice operations. -/
theorem welford_statistics_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) {n : Nat} (x : Fin n → ℝ) (hn : 0 < n) (xs : Nat → Ext)
    (hx : ∀ i : Fin n, xs i.val = .fin (x i)) :
    FP.WelfordInduction.state (back r plans) xs n = (.fin (twoPassMean x), .fin (twoPassS x)) := by
  rw [welford_state_exact r h plans x xs hx n le_rfl, (welford_eq_two_pass hn x).1,
    (welford_eq_two_pass hn x).2]

/-- The two original reductions and division by the positive count give the
real mean and population variance on a finite row. -/
theorem two_pass_statistics_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) {n : Nat} (x : Fin n → ℝ) (hn : 0 < n) :
    let xs := fun i : TileIndex [n] => Ext.fin (x i.1)
    let count := (back r plans).fromNat (some .fp32) n
    let mean := (back r plans).binary (some .fp32) .real .div
      ((back r plans).reduceSum (some .fp32) (shape := [n]) (0 : Fin 1) Bool.false xs PUnit.unit) count
    let delta := fun i : TileIndex [n] => (back r plans).binary (some .fp32) .real .sub (xs i) mean
    let squares := fun i : TileIndex [n] => (back r plans).binary (some .fp32) .real .mul (delta i) (delta i)
    mean = .fin (twoPassMean x) ∧
      (back r plans).binary (some .fp32) .real .div
        ((back r plans).reduceSum (some .fp32) (shape := [n]) (0 : Fin 1) Bool.false squares PUnit.unit) count =
        .fin (twoPassS x / n) := by
  dsimp only
  have nz : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  rw [sum_vector_exact r h plans x, nat_exact r h plans, div_exact r h plans _ _ nz]
  change Ext.fin (twoPassMean x) = _ ∧ _
  refine ⟨rfl, ?_⟩
  have he : (fun i : TileIndex [n] =>
        (back r plans).binary (some .fp32) .real .mul
          ((back r plans).binary (some .fp32) .real .sub (.fin (x i.1)) (.fin (twoPassMean x)))
          ((back r plans).binary (some .fp32) .real .sub (.fin (x i.1)) (.fin (twoPassMean x)))) =
      fun i => .fin ((x i.1 - twoPassMean x)^2) := by
    funext i
    rw [sub_exact r h plans, mul_exact r h plans, pow_two, sub_eq_add_neg]
  change (back r plans).binary (some .fp32) .real .div ((back r plans).reduceSum (some .fp32) (shape := [n]) (0 : Fin 1) Bool.false _ PUnit.unit) (.fin (n : ℝ)) = _
  rw [← show twoPassMean x = (∑ i, x i) / n from rfl]
  rw [he, sum_vector_exact r h plans (fun i => (x i - twoPassMean x)^2), div_exact r h plans _ _ nz]
  rfl


#axiomsClean add_exact
#axiomsClean sub_exact
#axiomsClean mul_exact
#axiomsClean div_exact
#axiomsClean literal_exact
#axiomsClean nat_exact
#axiomsClean standard_load_finite
#axiomsClean tree_exact
#axiomsClean state_retained
#axiomsClean initial_profile
#axiomsClean body_profile
#axiomsClean welford_state_exact
#axiomsClean sum_vector_exact
#axiomsClean welford_statistics_exact
#axiomsClean two_pass_statistics_exact
end
end VeriTile.Bench.RoundedExt.Admitted
