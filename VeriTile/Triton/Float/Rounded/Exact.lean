import VeriTile.Triton.Float.Rounded.Model

/-! The backend that never rounds. It admits the whole rule table, so a
counterexample computed in it is a counterexample under the table. Every
primitive is its exact real function on finite values. -/
namespace VeriTile.Bench.RoundedExt.Exact
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
noncomputable section
set_option linter.unusedSimpArgs false

def plans : Plans where
  sums := fun _ _ _ _ _ => FP.Equational.ReductionPlan.withSeed _
  dots := fun k => .fusedChain (List.finRange k) (List.Perm.refl _)
  scans := fun n => FP.Equational.ReductionPlan.withSeed n

def back : Algebra Ext := FP.ScalarReduction.algebra (algebraOf exact plans) plans.sums

instance : back.ExactInt := ⟨rfl⟩

theorem back_add (p d) (a b : ℝ) : back.binary p d .add (.fin a) (.fin b) = .fin (a + b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.add]
theorem back_sub (p d) (a b : ℝ) : back.binary p d .sub (.fin a) (.fin b) = .fin (a + -b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.add, Ext.neg]
theorem back_mul (p d) (a b : ℝ) : back.binary p d .mul (.fin a) (.fin b) = .fin (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.mul]
theorem back_div (p d) (a b : ℝ) (h : b ≠ 0) : back.binary p d .div (.fin a) (.fin b) = .fin (a / b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.div, h]
theorem back_pow (p d) (a b : ℝ) (h : 0 < a) : back.binary p d .pow (.fin a) (.fin b) = .fin (a ^ b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.pow, h]
theorem back_literal (p d) (x : ℝ) : back.literal p d x = .fin x := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, exact]
theorem back_cast (p s d) (a : ℝ) : back.cast p s d (.fin a) = .fin a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact]
theorem back_fromNat (p) (n : Nat) : back.fromNat p n = .fin n := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, exact]
theorem back_fromInt (p) (n : Int) : back.fromInt p n = .fin n := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, exact]
theorem back_load (a : ℝ) : back.fp32Load (.fin a) = .fin a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact]
theorem back_neg (p d) (a : ℝ) : back.unary p (.neg d) (.fin a) = .fin (-a) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Ext.neg]
theorem back_cos (p) (a : ℝ) : back.unary p .cos (.fin a) = .fin (Real.cos a) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, unaryFin]
theorem back_sin (p) (a : ℝ) : back.unary p .sin (.fin a) = .fin (Real.sin a) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, unaryFin]
theorem back_tanh (p) (a : ℝ) : back.unary p .tanh (.fin a) = .fin (Real.tanh a) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, unaryFin]
theorem back_erf (p) (a : ℝ) : back.unary p .erf (.fin a) = .fin (erfReal a) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, unaryFin]
theorem back_rsqrt (p) (a : ℝ) : back.unary p .rsqrt (.fin a) =
    if a < 0 then .nan else if a = 0 then .posInf else .fin (1 / Real.sqrt a) := by
  simp only [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, unaryFin]
  split_ifs <;> rfl

/-! ### Infinities, the exponential, comparisons -/

theorem back_negInf : back.negInf = Ext.negInf := rfl
theorem back_add_negInf (p d) (a : ℝ) : back.binary p d .add (.fin a) .negInf = .negInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.add]
theorem back_sub_negInf (p d) (a : ℝ) : back.binary p d .sub .negInf (.fin a) = .negInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.add, Ext.neg]
theorem back_cast_negInf (p s d) : back.cast p s d .negInf = .negInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact]
theorem back_exp_zero : back.unary (some .fp32) .exp (.fin 0) = .fin 1 := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply, exact, Ext.mul]
theorem back_exp_negInf : back.unary (some .fp32) .exp .negInf = .fin 0 := by
  have c : (0:ℝ) < 1.4426950408889634 := by norm_num
  simp [back, FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply, exact,
    Ext.mul, Ext.isZero, Ext.positive, c, c.ne']

/-! ### Row reductions -/

theorem foldl_max_zero (l : List Ext) (h : ∀ x ∈ l, x = .fin 0 ∨ x = .negInf) :
    l.foldl Ext.maxNum (.fin 0) = .fin 0 := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    have hx := h x (List.mem_cons_self ..)
    have step : Ext.maxNum (.fin 0) x = .fin 0 := by
      rcases hx with rfl | rfl <;> simp [Ext.maxNum, Ext.lt]
    rw [List.foldl_cons, step]
    exact ih fun y hy => h y (List.mem_cons_of_mem _ hy)

/-- The maximum of a row whose first entry is `0` and whose entries are all `0` or `-∞`. -/
theorem max_row {n : Nat} (xs : Values Ext .real [n+1,n+1]) (i : TileIndex [n+1,1])
    (h0 : xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i (0 : Fin (n+1))) = .fin 0)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i k) = .fin 0 ∨
      xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i k) = .negInf) :
    back.reduceMax (some .fp32) (shape := [n+1,n+1]) 1 Bool.true xs i = .fin 0 := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+1)).map
    (axisLanes [n+1,n+1] 1 Bool.true xs i)) = _
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (axisLanes [n+1,n+1] 1 Bool.true xs i (0 : Fin (n+1))) _ = _
  have first : axisLanes [n+1,n+1] 1 Bool.true xs i (0 : Fin (n+1)) = .fin 0 := h0
  rw [first]
  apply foldl_max_zero
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  exact h k

theorem foldl_max_any (l : List Ext) (x : Ext) (hx : x = .fin 0 ∨ x = .negInf)
    (h : ∀ y ∈ l, y = .fin 0 ∨ y = .negInf) (some : x = .fin 0 ∨ Ext.fin 0 ∈ l) :
    l.foldl Ext.maxNum x = .fin 0 := by
  induction l generalizing x with
  | nil =>
    rcases some with rfl | m
    · rfl
    · cases m
  | cons y ys ih =>
    have hy := h y (List.mem_cons_self ..)
    rw [List.foldl_cons]
    rcases hx with rfl | rfl
    · have step : Ext.maxNum (.fin 0) y = .fin 0 := by
        rcases hy with rfl | rfl <;> simp [Ext.maxNum, Ext.lt]
      rw [step]
      exact foldl_max_zero ys fun z hz => h z (List.mem_cons_of_mem _ hz)
    · rcases hy with rfl | rfl
      · have step : Ext.maxNum .negInf (.fin 0) = .fin 0 := by simp [Ext.maxNum, Ext.lt]
        rw [step]
        exact foldl_max_zero ys fun z hz => h z (List.mem_cons_of_mem _ hz)
      · have step : Ext.maxNum .negInf .negInf = .negInf := by simp [Ext.maxNum, Ext.lt]
        rw [step]
        refine ih .negInf (Or.inr rfl) (fun z hz => h z (List.mem_cons_of_mem _ hz)) ?_
        rcases some with e | m
        · cases e
        · rcases List.mem_cons.mp m with e | m
          · cases e
          · exact Or.inr m

/-- The maximum of a row whose entries are all `0` or `-∞`, with at least one `0`. -/
theorem max_row_any {n : Nat} (xs : Values Ext .real [n+1,n+1]) (i : TileIndex [n+1,1])
    (k0 : Fin (n+1)) (h0 : xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i k0) = .fin 0)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i k) = .fin 0 ∨
      xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i k) = .negInf) :
    back.reduceMax (some .fp32) (shape := [n+1,n+1]) 1 Bool.true xs i = .fin 0 := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+1)).map
    (axisLanes [n+1,n+1] 1 Bool.true xs i)) = _
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (axisLanes [n+1,n+1] 1 Bool.true xs i (0 : Fin (n+1))) _ = _
  apply foldl_max_any
  · exact h (0 : Fin (n+1))
  · intro x hx
    obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
    exact h k
  · refine Fin.cases (motive := fun k0 => xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i k0) = .fin 0 → _)
      (fun e => Or.inl e) (fun k' e => Or.inr ?_) k0 h0
    exact List.mem_map.mpr ⟨k'.succ, List.mem_map.mpr ⟨k', List.mem_finRange _, rfl⟩, e⟩

theorem back_exp (x : ℝ) :
    back.unary (some .fp32) .exp (.fin x) = .fin ((2 : ℝ) ^ (x * 1.4426950408889634)) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply, exact, Ext.mul]

theorem foldl_max_le (a : ℝ) (l : List Ext) (h : ∀ x ∈ l, x = .negInf ∨ ∃ y ≤ a, x = .fin y) :
    l.foldl Ext.maxNum (.fin a) = .fin a := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    have step : Ext.maxNum (.fin a) x = .fin a := by
      rcases h x (List.mem_cons_self ..) with rfl | ⟨y, hy, rfl⟩
      · simp [Ext.maxNum, Ext.lt]
      · simp [Ext.maxNum, Ext.lt, not_lt.mpr hy]
    rw [List.foldl_cons, step]
    exact ih fun y hy => h y (List.mem_cons_of_mem _ hy)

/-- The maximum of a row whose first entry is `a` and whose other entries are
`-∞` or finite and at most `a`. -/
theorem max_row_le {n : Nat} (xs : Values Ext .real [n+1,n+1]) (i : TileIndex [n+1,1]) (a : ℝ)
    (h0 : xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i (0 : Fin (n+1))) = .fin a)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i k) = .negInf ∨
      ∃ y ≤ a, xs (TileShape.replaceAxisIndex [n+1,n+1] 1 i k) = .fin y) :
    back.reduceMax (some .fp32) (shape := [n+1,n+1]) 1 Bool.true xs i = .fin a := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+1)).map
    (axisLanes [n+1,n+1] 1 Bool.true xs i)) = _
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (axisLanes [n+1,n+1] 1 Bool.true xs i (0 : Fin (n+1))) _ = _
  have first : axisLanes [n+1,n+1] 1 Bool.true xs i (0 : Fin (n+1)) = .fin a := h0
  rw [first]
  apply foldl_max_le
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  exact h k

theorem add_fin (d) (a b : ℝ) :
    FP.ScalarArithmetic.add (algebraOf exact d) (.fin a) (.fin b) = .fin (a + b) := rfl

theorem zero_fin (d) : FP.ScalarArithmetic.zero (algebraOf exact d) = .fin 0 := rfl

theorem tree_value {n : Nat} (xs : Fin n → Ext) (f : Fin n → ℝ) (h : ∀ i, xs i = .fin (f i))
    (t : FP.Equational.ReductionTree n) :
    FP.ScalarReduction.value (algebraOf exact plans) xs
        (FP.ScalarArithmetic.zero (algebraOf exact plans)) t =
      .fin ((t.leaves.map fun o => o.elim 0 f).sum) := by
  induction t with
  | input i => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, h]
  | zero => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, zero_fin]
  | add a b iha ihb =>
      simp only [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, iha, ihb, add_fin,
        List.map_append, List.sum_append]

theorem plan_sum {n : Nat} (f : Fin n → ℝ) (p : FP.Equational.ReductionPlan n) :
    (p.tree.leaves.map fun o => o.elim 0 f).sum = ∑ k, f k := by
  rw [(p.valid.map _).sum_eq, Fin.sum_univ_def]
  simp [List.map_append, List.sum_append, Function.comp_def]

/-- The fp32 sum of a row of finite values. -/
theorem sum_row {rows width : Nat} (xs : Values Ext .real [rows,width]) (i : TileIndex [rows,1])
    (f : Fin width → ℝ)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [rows,width] 1 i k) = .fin (f k)) :
    back.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true xs i = .fin (∑ k, f k) := by
  show FP.ScalarReduction.value (algebraOf exact plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [rows,width] 1 Bool.true xs i) f h _).trans ?_
  exact congrArg Ext.fin (plan_sum f _)

/-! ### Matrix products -/

/-- The product of two bf16 tiles as this backend computes it: products
accumulated in order, nothing rounded. -/
def dot : {m k n : Nat} → Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .real [m,n] :=
  fun {_ k _} a b i => ofFloat .fp32 ((List.finRange k).foldl (fun acc t =>
    match acc.add ((toFloat .bf16 (a (i.1,t,PUnit.unit))).mul (toFloat .bf16 (b (t,i.2.1,PUnit.unit)))) with
    | .fin x => .fin x
    | e => e) (.fin 0))

theorem dot_supported (p : Option ComputeDType) {m k n : Nat}
    (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) :
    back.dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b = some (dot a b) := by
  have f8 : ∀ p, (format p .bf16).prec = 8 := by
    intro p; rcases p with _ | c <;> first | rfl | (cases c <;> rfl)
  simp [back, FP.ScalarReduction.algebra, algebraOf, dotSpec, f8, floatOf, dotValues, dotEntry, plans,
    Rounding.apply, exact]
  rfl

theorem chain_fin {k : Nat} (x y : Fin k → Ext) (f g : Fin k → ℝ)
    (hx : ∀ t, x t = .fin (f t)) (hy : ∀ t, y t = .fin (g t)) (l : List (Fin k)) (s : ℝ) :
    l.foldl (fun (acc : Ext) t => match acc.add ((x t).mul (y t)) with
      | Ext.fin v => Ext.fin v
      | e => e) (Ext.fin s) = Ext.fin (s + (l.map fun t => f t * g t).sum) := by
  induction l generalizing s with
  | nil => simp
  | cons t ts ih =>
    have step : (match (Ext.fin s).add ((x t).mul (y t)) with
        | Ext.fin v => Ext.fin v
        | e => e) = Ext.fin (s + f t * g t) := by rw [hx, hy]; rfl
    rw [List.foldl_cons]
    refine (congrArg (fun z => List.foldl _ z ts) step).trans ?_
    rw [ih]
    simp [add_assoc]

/-- An entry of a product of finite tiles is the usual finite sum. -/
theorem dot_fin {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n])
    (i : Fin m) (j : Fin n) (f g : Fin k → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t)) :
    dot a b (i,j,PUnit.unit) = Ext.fin (∑ t, f t * g t) := by
  show (List.finRange k).foldl _ (Ext.fin 0) = _
  have h := chain_fin (fun t => a (i,t,PUnit.unit)) (fun t => b (t,j,PUnit.unit)) f g ha hb
    (List.finRange k) 0
  rw [zero_add, ← Fin.sum_univ_def] at h
  exact h

/-! ### Untyped matrix products -/

theorem apply_exact (k : Kind) (p : Option ComputeDType) (d : FloatDType) (x : Ext) :
    exact.apply k p d x = x := by
  cases x <;> rfl

theorem plain_chain_fin {k : Nat} (x y : Fin k → Ext) (f g : Fin k → ℝ)
    (hx : ∀ t, x t = .fin (f t)) (hy : ∀ t, y t = .fin (g t)) (l : List (Fin k)) (s : ℝ) :
    l.foldl (fun (acc : Ext) t => acc.add ((x t).mul (y t))) (Ext.fin s) =
      Ext.fin (s + (l.map fun t => f t * g t).sum) := by
  induction l generalizing s with
  | nil => simp
  | cons t ts ih =>
    have step : (Ext.fin s).add ((x t).mul (y t)) = Ext.fin (s + f t * g t) := by rw [hx, hy]; rfl
    rw [List.foldl_cons]
    refine (congrArg (fun z => List.foldl _ z ts) step).trans ?_
    rw [ih]
    simp [add_assoc]

/-- The product of two real-typed tiles (`tl.dot` on fp32 operands). -/
def dot32 (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .real [m,k])
    (b : Values Ext .real [k,n]) : Values Ext .real [m,n] :=
  (back.dot p (batch := []) a b).getD fun _ => Ext.nan

theorem dot32_supported (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .real [m,k])
    (b : Values Ext .real [k,n]) : back.dot p (batch := []) a b = some (dot32 p a b) := by
  have present : (back.dot p (batch := []) a b).isSome = Bool.true := by
    rcases p with _ | c
    · simp [back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format]
    · cases c <;> simp [back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format]
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp present
  simp [dot32, hv]

theorem dot32_fin (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .real [m,k])
    (b : Values Ext .real [k,n]) (i : Fin m) (j : Fin n) (f g : Fin k → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t)) :
    dot32 p a b (i,j,PUnit.unit) = Ext.fin (∑ t, f t * g t) := by
  have h := plain_chain_fin (fun t => a (i,t,PUnit.unit)) (fun t => b (t,j,PUnit.unit)) f g ha hb
    (List.finRange k) 0
  rw [zero_add, ← Fin.sum_univ_def] at h
  rcases p with _ | c
  · simpa [dot32, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format, dotValues, dotEntry,
      plans, apply_exact, show exact.round none none .real 0 = Ext.fin 0 from rfl] using h
  · have zero : ∀ q, exact.round none q .real 0 = Ext.fin 0 := fun _ => rfl
    cases c <;>
      simpa [dot32, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format, dotValues, dotEntry,
        plans, apply_exact, zero] using h

theorem back_sigmoid_zero : back.unary (some .fp32) .sigmoid (.fin 0) = .fin (1 / 2) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, sigmoidOf, expOf, expSingle, format, Rounding.apply,
    exact, Ext.mul, Ext.neg, Ext.add, Ext.div]
  norm_num

theorem back_sigmoid (x : ℝ) : back.unary (some .fp32) .sigmoid (.fin x) =
    .fin ((1 + (2 : ℝ) ^ (-(x * 1.4426950408889634)))⁻¹) := by
  have pos : (1 : ℝ) + (2 : ℝ) ^ (-(x * 1.4426950408889634)) ≠ 0 := by
    have := Real.rpow_pos_of_pos (show (0:ℝ) < 2 by norm_num) (-(x * 1.4426950408889634))
    linarith
  simp [back, FP.ScalarReduction.algebra, algebraOf, sigmoidOf, expOf, expSingle, format, Rounding.apply,
    exact, Ext.mul, Ext.neg, Ext.add, Ext.div]
  rw [ite_eq_right pos]

end
end VeriTile.Bench.RoundedExt.Exact
