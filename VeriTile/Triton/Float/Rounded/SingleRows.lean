import VeriTile.Triton.Float.Rounded.Single
import VeriTile.Triton.Float.Rounded.Exact

/-! Row reductions, matrix products and the edge cases of the exponential in
the backend whose fp32 arithmetic is exact and whose other operations round to
nearest. Shared by the attention counterexamples. -/
namespace VeriTile.Bench.RoundedExt.Single
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.Nearest
noncomputable section

set_option maxRecDepth 4096
set_option linter.unusedSimpArgs false

abbrev f8 : Format := ⟨8, 127, -134⟩
abbrev f11 : Format := ⟨11, 15, -25⟩
abbrev f24 : Format := ⟨24, 127, -150⟩

theorem back_pow (a b : ℝ) (h : 0 < a) :
    back.binary (some .fp32) .real .pow (.fin a) (.fin b) = .fin (a ^ b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.pow, h]
theorem back_sub (a b : ℝ) :
    back.binary (some .fp32) .real .sub (.fin a) (.fin b) = .fin (a + -b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.add, Ext.neg]
theorem back_negInf : back.negInf = Ext.negInf := rfl
theorem back_add_negInf (a : ℝ) :
    back.binary (some .fp32) .real .add (.fin a) .negInf = .negInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.add]
theorem back_sub_negInf (a : ℝ) :
    back.binary (some .fp32) .real .sub .negInf (.fin a) = .negInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.add, Ext.neg]
theorem back_cast_negInf (p s d) : back.cast p s d .negInf = .negInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply]
theorem back_cast_nan (p s d) : back.cast p s d .nan = .nan := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply]
theorem back_div_inf : back.binary (some .fp32) .real .div .posInf .posInf = .nan := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.div]
/-- Conversion to fp16 rounds to 11 bits and overflows beyond exponent 15. -/
theorem back_half_none (s) (a : ℝ) : back.cast none s .fp16 (.fin a) = nearestIn f11 a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]

theorem near24 (z k : ℤ) (hz : |z| ≤ 2 ^ 24) (hk : -149 ≤ k)
    (hi : |(z : ℝ) * (2 : ℝ) ^ k| < (2 : ℝ) ^ (128 : ℤ))
    (x : ℝ) (e : (z : ℝ) * (2 : ℝ) ^ k = x) : nearestIn f24 x = Ext.fin x := by
  subst e
  exact nearestIn_rep f24 (by norm_num) z k hz (by simpa [Format.jmin] using hk) (by simpa using hi)

theorem near8 (z k : ℤ) (hz : |z| ≤ 2 ^ 8) (hk : -133 ≤ k)
    (hi : |(z : ℝ) * (2 : ℝ) ^ k| < (2 : ℝ) ^ (128 : ℤ))
    (x : ℝ) (e : (z : ℝ) * (2 : ℝ) ^ k = x) : nearestIn f8 x = Ext.fin x := by
  subst e
  exact nearestIn_rep f8 (by norm_num) z k hz (by simpa [Format.jmin] using hk) (by simpa using hi)

theorem one24 : nearestIn f24 1 = Ext.fin 1 :=
  near24 1 0 (by norm_num) (by norm_num) (by norm_num) 1 (by norm_num)
theorem one8 : nearestIn f8 1 = Ext.fin 1 :=
  near8 1 0 (by norm_num) (by norm_num) (by norm_num) 1 (by norm_num)

theorem back_exp_zero : back.unary (some .fp32) .exp (.fin 0) = .fin 1 := by
  have h : back.unary (some .fp32) .exp (.fin 0) = nearestIn f24 1 := by
    simp [back, FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply,
      nearestExactSingle, exactSingle, arith, nearest, kindFormat, Ext.mul]
  rw [h, one24]
theorem back_exp_negInf : back.unary (some .fp32) .exp .negInf = .fin 0 := by
  have c : (0:ℝ) < 1.4426950408889634 := by norm_num
  simp [back, FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply,
    nearestExactSingle, exactSingle, arith, nearest, kindFormat, Ext.mul, Ext.isZero, Ext.positive, c, c.ne']
theorem back_exp_posInf : back.unary (some .fp32) .exp .posInf = .posInf := by
  have c : (0:ℝ) < 1.4426950408889634 := by norm_num
  simp [back, FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply,
    nearestExactSingle, exactSingle, arith, nearest, kindFormat, Ext.mul, Ext.isZero, Ext.positive, c, c.ne']

/-- A value at or beyond `2^16` overflows fp16. -/
theorem half_overflow {x : ℝ} (hx : (2 : ℝ) ^ (16 : ℤ) ≤ x) : nearestIn f11 x = .posInf := by
  have pos : 0 < x := lt_of_lt_of_le (two_zpow_pos _) hx
  have keep : roundQ 11 f11.jmin ((1 : ℤ) * (2 : ℝ) ^ (16 : ℤ)) = (1 : ℤ) * (2 : ℝ) ^ (16 : ℤ) :=
    roundQ_of_int_mul (p := 11) (by norm_num) f11.jmin 1 16 (by norm_num) (by norm_num [Format.jmin])
  have mono := roundQ_mono (p := 11) (by norm_num) f11.jmin
    (show ((1 : ℤ) : ℝ) * (2 : ℝ) ^ (16 : ℤ) ≤ x by simpa using hx)
  rw [keep] at mono
  have big : ¬ |roundQ f11.prec f11.jmin x| < (2 : ℝ) ^ (f11.emax + 1) := by
    have : (2 : ℝ) ^ (16 : ℤ) ≤ |roundQ 11 f11.jmin x| :=
      le_trans (by simpa using mono) (le_abs_self _)
    simpa using not_lt.mpr this
  simp only [nearestIn, big, ite_false, pos, ite_true]

/-! ### Row reductions -/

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
  apply Exact.foldl_max_le
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  exact h k

/-- The fp32 sum of a row of finite values is exact. -/
theorem sum_row {rows width : Nat} (xs : Values Ext .real [rows,width]) (i : TileIndex [rows,1])
    (f : Fin width → ℝ)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [rows,width] 1 i k) = .fin (f k)) :
    back.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true xs i = .fin (∑ k, f k) := by
  show FP.ScalarReduction.value (algebraOf N plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [rows,width] 1 Bool.true xs i) f h _).trans ?_
  exact congrArg Ext.fin (Exact.plan_sum f _)

/-! ### Matrix products of bf16 tiles -/

/-- One accumulation step of a tensor-core product: add the exact product,
round the sum to fp32. -/
def fuse (acc x y : Ext) : Ext := N.apply (some .mma) none .fp32 (acc.add (x.mul y))

/-- The product of two bf16 tiles: fused steps in index order. -/
def dot : {m k n : Nat} → Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .real [m,n] :=
  fun {_ k _} a b i => ofFloat .fp32 ((List.finRange k).foldl (fun acc t =>
    fuse acc (toFloat .bf16 (a (i.1,t,PUnit.unit))) (toFloat .bf16 (b (t,i.2.1,PUnit.unit))))
    (N.round none none .fp32 0))

theorem round32 (k : Kind) (p : Option ComputeDType) (x : ℝ) :
    N.round k p .fp32 x = N.round k none .fp32 x := by
  have f : format p .fp32 = format none .fp32 := by
    rcases p with _ | c
    · rfl
    · cases c <;> rfl
  simp [N, nearestExactSingle, exactSingle, nearest, f]

theorem apply32 (k : Kind) (p : Option ComputeDType) (x : Ext) :
    N.apply k p .fp32 x = N.apply k none .fp32 x := by
  cases x <;> simp [Rounding.apply, round32 k p]

theorem dot_supported (p : Option ComputeDType) {m k n : Nat}
    (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) :
    back.dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b = some (dot a b) := by
  have f8 : ∀ p, (format p .bf16).prec = 8 := by
    intro p; rcases p with _ | c <;> rfl
  have e := apply32 (some .mma) p
  have e0 := round32 none p 0
  simp [back, FP.ScalarReduction.algebra, algebraOf, dotSpec, f8, floatOf, dotValues, dotEntry, plans, e, e0]
  rfl

theorem fuse_fin (s a b : ℝ) : fuse (.fin s) (.fin a) (.fin b) = nearestIn f24 (s + a * b) := by
  simp [fuse, Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format,
    Ext.add, Ext.mul]

theorem fuse_nan (x y : Ext) : fuse .nan x y = .nan := by
  cases x <;> cases y <;> simp [fuse, Rounding.apply, Ext.add, Ext.mul]

theorem fuse_nan_left (acc y : Ext) : fuse acc .nan y = .nan := by
  cases acc <;> cases y <;> simp [fuse, Rounding.apply, Ext.add, Ext.mul]

theorem seed_zero : N.round none none .fp32 0 = Ext.fin 0 := by
  have h : N.round none none .fp32 0 = nearestIn f24 0 := by
    simp [N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]
  rw [h, nearestIn_zero]

/-- Steps whose product is zero keep a representable partial sum. -/
theorem chain_keep {k : Nat} (x y : Fin k → Ext) (f g : Fin k → ℝ)
    (hx : ∀ t, x t = .fin (f t)) (hy : ∀ t, y t = .fin (g t)) (l : List (Fin k)) (s : ℝ)
    (rep : nearestIn f24 s = .fin s) (zero : ∀ t ∈ l, f t * g t = 0) :
    l.foldl (fun acc t => fuse acc (x t) (y t)) (.fin s) = .fin s := by
  induction l with
  | nil => rfl
  | cons t ts ih =>
    rw [List.foldl_cons, hx, hy, fuse_fin, zero t (List.mem_cons_self ..), add_zero, rep]
    exact ih fun u hu => zero u (List.mem_cons_of_mem _ hu)

theorem chain_nan {k : Nat} (x y : Fin k → Ext) (l : List (Fin k)) :
    l.foldl (fun acc t => fuse acc (x t) (y t)) .nan = .nan := by
  induction l with
  | nil => rfl
  | cons t ts ih => rw [List.foldl_cons, fuse_nan]; exact ih

/-- An entry whose only nonzero product is the first one, with a representable value. -/
theorem dot_first {m k n : Nat} (a : Values Ext .bf16 [m,k+1]) (b : Values Ext .bf16 [k+1,n])
    (i : Fin m) (j : Fin n) (f g : Fin (k+1) → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t))
    (rep : nearestIn f24 (f 0 * g 0) = .fin (f 0 * g 0)) (zero : ∀ t : Fin k, f t.succ * g t.succ = 0) :
    dot a b (i,j,PUnit.unit) = Ext.fin (f 0 * g 0) := by
  show (List.finRange (k+1)).foldl (fun acc t => fuse acc (a (i,t,PUnit.unit)) (b (t,j,PUnit.unit)))
    (N.round none none .fp32 0) = _
  rw [seed_zero, List.finRange_succ, List.foldl_cons, ha, hb, fuse_fin, zero_add, rep]
  apply chain_keep _ _ f g ha hb _ _ rep
  intro t ht
  obtain ⟨u, -, rfl⟩ := List.mem_map.mp ht
  exact zero u

/-- An entry all of whose products are zero. -/
theorem dot_zero {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n])
    (i : Fin m) (j : Fin n) (f g : Fin k → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t))
    (zero : ∀ t, f t * g t = 0) :
    dot a b (i,j,PUnit.unit) = Ext.fin 0 := by
  show (List.finRange k).foldl (fun acc t => fuse acc (a (i,t,PUnit.unit)) (b (t,j,PUnit.unit)))
    (N.round none none .fp32 0) = _
  rw [seed_zero]
  exact chain_keep _ _ f g ha hb _ _ (nearestIn_zero _) fun t _ => zero t

/-- A NaN in the first position of the left row makes the entry NaN. -/
theorem dot_nan {m k n : Nat} (a : Values Ext .bf16 [m,k+1]) (b : Values Ext .bf16 [k+1,n])
    (i : Fin m) (j : Fin n) (ha : a (i,(0 : Fin (k+1)),PUnit.unit) = Ext.nan) :
    dot a b (i,j,PUnit.unit) = Ext.nan := by
  show (List.finRange (k+1)).foldl (fun acc t => fuse acc (a (i,t,PUnit.unit)) (b (t,j,PUnit.unit)))
    (N.round none none .fp32 0) = _
  rw [List.finRange_succ, List.foldl_cons, ha, fuse_nan_left]
  exact chain_nan _ _ _

end
end VeriTile.Bench.RoundedExt.Single
