import VeriTile.Triton.Float.Rounded.Roundings

/-! Consequences of the whole scalar rule table and FMA contraction for the
model's representable grid. CANCEL makes addition finite and strictly
order-preserving on the grid; distributivity makes multiplication finite.
Reciprocal cancellation and associativity exclude zero squares of nonzero
grid points. FMA contraction makes the product rounding residual round to
zero; this gives arbitrarily small positive grid points, exact products,
and exact inverses. Ratios of translates of those small points are
arbitrarily close to one, so monotonicity forces every finite ordinary
rounding to be exact. Scaling puts every real in the grid; DIV-ONE then
forces divFull to be exact too.

This concerns the rounded-real specification, not IEEE arithmetic or a
claim about physical hardware. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

private abbrev grid32 (r : Rounding) := r.grid (some .fp32) .real
private abbrev q32 (r : Rounding) := r.round none (some .fp32) .real
private abbrev d32 (r : Rounding) := r.round (some .divFull) (some .fp32) .real

private theorem grid_neg (r : Rounding) {a : ℝ} (ha : a ∈ grid32 r) :
    -a ∈ grid32 r := by
  apply r.into none (some .fp32) .real (-a) (-a)
  rw [r.odd, r.exactOn _ _ _ ha]
  rfl

private theorem grid_zero (r : Rounding) : 0 ∈ grid32 r :=
  r.into _ _ _ _ _ (r.round_none_zero _ _)

private theorem guard32 (r : Rounding) {a : ℝ} (ha : a ∈ grid32 r) :
    guards r .finite (.fin a) := ⟨a,ha,rfl⟩

private theorem add_finite (r : Rounding) (h : Admits r) (plans : Plans)
    {a b : ℝ} (ha : a ∈ grid32 r) (hb : b ∈ grid32 r) :
    ∃ c, q32 r (a+b) = .fin c := by
  have law := h .cancel (by decide) (.fin a) (.fin (-b)) (.fin 0)
    ⟨guard32 r ha, guard32 r (grid_neg r hb)⟩ plans
  change r.apply none (some .fp32) .real ((q32 r (a + - -b)).add (.fin (-b))) = .fin a at law
  rw [neg_neg] at law
  cases eq : q32 r (a+b) with
  | fin c => exact ⟨c,rfl⟩
  | posInf | negInf | nan => simp [eq, Ext.add, Rounding.apply] at law

private theorem mul_finite (r : Rounding) (h : Admits r) (plans : Plans)
    {a b : ℝ} (ha : a ∈ grid32 r) (hb : b ∈ grid32 r) :
    ∃ c, q32 r (a*b) = .fin c := by
  have law := h .mulDistribute (by decide) (.fin a) (.fin b) (.fin (-b))
    ⟨guard32 r ha, guard32 r hb, guard32 r (grid_neg r hb)⟩ plans
  change r.apply none (some .fp32) .real ((.fin a : Ext).mul (q32 r (b + -b))) =
    r.apply none (some .fp32) .real ((q32 r (a*b)).add (q32 r (a * -b))) at law
  rw [add_neg_cancel, show q32 r 0 = .fin 0 from r.round_none_zero _ _, Ext.mul, MulZeroClass.mul_zero, Rounding.apply, r.round_none_zero] at law
  cases eq : q32 r (a*b) with
  | fin c => exact ⟨c,rfl⟩
  | posInf | negInf | nan =>
    cases e : q32 r (a * -b) <;> simp only [eq,e,Ext.add,Rounding.apply] at law <;> contradiction

private theorem product_residual (r : Rounding) (h : FmaContract r) (plans : Plans)
    {a b u : ℝ} (ha : a ∈ grid32 r) (hb : b ∈ grid32 r) (hu : q32 r (a*b) = .fin u) :
    q32 r (a*b-u) = .fin 0 := by
  have hg : u ∈ grid32 r := r.into _ _ _ _ _ hu
  have law := h plans (.fin a) (.fin b) (.fin (-u)) (guard32 r ha) (guard32 r hb)
    (guard32 r (grid_neg r hg))
  change r.apply none (some .fp32) .real ((q32 r (a*b)).add (.fin (-u))) =
    q32 r (a*b + -u) at law
  rw [hu, Ext.add, add_neg_cancel, Rounding.apply, r.round_none_zero] at law
  exact law.symm

private theorem positive_one (r : Rounding) :
    ∃ e, q32 r 1 = .fin e ∧ 0 < e := by
  obtain ⟨e,he⟩ := r.finite none (some .fp32) .real 1 (by norm_num [safeMax,format])
  have hn := r.near none (some .fp32) .real 1 e he
  have lt : |e-1| < 1 := hn.trans_lt (by norm_num [slack,roundoff,tiny,format])
  exact ⟨e,he,by linarith [(abs_lt.mp lt).1]⟩

private theorem mul_unit (r : Rounding) (h : Admits r) (plans : Plans)
    {a e : ℝ} (ha : a ∈ grid32 r) (he : q32 r 1 = .fin e) :
    q32 r (a*e) = .fin a := by
  have law := h .mulOne (by decide) (.fin a) (.fin 0) (.fin 0) (guard32 r ha) plans
  change r.apply none (some .fp32) .real ((.fin a : Ext).mul (q32 r 1)) = .fin a at law
  rw [he] at law
  exact law

private theorem inverse_rounded (r : Rounding) (h : Admits r) (plans : Plans)
    {a e : ℝ} (ha : a ∈ grid32 r) (ha' : a ≠ 0)
    (he : q32 r 1 = .fin e) (_he' : 0 < e) :
    ∃ b, d32 r (e/a) = .fin b ∧ q32 r (a*b) = .fin e := by
  have law := h .mulRcpCancel (by decide) (.fin a) (.fin 0) (.fin 0)
    ⟨guard32 r ha, by simp [guards,ha']⟩ plans
  change r.apply none (some .fp32) .real ((.fin a : Ext).mul
    (r.apply (some .divFull) (some .fp32) .real ((q32 r 1).div (.fin a)))) = q32 r 1 at law
  rw [he] at law
  simp only [Ext.div, ha', ite_false, Rounding.apply] at law
  cases eq : d32 r (e/a) with
  | fin b => exact ⟨b,rfl,by simpa [eq, Ext.mul,Rounding.apply] using law⟩
  | posInf | negInf =>
    by_cases hp : 0 < a <;> simp [eq, Ext.mul, Ext.isZero, Ext.positive, ha', hp] at law
  | nan => simp [eq, Ext.mul] at law

private theorem square_small (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    {a : ℝ} (ha : a ∈ grid32 r) (hp : 0<a) (hs : a<1/4) :
    ∃ y, y ∈ grid32 r ∧ 0<y ∧ y<a/2 := by
  obtain ⟨y,hy⟩ := mul_finite r h.1 plans ha ha
  have yg := r.into _ _ _ _ _ hy
  have yn : 0 ≤ y := r.mono _ _ 0 (a*a) 0 y (mul_nonneg hp.le hp.le)
    (r.round_none_zero _ _) hy
  obtain ⟨e,he,ep⟩ := positive_one r
  obtain ⟨b,hb,ab⟩ := inverse_rounded r h.1 plans ha hp.ne' he ep
  have bg : b ∈ grid32 r := r.into _ _ _ _ _ hb
  have nz : y ≠ 0 := by
    intro yz
    have law := h.1 .mulAssociate (by decide) (.fin a) (.fin a) (.fin b)
      ⟨guard32 r ha,guard32 r ha,guard32 r bg⟩ plans
    change r.apply none (some .fp32) .real ((q32 r (a*a)).mul (.fin b)) =
      r.apply none (some .fp32) .real ((.fin a : Ext).mul (q32 r (a*b))) at law
    rw [hy,yz,ab] at law
    simp only [Ext.mul,zero_mul,Rounding.apply,r.round_none_zero,mul_unit r h.1 plans ha he] at law
    exact hp.ne' (Ext.fin.inj law).symm
  have residual := product_residual r h.2.1 plans ha ha hy
  have negres : q32 r (y-a*a) = .fin 0 := by
    rw [show y-a*a = -(a*a-y) by ring]
    change r.round none (some .fp32) .real (-(a*a-y)) = _
    rw [r.odd]
    change (q32 r (a*a-y)).neg = _
    rw [residual]
    simp [Ext.neg]
  have lt : y < 2*(a*a) := by
    by_contra! hn
    have q := r.mono _ _ (a*a) (y-a*a) y 0 (by linarith) hy negres
    exact nz (le_antisymm q yn)
  exact ⟨y, yg, lt_of_le_of_ne yn (Ne.symm nz), lt.trans (by nlinarith)⟩

private theorem arbitrarily_small (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    (δ : ℝ) (hd : 0 < δ) : ∃ a, a ∈ grid32 r ∧ 0 < a ∧ a < δ := by
  let S : Set ℝ := {a | a ∈ grid32 r ∧ 0<a ∧ a<1/4}
  obtain ⟨a,ha⟩ := r.finite none (some .fp32) .real (1/8) (by norm_num [safeMax,format])
  have near := r.near none (some .fp32) .real (1/8) a ha
  have small : |a - 1/8| < 1/8 := near.trans_lt (by norm_num [slack,roundoff,tiny,format])
  have nonempty : S.Nonempty := ⟨a,r.into _ _ _ _ _ ha,by linarith [(abs_lt.mp small).1],
    by linarith [(abs_lt.mp small).2]⟩
  have bounded : BddBelow S := ⟨0,fun _ hx => hx.2.1.le⟩
  have infn : 0 ≤ sInf S := le_csInf nonempty fun _ hx => hx.2.1.le
  have infz : sInf S=0 := by
    by_contra hn
    have infp : 0<sInf S := lt_of_le_of_ne infn (Ne.symm hn)
    obtain ⟨x,hx,hlt⟩ := exists_lt_of_csInf_lt nonempty (show sInf S < 2*sInf S by linarith)
    obtain ⟨y,yg,yp,yl⟩ := square_small r h plans hx.1 hx.2.1 hx.2.2
    have ym : y ∈ S := ⟨yg,yp,by linarith [hx.2.2]⟩
    have low := csInf_le bounded ym
    linarith
  obtain ⟨x,hx,lt⟩ := exists_lt_of_csInf_lt nonempty (show sInf S<δ by rwa [infz])
  exact ⟨x,hx.1,hx.2.1,lt⟩

private theorem mul_exact_on_grid (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    {a b : ℝ} (ha : a ∈ grid32 r) (hb : b ∈ grid32 r) :
    q32 r (a*b) = .fin (a*b) := by
  obtain ⟨y,hy⟩ := mul_finite r h.1 plans ha hb
  have er := product_residual r h.2.1 plans ha hb hy
  have eq : a*b-y=0 := by
    rcases lt_trichotomy (a*b-y) 0 with neg|eq|pos
    · obtain ⟨z,zg,zp,zlt⟩ := arbitrarily_small r h plans (-(a*b-y)) (by linarith)
      have er' : q32 r (-(a*b-y))=.fin 0 := by
        change r.round none (some .fp32) .real (-(a*b-y)) = _
        rw [r.odd]
        change (q32 r (a*b-y)).neg = _
        rw [er]; simp [Ext.neg]
      have rr := r.mono _ _ z (-(a*b-y)) z 0 zlt.le (r.exactOn _ _ _ zg) er'
      linarith
    · exact eq
    · obtain ⟨z,zg,zp,zlt⟩ := arbitrarily_small r h plans (a*b-y) pos
      have rr := r.mono _ _ z (a*b-y) z 0 zlt.le (r.exactOn _ _ _ zg) er
      linarith
  rw [hy,show y=a*b by linarith]

private theorem grid_mul (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    {a b : ℝ} (ha : a ∈ grid32 r) (hb : b ∈ grid32 r) : a*b ∈ grid32 r :=
  r.into _ _ _ _ _ (mul_exact_on_grid r h plans ha hb)

private theorem one_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans) :
    q32 r 1 = .fin 1 := by
  obtain ⟨e,he,ep⟩ := positive_one r
  have eg : e ∈ grid32 r := r.into _ _ _ _ _ he
  have law := mul_unit r h.1 plans eg he
  rw [mul_exact_on_grid r h plans eg eg] at law
  have eq : e*e=e := Ext.fin.inj law
  have ee : e=1 := by
    have ee' : e*(e-1)=0 := by linarith
    exact sub_eq_zero.mp ((mul_eq_zero.mp ee').resolve_left ep.ne')
  rw [he,ee]

private theorem grid_one (r : Rounding) (h : AdmitsTable r) (plans : Plans) :
    1 ∈ grid32 r := r.into _ _ _ _ _ (one_exact r h plans)

private theorem grid_inv (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    {a : ℝ} (ha : a ∈ grid32 r) (hn : a ≠ 0) : a⁻¹ ∈ grid32 r := by
  obtain ⟨b,hb,hprod⟩ := inverse_rounded r h.1 plans ha hn (one_exact r h plans) (by norm_num)
  have bg : b ∈ grid32 r := r.into _ _ _ _ _ hb
  rw [mul_exact_on_grid r h plans ha bg] at hprod
  have eq : a*b=1 := Ext.fin.inj hprod
  have e : b=a⁻¹ := by
    rw [← one_div, eq_div_iff hn, mul_comm]
    exact eq
  rw [←e]
  exact bg

private theorem grid_div (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    {a b : ℝ} (ha : a ∈ grid32 r) (hb : b ∈ grid32 r) (hn : b≠0) : a/b ∈ grid32 r := by
  rw [div_eq_mul_inv]
  exact grid_mul r h plans ha (grid_inv r h plans hb hn)

private theorem add_cancel_shift (r : Rounding) (h : Admits r) (plans : Plans)
    {a b c : ℝ} (ha : a ∈ grid32 r) (hb : b ∈ grid32 r) (e : q32 r (a+b)=.fin c) :
    q32 r (c-b)=.fin a := by
  have law := h .cancel (by decide) (.fin a) (.fin (-b)) (.fin 0)
    ⟨guard32 r ha,guard32 r (grid_neg r hb)⟩ plans
  change r.apply none (some .fp32) .real ((q32 r (a + - -b)).add (.fin (-b))) = .fin a at law
  rw [neg_neg,e] at law
  exact law

private theorem add_strict (r : Rounding) (h : Admits r) (plans : Plans)
    {a b c u v : ℝ} (ha : a ∈ grid32 r) (hb : b ∈ grid32 r) (hc : c ∈ grid32 r)
    (lt : a<b) (hu : q32 r (a+c)=.fin u) (hv : q32 r (b+c)=.fin v) : u<v := by
  have le : u≤v := r.mono _ _ (a+c) (b+c) u v (by linarith) hu hv
  refine lt_of_le_of_ne le ?_
  intro e
  have au := add_cancel_shift r h plans ha hc hu
  have bv := add_cancel_shift r h plans hb hc hv
  rw [e,bv] at au
  exact lt.ne (Ext.fin.inj au).symm

/-- The exact products and inverses make the grid multiplicatively closed.
The infinitely many distinct translates of small positive grid points imply
that there are grid ratios arbitrarily close to, and strictly above, one. -/
private theorem just_above_one (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    (δ : ℝ) (hd : 0<δ) : ∃ q, q ∈ grid32 r ∧ 1<q ∧ q<1+δ := by
  let S : Set ℝ := {y | ∃ a, a∈grid32 r ∧ 0<a ∧ q32 r (a+1)=.fin y}
  have og := grid_one r h plans
  have lower : ∀ y∈S, (1:ℝ) ≤ y := by
    rintro y ⟨a,_,ap,eq⟩
    exact r.mono _ _ 1 (a+1) 1 y (by linarith) (one_exact r h plans) eq
  obtain ⟨a,ag,ap,_⟩ := arbitrarily_small r h plans 1 (by norm_num)
  obtain ⟨y,hy⟩ := add_finite r h.1 plans ag og
  have nonempty : S.Nonempty := ⟨y,a,ag,ap,hy⟩
  have bounded : BddBelow S := ⟨1,lower⟩
  obtain ⟨v,vm,vlt⟩ := exists_lt_of_csInf_lt nonempty (show sInf S<sInf S+δ by linarith)
  obtain ⟨b,bg,bp,bv⟩ := vm
  obtain ⟨a,ag,ap,ab⟩ := arbitrarily_small r h plans b bp
  obtain ⟨u,au⟩ := add_finite r h.1 plans ag og
  have um : u∈S := ⟨a,ag,ap,au⟩
  have uv : u<v := add_strict r h.1 plans ag bg og ab au bv
  have ulo : 1≤u := lower u um
  have up : 0<u := by linarith
  have gap : v-u<δ := by linarith [csInf_le bounded um]
  refine ⟨v/u,grid_div r h plans (r.into _ _ _ _ _ bv) (r.into _ _ _ _ _ au) up.ne',?_ ,?_⟩
  · exact (lt_div_iff₀ up).mpr (by linarith)
  · apply (div_lt_iff₀ up).mpr
    nlinarith [mul_le_mul_of_nonneg_left ulo hd.le]

private theorem positive_exact_of_finite (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    {x y : ℝ} (xp : 0<x) (eq : q32 r x=.fin y) : q32 r x=.fin x := by
  obtain ⟨a,ag,ap,ax⟩ := arbitrarily_small r h plans x xp
  have ay : a≤y := r.mono _ _ a x a y ax.le (r.exactOn _ _ _ ag) eq
  have yp : 0<y := ap.trans_le ay
  have yg : y∈grid32 r := r.into _ _ _ _ _ eq
  rcases lt_trichotomy x y with xy|xy|yx
  · have δ : 0<y/x-1 := by rw [sub_pos, lt_div_iff₀ xp]; linarith
    obtain ⟨q,qg,qp,qlt⟩ := just_above_one r h plans (y/x-1) δ
    have qpos : 0<q := by linarith
    have z := grid_div r h plans yg qg qpos.ne'
    have xz : x<y/q := by
      apply (lt_div_iff₀ qpos).mpr
      have fact : q<y/x := by linarith
      linarith [(lt_div_iff₀ xp).mp fact]
    have bad := r.mono _ _ x (y/q) y (y/q) xz.le eq (r.exactOn _ _ _ z)
    have : y/q<y := (div_lt_iff₀ qpos).mpr (by nlinarith)
    linarith
  · rwa [←xy] at eq
  · have δ : 0<x/y-1 := by rw [sub_pos, lt_div_iff₀ yp]; linarith
    obtain ⟨q,qg,qp,qlt⟩ := just_above_one r h plans (x/y-1) δ
    have fact : q<x/y := by linarith
    have zx : y*q<x := by linarith [(lt_div_iff₀ yp).mp fact]
    have z := grid_mul r h plans yg qg
    have bad := r.mono _ _ (y*q) x (y*q) y zx.le (r.exactOn _ _ _ z) eq
    nlinarith

private theorem moderate_exact (r : Rounding) (h : AdmitsTable r) (plans : Plans)
    (x : ℝ) (hx : |x| ≤ safeMax (some .fp32) .real) : q32 r x = .fin x := by
  rcases lt_trichotomy x 0 with neg|zero|pos
  · obtain ⟨y,hy⟩ := r.finite none (some .fp32) .real (-x) (by simpa using hx)
    have n := positive_exact_of_finite r h plans (neg_pos.mpr neg) hy
    have eq : q32 r (-(-x))=(q32 r (-x)).neg := r.odd _ _ _
    rw [n,neg_neg,Ext.neg,neg_neg] at eq
    exact eq
  · rw [zero]; exact r.round_none_zero _ _
  · obtain ⟨y,hy⟩ := r.finite none (some .fp32) .real x hx
    exact positive_exact_of_finite r h plans pos hy

private def witnessPlans : Plans where
  sums := fun _ _ _ _ _ => FP.Equational.ReductionPlan.withSeed _
  dots := fun k => .fusedChain (List.finRange k) (List.Perm.refl _)
  scans := fun n => FP.Equational.ReductionPlan.withSeed n

set_option maxRecDepth 4096 in
/-- The admitted table in this model forces the entire tagged fp32 real
arithmetic grid to contain every real, not just machine-representable values.
The proof uses no bound on the input of the conclusion. -/
theorem admitted_fp32_grid (r : Rounding) (h : AdmitsTable r) (x : ℝ) :
    x ∈ r.grid (some .fp32) .real := by
  let bound := safeMax (some .fp32) .real
  have bp : 0<bound := by dsimp [bound,safeMax]; positivity
  obtain ⟨a,ag,ap,alt⟩ := arbitrarily_small r h witnessPlans (bound/(|x|+1)) (by positivity)
  have xe : |x*a|≤bound := by
    rw [abs_mul, abs_of_pos ap]
    have fact := (lt_div_iff₀ (show 0 < |x| + 1 by positivity)).mp alt
    nlinarith
  have xg : x*a∈grid32 r := r.into _ _ _ _ _ (moderate_exact r h witnessPlans (x*a) xe)
  have ai := grid_inv r h witnessPlans ag ap.ne'
  have eq := grid_mul r h witnessPlans xg ai
  rwa [mul_assoc, mul_inv_cancel₀ ap.ne', mul_one] at eq

/-- Ordinary arithmetic and literals/conversions in the tagged fp32 real
slot are exact in every rounding that admits the table. -/
theorem admitted_fp32_exact (r : Rounding) (h : AdmitsTable r) (x : ℝ) :
    r.round none (some .fp32) .real x = .fin x :=
  r.exactOn _ _ x (admitted_fp32_grid r h x)

/-- DIV-ONE, applied after the entire grid has been established, also forces
the separately modelled div.full.f32 rounding to be exact. -/
theorem admitted_fp32_div_exact (r : Rounding) (h : AdmitsTable r) (x : ℝ) :
    r.round (some .divFull) (some .fp32) .real x = .fin x := by
  have law := h.1 .divOne (by decide) (.fin x) (.fin 0) (.fin 0)
    (guard32 r (admitted_fp32_grid r h x)) witnessPlans
  change r.apply (some .divFull) (some .fp32) .real ((.fin x : Ext).div (q32 r 1)) = .fin x at law
  rw [one_exact r h witnessPlans] at law
  simpa [Ext.div,Rounding.apply] using law

#axiomsClean admitted_fp32_grid
#axiomsClean admitted_fp32_exact
#axiomsClean admitted_fp32_div_exact
end
end VeriTile.Bench.RoundedExt
