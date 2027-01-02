import VeriTile.Triton.Float.Rounded.Core
import VeriTile.Triton.Float.Rounded.Nearest

/-! Roundings that admit the rule table: the exact backend, the backend whose
fp32 arithmetic is exact, and round-to-nearest with overflow and gradual
underflow. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural FP.Guarded FP.ScalarArithmetic
open Classical
noncomputable section
/-! ### Roundings that admit the table -/

/-- If fp32 arithmetic never rounds, every rule of the table holds. -/
theorem admits_of_exact_single (r : Rounding)
    (h : ∀ x, r.round none (some .fp32) .real x = .fin x)
    (hd : ∀ x, r.round (some .divFull) (some .fp32) .real x = .fin x) : Admits r := by
  intro atom _ a b c hin dots
  cases atom
  all_goals
    simp only [Inputs, guards] at hin
  case addCommute | mulCommute | cancel =>
    obtain ⟨⟨a, -, rfl⟩, ⟨b, -, rfl⟩⟩ := hin
    simp [leftValue, rightValue, FP.ScalarArithmetic.add, FP.ScalarArithmetic.sub,
      FP.ScalarArithmetic.mul, algebraOf, Rounding.apply, binaryExact, format, hd, Ext.add, Ext.mul, Ext.neg, h]
    try ring
  case addAssociate | mulAssociate | mulDistribute =>
    obtain ⟨⟨a, -, rfl⟩, ⟨b, -, rfl⟩, ⟨c, -, rfl⟩⟩ := hin
    simp [leftValue, rightValue, FP.ScalarArithmetic.add, FP.ScalarArithmetic.mul,
      algebraOf, Rounding.apply, binaryExact, format, hd, Ext.add, Ext.mul, h]
    ring
  case addZero | mulOne | divOne =>
    obtain ⟨a, -, rfl⟩ := hin
    simp [leftValue, rightValue, FP.ScalarArithmetic.add, FP.ScalarArithmetic.mul,
      FP.ScalarArithmetic.div, FP.ScalarArithmetic.zero, FP.ScalarArithmetic.one,
      algebraOf, Rounding.apply, binaryExact, format, hd, Ext.add, Ext.mul, Ext.div, h]
  case divMulRcp =>
    obtain ⟨⟨a, -, rfl⟩, ⟨b, -, rfl⟩, hb⟩ := hin
    have hb' : b ≠ 0 := fun e => hb (by rw [e])
    simp [leftValue, rightValue, FP.ScalarArithmetic.mul, FP.ScalarArithmetic.div,
      FP.ScalarArithmetic.one, algebraOf, Rounding.apply, binaryExact, format, hd, Ext.mul, Ext.div, h, hb']
    field_simp
  case mulRcpCancel =>
    obtain ⟨⟨a, -, rfl⟩, ha⟩ := hin
    have ha' : a ≠ 0 := fun e => ha (by rw [e])
    simp [leftValue, rightValue, FP.ScalarArithmetic.mul, FP.ScalarArithmetic.div,
      FP.ScalarArithmetic.one, algebraOf, Rounding.apply, binaryExact, format, hd, Ext.mul, Ext.div, h, ha']

theorem fmaContract_of_exact_single (r : Rounding)
    (h : ∀ x, r.round none (some .fp32) .real x = .fin x) : FmaContract r := by
  rintro plans a b c ⟨a, -, rfl⟩ ⟨b, -, rfl⟩ ⟨c, -, rfl⟩
  simp [FP.ScalarArithmetic.add, FP.ScalarArithmetic.mul, algebraOf, Rounding.apply, binaryExact,
    Ext.add, Ext.mul, h]

/-- No rounding anywhere: exact real arithmetic. -/
def exact : Rounding where
  grid _ _ := Set.univ
  round _ _ _ x := .fin x
  into _ _ _ _ _ _ := trivial
  exactOn _ _ _ _ := rfl
  near k p d x y h := by
    injection h with h; subst h; simpa using allowance_nonneg k p d x
  finite _ _ _ x _ := ⟨x, rfl⟩
  odd _ _ _ := rfl
  mono _ _ x x' y y' h hy hy' := by injection hy with hy; injection hy' with hy'; subst hy hy'; exact h

theorem exact_admits : Admits exact := admits_of_exact_single exact (fun _ => rfl) (fun _ => rfl)

theorem exact_admitsTable : AdmitsTable exact :=
  ⟨exact_admits, fmaContract_of_exact_single exact (fun _ => rfl),
    mmaAddZero_of_none exact (fun _ _ => rfl)⟩

/-- The kinds that make up fp32 arithmetic: correctly rounded operations and fp32 division. -/
def arith (k : Kind) : Prop := k = none ∨ k = some .divFull

/-- fp32 arithmetic (division included) exact; every other operation,
conversion and library function rounds as in an arbitrary given rounding `n`. -/
def exactSingle (n : Rounding) : Rounding where
  grid p d := if p = some .fp32 ∧ d = .real then Set.univ else n.grid p d
  round k p d x := if arith k ∧ p = some .fp32 ∧ d = .real then .fin x else n.round k p d x
  into k p d x y hy := by
    by_cases hpd : p = some .fp32 ∧ d = .real
    · simp [hpd]
    · have : ¬ (arith k ∧ p = some .fp32 ∧ d = .real) := fun h => hpd h.2
      simp only [this, ite_false] at hy
      simpa [hpd] using n.into k p d x y hy
  exactOn p d x hx := by
    by_cases hpd : p = some .fp32 ∧ d = .real
    · simp [hpd, arith]
    · have hx' : x ∈ n.grid p d := by simpa [hpd] using hx
      simpa [hpd] using n.exactOn p d x hx'
  near k p d x y h := by
    by_cases c : arith k ∧ p = some .fp32 ∧ d = .real
    · simp only [c, and_self, ite_true] at h
      injection h with h; subst h; simpa using allowance_nonneg k p d x
    · simp only [c, ite_false] at h
      exact n.near k p d x y h
  finite k p d x hx := by
    by_cases c : arith k ∧ p = some .fp32 ∧ d = .real
    · exact ⟨x, by simp [c]⟩
    · simpa [c] using n.finite k p d x hx
  odd p d x := by
    by_cases c : p = some .fp32 ∧ d = .real
    · simp [c, arith, Ext.neg]
    · simpa [c] using n.odd p d x
  mono p d x x' y y' h hy hy' := by
    by_cases c : p = some .fp32 ∧ d = .real
    · simp only [c, arith, true_or, and_self, ite_true] at hy hy'
      injection hy with hy; injection hy' with hy'; subst hy hy'; exact h
    · simp only [c, and_false, ite_false] at hy hy'
      exact n.mono p d x x' y y' h hy hy'

theorem exactSingle_admits (n : Rounding) : Admits (exactSingle n) :=
  admits_of_exact_single _ (fun _ => by simp [exactSingle, arith]) (fun _ => by simp [exactSingle, arith])

/-! ### A real rounding: nearest, ties to even, with overflow and gradual underflow -/

/-- The subnormal spacing exponent of a format. -/
def Format.jmin (f : Format) : ℤ := f.tinyExp + 1

theorem format_tiny_small (p d) : (format p d).tinyExp + 2 ≤ (format p d).emax := by
  cases d <;> first | decide | (rcases p with _ | p <;> first | decide | (cases p <;> decide))

open VeriTile.Bench.Nearest in
/-- Round to nearest with the format's significand width, ties to even, with
gradual underflow; a result at or beyond `2^(emax+1)` overflows to the infinity
of the same sign. -/
def nearestIn (f : Format) (x : ℝ) : Ext :=
  if |roundQ f.prec f.jmin x| < (2 : ℝ) ^ (f.emax + 1) then .fin (roundQ f.prec f.jmin x)
  else if 0 < x then .posInf else .negInf

open VeriTile.Bench.Nearest in
theorem nearestIn_fin {f : Format} {x y : ℝ} (h : nearestIn f x = .fin y) :
    y = roundQ f.prec f.jmin x ∧ |y| < (2 : ℝ) ^ (f.emax + 1) := by
  unfold nearestIn at h
  split_ifs at h with c
  · injection h with h; subst h; exact ⟨rfl, c⟩

open VeriTile.Bench.Nearest in
theorem nearestIn_finite (f : Format) (hp : 1 ≤ f.prec) (ht : f.tinyExp + 2 ≤ f.emax)
    (x : ℝ) (hx : |x| ≤ (2 : ℝ) ^ f.emax) : ∃ y, nearestIn f x = .fin y := by
  refine ⟨roundQ f.prec f.jmin x, ?_⟩
  have e := abs_roundQ_sub_le f.prec f.jmin x
  have half : (2 : ℝ) ^ (-(f.prec : ℤ)) ≤ 1 / 2 := by
    calc (2 : ℝ) ^ (-(f.prec : ℤ)) ≤ (2 : ℝ) ^ (-1 : ℤ) :=
          zpow_le_zpow_right₀ (by norm_num) (by omega)
      _ = 1 / 2 := by norm_num
  have small : (2 : ℝ) ^ f.jmin / 2 ≤ (2 : ℝ) ^ f.emax / 4 := by
    have : (2 : ℝ) ^ f.jmin ≤ (2 : ℝ) ^ (f.emax - 1) :=
      zpow_le_zpow_right₀ (by norm_num) (by unfold Format.jmin; omega)
    rw [zpow_sub₀ (by norm_num), zpow_one] at this
    linarith
  have tri : |roundQ f.prec f.jmin x| ≤ |roundQ f.prec f.jmin x - x| + |x| := by
    calc |roundQ f.prec f.jmin x| = |(roundQ f.prec f.jmin x - x) + x| := by ring_nf
      _ ≤ _ := abs_add_le _ _
  have lt : |roundQ f.prec f.jmin x| < (2 : ℝ) ^ (f.emax + 1) := by
    have pos := zpow_pos (by norm_num : (0 : ℝ) < 2) f.emax
    rw [zpow_add₀ (by norm_num), zpow_one]
    nlinarith [abs_nonneg x]
  simp only [nearestIn, lt, ite_true]

/-- The format a TF32 input conversion rounds to: 11 significant bits, when
the surrounding format is fp32 or narrower. -/
def tf32Of (f : Format) : Format := { f with prec := if f.prec ≤ 24 then min 11 f.prec else f.prec }

theorem tf32Of_prec_le (f : Format) : (tf32Of f).prec ≤ f.prec := by
  unfold tf32Of; dsimp only; split_ifs <;> omega

theorem tf32Of_prec_pos (f : Format) (h : 1 ≤ f.prec) : 1 ≤ (tf32Of f).prec := by
  unfold tf32Of; dsimp only; split_ifs <;> omega

theorem tf32_roundoff (p d) :
    (2 : ℝ) ^ (-((tf32Of (format p d)).prec : ℤ)) ≤ 16384 * roundoff p d := by
  rcases p with _ | (_ | _ | _ | _) <;> cases d <;> norm_num [format, tf32Of, roundoff]

/-- Which format a given kind of operation rounds to. -/
def kindFormat (k : Kind) (f : Format) : Format :=
  match k with
  | some .tf32 => tf32Of f
  | _ => f

open VeriTile.Bench.Nearest in
/-- Every operation, conversion and library function is rounded to nearest in
the format in force; a TF32 input conversion keeps 11 significant bits. -/
def nearest : Rounding where
  grid p d := {y | roundQ (format p d).prec (format p d).jmin y = y ∧
    |y| < (2 : ℝ) ^ ((format p d).emax + 1)}
  round k p d x := nearestIn (kindFormat k (format p d)) x
  into k p d x y h := by
    obtain ⟨e, lt⟩ := nearestIn_fin h
    have same : (kindFormat k (format p d)).emax = (format p d).emax ∧
        (kindFormat k (format p d)).jmin = (format p d).jmin := by
      rcases k with _ | f <;> [exact ⟨rfl, rfl⟩; (cases f <;> exact ⟨rfl, rfl⟩)]
    have le : (kindFormat k (format p d)).prec ≤ (format p d).prec := by
      rcases k with _ | f
      · exact le_rfl
      · cases f <;> first | exact le_rfl | exact tf32Of_prec_le _
    refine ⟨?_, same.1 ▸ lt⟩
    rw [e, same.2]
    exact roundQ_coarse (format_prec_pos p d) le le_rfl x
  exactOn p d x hx := by
    obtain ⟨fix, lt⟩ := hx
    simp only [kindFormat, nearestIn, fix, lt, ite_true]
  near k p d x y h := by
    obtain ⟨e, -⟩ := nearestIn_fin h
    subst e
    have err := abs_roundQ_sub_le (kindFormat k (format p d)).prec (kindFormat k (format p d)).jmin x
    have tinyEq : (2 : ℝ) ^ (kindFormat k (format p d)).jmin / 2 = tiny p d := by
      have : (kindFormat k (format p d)).jmin = (format p d).tinyExp + 1 := by
        rcases k with _ | f <;> [rfl; (cases f <;> rfl)]
      rw [this, zpow_add₀ (by norm_num), zpow_one]; unfold tiny; ring
    rw [tinyEq] at err
    have t : 0 ≤ tiny p d := (zpow_pos (by norm_num) _).le
    have ax := abs_nonneg x
    have rel : (2 : ℝ) ^ (-((kindFormat k (format p d)).prec : ℤ)) ≤ slack k * roundoff p d := by
      have r0 : 0 ≤ roundoff p d := (zpow_pos (by norm_num) _).le
      rcases k with _ | f
      · simp [kindFormat, slack, roundoff]
      · cases f
        case tf32 => simpa [kindFormat, slack] using tf32_roundoff p d
        all_goals exact le_mul_of_one_le_left r0 (slack_ge_one _)
    have s1 := slack_ge_one k
    have : (2 : ℝ) ^ (-((kindFormat k (format p d)).prec : ℤ)) * |x| ≤ slack k * roundoff p d * |x| :=
      mul_le_mul_of_nonneg_right rel ax
    nlinarith
  finite k p d x hx := by
    have hp : 1 ≤ (kindFormat k (format p d)).prec := by
      rcases k with _ | f
      · exact format_prec_pos p d
      · cases f <;> first | exact format_prec_pos p d | exact tf32Of_prec_pos _ (format_prec_pos p d)
    have ht : (kindFormat k (format p d)).tinyExp + 2 ≤ (kindFormat k (format p d)).emax := by
      rcases k with _ | f <;> [exact format_tiny_small p d; (cases f <;> exact format_tiny_small p d)]
    have hx' : |x| ≤ (2 : ℝ) ^ (kindFormat k (format p d)).emax := by
      rcases k with _ | f <;> [exact hx; (cases f <;> exact hx)]
    exact nearestIn_finite _ hp ht x hx'
  odd p d x := by
    simp only [kindFormat, nearestIn]
    by_cases c : |roundQ (format p d).prec (format p d).jmin x| < (2 : ℝ) ^ ((format p d).emax + 1)
    · erw [ite_eq_left c, ite_eq_left (by rwa [roundQ_neg, abs_neg]), roundQ_neg]
      rfl
    · erw [ite_eq_right c, ite_eq_right (by rwa [roundQ_neg, abs_neg])]
      have z : x ≠ 0 := by
        rintro rfl
        have : roundQ (format p d).prec (format p d).jmin 0 = 0 := by
          have z : rne (0 : ℝ) = 0 := by simpa using rne_int 0
          simp [roundQ, z]
        rw [this] at c
        simp at c
        exact absurd (zpow_pos (by norm_num : (0 : ℝ) < 2) _) (not_lt.mpr c)
      rcases lt_or_gt_of_ne z with h | h <;> simp [h, h.not_gt, Ext.neg]
  mono p d x x' y y' h hy hy' := by
    obtain ⟨e, -⟩ := nearestIn_fin hy
    obtain ⟨e', -⟩ := nearestIn_fin hy'
    rw [e, e']
    exact roundQ_mono (format_prec_pos p d) _ h

/-- The rounding used for precision counterexamples: fp32 arithmetic is exact
(so the rule table is admitted) and everything else rounds to nearest. -/
def nearestExactSingle : Rounding := exactSingle nearest

theorem nearestExactSingle_admits : Admits nearestExactSingle := exactSingle_admits nearest

theorem nearest_mma (p d) : nearest.round (some .mma) p d = nearest.round none p d := rfl

theorem nearestExactSingle_admitsTable : AdmitsTable nearestExactSingle :=
  ⟨nearestExactSingle_admits, fmaContract_of_exact_single _ (fun _ => by simp [nearestExactSingle, exactSingle, arith]),
    ⟨fun p d x y hy => by
        have e : nearestExactSingle.round (some .mma) p d = nearest.round (some .mma) p d := by
          funext z; simp [nearestExactSingle, exactSingle, arith]
        rw [e] at hy ⊢
        exact (mmaAddZero_of_none nearest nearest_mma).1 p d x y hy,
      fun p d => by
        have e : nearestExactSingle.round (some .mma) p d = nearest.round (some .mma) p d := by
          funext z; simp [nearestExactSingle, exactSingle, arith]
        rw [e]; exact (mmaAddZero_of_none nearest nearest_mma).2 p d⟩⟩

#axiomsClean exact_admits
#axiomsClean exactSingle_admits
#axiomsClean nearestExactSingle_admits
#axiomsClean nearestExactSingle_admitsTable
end
end VeriTile.Bench.RoundedExt
