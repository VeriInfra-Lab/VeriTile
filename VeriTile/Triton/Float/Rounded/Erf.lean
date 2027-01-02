import VeriTile.Triton.Float.Rounded.Model

/-! Two elementary bounds that separate the error function from a hyperbolic
tangent far from the origin: `erf b ≤ 1 - (2/√π)·e^{-(b+1)²}` and
`tanh z ≥ 1 - 2·e^{-2z}`. -/
namespace VeriTile.Bench.RoundedExt
open MeasureTheory Set
noncomputable section

theorem gauss_continuous : Continuous fun t : ℝ => Real.exp (-(t ^ 2)) := by fun_prop

/-- The Gaussian mass on `[0, c]` is at most the mass on the half line. -/
theorem gauss_le_half (c : ℝ) (hc : 0 ≤ c) :
    ∫ t in (0:ℝ)..c, Real.exp (-(t ^ 2)) ≤ Real.sqrt Real.pi / 2 := by
  have mass := integral_gaussian_Ioi 1
  have same : (fun x : ℝ => Real.exp (-1 * x ^ 2)) = fun t : ℝ => Real.exp (-(t ^ 2)) := by
    funext x; congr 1; ring
  rw [same, div_one] at mass
  have integrable : Integrable fun t : ℝ => Real.exp (-(t ^ 2)) := by
    have h := integrable_exp_neg_mul_sq (b := 1) one_pos
    rwa [same] at h
  rw [intervalIntegral.integral_of_le hc, ← mass]
  refine setIntegral_mono_set integrable.integrableOn ?_ ?_
  · exact Filter.Eventually.of_forall fun t => (Real.exp_pos _).le
  · exact (Ioc_subset_Ioi_self).eventuallySubset

theorem erf_le (b : ℝ) (hb : 0 ≤ b) :
    erfReal b ≤ 1 - 2 / Real.sqrt Real.pi * Real.exp (-((b + 1) ^ 2)) := by
  have split : (∫ t in (0:ℝ)..b, Real.exp (-(t ^ 2))) + ∫ t in b..(b + 1), Real.exp (-(t ^ 2)) =
      ∫ t in (0:ℝ)..(b + 1), Real.exp (-(t ^ 2)) :=
    intervalIntegral.integral_add_adjacent_intervals
      (gauss_continuous.intervalIntegrable _ _) (gauss_continuous.intervalIntegrable _ _)
  have tail : Real.exp (-((b + 1) ^ 2)) ≤ ∫ t in b..(b + 1), Real.exp (-(t ^ 2)) := by
    have constant : IntervalIntegrable (fun _ : ℝ => Real.exp (-((b + 1) ^ 2))) volume b (b + 1) :=
      continuous_const.intervalIntegrable _ _
    have mono := intervalIntegral.integral_mono_on (μ := volume) (a := b) (b := b + 1) (by linarith)
      constant (gauss_continuous.intervalIntegrable _ _)
      (fun t ht => Real.exp_le_exp.mpr (by
        have h1 : 0 ≤ t := hb.trans ht.1
        have h2 : t ≤ b + 1 := ht.2
        nlinarith))
    simpa using mono
  have whole := gauss_le_half (b + 1) (by linarith)
  have sp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  unfold erfReal
  have bound : (∫ t in (0:ℝ)..b, Real.exp (-(t ^ 2))) ≤
      Real.sqrt Real.pi / 2 - Real.exp (-((b + 1) ^ 2)) := by linarith
  calc 2 / Real.sqrt Real.pi * ∫ t in (0:ℝ)..b, Real.exp (-(t ^ 2))
      ≤ 2 / Real.sqrt Real.pi * (Real.sqrt Real.pi / 2 - Real.exp (-((b + 1) ^ 2))) :=
        mul_le_mul_of_nonneg_left bound (by positivity)
    _ = 1 - 2 / Real.sqrt Real.pi * Real.exp (-((b + 1) ^ 2)) := by field_simp

theorem tanh_ge (z : ℝ) : 1 - 2 * Real.exp (-(2 * z)) ≤ Real.tanh z := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have p := Real.exp_pos z
  have q := Real.exp_pos (-z)
  have e : Real.exp (-(2 * z)) = Real.exp (-z) * Real.exp (-z) := by
    rw [← Real.exp_add]; congr 1; ring
  have one : Real.exp z * Real.exp (-z) = 1 := by rw [← Real.exp_add]; simp
  rw [e, div_div_div_cancel_right₀ (by norm_num), le_div_iff₀ (by positivity)]
  nlinarith [mul_pos q q, mul_pos (mul_pos q q) q]

/-- Far enough out the hyperbolic tangent is closer to one than the error function. -/
theorem erf_lt_tanh (b z : ℝ) (hb : 0 ≤ b) (far : (b + 1) ^ 2 + 1 ≤ 2 * z) :
    erfReal b < Real.tanh z := by
  have sp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  have small : Real.sqrt Real.pi < 2 := by
    rw [show (2:ℝ) = Real.sqrt 4 by rw [show (4:ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_lt_sqrt Real.pi_pos.le Real.pi_lt_four
  have coefficient : 1 < 2 / Real.sqrt Real.pi := by rw [lt_div_iff₀ sp]; linarith
  have e2 : (2:ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp 1]
  have shift : Real.exp (-(2 * z)) * Real.exp 1 ≤ Real.exp (-((b + 1) ^ 2)) := by
    rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (by linarith)
  have pz := Real.exp_pos (-(2 * z))
  have pb := Real.exp_pos (-((b + 1) ^ 2))
  have gap : 2 * Real.exp (-(2 * z)) < 2 / Real.sqrt Real.pi * Real.exp (-((b + 1) ^ 2)) := by
    nlinarith
  linarith [erf_le b hb, tanh_ge z]

end
end VeriTile.Bench.RoundedExt
