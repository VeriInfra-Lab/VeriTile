import VeriTile.Triton.Float.Rounded.NearestBinade
import Mathlib.Analysis.Complex.ExponentialBounds
namespace VeriTile.Bench.Examples.OnlineSoftmax.RoundedFP.Numbers
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.RoundedExt.Single
noncomputable section

def e1 : ℝ := 12343986 / (2:ℝ)^25
def e2 : ℝ := 9082197 / (2:ℝ)^26

private theorem exp_neg_one_bounds :
    (0.3678794411:ℝ) < Real.exp (-1) ∧ Real.exp (-1) < 0.3678794413 := by
  rw [Real.exp_neg,←one_div]
  have pos := Real.exp_pos 1
  constructor
  · apply (lt_div_iff₀ pos).2
    norm_num
    linarith [Real.exp_one_lt_d9]
  · apply (div_lt_iff₀ pos).2
    norm_num
    linarith [Real.exp_one_gt_d9]

private theorem exp_neg_two_bounds :
    (0.1353352831:ℝ) < Real.exp (-2) ∧ Real.exp (-2) < 0.1353352834 := by
  have e : Real.exp (-2) = (Real.exp (-1))^2 := by
    rw [pow_two,←Real.exp_add]; norm_num
  rw [e]
  have hlo := exp_neg_one_bounds.1
  have hhi := exp_neg_one_bounds.2
  constructor
  · have h:=mul_lt_mul_of_pos_right hlo (show 0<Real.exp (-1) from Real.exp_pos _)
    nlinarith
  · have h:=mul_lt_mul_of_pos_right hhi (show 0<Real.exp (-1) from Real.exp_pos _)
    nlinarith

theorem exp_neg_one_nearest : back.unary (some .fp32) .libdeviceExp (.fin (-1)) = .fin e1 := by
  have hlo:=exp_neg_one_bounds.1
  have hhi:=exp_neg_one_bounds.2
  have h:=nearestIn_binade f24 (-2) 12343986 (Real.exp (-1))
    (by norm_num;linarith) (by norm_num;linarith) (by norm_num [Format.jmin])
    (by norm_num;rw [abs_lt];constructor <;> linarith) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,
    nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  convert h using 2 <;> norm_num [e1]

theorem exp_neg_two_nearest : back.unary (some .fp32) .libdeviceExp (.fin (-2)) = .fin e2 := by
  have hlo:=exp_neg_two_bounds.1
  have hhi:=exp_neg_two_bounds.2
  have h:=nearestIn_binade f24 (-3) 9082197 (Real.exp (-2))
    (by norm_num;linarith) (by norm_num;linarith) (by norm_num [Format.jmin])
    (by norm_num;rw [abs_lt];constructor <;> linarith) (by norm_num)
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,unaryFin,
    nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]
  convert h using 2 <;> norm_num [e2]

theorem exp_product_diff : e1*e1 ≠ e2 := by norm_num [e1,e2]

#axiomsClean exp_neg_one_nearest
#axiomsClean exp_neg_two_nearest
#axiomsClean exp_product_diff
end
end VeriTile.Bench.Examples.OnlineSoftmax.RoundedFP.Numbers
